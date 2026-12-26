#!/usr/bin/env bash
# Idempotent deploy script for vetto.org on app-test (164.90.255.17).
#
# Usage:
#   ./scripts/deploy_vetto.sh                  # Full deploy (tests + code + public data + service + nginx + verify)
#   ./scripts/deploy_vetto.sh --skip-data      # Fast code/UI-only deploy
#   ./scripts/deploy_vetto.sh --skip-tests     # Skip local pytest gate
#   ./scripts/deploy_vetto.sh --certbot        # Also run/renew Certbot TLS certificate for vetto.org + www.vetto.org
#
# Security guarantees:
#   - Strictly whitelists ONLY public-safe parquet/dossier artifacts.
#   - NEVER transfers stage1c/, state_registries/, iati_local/, blind_stage/, private_maps/, or local_fenced/.
#   - Preserves remote workbench_feedback.db* across redeploys so public Likes & Comments are never lost.
#   - Enforces USAID_PUBLIC_MODE=1, USAID_TRUST_PROXY=1, and --public on the remote service.

set -euo pipefail

SSH_HOST="vetto"
DOMAIN="vetto.org"
WWW_DOMAIN="www.vetto.org"
API_DOMAIN="api.vetto.org"
API_PORT="8766"
REMOTE_HOME="/home/vetto"
REMOTE_API="${REMOTE_HOME}/api"
REMOTE_WEB="${REMOTE_HOME}/web"
REMOTE_VENV="${REMOTE_HOME}/venv"
REMOTE_DATA="${REMOTE_API}/data"
SERVICE_NAME="vetto.service"
NGINX_CONF="/etc/nginx/conf.d/${DOMAIN}.conf"

SKIP_TESTS=0
SKIP_DATA=0
RUN_CERTBOT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-data)  SKIP_DATA=1; shift ;;
    --certbot)    RUN_CERTBOT=1; shift ;;
    --host)       SSH_HOST="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# 1. Local test gate
if [[ "${SKIP_TESTS}" -eq 0 ]]; then
  log "1/7 Running local workbench test suite..."
  if [[ -x "${REPO_ROOT}/.venv/bin/pytest" ]]; then
    "${REPO_ROOT}/.venv/bin/pytest" -q tests/test_workbench.py
  else
    pytest -q tests/test_workbench.py
  fi
else
  log "1/7 Skipping local tests (--skip-tests)."
fi

# 2. Check SSH & prepare remote directories + venv
log "2/7 Checking SSH connectivity to '${SSH_HOST}' and preparing remote directories..."
ssh -o BatchMode=yes "${SSH_HOST}" bash -s -- "${REMOTE_API}" "${REMOTE_WEB}" "${REMOTE_DATA}" "${REMOTE_VENV}" <<'REMOTE_PREP'
set -euo pipefail
REMOTE_API="$1"
REMOTE_WEB="$2"
REMOTE_DATA="$3"
REMOTE_VENV="$4"

mkdir -p \
  "${REMOTE_API}/src" \
  "${REMOTE_DATA}/parquet" \
  "${REMOTE_DATA}/artifacts/dossiers" \
  "${REMOTE_DATA}/artifacts/engagements" \
  "${REMOTE_DATA}/artifacts/reports" \
  "${REMOTE_DATA}/dossiers" \
  "${REMOTE_WEB}" \
  /home/vetto/deploy-backups

sudo mkdir -p /var/www/certbot
chmod 711 /home/vetto
chmod 755 "${REMOTE_WEB}"

if [[ ! -x "${REMOTE_VENV}/bin/python" ]]; then
  python3 -m venv "${REMOTE_VENV}"
  "${REMOTE_VENV}/bin/pip" install --upgrade pip --quiet
  "${REMOTE_VENV}/bin/pip" install --quiet duckdb pyarrow numpy scipy scikit-learn httpx lxml pydantic python-dotenv "psycopg[binary]"
fi
REMOTE_PREP

# 3. Sync source code & web static files
log "3/7 Syncing application source code to ${SSH_HOST}:${REMOTE_API}/src/ and web assets to ${REMOTE_WEB}/..."
rsync -az --delete \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.DS_Store' \
  "${REPO_ROOT}/src/" "${SSH_HOST}:${REMOTE_API}/src/"

rsync -az \
  "${REPO_ROOT}/src/workbench/static/index.html" \
  "${REPO_ROOT}/src/workbench/static/favicon.svg" \
  "${REPO_ROOT}/src/workbench/static/favicon.ico" \
  "${REPO_ROOT}/src/workbench/static/favicon-32x32.png" \
  "${REPO_ROOT}/src/workbench/static/apple-touch-icon.png" \
  "${SSH_HOST}:${REMOTE_WEB}/"

ssh -o BatchMode=yes "${SSH_HOST}" bash -s -- "${REMOTE_WEB}" <<'REMOTE_WEB_FILES'
set -euo pipefail
REMOTE_WEB="$1"
cat > "${REMOTE_WEB}/robots.txt" <<'ROBOTS'
User-agent: *
Allow: /
Disallow: /api/poi/
Disallow: /api/org-people
ROBOTS
chmod 644 \
  "${REMOTE_WEB}/index.html" \
  "${REMOTE_WEB}/favicon.svg" \
  "${REMOTE_WEB}/favicon.ico" \
  "${REMOTE_WEB}/favicon-32x32.png" \
  "${REMOTE_WEB}/apple-touch-icon.png" \
  "${REMOTE_WEB}/robots.txt"
REMOTE_WEB_FILES

# 4. Sync strictly public-safe data (whitelist only; never sync stage1c/local_fenced or overwrite feedback DB)
if [[ "${SKIP_DATA}" -eq 0 ]]; then
  log "4/7 Syncing strictly PUBLIC-SAFE parquet and dossier datasets..."

  # Small markdown/JSON artifacts & dossiers first (compressible -> -az)
  for artdir in dossiers engagements reports; do
    if [[ -d "${REPO_ROOT}/data/artifacts/${artdir}" ]]; then
      rsync -az --delete \
        --exclude='.DS_Store' \
        --exclude='workbench_feedback.db*' \
        "${REPO_ROOT}/data/artifacts/${artdir}/" \
        "${SSH_HOST}:${REMOTE_DATA}/artifacts/${artdir}/"
    fi
  done

  # Sync ONLY top-level public markdown dossiers (strictly exclude local_fenced/ and any subdirectory)
  if [[ -d "${REPO_ROOT}/data/dossiers" ]]; then
    rsync -az --delete \
      --include='/*.md' \
      --exclude='*' \
      "${REPO_ROOT}/data/dossiers/" \
      "${SSH_HOST}:${REMOTE_DATA}/dossiers/"
  fi

  # Parquet datasets (already binary-compressed -> -a --partial without -z)
  for subdir in detector_leads dol_form5500 normalized usaspending_prime irs990; do
    if [[ -d "${REPO_ROOT}/data/parquet/${subdir}" ]]; then
      rsync -a --partial --delete \
        --exclude='.DS_Store' \
        --exclude='*.tmp' \
        "${REPO_ROOT}/data/parquet/${subdir}/" \
        "${SSH_HOST}:${REMOTE_DATA}/parquet/${subdir}/"
    fi
  done

  if [[ -f "${REPO_ROOT}/data/parquet/irs_eo_bmf.parquet" ]]; then
    rsync -a --partial \
      "${REPO_ROOT}/data/parquet/irs_eo_bmf.parquet" \
      "${SSH_HOST}:${REMOTE_DATA}/parquet/irs_eo_bmf.parquet"
  fi
else
  log "4/7 Skipping data sync (--skip-data)."
fi

# Verify public data fence on remote host (fail closed if any restricted directory exists)
ssh -o BatchMode=yes "${SSH_HOST}" bash -s -- "${REMOTE_DATA}" <<'REMOTE_FENCE'
set -euo pipefail
REMOTE_DATA="$1"
for forbidden in \
  "${REMOTE_DATA}/parquet/stage1c" \
  "${REMOTE_DATA}/parquet/state_registries" \
  "${REMOTE_DATA}/parquet/iati_local" \
  "${REMOTE_DATA}/blind_stage" \
  "${REMOTE_DATA}/private_maps" \
  "${REMOTE_DATA}/dossiers/local_fenced"; do
  if [[ -e "${forbidden}" ]]; then
    echo "FATAL: Forbidden private path detected on public server: ${forbidden}" >&2
    exit 1
  fi
done
echo "Public data fence verified clean."
REMOTE_FENCE

# 5. Install/update systemd service & restart API
log "5/7 Ensuring systemd service (${SERVICE_NAME}) is installed and running..."
ssh -o BatchMode=yes "${SSH_HOST}" bash -s -- "${SERVICE_NAME}" "${REMOTE_API}" "${REMOTE_DATA}" "${REMOTE_VENV}" "${API_PORT}" <<'REMOTE_SYSTEMD'
set -euo pipefail
SERVICE_NAME="$1"
REMOTE_API="$2"
REMOTE_DATA="$3"
REMOTE_VENV="$4"
API_PORT="$5"

TMP_UNIT="$(mktemp)"
cat > "${TMP_UNIT}" <<UNIT
[Unit]
Description=Vetto.org Public Investigative Aid Workbench API
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=vetto
Group=vetto
WorkingDirectory=${REMOTE_API}
Environment=PYTHONPATH=${REMOTE_API}/src
Environment=PYTHONUNBUFFERED=1
Environment=USAID_AUDIT_DATA_DIR=${REMOTE_DATA}
Environment=USAID_PUBLIC_MODE=1
Environment=USAID_TRUST_PROXY=1
ExecStart=${REMOTE_VENV}/bin/python -m workbench.app --host 127.0.0.1 --port ${API_PORT} --public
Restart=always
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths=${REMOTE_DATA}/artifacts

[Install]
WantedBy=multi-user.target
UNIT

if ! sudo cmp -s "${TMP_UNIT}" "/etc/systemd/system/${SERVICE_NAME}" 2>/dev/null; then
  sudo install -m 0644 "${TMP_UNIT}" "/etc/systemd/system/${SERVICE_NAME}"
  sudo systemctl daemon-reload
fi
rm -f "${TMP_UNIT}"

sudo systemctl enable "${SERVICE_NAME}" >/dev/null 2>&1 || true
sudo systemctl restart "${SERVICE_NAME}"

# Wait up to 15 seconds for health endpoint
for i in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${API_PORT}/api/health" >/dev/null 2>&1; then
    echo "Service ${SERVICE_NAME} is healthy on 127.0.0.1:${API_PORT}."
    exit 0
  fi
  sleep 0.5
done
sudo journalctl -u "${SERVICE_NAME}" -n 40 --no-pager >&2 || true
echo "FATAL: ${SERVICE_NAME} failed to become healthy on 127.0.0.1:${API_PORT}." >&2
exit 1
REMOTE_SYSTEMD

# 6. Configure Nginx (+ optional Certbot TLS issuance/renewal)
log "6/7 Configuring Nginx vhost (${NGINX_CONF}) for ${DOMAIN}, ${WWW_DOMAIN}, ${API_DOMAIN}${RUN_CERTBOT:+ and running Certbot}..."
ssh -o BatchMode=yes "${SSH_HOST}" bash -s -- "${DOMAIN}" "${WWW_DOMAIN}" "${API_DOMAIN}" "${API_PORT}" "${REMOTE_WEB}" "${NGINX_CONF}" "${RUN_CERTBOT}" <<'REMOTE_NGINX'
set -euo pipefail
DOMAIN="$1"
WWW_DOMAIN="$2"
API_DOMAIN="$3"
API_PORT="$4"
REMOTE_WEB="$5"
NGINX_CONF="$6"
RUN_CERTBOT="$7"
CERT_DIR="/etc/letsencrypt/live/${DOMAIN}"

CF_GEO_BLOCK='geo $realip_remote_addr $vetto_from_cloudflare {
    default 0;
    127.0.0.1 1;
    ::1 1;
    164.90.255.17 1;
    173.245.48.0/20 1;
    103.21.244.0/22 1;
    103.22.200.0/22 1;
    103.31.4.0/22 1;
    141.101.64.0/18 1;
    108.162.192.0/18 1;
    190.93.240.0/20 1;
    188.114.96.0/20 1;
    197.234.240.0/22 1;
    198.41.128.0/17 1;
    162.158.0.0/15 1;
    104.16.0.0/13 1;
    104.24.0.0/14 1;
    172.64.0.0/13 1;
    131.0.72.0/22 1;
    2400:cb00::/32 1;
    2606:4700::/32 1;
    2803:f800::/32 1;
    2405:b500::/32 1;
    2405:8100::/32 1;
    2a06:98c0::/29 1;
    2c0f:f248::/32 1;
}'

write_nginx_http() {
  local tmp_conf
  tmp_conf="$(mktemp)"
  cat > "${tmp_conf}" <<CONF
# ${DOMAIN}, ${WWW_DOMAIN}, ${API_DOMAIN} — Cloudflare-proxied HTTP bootstrap vhost.
# Ready for Certbot ACME webroot challenge.

${CF_GEO_BLOCK}

server {
    listen 80;
    listen [::]:80;
    server_name ${DOMAIN} ${WWW_DOMAIN} ${API_DOMAIN};
    server_tokens off;

    access_log /var/log/nginx/${DOMAIN}.access.log main;
    error_log  /var/log/nginx/${DOMAIN}.error.log;

    if (\$vetto_from_cloudflare = 0) { return 444; }
    if (\$bad_bot) { return 444; }

    limit_req zone=req_limit burst=120 nodelay;
    limit_conn conn_limit 50;

    gzip on;
    gzip_vary on;
    gzip_min_length 256;
    gzip_types text/plain text/css application/javascript application/json image/svg+xml;

    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        default_type text/plain;
    }

    location ~ /\.(?!well-known/) {
        deny all;
        access_log off;
        log_not_found off;
    }

    location ~* \.(env|sql|db|sqlite|parquet|bak|old|orig|swp|tar|tgz|zip|gz|dump|key|pem|p12|pfx|ini|toml|py|sh|log)\$ {
        deny all;
        access_log off;
        log_not_found off;
    }

    location = /robots.txt {
        root ${REMOTE_WEB};
        default_type text/plain;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:${API_PORT};
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header CF-Connecting-IP \$http_cf_connecting_ip;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 60s;
        proxy_send_timeout 60s;
        client_max_body_size 64k;
    }

    location = /index.html {
        return 301 /;
    }

    location = / {
        proxy_pass http://127.0.0.1:${API_PORT};
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header CF-Connecting-IP \$http_cf_connecting_ip;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 30s;
    }

    location / {
        root ${REMOTE_WEB};
        try_files \$uri \$uri/ =404;
    }
}
CONF
  if ! sudo cmp -s "${tmp_conf}" "${NGINX_CONF}" 2>/dev/null; then
    sudo install -m 0644 "${tmp_conf}" "${NGINX_CONF}"
    sudo nginx -t
    sudo systemctl reload nginx
  fi
  rm -f "${tmp_conf}"
}

write_nginx_https() {
  local tmp_conf
  tmp_conf="$(mktemp)"
  cat > "${tmp_conf}" <<CONF
# ${DOMAIN}, ${WWW_DOMAIN}, ${API_DOMAIN} — Cloudflare-proxied Public Investigative Aid Workbench
# Real client IP comes from conf.d/00-cloudflare-realip.conf; origin lock refuses direct-to-IP bypasses.
# Certificate: certbot certonly --webroot -w /var/www/certbot -d ${DOMAIN} -d ${WWW_DOMAIN} -d ${API_DOMAIN}

${CF_GEO_BLOCK}

server {
    listen 80;
    listen [::]:80;
    server_name ${DOMAIN} ${WWW_DOMAIN} ${API_DOMAIN};
    server_tokens off;

    if (\$vetto_from_cloudflare = 0) { return 444; }
    if (\$bad_bot) { return 444; }

    limit_req zone=req_limit burst=120 nodelay;
    limit_conn conn_limit 50;

    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        default_type text/plain;
    }

    location ~ /\.(?!well-known/) {
        deny all;
        access_log off;
        log_not_found off;
    }

    location / {
        return 301 https://\$host\$request_uri;
    }
}

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    server_name ${WWW_DOMAIN};
    server_tokens off;

    ssl_certificate     ${CERT_DIR}/fullchain.pem;
    ssl_certificate_key ${CERT_DIR}/privkey.pem;
    include /etc/letsencrypt/options-ssl-nginx.conf;
    ssl_dhparam /etc/letsencrypt/ssl-dhparams.pem;

    if (\$vetto_from_cloudflare = 0) { return 444; }
    if (\$bad_bot) { return 444; }

    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains; preload" always;

    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        default_type text/plain;
    }

    location / {
        return 301 https://${DOMAIN}\$request_uri;
    }
}

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    server_name ${API_DOMAIN};
    server_tokens off;

    ssl_certificate     ${CERT_DIR}/fullchain.pem;
    ssl_certificate_key ${CERT_DIR}/privkey.pem;
    include /etc/letsencrypt/options-ssl-nginx.conf;
    ssl_dhparam /etc/letsencrypt/ssl-dhparams.pem;

    access_log /var/log/nginx/${API_DOMAIN}.access.log main;
    error_log  /var/log/nginx/${API_DOMAIN}.error.log;

    if (\$vetto_from_cloudflare = 0) { return 444; }
    if (\$bad_bot) { return 444; }

    limit_req zone=req_limit burst=120 nodelay;
    limit_conn conn_limit 50;

    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains; preload" always;
    add_header X-Frame-Options "DENY" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header Referrer-Policy "no-referrer" always;
    add_header Permissions-Policy "geolocation=(), camera=(), microphone=(), payment=(), usb=(), interest-cohort=()" always;
    add_header Cache-Control "no-store" always;

    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        default_type text/plain;
    }

    location ~ /\.(?!well-known/) {
        deny all;
        access_log off;
        log_not_found off;
    }

    location / {
        proxy_pass http://127.0.0.1:${API_PORT};
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header CF-Connecting-IP \$http_cf_connecting_ip;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 60s;
        proxy_send_timeout 60s;
        client_max_body_size 64k;

        proxy_hide_header Strict-Transport-Security;
        proxy_hide_header X-Frame-Options;
        proxy_hide_header X-Content-Type-Options;
        proxy_hide_header Referrer-Policy;
        proxy_hide_header Permissions-Policy;
        proxy_hide_header Cache-Control;
    }
}

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    server_name ${DOMAIN};
    server_tokens off;

    ssl_certificate     ${CERT_DIR}/fullchain.pem;
    ssl_certificate_key ${CERT_DIR}/privkey.pem;
    include /etc/letsencrypt/options-ssl-nginx.conf;
    ssl_dhparam /etc/letsencrypt/ssl-dhparams.pem;

    access_log /var/log/nginx/${DOMAIN}.access.log main;
    error_log  /var/log/nginx/${DOMAIN}.error.log;

    if (\$vetto_from_cloudflare = 0) { return 444; }
    if (\$bad_bot) { return 444; }

    limit_req zone=req_limit burst=120 nodelay;
    limit_conn conn_limit 50;

    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains; preload" always;
    add_header X-Frame-Options "DENY" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header Referrer-Policy "no-referrer" always;
    add_header Permissions-Policy "geolocation=(), camera=(), microphone=(), payment=(), usb=(), interest-cohort=()" always;

    gzip on;
    gzip_vary on;
    gzip_min_length 256;
    gzip_types text/plain text/css application/javascript application/json image/svg+xml;

    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        default_type text/plain;
    }

    location ~ /\.(?!well-known/) {
        deny all;
        access_log off;
        log_not_found off;
    }

    location ~* \.(env|sql|db|sqlite|parquet|bak|old|orig|swp|tar|tgz|zip|gz|dump|key|pem|p12|pfx|ini|toml|py|sh|log)\$ {
        deny all;
        access_log off;
        log_not_found off;
    }

    location = /robots.txt {
        root ${REMOTE_WEB};
        default_type text/plain;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:${API_PORT};
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header CF-Connecting-IP \$http_cf_connecting_ip;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 60s;
        proxy_send_timeout 60s;
        client_max_body_size 64k;

        proxy_hide_header Strict-Transport-Security;
        proxy_hide_header X-Frame-Options;
        proxy_hide_header X-Content-Type-Options;
        proxy_hide_header Referrer-Policy;
        proxy_hide_header Permissions-Policy;
    }

    location = /index.html {
        return 301 /;
    }

    location = / {
        proxy_pass http://127.0.0.1:${API_PORT};
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header CF-Connecting-IP \$http_cf_connecting_ip;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 30s;

        proxy_hide_header Strict-Transport-Security;
        proxy_hide_header X-Frame-Options;
        proxy_hide_header X-Content-Type-Options;
        proxy_hide_header Referrer-Policy;
        proxy_hide_header Permissions-Policy;
    }

    location / {
        root ${REMOTE_WEB};
        try_files \$uri \$uri/ =404;
    }
}
CONF
  if ! sudo cmp -s "${tmp_conf}" "${NGINX_CONF}" 2>/dev/null; then
    sudo install -m 0644 "${tmp_conf}" "${NGINX_CONF}"
    sudo nginx -t
    sudo systemctl reload nginx
  fi
  rm -f "${tmp_conf}"
}

if ! sudo test -f "${CERT_DIR}/fullchain.pem"; then
  write_nginx_http
fi

if [[ "${RUN_CERTBOT}" -eq 1 ]]; then
  echo "Running Certbot webroot issuance for ${DOMAIN}, ${WWW_DOMAIN}, and ${API_DOMAIN}..."
  sudo certbot certonly \
    --webroot -w /var/www/certbot \
    -d "${DOMAIN}" -d "${WWW_DOMAIN}" -d "${API_DOMAIN}" \
    --expand --non-interactive --agree-tos --keep-until-expiring
fi

if sudo test -f "${CERT_DIR}/fullchain.pem"; then
  write_nginx_https
  echo "Nginx TLS vhost active for https://${DOMAIN}, https://${WWW_DOMAIN}, https://${API_DOMAIN}."
else
  write_nginx_http
  echo "Nginx HTTP bootstrap vhost active (no TLS cert yet at ${CERT_DIR}/fullchain.pem)."
fi
REMOTE_NGINX

# 7. End-to-end live verification (API health, stories, Stage 1C 403 fence, Nginx)
log "7/7 Running post-deploy health & security verification..."
ssh -o BatchMode=yes "${SSH_HOST}" bash -s -- "${DOMAIN}" "${API_DOMAIN}" "${API_PORT}" <<'REMOTE_VERIFY'
set -euo pipefail
DOMAIN="$1"
API_DOMAIN="$2"
API_PORT="$3"

echo "Checking systemd status..."
systemctl is-active --quiet vetto.service

echo "Checking /api/health..."
curl -fsS "http://127.0.0.1:${API_PORT}/api/health"

echo "Checking /api/stories..."
curl -fsS "http://127.0.0.1:${API_PORT}/api/stories" | python3 -c '
import json, sys
d = json.load(sys.stdin)
stories = d.get("featured_stories") or []
digests = d.get("dossier_digests") or []
assert len(stories) >= 5, f"Expected >=5 featured_stories, got {len(stories)}"
print(f"OK: {len(stories)} featured stories and {len(digests)} dossier digests loaded.")
'

echo "Checking Stage 1C / FEC public fence (must be 403)..."
POI_CODE="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${API_PORT}/api/poi/summary")"
ORG_CODE="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${API_PORT}/api/org-people?ein=042679824")"
if [[ "${POI_CODE}" != "403" || "${ORG_CODE}" != "403" ]]; then
  echo "FATAL: Stage 1C fence leak! poi=${POI_CODE}, org-people=${ORG_CODE}" >&2
  exit 1
fi
echo "OK: Stage 1C fenced (poi=${POI_CODE}, org-people=${ORG_CODE})."

if sudo test -f "/etc/letsencrypt/live/${DOMAIN}/fullchain.pem"; then
  echo "Checking Nginx HTTPS vhosts locally (${DOMAIN} + ${API_DOMAIN})..."
  curl -fsS -A "VettoHealthCheck/1.0" --resolve "${DOMAIN}:443:127.0.0.1" "https://${DOMAIN}/api/health"
  curl -fsS -A "VettoHealthCheck/1.0" --resolve "${API_DOMAIN}:443:127.0.0.1" "https://${API_DOMAIN}/api/health"
  echo "OK: HTTPS vhosts responding cleanly."
else
  echo "Checking Nginx HTTP vhost locally..."
  curl -fsS -A "VettoHealthCheck/1.0" -H "Host: ${DOMAIN}" "http://127.0.0.1/api/health"
  echo "OK: HTTP vhost responding cleanly (TLS pending DNS + --certbot)."
fi
REMOTE_VERIFY

log "Deploy complete!"
