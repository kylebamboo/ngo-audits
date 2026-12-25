#!/usr/bin/env bash
# Dedicated Buzz ACP launcher for #ngo-usaid-deepseek (goose acp -> deepseek-flash).
# Prereqs:
#   1. Create private channel #ngo-usaid-deepseek in Buzz Desktop and set BUZZ_NGO_USAID_DEEPSEEK_CHANNEL_ID.
#   2. Register bot keypair (~/.config/buzz-agents/keys/ngo-usaid-deepseek.env) via `buzz-admin add-member`.
set -euo pipefail

WORKDIR="${1:-$(pwd)}"
cd "$WORKDIR"

BUZZ_AGENTS_DIR="${BUZZ_AGENTS_DIR:-$HOME/.config/buzz-agents}"
set -a
source "$BUZZ_AGENTS_DIR/common.env"
source "$BUZZ_AGENTS_DIR/keys/deepseek.env"
source "$BUZZ_AGENTS_DIR/keys/ngo-usaid-deepseek.env"
set +a

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export BUZZ_RELAY_URL="$BUZZ_RELAY_URL"
export BUZZ_AGENT_ROLE="forensic-reviewer"
export BUZZ_AGENT_ACTOR="ngo-usaid-deepseek"
export GOOSE_MODE="auto"
export GOOSE_PROVIDER="deepseek_api"
export GOOSE_MODEL="${GOOSE_MODEL:-deepseek-flash}"

echo "Starting @ngo-usaid-deepseek (goose acp -> $GOOSE_PROVIDER / $GOOSE_MODEL)"
exec buzz-acp \
  --relay-url "$BUZZ_RELAY_URL" \
  --agent-owner "$BUZZ_ACP_AGENT_OWNER" \
  --agent-command goose \
  --agent-args "acp" \
  --channels "${BUZZ_NGO_USAID_DEEPSEEK_CHANNEL_ID:?Set BUZZ_NGO_USAID_DEEPSEEK_CHANNEL_ID}" \
  --respond-to owner-only \
  --allowed-respond-to "owner-only,allowlist" \
  --session-policy thread \
  --multiple-event-handling queue \
  --lazy-pool \
  --idle-pool-sleep 1800 \
  --idle-timeout 600 \
  --agents 2 \
  --system-prompt-file "$WORKDIR/recipes/ngo_usaid_deepseek.yaml"
