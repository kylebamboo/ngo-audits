#!/usr/bin/env bash
# Dedicated Buzz ACP launcher for #ngo-usaid-codex (codex-acp -> gpt-6.2-sol high).
# Prereqs:
#   1. Create private channel #ngo-usaid-codex in Buzz Desktop and set BUZZ_NGO_USAID_CODEX_CHANNEL_ID.
#   2. Register bot keypair (~/.config/buzz-agents/keys/ngo-usaid-codex.env) via `buzz-admin add-member`.
set -euo pipefail

WORKDIR="${1:-$(pwd)}"
cd "$WORKDIR"

BUZZ_AGENTS_DIR="${BUZZ_AGENTS_DIR:-$HOME/.config/buzz-agents}"
set -a
source "$BUZZ_AGENTS_DIR/common.env"
source "$BUZZ_AGENTS_DIR/keys/ngo-usaid-codex.env"
set +a

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export BUZZ_RELAY_URL="$BUZZ_RELAY_URL"
export BUZZ_AGENT_ROLE="forensic-reviewer"
export BUZZ_AGENT_ACTOR="ngo-usaid-codex"

AGENT_CMD="${CODEX_ACP_CMD:-$BUZZ_AGENTS_DIR/codex-acp-shim.py}"
MODEL="${BUZZ_ACP_MODEL:-gpt-6.2-sol}"
EFFORT="${BUZZ_ACP_EFFORT_LEVEL:-high}"

echo "Starting @ngo-usaid-codex (codex-acp, model=$MODEL, effort=$EFFORT)"
exec buzz-acp \
  --relay-url "$BUZZ_RELAY_URL" \
  --agent-owner "$BUZZ_ACP_AGENT_OWNER" \
  --agent-command "$AGENT_CMD" \
  --agent-args "" \
  --model "$MODEL" \
  --effort-level "$EFFORT" \
  --channels "${BUZZ_NGO_USAID_CODEX_CHANNEL_ID:?Set BUZZ_NGO_USAID_CODEX_CHANNEL_ID}" \
  --respond-to owner-only \
  --allowed-respond-to "owner-only,allowlist" \
  --session-policy thread \
  --multiple-event-handling queue \
  --lazy-pool \
  --idle-pool-sleep 1800 \
  --idle-timeout 600 \
  --agents 2 \
  --system-prompt-file "$WORKDIR/recipes/ngo_usaid_codex.yaml"
