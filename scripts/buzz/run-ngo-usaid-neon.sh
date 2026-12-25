#!/usr/bin/env bash
# Dedicated Buzz ACP launcher for #ngo-usaid-neon (agy acp -> gemini-4-neon-high).
# Prereqs:
#   1. Create private channel #ngo-usaid-neon in Buzz Desktop and set BUZZ_NGO_USAID_NEON_CHANNEL_ID.
#   2. Register bot keypair (~/.config/buzz-agents/keys/ngo-usaid-neon.env) via `buzz-admin add-member`.
set -euo pipefail

WORKDIR="${1:-$(pwd)}"
cd "$WORKDIR"

BUZZ_AGENTS_DIR="${BUZZ_AGENTS_DIR:-$HOME/.config/buzz-agents}"
set -a
source "$BUZZ_AGENTS_DIR/common.env"
source "$BUZZ_AGENTS_DIR/keys/ngo-usaid-neon.env"
set +a

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export BUZZ_RELAY_URL="$BUZZ_RELAY_URL"
export BUZZ_AGENT_ROLE="forensic-reviewer"
export BUZZ_AGENT_ACTOR="ngo-usaid-neon"

MODEL="${BUZZ_ACP_MODEL:-gemini-4-neon-high}"

echo "Starting @ngo-usaid-neon (agy acp --sandbox, model=$MODEL)"
exec buzz-acp \
  --relay-url "$BUZZ_RELAY_URL" \
  --agent-owner "$BUZZ_ACP_AGENT_OWNER" \
  --agent-command agy \
  --agent-args "acp,--sandbox,--add-dir,$WORKDIR" \
  --model "$MODEL" \
  --channels "${BUZZ_NGO_USAID_NEON_CHANNEL_ID:?Set BUZZ_NGO_USAID_NEON_CHANNEL_ID}" \
  --respond-to owner-only \
  --allowed-respond-to "owner-only,allowlist" \
  --session-policy thread \
  --multiple-event-handling queue \
  --lazy-pool \
  --idle-pool-sleep 1800 \
  --idle-timeout 600 \
  --agents 2 \
  --system-prompt-file "$WORKDIR/recipes/ngo_usaid_neon.yaml"
