#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
MAX_CTX="${2:-}"
FORCE="${3:-false}"
if [ "$MODE" != "fp8" ] && [ "$MODE" != "zl2" ]; then
  echo "Usage: $0 <fp8|zl2> [max_ctx] [force:true|false]" >&2
  exit 2
fi

API_KEY="${ZEROLATTICE_API_KEY:-}"
if [ -z "$API_KEY" ] && [ -r /etc/zerolattice/engine.env ]; then
  RAW_KEYS="$(grep -E '^ZEROLATTICE_API_KEYS?=' /etc/zerolattice/engine.env | head -n1 | cut -d= -f2- || true)"
  API_KEY="$(echo "$RAW_KEYS" | cut -d, -f1 | tr -d '[:space:]\"'\''')"
fi
if [ -z "$API_KEY" ]; then
  echo "ERROR: Set ZEROLATTICE_API_KEY or run on host with readable /etc/zerolattice/engine.env" >&2
  exit 1
fi

HOST_URL="${ZEROLATTICE_URL:-http://127.0.0.1:8000}"
if [ -n "$MAX_CTX" ]; then
  BODY="{\"kv_mode\":\"$MODE\",\"max_ctx\":$MAX_CTX,\"force\":$FORCE}"
else
  BODY="{\"kv_mode\":\"$MODE\",\"force\":$FORCE}"
fi

curl -sfS -X POST "${HOST_URL}/v1/admin/profile" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$BODY"
echo ""
