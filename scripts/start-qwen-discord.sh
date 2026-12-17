#!/usr/bin/env bash
# Ensure the local TabbyAPI Qwen4 server is up, then run the Discord bot.
# Uses whichever TABBY_CONFIG is set (default: the 256k profile in the workspace).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_BASE="${QWEN_API_BASE:-http://127.0.0.1:5000/v1}"
KEY_FILE="${QWEN_API_KEY_PATH:-$HOME/.config/opencode/secrets/tabby-api-key}"
KEY="${QWEN_API_KEY:-}"
if [[ -z "$KEY" && -f "$KEY_FILE" ]]; then
  KEY="$(cat "$KEY_FILE")"
fi

health() {
  local args=(-fsS --max-time 3)
  [[ -n "$KEY" ]] && args+=(-H "Authorization: Bearer $KEY")
  curl "${args[@]}" "$API_BASE/models" >/dev/null 2>&1
}

if health; then
  echo "TabbyAPI already reachable at $API_BASE"
else
  export TABBY_CONFIG="${TABBY_CONFIG:-$ROOT/tabby-config.yml}"
  echo "Starting TabbyAPI with $TABBY_CONFIG (log: logs/tabby-discord.log)"
  mkdir -p "$ROOT/logs"
  nohup bash "$ROOT/scripts/run-tabby.sh" > "$ROOT/logs/tabby-discord.log" 2>&1 &
  SERVER_PID=$!
  echo "Server PID: $SERVER_PID"
  for _ in $(seq 1 600); do
    if health; then
      echo "Server ready"
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Server exited early; see logs/tabby-discord.log" >&2
      exit 1
    fi
    sleep 1
  done
  if ! health; then
    echo "Timed out waiting for the server; see logs/tabby-discord.log" >&2
    exit 1
  fi
fi

exec bash "$ROOT/scripts/run-discord-bot.sh"
