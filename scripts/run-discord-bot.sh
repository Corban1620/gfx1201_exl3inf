#!/usr/bin/env bash
# Run the Discord /ask bot against the local TabbyAPI Qwen4 server.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export PYTHONUNBUFFERED=1
export DISCORD_BOT_ENV="${DISCORD_BOT_ENV:-$ROOT/discord_bot/.env}"

exec "$ROOT/discord-bot-venv/bin/python" "$ROOT/discord_bot/qwen_bot.py" "$@"
