#!/usr/bin/env bash
# Smoke-test the local server once READY appears in the log.
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8085}"
KEY="${STRATA_API_KEY:-}"
AUTH=()
[[ -n "$KEY" ]] && AUTH=(-H "Authorization: Bearer $KEY")

curl -fsS "${BASE}/v1/models" "${AUTH[@]}"
printf '\n'
curl -fsS "${BASE}/v1/chat/completions" "${AUTH[@]}" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"reasoning_effort":"off"}'
printf '\n'
