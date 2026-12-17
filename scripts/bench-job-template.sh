#!/usr/bin/env bash
# Standard queued-bench job body. Copy into a gpu-queue job script:
#   # timeout: 1200
#   source scripts/bench-job-template.sh   (after cd $ROOT — template cds itself)
#   TAG=mybench; launch_cfg "$TABBY_CONFIG"; chat_json req.json; ...
# Provides: kill_server, launch_cfg, wait_ready, chat_file (prints usage tok/s).
# Env knobs: BENCH_MODEL_ID (default: first /v1/models id), BENCH_KEEP=1 (do not kill on EXIT).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
API_KEY="$(cat "$HOME/.config/opencode/secrets/tabby-api-key" 2>/dev/null || true)"
AUTH_HDR=(); [ -n "$API_KEY" ] && AUTH_HDR=(-H "Authorization: Bearer $API_KEY")

kill_server() { fuser -k 5000/tcp >/dev/null 2>&1 || true; sleep 2; }
cleanup_on_exit() { [ "${BENCH_KEEP:-0}" = 1 ] || kill_server; }
trap cleanup_on_exit EXIT

wait_ready() { # seconds budget arg
  local budget="${1:-180}" t=0
  while [ $t -lt "$budget" ]; do
    curl -s -m 3 "${AUTH_HDR[@]}" http://127.0.0.1:5000/v1/models >/dev/null 2>&1 && return 0
    sleep 2; t=$((t+2))
  done
  echo "READY_TIMEOUT after ${budget}s" >&2; tail -20 "logs/${TAG:-bench}-server.log" >&2 2>/dev/null; return 1
}

launch_cfg() { # $1 = config path (absolute or workspace-relative)
  local cfg="$1"; kill_server
  setsid bash -c "TABBY_CONFIG='$cfg' exec bash scripts/run-tabby-hostkv.sh" > "logs/${TAG:-bench}-server.log" 2>&1 &
  disown
  wait_ready 180
}

# chat_file <request.json> : POSTs, prints one-line summary (tok/s from usage), saves raw to stdout file1
chat_file() {
  local req="$1" out="${2:-/dev/stdout}"
  curl -s -m 900 "${AUTH_HDR[@]}" -H 'Content-Type: application/json' \
    -d @"$req" http://127.0.0.1:5000/v1/chat/completions > "$out"
  python3 - "$out" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); u=d.get("usage") or {}
    ch=(d.get("choices") or [{}])[0]
    print(f"tps={u.get('completion_tokens_per_sec')} finish={ch.get('finish_reason')} "
          f"prompt_tok={u.get('prompt_tokens')} completion_tok={u.get('completion_tokens')}")
except Exception as e:
    print(f"PARSE_FAIL {e}")
PY
}

# mkreq <outfile> <content> <max_tokens> <temp> : write a chat request JSON (temp=1 default)
mkreq() {
  local out="$1" content="$2" maxtok="${3:-400}" temp="${4:-1.0}" model="${BENCH_MODEL_ID:-Qwen4-35B-A3B-EXL3-v2-16GB}"
  python3 - "$out" "$content" "$maxtok" "$temp" "$model" <<'PY'
import json,sys
out,content,maxtok,temp,model=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
json.dump({"model":model,"messages":[{"role":"user","content":content}],
           "temperature":temp,"top_p":1.0,"max_tokens":maxtok,"stream":False},open(out,"w"))
PY
}
