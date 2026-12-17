#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
N="${1:-3}"
KEY="$(cat /home/corba/.config/opencode/secrets/tabby-api-key)"
PF="${PROMPT_FILE:-/tmp/opencode/qwen4-long.txt}"
MODEL_ID="${MODEL_ID:-Qwen4-35B-A3B-EXL3-16GB-fixed}"
python3 - "$N" "$PF" <<'PY'
import json, sys
n, path = int(sys.argv[1]), sys.argv[2]
text = open(path).read()
for i in range(1, n + 1):
    body = {"model":__import__("os").environ.get("MODEL_ID","Qwen4-35B-A3B-EXL3-16GB-fixed"),
            "messages":[{"role":"user","content":text+"\n\nSummarize in one sentence."}],
            "max_tokens":int(__import__('os').environ.get('MAX_TOKENS','32')),"temperature":0,"top_p":1,"top_k":1,"reasoning_effort":"off"}
    open(f"/tmp/opencode/n-req{i}.json","w").write(json.dumps(body))
PY
start=$(date +%s)
pids=()
for i in $(seq 1 "$N"); do
  curl -fsS http://127.0.0.1:5000/v1/chat/completions -H "Authorization: Bearer $KEY" \
    -H 'Content-Type: application/json' -d @/tmp/opencode/n-req$i.json \
    > /tmp/opencode/n-out$i.json 2>/tmp/opencode/n-err$i &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
end=$(date +%s)
echo "streams=$N wall_seconds=$((end-start))"
total=0
for i in $(seq 1 "$N"); do
  if [ -s /tmp/opencode/n-out$i.json ]; then
    python3 - /tmp/opencode/n-out$i.json "$i" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); u=d['usage']; t=d['timings']
print('stream {}: prompt {} tok {:.0f} tok/s, gen {:.1f} tok/s'.format(
  sys.argv[2], u['prompt_tokens'], u['prompt_tokens_per_sec'], u['completion_tokens_per_sec']))
PY
  else
    echo "stream $i FAILED: $(head -c 200 /tmp/opencode/n-err$i.json 2>/dev/null)"
  fi
done
