#!/usr/bin/env bash
# Concurrent benchmark with a distinct prompt per stream (avoids prefix-cache skew).
# Usage: bash scripts/bench-multi.sh PROMPT_FILE [PROMPT_FILE ...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

KEY="$(cat /home/corba/.config/opencode/secrets/tabby-api-key)"
MODEL_ID="${MODEL_ID:-Qwen4-35B-A3B-EXL3-16GB-fixed}"
MAX_TOKENS="${MAX_TOKENS:-32}"
files=("$@")
n=${#files[@]}

python3 - "${MODEL_ID}" "${MAX_TOKENS}" "${files[@]}" <<'PY'
import json, sys
model, max_tokens, *paths = sys.argv[1:]
for i, path in enumerate(paths, 1):
    body = {"model": model,
            "messages": [{"role": "user", "content": open(path).read() + "\n\nSummarize in one sentence."}],
            "max_tokens": int(max_tokens), "temperature": 0, "top_p": 1, "top_k": 1,
            "reasoning_effort": "off"}
    open(f"/tmp/opencode/multi-req{i}.json", "w").write(json.dumps(body))
PY

start=$(date +%s)
pids=()
for i in $(seq 1 "$n"); do
    curl -fsS http://127.0.0.1:5000/v1/chat/completions \
        -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
        -d @/tmp/opencode/multi-req$i.json \
        > "/tmp/opencode/multi-out$i.json" 2> "/tmp/opencode/multi-err$i.json" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
end=$(date +%s)
echo "streams=$n wall_seconds=$((end-start))"
for i in $(seq 1 "$n"); do
    if [ -s "/tmp/opencode/multi-out$i.json" ]; then
        python3 - "/tmp/opencode/multi-out$i.json" "$i" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); u = d["usage"]
print("stream {}: prompt {} tok, gen {:.1f} tok/s".format(
    sys.argv[2], u["prompt_tokens"], u["completion_tokens_per_sec"]))
PY
    else
        echo "stream $i FAILED: $(head -c 200 /tmp/opencode/multi-err$i.json 2>/dev/null)"
    fi
done
