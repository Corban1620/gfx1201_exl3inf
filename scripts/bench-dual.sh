#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
KEY="$(cat /home/corba/.config/opencode/secrets/tabby-api-key)"
PROMPT_FILE=/tmp/opencode/qwen4-long.txt
python3 - "$PROMPT_FILE" <<'PY'
import json, sys
text=open(sys.argv[1]).read()
for i in (1,2):
    body={"model":"Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8",
          "messages":[{"role":"user","content":text+"\n\nSummarize the last paragraph in one sentence."}],
          "max_tokens":32,"temperature":0,"top_p":1,"top_k":1,"reasoning_effort":"off"}
    open(f"/tmp/opencode/dual-req{i}.json","w").write(json.dumps(body))
PY
start=$(date +%s)
curl -fsS http://127.0.0.1:5000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d @/tmp/opencode/dual-req1.json > /tmp/opencode/dual-out1.json 2>/tmp/opencode/dual-err1 &
p1=$!
curl -fsS http://127.0.0.1:5000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d @/tmp/opencode/dual-req2.json > /tmp/opencode/dual-out2.json 2>/tmp/opencode/dual-err2 &
p2=$!
wait "$p1"; e1=$?
wait "$p2"; e2=$?
end=$(date +%s)
echo "wall_seconds=$((end-start)) exits=$e1,$e2"
for i in 1 2; do
  if [ -s "/tmp/opencode/dual-out$i.json" ]; then
    python3 - "/tmp/opencode/dual-out$i.json" "$i" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); u=d["usage"]; t=d["timings"]
print("session {}: prompt {} tok in {:.0f}s ({:.0f} tok/s), gen {} tok at {:.1f} tok/s, draft {} accepted {}".format(
 sys.argv[2], u["prompt_tokens"], t["prompt_ms"]/1000, u["prompt_tokens_per_sec"],
 u["completion_tokens"], u["completion_tokens_per_sec"], t.get("draft_n"), t.get("draft_n_accepted")))
PY
  else
    echo "session $i FAILED: $(cat /tmp/opencode/dual-err$i.json 2>/dev/null | head -c 300)"
  fi
done
