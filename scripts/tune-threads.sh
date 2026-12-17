#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONF="$ROOT/tabby-config.yml"
KEY="$(cat /home/corba/.config/opencode/secrets/tabby-api-key)"
PROMPT='Explain in detail how a TCP congestion window evolves during slow start and congestion avoidance.'
BASE="$(cat "$CONF")"
stop_server() {
  local pid
  pid=$(ss -tlnp 2>/dev/null | grep ':5000' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] && kill "$pid" 2>/dev/null
  for _ in $(seq 1 40); do ss -tlnp 2>/dev/null | grep -q ':5000' || return 0; sleep 0.5; done
}
measure() {
  local label="$1"
  stop_server
  bash "$ROOT/scripts/run-tabby.sh" > "$ROOT/logs/tabby-threads.log" 2>&1 &
  for _ in $(seq 1 240); do ss -tlnp 2>/dev/null | grep -q ':5000' && break; sleep 1; done
  if ! ss -tlnp 2>/dev/null | grep -q ':5000'; then echo "$label LOAD FAILED"; return; fi
  local out
  out=$(curl -fsS http://127.0.0.1:5000/v1/chat/completions -H "Authorization: Bearer $KEY" \
    -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"model":"Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":160,"temperature":0,"top_p":1,"top_k":1,"reasoning_effort":"xhigh"}))' "$PROMPT")" 2>/dev/null)
  [ -z "$out" ] && { echo "$label REQUEST FAILED"; return; }
  printf '%s' "$out" > /tmp/opencode/tabby-threads-result.json
  python3 - "$label" /tmp/opencode/tabby-threads-result.json <<'PY'
import json,sys
d=json.load(open(sys.argv[2])); u=d['usage']; t=d['timings']
print('{}: {:.1f} tok/s, draft {} accepted {}'.format(sys.argv[1],u['completion_tokens_per_sec'],t.get('draft_n'),t.get('draft_n_accepted')))
PY
}
for n in 12 16 24; do
  printf '%s\n' "$BASE" > "$CONF"
  python3 - "$n" <<'PY'
import re,sys
p='tabby-config.yml'; s=open(p).read()
n=sys.argv[1]
if re.search(r'^  cpu_moe_threads:.*$',s,re.M):
    s=re.sub(r'^  cpu_moe_threads:.*$','  cpu_moe_threads: '+n,s,flags=re.M)
else:
    s=s.replace('  cpu_moe_pinned_arena:','  cpu_moe_threads: '+n+'\n  cpu_moe_pinned_arena:',1)
open(p,'w').write(s)
PY
  measure "threads-$n"
done
printf '%s\n' "$BASE" > "$CONF"
