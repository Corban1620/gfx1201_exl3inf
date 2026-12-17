#!/usr/bin/env bash
# Tune TabbyAPI decode throughput for Qwen4-35B-A3B on this 16 GB card / AVX2 CPU.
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
  if [ -n "$pid" ]; then kill "$pid" 2>/dev/null; fi
  for _ in $(seq 1 40); do
    ss -tlnp 2>/dev/null | grep -q ':5000' || return 0
    sleep 0.5
  done
}

measure() {
  local label="$1"
  stop_server
  bash "$ROOT/scripts/run-tabby.sh" > "$ROOT/logs/tabby-tune.log" 2>&1 &
  for _ in $(seq 1 240); do
    ss -tlnp 2>/dev/null | grep -q ':5000' && break
    sleep 1
  done
  if ! ss -tlnp 2>/dev/null | grep -q ':5000'; then
    echo "$label LOAD FAILED: $(grep -iE 'error|insufficient|Traceback' "$ROOT/logs/tabby-tune.log" | tail -2 | tr '\n' ' ')"
    return
  fi
  local out
  out=$(curl -fsS http://127.0.0.1:5000/v1/chat/completions \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"model":"Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":160,"temperature":0,"top_p":1,"top_k":1,"reasoning_effort":"xhigh"}))' "$PROMPT")" 2>/dev/null)
  if [ -z "$out" ]; then echo "$label REQUEST FAILED"; return; fi
  printf '%s' "$out" > /tmp/opencode/tabby-tune-result.json
  python3 - "$label" /tmp/opencode/tabby-tune-result.json <<'PY'
import json, sys
label, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
u, t = d["usage"], d["timings"]
print("{}: {} tok, {:.1f} tok/s, draft {} accepted {}".format(
    label, u["completion_tokens"], u["completion_tokens_per_sec"],
    t.get("draft_n"), t.get("draft_n_accepted")))
PY
}

variant() {
  local label="$1"; shift
  printf '%s\n' "$BASE" > "$CONF"
  python3 - "$@" <<'PY'
import re, sys
p = 'tabby-config.yml'
s = open(p).read()
for key, val in zip(sys.argv[1::2], sys.argv[2::2]):
    if re.search(r'^  ' + re.escape(key) + r':.*$', s, re.M):
        s = re.sub(r'^  ' + re.escape(key) + r':.*$', '  ' + key + ': ' + val, s, flags=re.M)
    else:
        marker = 'draft_model:' if key in ('dynamic_draft','draft_confidence','draft_num_tokens','draft_max_rows') else 'memory:'
        s = s.replace(marker + '\n', marker + '\n  ' + key + ': ' + val + '\n', 1)
open(p, 'w').write(s)
PY
  measure "$label"
}

variant 'A adaptive-draft' dynamic_draft true draft_confidence 0.5 draft_num_tokens 5
variant 'B reserve1024-split112' dynamic_draft true draft_confidence 0.5 draft_num_tokens 5 autosplit_reserve '[1024]' cpu_moe_split_experts 112
variant 'C q4-reserve1200-split112' cache_mode Q4 dynamic_draft true draft_confidence 0.5 draft_num_tokens 5 autosplit_reserve '[1200]' cpu_moe_split_experts 112
variant 'D q4-reserve1024-split104' cache_mode Q4 dynamic_draft true draft_confidence 0.5 draft_num_tokens 5 autosplit_reserve '[1024]' cpu_moe_split_experts 104

printf '%s\n' "$BASE" > "$CONF"
