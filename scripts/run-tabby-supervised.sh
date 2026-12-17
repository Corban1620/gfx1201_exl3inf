#!/usr/bin/env bash
# Supervised TabbyAPI launcher: wraps scripts/run-tabby-hostkv.sh (which wraps
# scripts/run-tabby.sh), restarting the server on unexpected exit (crash/OOM/
# GPU fault) with exponential backoff. Caller env (TABBY_CONFIG, EXL3_*, ...)
# is inherited untouched by every child launch.
#
# Usage:
#   TABBY_CONFIG=$PWD/tabby-config-v2-s1-84.yml bash scripts/run-tabby-supervised.sh
#   # relative TABBY_CONFIG values are resolved against the workspace root.
# Stop with SIGTERM/SIGINT (e.g. Ctrl-C): forwarded to the server, clean exit 0.
#
# Behaviour:
#   - Restart on unexpected exit: backoff 2,4,8,16,30,30,...s (cap 30s),
#     at most 10 restarts, then exit nonzero.
#   - Fast-fail guard: 3 consecutive exits <10s after start -> stop, exit 1.
#   - After each (re)start: poll GET /v1/models (Bearer key from
#     ~/.config/opencode/secrets/tabby-api-key if present, else unauthenticated)
#     until ready, then fire ONE sacrificial warmup chat request
#     (max_tokens=64, temperature=1) to re-engage calibrators/JIT.
#   - Supervisor log (timestamps + exit codes): logs/supervised-tabby.log
#     (override SUPERVISED_LOG). The server's own stdout/stderr pass through
#     this script's stdout/stderr unchanged.
#
# Knobs (defaults are the values above): SUPERVISOR_MAX_RESTARTS=10,
# SUPERVISOR_BACKOFF_CAP=30, SUPERVISOR_FAST_FAIL_WINDOW=10,
# SUPERVISOR_FAST_FAIL_LIMIT=3, SUPERVISOR_READY_TIMEOUT=900 (s),
# TABBY_PORT=5000, SUPERVISED_LAUNCHER (testing only; default
# scripts/run-tabby-hostkv.sh).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOG_FILE="${SUPERVISED_LOG:-$ROOT/logs/supervised-tabby.log}"
mkdir -p "$(dirname "$LOG_FILE")"
PORT="${TABBY_PORT:-5000}"
BASE="http://127.0.0.1:${PORT}"
LAUNCHER="${SUPERVISED_LAUNCHER:-$ROOT/scripts/run-tabby-hostkv.sh}"
MAX_RESTARTS="${SUPERVISOR_MAX_RESTARTS:-10}"
BACKOFF_CAP="${SUPERVISOR_BACKOFF_CAP:-30}"
FAST_WINDOW="${SUPERVISOR_FAST_FAIL_WINDOW:-10}"
FAST_LIMIT="${SUPERVISOR_FAST_FAIL_LIMIT:-3}"
READY_TIMEOUT="${SUPERVISOR_READY_TIMEOUT:-900}"
STOP_GRACE="${SUPERVISOR_STOP_GRACE:-30}"

# Resolve a relative caller TABBY_CONFIG against the workspace root (the leaf
# launcher cd's away before python reads it, so a relative path would break).
if [[ -n "${TABBY_CONFIG:-}" && "$TABBY_CONFIG" != /* ]]; then
  if [[ -f "$ROOT/$TABBY_CONFIG" ]]; then
    TABBY_CONFIG="$ROOT/$TABBY_CONFIG"; export TABBY_CONFIG
  elif [[ -f "$PWD/$TABBY_CONFIG" ]]; then
    TABBY_CONFIG="$PWD/$TABBY_CONFIG"; export TABBY_CONFIG
  fi
fi

# API key for readiness/warmup probes; never logged.
API_KEY="${TABBY_API_KEY:-}"
KEY_FILE="${TABBY_API_KEY_FILE:-$HOME/.config/opencode/secrets/tabby-api-key}"
if [[ -z "$API_KEY" && -f "$KEY_FILE" ]]; then
  API_KEY="$(tr -d ' \r\n' < "$KEY_FILE" 2>/dev/null || true)"
fi
AUTH=()
[[ -n "$API_KEY" ]] && AUTH=(-H "Authorization: Bearer $API_KEY")

CHILD_PID=""
WATCHER_PID=""
STOPPING=0

log() {
  local line
  line="[$(date '+%F %T %z')] $*"
  printf '%s\n' "$line" >> "$LOG_FILE"
  printf '%s\n' "$line"
}

alive() {  # pid alive and not a zombie
  local p="$1" st
  [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null || return 1
  st="$(sed 's/^.*) //' "/proc/$p/stat" 2>/dev/null | awk '{print $1}')"
  [[ -n "$st" && "$st" != "Z" ]]
}

signal_child() {  # signal_child TERM|INT|KILL ; child runs in its own session
  local sig="$1"
  [[ -n "$CHILD_PID" ]] || return 0
  kill -"$sig" -- "-$CHILD_PID" 2>/dev/null || kill -"$sig" "$CHILD_PID" 2>/dev/null || true
}

handle_stop() {
  local sig="$1" i
  trap '' TERM INT   # no re-entry; second stop signal waits for cleanup
  STOPPING=1
  log "STOP received SIG$sig (supervisor pid=$$); forwarding to child pid=${CHILD_PID:-none}"
  if [[ -n "$WATCHER_PID" ]] && alive "$WATCHER_PID"; then
    kill -TERM "$WATCHER_PID" 2>/dev/null || true
  fi
  signal_child TERM
  i=0
  while alive "$CHILD_PID" && [[ $i -lt "$STOP_GRACE" ]]; do
    sleep 1; i=$((i + 1))
  done
  if alive "$CHILD_PID"; then
    log "STOP child pid=$CHILD_PID still alive after ${STOP_GRACE}s grace; sending SIGKILL to its process group"
    signal_child KILL
  fi
  [[ -n "$CHILD_PID" ]] && wait "$CHILD_PID" 2>/dev/null
  [[ -n "$WATCHER_PID" ]] && wait "$WATCHER_PID" 2>/dev/null
  log "STOP clean exit after SIG$sig"
  exit 0
}
trap 'handle_stop TERM' TERM
trap 'handle_stop INT' INT

# Runs in a subshell per launch: poll /v1/models until ready (or the child
# dies / we are stopping), then fire one sacrificial warmup request.
watch_ready_and_warmup() {
  local child="$1" attempt="$2" start_epoch now models_json model_id
  local warm_rc warm_out http_code json_out ctoks wstart wend
  start_epoch=$(date +%s)
  while :; do
    [[ "$STOPPING" == 1 ]] && return 0
    if ! alive "$child"; then
      log "attempt=$attempt child pid=$child exited before readiness; watcher exiting"
      return 1
    fi
    now=$(date +%s)
    if [[ $((now - start_epoch)) -ge "$READY_TIMEOUT" ]]; then
      log "attempt=$attempt READY TIMEOUT after ${READY_TIMEOUT}s waiting for $BASE/v1/models (child pid=$child still running; warmup skipped)"
      return 3
    fi
    if models_json=$(curl -fsS -m 10 "${AUTH[@]}" "$BASE/v1/models" 2>/dev/null); then
      break
    fi
    sleep 2
  done

  model_id=$(printf '%s' "$models_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true)
  log "attempt=$attempt READY model=${model_id:-<unknown>} after $(( $(date +%s) - start_epoch ))s; firing sacrificial warmup"
  if [[ -z "$model_id" ]]; then
    log "attempt=$attempt WARMUP SKIPPED: no model id in /v1/models response"
    return 2
  fi

  local body
  body=$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":"Say hi in one short sentence."}],"max_tokens":64,"temperature":1.0,"reasoning_effort":"off"}))' "$model_id" 2>/dev/null || true)
  if [[ -z "$body" ]]; then
    log "attempt=$attempt WARMUP SKIPPED: could not build request body (python3)"
    return 2
  fi

  wstart=$(date +%s%3N)
  warm_out=$(curl -sS -m 180 -w '\n__HTTP_CODE__:%{http_code}' "${AUTH[@]}" \
    -H 'Content-Type: application/json' -d "$body" \
    "$BASE/v1/chat/completions" 2>&1)
  warm_rc=$?
  wend=$(date +%s%3N)
  http_code=$(printf '%s' "$warm_out" | tail -n 1 | sed 's/^__HTTP_CODE__://')
  json_out=$(printf '%s' "$warm_out" | sed '$d')
  ctoks=$(printf '%s' "$json_out" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("usage",{}).get("completion_tokens","?"))' 2>/dev/null || echo "?")
  if [[ "$warm_rc" == 0 && "$http_code" == 200 ]]; then
    log "attempt=$attempt WARMUP OK model=$model_id http=$http_code rc=$warm_rc elapsed_ms=$((wend - wstart)) completion_tokens=$ctoks"
  else
    log "attempt=$attempt WARMUP FAILED model=$model_id http=${http_code:-?} rc=$warm_rc elapsed_ms=$((wend - wstart)) completion_tokens=$ctoks (server left running; see server output)"
  fi
  return 0
}

log "SUPERVISOR START pid=$$ launcher=$LAUNCHER TABBY_CONFIG=${TABBY_CONFIG:-<hostkv-default>} base=$BASE max_restarts=$MAX_RESTARTS backoff_cap=${BACKOFF_CAP}s fast_fail=${FAST_LIMIT}x<${FAST_WINDOW}s auth=$([[ -n "$API_KEY" ]] && echo key-file || echo none)"

attempt=0; restarts=0; fast_fails=0
while :; do
  attempt=$((attempt + 1))
  start_epoch=$(date +%s)
  log "START attempt=$attempt restarts_used=$restarts/$MAX_RESTARTS launching $LAUNCHER"
  setsid bash "$LAUNCHER" &
  CHILD_PID=$!
  ( watch_ready_and_warmup "$CHILD_PID" "$attempt" ) &
  WATCHER_PID=$!

  wait "$CHILD_PID" 2>/dev/null; rc=$?
  end_epoch=$(date +%s); runtime=$((end_epoch - start_epoch)); dead_pid=$CHILD_PID

  # Give the watcher a brief grace to log its outcome, then stop it.
  i=0
  while [[ -n "$WATCHER_PID" ]] && alive "$WATCHER_PID" && [[ $i -lt 25 ]]; do
    sleep 0.2; i=$((i + 1))
  done
  if [[ -n "$WATCHER_PID" ]] && alive "$WATCHER_PID"; then
    kill -TERM "$WATCHER_PID" 2>/dev/null || true
    sleep 0.5
    alive "$WATCHER_PID" && kill -KILL "$WATCHER_PID" 2>/dev/null || true
  fi
  [[ -n "$WATCHER_PID" ]] && wait "$WATCHER_PID" 2>/dev/null
  WATCHER_PID=""; CHILD_PID=""

  if [[ "$STOPPING" == 1 ]]; then
    log "STOP supervisor exiting cleanly (child already reaped)"
    exit 0
  fi

  if [[ $runtime -lt $FAST_WINDOW ]]; then
    fast_fails=$((fast_fails + 1))
  else
    fast_fails=0
  fi

  sig_note=""
  [[ $rc -gt 128 ]] && sig_note=" (signal $((rc - 128)))"
  log "EXIT attempt=$attempt pid=$dead_pid exit_status=$rc$sig_note runtime=${runtime}s fast_fails=$fast_fails"

  if [[ $fast_fails -ge $FAST_LIMIT ]]; then
    log "!!! FAST-FAIL LOOP: server died <${FAST_WINDOW}s after start ${FAST_LIMIT}x in a row (last exit_status=$rc runtime=${runtime}s); NOT restarting, supervisor exiting nonzero"
    exit 1
  fi
  if [[ $restarts -ge $MAX_RESTARTS ]]; then
    log "!!! MAX RESTARTS ($MAX_RESTARTS) reached (last exit_status=$rc); supervisor exiting nonzero"
    exit 1
  fi

  restarts=$((restarts + 1))
  delay=$((1 << restarts)); [[ $delay -gt $BACKOFF_CAP ]] && delay=$BACKOFF_CAP
  log "RESTART $restarts/$MAX_RESTARTS in ${delay}s (backoff; last exit_status=$rc$sig_note)"
  sleep "$delay" & sleep_pid=$!
  wait "$sleep_pid" 2>/dev/null
done
