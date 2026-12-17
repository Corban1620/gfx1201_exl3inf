#!/usr/bin/env bash
# Serialized GPU job queue: one job at a time on the single GPU, with an explicit
# internal process-group kill timeout (never rely on caller shell timeouts).
#
# Usage: gpu-queue.sh <timeout_sec> <label> -- <command...>
#   timeout_sec  hard wall-clock kill limit for the job (e.g. 90 compile, 20 smoke bench)
#   label        short tag written to the queue log
#   command      arbitrary command run under the lock, in its own session/process group
# Exit code: the job's exit code, or 124 on timeout kill.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QDIR="${GPU_QUEUE_DIR:-$ROOT/.tmp_probe/gpu-queue}"
mkdir -p "$QDIR"
LOCK="$QDIR/lock"
LOG="$QDIR/queue.log"

TIMEOUT_SEC="${1:?usage: gpu-queue.sh <timeout_sec> <label> -- <cmd...>}"
LABEL="${2:?missing label}"
shift 2
[ "${1:-}" = "--" ] && shift
[ $# -ge 1 ] || { echo "gpu-queue: no command" >&2; exit 2; }

exec 9>"$LOCK"
echo "$(date +%H:%M:%S) QUEUE $LABEL timeout=${TIMEOUT_SEC}s pid=$$" >> "$LOG"
flock 9
START=$(date +%s)
echo "$(date +%H:%M:%S) START $LABEL pid=$$" >> "$LOG"

setsid "$@" &
JOBPID=$!
DEADLINE=$((START + TIMEOUT_SEC))
STATUS=""
while kill -0 "$JOBPID" 2>/dev/null; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "$(date +%H:%M:%S) TIMEOUT-KILL $LABEL after ${TIMEOUT_SEC}s (pgid $JOBPID)" >> "$LOG"
    kill -TERM -- "-$JOBPID" 2>/dev/null
    sleep 5
    kill -KILL -- "-$JOBPID" 2>/dev/null
    STATUS=124
    break
  fi
  sleep 1
done
if [ -z "$STATUS" ]; then
  wait "$JOBPID"
  STATUS=$?
fi
END=$(date +%s)
echo "$(date +%H:%M:%S) END $LABEL status=$STATUS elapsed=$((END-START))s" >> "$LOG"
exit "$STATUS"
