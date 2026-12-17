#!/usr/bin/env python3
"""Coordinator-owned GPU job daemon: executes job scripts from
.tmp_probe/gpu-queue/jobs/*.sh strictly one at a time, with an internal
process-group kill timeout taken from the job file's first lines:

    # timeout: 600
    # label: my-job

Outputs: <label>.out (combined stdout/stderr), and on completion
.done/<label>.done containing `status=<rc> elapsed=<s>`.

Workers drop a job file, then poll for the .done marker in FOREGROUND
short sleeps. They must never detach GPU work with &/nohup/setsid inside
their own shells, and must not end their session before reading .done.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / ".tmp_probe" / "gpu-queue" / "jobs"
DONE = ROOT / ".tmp_probe" / "gpu-queue" / "done"
RUNNING = ROOT / ".tmp_probe" / "gpu-queue" / "running"
OUT = ROOT / ".tmp_probe" / "gpu-queue" / "out"
for d in (JOBS, DONE, RUNNING, OUT):
    d.mkdir(parents=True, exist_ok=True)


def parse_timeout(path):
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except FileNotFoundError:
        return 300
    for line in lines[:5]:
        line = line.strip()
        if line.startswith("# timeout:"):
            try:
                return max(5, int(line.split(":", 1)[1].strip()))
            except ValueError:
                pass
    return 300


def run_job(job: Path):
    label = job.stem
    running = RUNNING / job.name
    try:
        job.rename(running)  # atomic claim first: a second daemon/worker may take it otherwise
    except FileNotFoundError:
        return None
    timeout = parse_timeout(running)
    out_path = OUT / f"{label}.out"
    start = time.time()
    with open(out_path, "w") as out:
        out.write(f"# label={label} timeout={timeout} start={time.strftime('%H:%M:%S')}\n")
        out.flush()
        proc = subprocess.Popen(
            ["bash", str(running)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            rc = 124
    elapsed = int(time.time() - start)
    (DONE / f"{label}.done").write_text(f"status={rc} elapsed={elapsed}s timeout={timeout}\n")
    try:
        running.unlink()
    except FileNotFoundError:
        pass
    print(f"[{time.strftime('%H:%M:%S')}] DONE {label} status={rc} elapsed={elapsed}s", flush=True)
    return rc


def main():
    print(f"gpu-queue-daemon up jobs={JOBS}", flush=True)
    while True:
        jobs = sorted(JOBS.glob("*.sh"))
        if not jobs:
            time.sleep(2)
            continue
        for job in jobs:
            try:
                run_job(job)
            except FileNotFoundError:
                continue
            except Exception as e:  # never let one bad job kill the daemon
                print(f"[{time.strftime('%H:%M:%S')}] ERROR {job.name}: {e}", flush=True)
                (DONE / f"{job.stem}.done").write_text(f"status=1 elapsed=0s daemon-error={e}\n")
                try:
                    (RUNNING / job.name).unlink()
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    sys.exit(main())
