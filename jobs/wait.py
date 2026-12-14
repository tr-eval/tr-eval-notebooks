"""Print progress until the run ends, then exit with its exit code. Safe to run again.

This also keeps the kernel busy: Colab can reclaim a VM whose kernel is idle, even while a
background process is using the GPU.
"""
import json
import pathlib
import sys
import time

JOB = json.loads(pathlib.Path("/content/job.json").read_text())
EXIT = pathlib.Path("/content/job.exit")
LOG = pathlib.Path("/content/full_run.log")


def tail(n):
    lines = [l for l in LOG.read_text(errors="replace").replace("\r", "\n").split("\n") if l.strip()]
    return [l[-260:] for l in lines[-n:]]


def alive():
    try:
        stat = pathlib.Path(f"/proc/{JOB['pid']}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


start = time.time()
while not EXIT.exists() and alive():
    print(f"[{(time.time() - start) / 60:.0f} min]", *tail(1), flush=True)
    time.sleep(60)

print(*tail(15), sep="\n")
code = int(EXIT.read_text()) if EXIT.exists() else 1
print("RUN_EXIT =", code if EXIT.exists() else "unknown (the job was killed)")
sys.exit(code)
