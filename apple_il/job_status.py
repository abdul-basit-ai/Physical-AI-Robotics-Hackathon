#!/usr/bin/env python3
"""Status of the experiment jobs listed in .jobs.txt: stage, training step, errors.

    python job_status.py [--tail N]
"""
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi

api = HfApi()
tail = int(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else 0
for line in Path(__file__).with_name(".jobs.txt").read_text().split("\n"):
    if not line.strip():
        continue
    name, job_id, model = line.split()
    status = api.inspect_job(job_id=job_id).status
    try:
        log = "".join(api.fetch_job_logs(job_id=job_id))
    except Exception:
        log = ""
    step = re.findall(r"(\d+)/(\d+) \[[\d:]+<([\d:]+)", log)
    evals = log.count('"label":')
    errors = [l for l in log.split("\n") if re.search(r"Error|Traceback|error:", l)][-2:]
    print(f"{name:15s} {status.stage:10s} step {step[-1] if step else '-'} evals {evals} {'DONE' if 'ALL_DONE' in log else ''}")
    for e in errors:
        print("    !", e[:240])
    if tail:
        for l in log.replace("\r", "\n").split("\n")[-tail:]:
            print("    |", l[:240])
