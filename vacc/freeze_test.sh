#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DATASET="${DATASET:-e001}" PROFILE="${PROFILE:-confirmatory}"
python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

from common import evaluation_jobs, evaluation_plan, planned_checkpoints, sha256_file

dataset = os.environ["DATASET"]
run = f"{dataset}-{os.environ['PROFILE']}"
if os.environ.get("GRID") == "factorial":
    run += "-factorial"
plan = evaluation_plan(run)
label = plan["label"] if plan is not None else run
design = Path(f"e_design/output/{run}.csv")
jobs = evaluation_jobs(pd.read_csv(design), plan)
fit = Path(f"f_train/output/{run}")
records = [json.loads((fit / f"{job:05}.json").read_text()) for job in jobs]
signatures = {r["signature"] for r in records}
if len(signatures) != 1:
    raise SystemExit("Mixed fitted signatures")
signature = signatures.pop()
validation = Path(f"g_evaluate/output/{label}-val/status.json")
if not validation.is_file():
    raise SystemExit("Complete validation evaluation before freezing the test")
plan_identity = {}
if plan is not None:
    plan_identity = planned_checkpoints(plan, fit, jobs)
    status = json.loads(validation.read_text())
    required = {"split": "val", "jobs": len(jobs), "fit_signature": signature, **plan_identity}
    if any(status.get(key) != value for key, value in required.items()):
        raise SystemExit("Validation scores do not match the frozen plan and checkpoints")
lock = Path(f"vacc/submissions/{label}-test-lock.json")
lock.parent.mkdir(exist_ok=True)
with lock.open("x") as file:
    json.dump({"dataset": dataset, "run": run, "fit_signature": signature,
               "design_sha256": sha256_file(design), **plan_identity}, file, indent=2)
    file.write("\n")
print(lock)
PY
