#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DATASET="${DATASET:-e001}" PROFILE="${PROFILE:-confirmatory}"
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

dataset = os.environ["DATASET"]
run = f"{dataset}-{os.environ['PROFILE']}"
if os.environ.get("GRID") == "factorial":
    run += "-factorial"
design = Path(f"e_design/output/{run}.csv")
jobs = pd.read_csv(design).job.tolist()
fit = Path(f"f_train/output/{run}")
records = [json.loads((fit / f"{job:05}.json").read_text()) for job in jobs]
signatures = {r["signature"] for r in records}
if len(signatures) != 1:
    raise SystemExit("Mixed fitted signatures")
if not Path(f"g_evaluate/output/{run}-val/status.json").is_file():
    raise SystemExit("Complete validation evaluation before freezing the test")
lock = Path(f"vacc/submissions/{run}-test-lock.json")
lock.parent.mkdir(exist_ok=True)
with lock.open("x") as file:
    json.dump({"dataset": dataset, "run": run, "fit_signature": signatures.pop(),
               "design_sha256": hashlib.sha256(design.read_bytes()).hexdigest()}, file, indent=2)
    file.write("\n")
print(lock)
PY
