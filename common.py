import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import uuid

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
TASKS = (
    "a_import", "b_prepare", "c_validate", "d_baselines", "e_design",
    "f_train", "g_evaluate", "h_synthetic", "i_analyze",
)

def seed(*keys):
    value = json.dumps([CONFIG["seed"], *keys], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")

def atomic(path, writer):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

def write_json(path, payload):
    atomic(path, lambda tmp: tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n"))

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def evaluation_plan(run):
    name = os.environ.get("EVAL_PLAN")
    if name is None:
        return None
    if not name.isascii() or not name.replace("-", "").isalnum():
        raise ValueError("EVAL_PLAN must be a plan name from e_design/src/plans")
    path = ROOT / "e_design/src/plans" / f"{name}.json"
    content = path.read_bytes()
    plan = json.loads(content)
    if plan["run"] != run:
        raise ValueError(f"EVAL_PLAN={name} requires run {plan['run']}, received {run}")
    return {**plan, "label": f"{run}-{name}", "plan_sha256": hashlib.sha256(content).hexdigest()}

def evaluation_jobs(design, plan):
    if plan is not None:
        design = design[design.architecture.isin(plan["architectures"])]
        reps = design.groupby("architecture").rep.apply(lambda values: sorted(values)).to_dict()
        if reps != {model: plan["replicates"] for model in plan["architectures"]}:
            raise ValueError("Fit manifest does not cover all planned architectures and replicates")
    return design.job.tolist()

def planned_checkpoints(plan, fit, jobs):
    hashes = [sha256_file(fit / f"{job:05}.pt") for job in jobs]
    return {"plan_sha256": plan["plan_sha256"], "checkpoint_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest()}

def execute(task, extra=None, notebook_name=None):
    notebook = ROOT / task / "src" / f"{notebook_name or task}.ipynb"
    namespace = {"__name__": "__main__", **(extra or {})}
    for index, cell in enumerate(json.loads(notebook.read_text())["cells"], 1):
        exec(compile("".join(cell["source"]), f"{notebook}:{index}", "exec"), namespace)
    return namespace

def runtime():
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__,
            "device": os.environ.get("DEVICE", "cpu")}

if __name__ == "__main__":
    task = sys.argv[1]
    if task not in TASKS:
        raise SystemExit(f"Expected task in {', '.join(TASKS)}")
    os.chdir(ROOT)
    if task == "f_train" and sys.argv[2:] == ["hbr_sensitivity"]:
        execute(task, notebook_name="hbr_sensitivity")
    elif len(sys.argv) == 2:
        execute(task)
    else:
        raise SystemExit("Unexpected task arguments")
