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
