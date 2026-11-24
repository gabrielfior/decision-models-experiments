"""Modal driver for the Inkling-2-Mini decider (workspace fior-labs).

Budget: $800 of Modal compute for this goal, from a baseline of $13.65 compute on 2026-11-23.
No GPU job launches once month-to-date compute (metered minus volume storage) reaches $790.

    uvx modal run inkling/modal_app.py::smoke
    uvx modal run inkling/modal_app.py::job --script inkling/variants/a_readout.py --args "--seed 0"
Volume `inkling-data`: /vol/hf (weights), /vol/runs/<name>/ (adapters, preds, metrics.json).
"""
from __future__ import annotations

import os
import subprocess
import time

import modal

BASELINE, CAP = 13.65, 790.0
GPU = os.environ.get("INKLING_GPU", "H100")
VOL = modal.Volume.from_name("inkling-data", create_if_missing=True)
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.24.0", "peft>=0.22.0", "accelerate>=1.15.0", "huggingface-hub>=0.30",
                 "safetensors>=0.4", "numpy>=2.0", "kernels")
    .env({"HF_HOME": f"{V}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "INKLING_RUNS": f"{V}/runs", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("prepare", "head", "serve")
    .add_local_dir("data/splits", remote_path="/root/data/splits")
    .add_local_dir("data/raw", remote_path="/root/data/raw")
    .add_local_dir("data/open", remote_path="/root/data/open")
    .add_local_dir("data/synth", remote_path="/root/data/synth")
    .add_local_dir("data/harddev", remote_path="/root/data/harddev")
    .add_local_dir("data/distill", remote_path="/root/data/distill", ignore=["runs", "runs/**", "calls.jsonl"])
    .add_local_dir("jevbench/jevbench", remote_path="/root/jevbench/jevbench")
    .add_local_dir("jevbench/datasets/public", remote_path="/root/jevbench/datasets/public")
    .add_local_dir("inkling", remote_path="/root/inkling")
)
app = modal.App("inkling-decider", image=image)


def compute_spend() -> float:
    import json
    j = json.loads(subprocess.check_output(["uvx", "modal", "billing", "summary", "--json"]).decode())
    return float(j["metered_cost"]) - float(j.get("metered_cost_breakdown", {}).get("volumes", 0))


def guard():
    s = compute_spend()
    if s >= CAP:
        raise SystemExit(f"STOP: Modal compute ${s:.2f} >= launch cap ${CAP:.2f} (goal budget $800 from ${BASELINE})")
    print(f"[budget] compute ${s:.2f}; goal spend ${s - BASELINE:.2f} of $800")


def _run(script: str, args: list[str], name: str):
    os.makedirs(f"{V}/runs/{name}", exist_ok=True)
    env = {**os.environ, "PYTHONPATH": "/root", "INKLING_RUN": f"{V}/runs/{name}"}
    t0 = time.time()
    rc = subprocess.run(["python", "-u", script, "--out", f"{V}/runs/{name}", *args], cwd="/root", env=env).returncode
    VOL.commit()
    print(f"[{name}] rc={rc} wall={time.time() - t0:.0f}s")
    return rc


@app.function(gpu=GPU, volumes={V: VOL}, timeout=24 * 3600, retries=0)
def run_gpu(script: str, args: list[str], name: str):
    return _run(script, args, name)


@app.function(gpu="B200", volumes={V: VOL}, timeout=24 * 3600, retries=0)
def run_b200(script: str, args: list[str], name: str):
    return _run(script, args, name)


@app.function(gpu="H100:2", volumes={V: VOL}, timeout=24 * 3600, retries=0)
def run_2h100(script: str, args: list[str], name: str):
    return _run(script, args, name)


@app.function(volumes={V: VOL}, timeout=3 * 3600, cpu=8, memory=32768)
def download():
    from huggingface_hub import snapshot_download
    p = snapshot_download("thinkingmachines/Inkling-2-Mini", allow_patterns=["*.json", "*.jinja", "model-*.safetensors", "tiktoken/*"])
    VOL.commit()
    print(p)


@app.local_entrypoint()
def fetch():
    download.remote()


@app.local_entrypoint()
def job(script: str, name: str, args: str = "", gpu: str = "H100"):
    guard()
    fn = {"H100": run_gpu, "B200": run_b200, "H100:2": run_2h100}[gpu]
    rc = fn.remote(script, args.split() if args else [], name)
    print(f"rc={rc}")
    if rc:
        raise SystemExit(rc)
