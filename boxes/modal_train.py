"""Modal driver for the multi-box LoRA (workspace profile `fior-labs`; check with `modal profile current`).

    uv run modal run boxes/modal_train.py::data --coco-shards 2          # build /vol/boxes/data (CPU)
    uv run modal run boxes/modal_train.py::train --name smoke --max-steps 40 --extra ""
    uv run modal run boxes/modal_train.py::evaluate --name smoke            # adapter eval on the held-out slice
    uv run modal run boxes/modal_train.py::evaluate --name zeroshot --no-adapter 1
    uv run modal volume get boxes-data runs/<name>/ <local dir>

Volume `boxes-data`: /vol/hf (model cache), /vol/boxes/data (jsonl + images), /vol/boxes/runs/<name>/ (adapter, logs, eval).
Every GPU function has a hard timeout and train has --max-minutes; adapters are committed to the volume on every save.
"""
from __future__ import annotations

import os

import modal

GPU = os.environ.get("BOXES_GPU", "A100-40GB")
VOL = modal.Volume.from_name("boxes-data", create_if_missing=True)
V = "/vol"
HERE = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate>=1.15.0", "datasets>=3.0", "huggingface-hub>=0.30",
                 "safetensors>=0.4", "numpy>=2.0", "pillow", "pyarrow", "flash-linear-attention==0.5.2")
    .env({"HF_HOME": f"{V}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE, remote_path="/root/boxes", ignore=["__pycache__"])
)
app = modal.App("boxes-train", image=image)
DATA, RUNS = f"{V}/boxes/data", f"{V}/boxes/runs"


@app.function(volumes={V: VOL}, timeout=3600, cpu=4, memory=16384)
def _data(coco_shards: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import data as D
    D.build(DATA, None, coco_shards, 0)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=3 * 3600, cpu=8, memory=32768)
def _train(name: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import train_lora
    train_lora.main(["--data", DATA, "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=2 * 3600, cpu=8, memory=32768)
def _eval(name: str, no_adapter: bool, limit: int, bs: int):
    import json
    import sys
    sys.path.insert(0, "/root/boxes")
    import gen_eval
    out = f"{RUNS}/{name}/eval_zeroshot" if no_adapter else f"{RUNS}/{name}/eval"
    argv = ["--data", DATA, "--out", out, "--bs", str(bs), "--limit", str(limit)]
    argv += ["--no-adapter"] if no_adapter else ["--adapter", f"{RUNS}/{name}/adapter"]
    gen_eval.main(argv)
    VOL.commit()
    return json.load(open(f"{out}/metrics.json"))


@app.local_entrypoint()
def data(coco_shards: int = 2):
    _data.remote(coco_shards)


@app.local_entrypoint()
def train(name: str, max_steps: int = 0, epochs: float = 2.0, max_minutes: float = 120, extra: str = ""):
    argv = ["--epochs", str(epochs), "--max-minutes", str(max_minutes), *extra.split()]
    if max_steps:
        argv += ["--max-steps", str(max_steps)]
    _train.remote(name, argv)


@app.local_entrypoint()
def evaluate(name: str, no_adapter: int = 0, limit: int = 0, bs: int = 24):
    m = _eval.remote(name, bool(no_adapter), limit, bs)
    print(m["overall"])
