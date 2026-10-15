"""Modal driver for the Clef-Flash 9B multi-box LoRA (profile fior-labs). App `clef-boxes`, volume boxes-data.
    uv run modal run boxes/clef_modal.py::train --name clef_tp --max-steps 12 --max-minutes 15 --extra "--bs 8 ..."
    uv run modal run boxes/clef_modal.py::evaluate --name clef1 [--no-adapter 1]
Runs live in /vol/boxes/runs/<name>; evals in <name>/eval or <name>/eval_zeroshot (preds_all.jsonl has raw text)."""
import os

import modal

GPU = os.environ.get("CLEF_GPU", "A100-80GB")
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
app = modal.App("clef-boxes", image=image)
DATA, RUNS = f"{V}/boxes/data", f"{V}/boxes/runs"


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(5.5 * 3600), cpu=8, memory=65536)
def _train(name: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import clef_train
    clef_train.T.main(["--data", DATA, "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=2 * 3600, cpu=8, memory=65536)
def _eval(name: str, no_adapter: bool, limit: int, bs: int, model: str = "", tag: str = ""):
    import sys
    sys.path.insert(0, "/root/boxes")
    import clef_train
    import gen_eval
    if model:
        clef_train.T.MODEL = model
    out = f"{RUNS}/{name}/eval_zeroshot" if no_adapter else f"{RUNS}/{name}/eval"
    out += tag
    argv = ["--data", DATA, "--out", out, "--bs", str(bs), "--limit", str(limit)]
    argv += ["--no-adapter"] if no_adapter else ["--adapter", f"{RUNS}/{name}/adapter"]
    gen_eval.main(argv)
    VOL.commit()


@app.local_entrypoint()
def train(name: str, max_steps: int = 0, epochs: float = 2.0, max_minutes: float = 120, extra: str = ""):
    argv = ["--epochs", str(epochs), "--max-minutes", str(max_minutes), *extra.split()]
    if max_steps:
        argv += ["--max-steps", str(max_steps)]
    _train.remote(name, argv)


@app.local_entrypoint()
def evaluate(name: str, no_adapter: int = 0, limit: int = 0, bs: int = 16, model: str = "", tag: str = ""):
    _eval.remote(name, bool(no_adapter), limit, bs, model, tag)
