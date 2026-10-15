"""Modal driver for the count_ experiments (app boxes-count, profile fior-labs, volume boxes-data).
    uv run modal run boxes/count_modal.py::train --name count1 --fmt count --epochs 1.5
    uv run modal run boxes/count_modal.py::gen --name count1 --variants "base,prefill"
Outputs land in /vol/boxes/runs/<name>/cgen_<variant>/preds.jsonl ; scoring is done locally (count_score.py)."""
import os, modal
GPU = os.environ.get("BOXES_GPU", "A100-40GB")
VOL = modal.Volume.from_name("boxes-data", create_if_missing=True)
V = "/vol"
HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate>=1.15.0", "datasets>=3.0", "huggingface-hub>=0.30",
                 "safetensors>=0.4", "numpy>=2.0", "pillow", "pyarrow", "flash-linear-attention==0.5.2")
    .env({"HF_HOME": f"{V}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE, remote_path="/root/boxes", ignore=["__pycache__"]))
app = modal.App("boxes-count", image=image)
DATA, RUNS = f"{V}/boxes/data", f"{V}/boxes/runs"


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.4 * 3600), cpu=8, memory=32768)
def _train(name: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import count_train
    count_train.main(["--src", DATA, "--dst", f"{V}/boxes/data_{name}", "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.2 * 3600), cpu=8, memory=32768)
def _gen(name: str, variants: list[str], bs: int, limit: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import count_gen
    count_gen.main(["--data", DATA, "--adapter", f"{RUNS}/{name}/adapter", "--out", f"{RUNS}/{name}", "--variants", ",".join(variants),
                    "--bs", str(bs), "--limit", str(limit)], on_done=VOL.commit)
    VOL.commit()


@app.local_entrypoint()
def train(name: str, fmt: str = "count", epochs: float = 1.5, max_minutes: float = 75, extra: str = ""):
    _train.remote(name, ["--fmt", fmt, "--epochs", str(epochs), "--max-minutes", str(max_minutes), "--bs", "8", "--merger",
                         "--grad-ckpt", "--save-every", "300", *extra.split()])


@app.local_entrypoint()
def gen(name: str, variants: str = "base", bs: int = 24, limit: int = 0):
    _gen.remote(name, variants.split(","), bs, limit)
