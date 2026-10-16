"""Modal driver (app `clefstd`, profile fior-labs, volume boxes-data): Clef-flash 9B on the ODinW-13 standard protocol.
    uv run modal run boxes/clefstd_modal.py::train --name clefstd_coco --epochs 1.5 --max-minutes 150 [--max-steps 12]
    uv run modal run boxes/clefstd_modal.py::evaluate --tag base [--adapter boxes/runs/clefstd_coco/adapter] [--prefill 1] [--max-side 448] [--nshards 6]
Preds -> /vol/boxes/clefstd/<tag>/preds_<i>.jsonl. Training data = /vol/boxes/data_std_coco (COCO only, 2x oversampled multi-box rows)."""
import os, modal
GPU = os.environ.get("CLEF_GPU", "A100-80GB")
VOL = modal.Volume.from_name("boxes-data", create_if_missing=True)
V = "/vol"
HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate>=1.15.0", "datasets>=3.0", "huggingface-hub>=0.30",
                 "safetensors>=0.4", "numpy>=2.0", "pillow", "pyarrow", "flash-linear-attention==0.5.2")
    .env({"HF_HOME": f"{V}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE, remote_path="/root/boxes", ignore=["__pycache__", "*.json", "*.jsonl", "*.parquet", "*.pkl", "clefdata", "pull", "data_dbg", "out_dbg*"]))
app = modal.App("clefstd", image=image)
STD, RUNS = f"{V}/boxes/clefstd", f"{V}/boxes/runs"


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(3.2 * 3600), cpu=8, memory=65536)
def _train(name: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import train_lora as T
    T.MODEL = "Cloudflare/clef-flash"
    import std_train
    std_train.main(["train", "--dst", f"{V}/boxes/data_std_coco", "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.6 * 3600), cpu=8, memory=65536)
def _eval(tag: str, adapter: str, shard: int, nshards: int, limit: int, bs: int, max_minutes: float, prefill: int, max_side: int, no_stop: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import clefstd_eval as C
    os.makedirs(f"{STD}/{tag}", exist_ok=True)
    argv = ["--parquet", f"{V}/boxes/std/odinw.parquet", "--out", f"{STD}/{tag}/preds_{shard}.jsonl", "--shard", str(shard),
            "--nshards", str(nshards), "--bs", str(bs), "--limit", str(limit), "--max-minutes", str(max_minutes),
            "--prefill", str(prefill), "--max-side", str(max_side), "--no-stop", str(no_stop)]
    if adapter:
        argv += ["--adapter", f"{V}/{adapter}"]
    C.gen_main(argv, on_progress=VOL.commit)
    VOL.commit()


@app.local_entrypoint()
def train(name: str = "clefstd_coco", epochs: float = 1.5, max_minutes: float = 150, max_steps: int = 0, gc: int = 1, bs: int = 8, extra: str = ""):
    argv = ["--epochs", str(epochs), "--max-minutes", str(max_minutes), "--bs", str(bs), "--merger", "--save-every", "300", *extra.split()]
    if gc:
        argv.append("--grad-ckpt")
    if max_steps:
        argv += ["--max-steps", str(max_steps)]
    _train.remote(name, argv)


@app.local_entrypoint()
def evaluate(tag: str, adapter: str = "", nshards: int = 6, limit: int = 0, bs: int = 32, max_minutes: float = 75,
             prefill: int = 0, max_side: int = 448, no_stop: int = 0):
    list(_eval.starmap([(tag, adapter, i, nshards, limit, bs, max_minutes, prefill, max_side, no_stop) for i in range(nshards)]))
