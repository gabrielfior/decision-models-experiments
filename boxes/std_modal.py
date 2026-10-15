"""Modal driver for the standard-protocol ODinW-13 eval + COCO-only training (app `boxes-std`, profile fior-labs, volume boxes-data).
    uv run modal run boxes/std_modal.py::upload --parquet PATH               # once: odinw.parquet -> /vol/boxes/std/odinw.parquet
    uv run modal run boxes/std_modal.py::build_coco --shards 4
    uv run modal run boxes/std_modal.py::train --name std_coco --epochs 1.5
    uv run modal run boxes/std_modal.py::evaluate --tag base [--adapter boxes/runs/std_coco/adapter] [--nshards 4] [--limit N]
Preds land in /vol/boxes/std/<tag>/preds_<i>.jsonl ; pull with `modal volume get boxes-data boxes/std/<tag> DIR` and score locally:
    uv run --with pycocotools --with pyarrow --with pillow python boxes/std_eval.py score PARQUET "DIR/preds_0.jsonl,DIR/preds_1.jsonl,..." --names tag
Reusable for any adapter on Qwen3.5-2B-Base (other base models: set T.MODEL; Clef-9B needs clef_train's patching)."""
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
    .add_local_dir(HERE, remote_path="/root/boxes", ignore=["__pycache__", "*.json", "*.jsonl", "*.parquet", "*.pkl", "clefdata", "pull", "data_dbg", "out_dbg*"]))
app = modal.App("boxes-std", image=image)
STD, RUNS = f"{V}/boxes/std", f"{V}/boxes/runs"


@app.function(volumes={V: VOL}, timeout=1800, cpu=4, memory=16384)
def _build(shards: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import std_train
    std_train.main(["build", "--dst", f"{V}/boxes/data_std_coco", "--shards", str(shards)])
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.5 * 3600), cpu=8, memory=32768)
def _train(name: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import std_train
    std_train.main(["train", "--dst", f"{V}/boxes/data_std_coco", "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.25 * 3600), cpu=8, memory=32768)
def _eval(tag: str, adapter: str, shard: int, nshards: int, limit: int, bs: int, max_minutes: float):
    import sys
    sys.path.insert(0, "/root/boxes")
    import std_eval
    os.makedirs(f"{STD}/{tag}", exist_ok=True)
    argv = ["--parquet", f"{STD}/odinw.parquet", "--out", f"{STD}/{tag}/preds_{shard}.jsonl", "--shard", str(shard),
            "--nshards", str(nshards), "--bs", str(bs), "--limit", str(limit), "--max-minutes", str(max_minutes)]
    if adapter:
        argv += ["--adapter", f"{V}/{adapter}"]
    std_eval.gen_main(argv, on_progress=VOL.commit)
    VOL.commit()


@app.local_entrypoint()
def upload(parquet: str):
    with VOL.batch_upload(force=True) as b:
        b.put_file(parquet, "boxes/std/odinw.parquet")


@app.local_entrypoint()
def build_coco(shards: int = 4):
    _build.remote(shards)


@app.local_entrypoint()
def train(name: str = "std_coco", epochs: float = 1.5, max_minutes: float = 80, extra: str = ""):
    _train.remote(name, ["--epochs", str(epochs), "--max-minutes", str(max_minutes), "--bs", "8", "--merger", "--grad-ckpt",
                         "--save-every", "300", *extra.split()])


@app.local_entrypoint()
def evaluate(tag: str, adapter: str = "", nshards: int = 4, limit: int = 0, bs: int = 32, max_minutes: float = 60):
    list(_eval.starmap([(tag, adapter, i, nshards, limit, bs, max_minutes) for i in range(nshards)]))
