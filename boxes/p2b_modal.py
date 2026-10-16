"""Modal driver for the p2b experiments (app `boxes-p2b`, profile fior-labs, volume boxes-data). See p2b_eval.py / p2b_train.py.
    modal run boxes/p2b_modal.py::evaluate --tag p2b_e1 --adapter boxes/runs/std_coco/adapter [--maxpix 448]
Raw per-token preds -> /vol/boxes/p2b/<tag>/raw_<i>.jsonl; pull and `p2b_eval.py rescore` locally."""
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
app = modal.App("boxes-p2b", image=image)
P2B, RUNS, STD = f"{V}/boxes/p2b", f"{V}/boxes/runs", f"{V}/boxes/std"


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.25 * 3600), cpu=8, memory=32768)
def _eval(tag: str, adapter: str, shard: int, nshards: int, limit: int, bs: int, max_minutes: float, maxpix: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import p2b_eval
    os.makedirs(f"{P2B}/{tag}", exist_ok=True)
    argv = ["--parquet", f"{STD}/odinw.parquet", "--out", f"{P2B}/{tag}/raw_{shard}.jsonl", "--shard", str(shard),
            "--nshards", str(nshards), "--bs", str(bs), "--limit", str(limit), "--max-minutes", str(max_minutes), "--maxpix", str(maxpix)]
    if adapter:
        argv += ["--adapter", f"{V}/{adapter}"]
    p2b_eval.gen_main(argv, on_progress=VOL.commit)
    VOL.commit()


@app.function(volumes={V: VOL}, timeout=3 * 3600, cpu=4, memory=16384)
def _build_shard(dst: str, shard: int, maxpix: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import p2b_train
    p2b_train.build_shard(f"{V}/boxes/{dst}", shard, maxpix)
    VOL.commit()


@app.function(volumes={V: VOL}, timeout=2 * 3600, cpu=4, memory=32768)
def _build_o365(dst: str, patch: int, maxpix: int, max_images: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import p2b_train
    p2b_train.build_obj365(f"{V}/boxes/{dst}", patch, maxpix, max_images)
    VOL.commit()


@app.function(volumes={V: VOL}, timeout=1800, cpu=4, memory=16384)
def _merge(dst: str, extra: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import p2b_train
    p2b_train.merge(f"{V}/boxes/{dst}", extra=[f"{V}/{e}" for e in extra])
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(2.5 * 3600), cpu=8, memory=32768)
def _train(name: str, data: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import p2b_train
    p2b_train.train_main(["--data", f"{V}/boxes/{data}", "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.local_entrypoint()
def build(dst: str, maxpix: int = 672, shards: str = "0-39"):
    a, b = shards.split("-")
    list(_build_shard.starmap([(dst, i, maxpix) for i in range(int(a), int(b) + 1)]))
    _merge.remote(dst, [])


@app.local_entrypoint()
def build_o365(dst: str, patches: str = "0,1", maxpix: int = 448, max_images: int = 12000):
    list(_build_o365.starmap([(dst, int(p), maxpix, max_images) for p in patches.split(",")]))


@app.local_entrypoint()
def merge(dst: str, extra: str = ""):
    _merge.remote(dst, [e for e in extra.split(",") if e])


@app.function(volumes={V: VOL}, timeout=1800, cpu=4, memory=16384)
def _mix(dst: str, specs: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import p2b_train
    p2b_train.mix(f"{V}/boxes/{dst}", specs)
    VOL.commit()


@app.local_entrypoint()
def mix(dst: str, specs: str):
    _mix.remote(dst, specs.split(","))


@app.local_entrypoint()
def train(name: str, data: str = "data_std_coco", extra: str = "", max_minutes: float = 120):
    _train.remote(name, data, ["--max-minutes", str(max_minutes), *extra.split()])


@app.local_entrypoint()
def evaluate(tag: str, adapter: str = "", nshards: int = 4, limit: int = 0, bs: int = 32, max_minutes: float = 60, maxpix: int = 448):
    list(_eval.starmap([(tag, adapter, i, nshards, limit, bs, max_minutes, maxpix) for i in range(nshards)]))
