"""Modal driver (app `boxes-qvl`, profile fior-labs, volume boxes-data) for Qwen3-VL zero-shot / COCO-LoRA on ODinW-13 standard protocol.
    uv run modal run boxes/qvl_modal.py::evaluate --tag q2b448 --model Qwen/Qwen3-VL-2B-Instruct --maxpx 200704 [--adapter boxes/runs/qvl2b/adapter]
    uv run modal run boxes/qvl_modal.py::train --name qvl2b --model Qwen/Qwen3-VL-2B-Instruct --epochs 1.5
Preds: /vol/boxes/std/<tag>/preds_<i>.jsonl (needs /vol/boxes/std/odinw.parquet and /vol/boxes/data_std_coco from std_modal)."""
import os, modal
GPU = os.environ.get("BOXES_GPU", "A100-40GB")
VOL = modal.Volume.from_name("boxes-data", create_if_missing=True)
V = "/vol"
HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate>=1.15.0", "datasets>=3.0", "huggingface-hub>=0.30",
                 "safetensors>=0.4", "numpy>=2.0", "pillow", "pyarrow")
    .env({"HF_HOME": f"{V}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE, remote_path="/root/boxes", ignore=["__pycache__", "*.json", "*.jsonl", "*.parquet", "*.pkl", "clefdata", "pull", "data_dbg", "out_dbg*"]))
app = modal.App("boxes-qvl", image=image)
STD, RUNS = f"{V}/boxes/std", f"{V}/boxes/runs"


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.5 * 3600), cpu=8, memory=32768)
def _train(name: str, model: str, argv: list[str]):
    import sys
    sys.path.insert(0, "/root/boxes")
    import qvl_train
    qvl_train.main(["--model", model, "--dst", f"{V}/boxes/data_std_coco", "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(1.25 * 3600), cpu=8, memory=32768)
def _eval(tag: str, model: str, maxpx: int, adapter: str, shard: int, nshards: int, limit: int, bs: int, max_minutes: float):
    import sys
    sys.path.insert(0, "/root/boxes")
    import qvl_eval, std_eval
    VOL.reload()
    qvl_eval.patch(model, maxpx)
    os.makedirs(f"{STD}/{tag}", exist_ok=True)
    argv = ["--parquet", f"{STD}/odinw.parquet", "--out", f"{STD}/{tag}/preds_{shard}.jsonl", "--shard", str(shard),
            "--nshards", str(nshards), "--bs", str(bs), "--limit", str(limit), "--max-minutes", str(max_minutes)]
    if adapter:
        argv += ["--adapter", f"{V}/{adapter}"]
    std_eval.gen_main(argv, on_progress=VOL.commit)
    VOL.commit()


@app.local_entrypoint()
def train(name: str, model: str = "Qwen/Qwen3-VL-2B-Instruct", epochs: float = 1.5, max_minutes: float = 80, extra: str = ""):
    _train.remote(name, model, ["--epochs", str(epochs), "--max-minutes", str(max_minutes), "--bs", "8", "--merger", "--grad-ckpt",
                                "--save-every", "300", *extra.split()])


@app.local_entrypoint()
def evaluate(tag: str, model: str = "Qwen/Qwen3-VL-2B-Instruct", maxpx: int = 448 * 448, adapter: str = "", nshards: int = 4,
             limit: int = 0, bs: int = 32, max_minutes: float = 45):
    list(_eval.starmap([(tag, model, maxpx, adapter, i, nshards, limit, bs, max_minutes) for i in range(nshards)]))
