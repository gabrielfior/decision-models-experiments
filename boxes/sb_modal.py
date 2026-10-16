"""Modal driver (app `boxes-sb`, profile fior-labs, volume boxes-data) for the single-box experiments.
    uv run modal run boxes/sb_modal.py::build [--shards 4]
    uv run modal run boxes/sb_modal.py::train --name sb2b_l28 [--layers 16] [--epochs 1]
    uv run modal run boxes/sb_modal.py::evaluate --tag sb2b_l28 --run sb2b_l28 [--maxside 448]
    uv run modal run boxes/sb_modal.py::zeroshot --tag zs2b --model Qwen/Qwen3-VL-2B-Instruct
Bench cache: /vol/boxes/sb/sb_bench.parquet (sb_bench.save_cache format). Preds (absolute px, original image size): /vol/boxes/sb/preds/<tag>.jsonl"""
import os, modal
GPU = os.environ.get("SB_GPU", "A100-40GB")
EGPU = os.environ.get("SB_EGPU", "A10G")
VOL = modal.Volume.from_name("boxes-data", create_if_missing=True)
V = "/vol"
HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate>=1.15.0", "datasets>=3.0", "huggingface-hub>=0.30",
                 "safetensors>=0.4", "numpy>=2.0", "pillow", "pyarrow", "flash-linear-attention==0.5.2")
    .env({"HF_HOME": f"{V}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE, remote_path="/root/boxes", ignore=["__pycache__", "*.json", "*.jsonl", "*.parquet", "*.pkl", "clefdata", "pull", "data_dbg", "out_dbg*"]))
app = modal.App("boxes-sb", image=image)
SB, RUNS = f"{V}/boxes/sb", f"{V}/boxes/sb/runs"
BENCH = f"{SB}/sb_bench.parquet"


@app.function(volumes={V: VOL}, timeout=2 * 3600, cpu=4, memory=16384)
def _build(shards: int, max_ref: int, max_cat: int, dst: str = "data_train", plus: bool = False):
    import sys
    sys.path.insert(0, "/root/boxes")
    import sb_train
    repos = ("jxu124/refcoco", "jxu124/refcocoplus", "jxu124/refcocog") if plus else ("jxu124/refcoco",)
    sb_train.build(f"{SB}/{dst}", shards, max_ref, max_cat, repos=repos)
    VOL.commit()


@app.function(volumes={V: VOL}, timeout=2 * 3600, cpu=4, memory=16384)
def _build_rf(dst: str, per_ds: int):
    import sys
    sys.path.insert(0, "/root/boxes")
    import sb_train
    sb_train.build_rf(f"{SB}/{dst}", per_ds)
    VOL.commit()


@app.function(gpu=GPU, volumes={V: VOL}, timeout=int(2.5 * 3600), cpu=8, memory=32768)
def _train(name: str, argv: list[str], data: str = "data_train"):
    import sys
    sys.path.insert(0, "/root/boxes")
    import sb_train
    sb_train.train(["--data", f"{SB}/{data}", "--out", f"{RUNS}/{name}", *argv], on_save=VOL.commit)
    VOL.commit()


def _bench_rows(limit, bench="sb_bench.parquet"):
    import sys
    sys.path.insert(0, "/root/boxes")
    import sb_bench
    rows = sb_bench.load_cache(f"{SB}/{bench}")
    if limit:
        import random
        random.Random(0).shuffle(rows); rows = sorted(rows[:limit], key=lambda r: r["id"])
    return sb_bench, rows


def _finish(sb_bench, rows, preds, tag):
    import json
    os.makedirs(f"{SB}/preds", exist_ok=True)
    with open(f"{SB}/preds/{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(dict(id=k, **v)) + "\n" for k, v in preds.items())
    m = sb_bench.score(rows, preds)
    json.dump(m, open(f"{SB}/preds/{tag}_score.json", "w"), indent=1)
    VOL.commit()
    print(sb_bench.fmt(m), flush=True)
    return m


@app.function(gpu=EGPU, volumes={V: VOL}, timeout=int(1.5 * 3600), cpu=8, memory=32768)
def _eval(tag: str, run: str, maxside: int, limit: int, bs: int, layers: int, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", refine: int = 0, bench: str = "sb_bench.parquet"):
    import io, json, sys, time
    sys.path.insert(0, "/root/boxes")
    import torch
    from PIL import Image
    import sb_model as M, sb_train
    VOL.reload()
    sb_bench, rows = _bench_rows(limit, bench)
    rj = json.load(open(f"{RUNS}/{run}/run.json"))
    layers = layers or rj.get("layers", 0)
    proc, model = M.load("cuda", layers, model_id=model_id, head=rj.get("head", "reg"), adapter=f"{RUNS}/{run}/adapter", train=False)
    model.heads.load_state_dict(torch.load(f"{RUNS}/{run}/heads.pt", map_location="cpu"))
    model.eval()
    byid = {r["id"]: r for r in rows}
    items = ({"id": r["id"], "image": Image.open(io.BytesIO(r["image"])).convert("RGB"), "query": r["query"]} for r in rows)
    preds, preds1, predsm, combos, t0 = {}, {}, {}, {}, time.time()
    for p in sb_train.predict_items(proc, model, items, maxside, bs, refine=refine):
        r = byid[p["id"]]
        sc = lambda b: [b[0] * r["w"], b[1] * r["h"], b[2] * r["w"], b[3] * r["h"]]
        preds[p["id"]] = dict(box=sc(p["box"]), confidence=p["confidence"])
        if p.get("mass") is not None:
            predsm[p["id"]] = dict(box=sc(p["box"]), confidence=(p["confidence"] * p["mass"]) ** 0.5)
        if "box1" in p:
            preds1[p["id"]] = dict(box=sc(p["box1"]), confidence=p["confidence1"])
            c1, c2 = p["confidence1"], p["confidence"]
            for nm, cv in (("cmin", min(c1, c2)), ("cgeo", (c1 * c2) ** 0.5), ("cp1", c1)):
                combos.setdefault(nm, {})[p["id"]] = dict(box=sc(p["box"]), confidence=cv)
    print(f"predicted {len(preds)} in {time.time() - t0:.0f}s", flush=True)
    if preds1:
        print("--- pass 1 only", flush=True); _finish(sb_bench, rows, preds1, tag + "_pass1")
    for nm, pc in combos.items():
        print(f"--- refine, confidence {nm}", flush=True); _finish(sb_bench, rows, pc, tag + "_" + nm)
    if predsm and not combos:
        print("--- conf = sqrt(iou_head * mass)", flush=True); _finish(sb_bench, rows, predsm, tag + "_massconf")
    return _finish(sb_bench, rows, preds, tag)


ZS_PROMPT = ("Locate: {q}. Output exactly one bounding box for it as JSON: [{{\"bbox_2d\": [x1, y1, x2, y2]}}], "
             "coordinates relative to a 0-1000 grid. Output only the JSON.")


@app.function(gpu=EGPU, volumes={V: VOL}, timeout=int(1.5 * 3600), cpu=8, memory=32768)
def _zeroshot(tag: str, model_id: str, maxside: int, limit: int, bs: int, bench: str = "sb_bench.parquet"):
    import io, re, sys, time
    sys.path.insert(0, "/root/boxes")
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import sb_model as M
    VOL.reload()
    sb_bench, rows = _bench_rows(limit, bench)
    proc = AutoProcessor.from_pretrained(model_id)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
    stop = [tok.convert_tokens_to_ids("<|im_end|>")]
    preds, t0 = {}, time.time()
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        tok.padding_side = "left"
        ims = [M.fit_image(Image.open(io.BytesIO(r["image"])), maxside) for r in chunk]
        pre = "<think>\n\n</think>\n\n" if ("qwen3.5" in model_id.lower() or "clef" in model_id.lower()) else ""
        texts = [f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{ZS_PROMPT.format(q=r['query'])}<|im_end|>\n<|im_start|>assistant\n{pre}" for r in chunk]
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
        assert tok.padding_side == "left" and bool(enc["attention_mask"][:, -1].all())
        enc = {k: v.to("cuda") for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, eos_token_id=stop, output_scores=True, return_dict_in_generate=True)
        seq = out.sequences[:, enc["input_ids"].shape[1]:]
        lp = torch.stack([torch.log_softmax(s.float(), -1) for s in out.scores], 1)       # B, T, V
        tl = lp.gather(-1, seq.unsqueeze(-1)).squeeze(-1)
        for j, r in enumerate(chunk):
            ids = seq[j].tolist()
            text = tok.decode(ids, skip_special_tokens=True)
            nums = re.findall(r"-?\d+(?:\.\d+)?", text.split("]")[0]) if "[" in text else []
            nums = [float(x) for x in nums[-4:]] if len(nums) >= 4 else None
            if not nums:
                continue
            dig = [k for k, t in enumerate(ids) if tok.decode([t]).strip().isdigit()][:12]
            conf = float(torch.exp(tl[j, dig].mean())) if dig else 0.0
            x1, y1, x2, y2 = nums
            x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
            preds[r["id"]] = dict(box=[x1 / 1000 * r["w"], y1 / 1000 * r["h"], x2 / 1000 * r["w"], y2 / 1000 * r["h"]], confidence=conf)
        if (i // bs) % 10 == 0:
            print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    return _finish(sb_bench, rows, preds, tag)


_RET = modal.Retries(max_retries=3, initial_delay=0.0)
_train_big = app.function(name="_train_big", gpu="A100-80GB", volumes={V: VOL}, timeout=int(4 * 3600), cpu=8, memory=65536, retries=_RET)(_train._raw_f_)
_eval_big = app.function(name="_eval_big", gpu="A100-80GB", volumes={V: VOL}, timeout=int(1.5 * 3600), cpu=8, memory=65536)(_eval._raw_f_)
_zeroshot_big = app.function(name="_zeroshot_big", gpu="A100-80GB", volumes={V: VOL}, timeout=int(2 * 3600), cpu=8, memory=65536)(_zeroshot._raw_f_)


@app.local_entrypoint()
def build(shards: int = 4, max_ref: int = 14000, max_cat: int = 9000, dst: str = "data_train", plus: bool = False):
    _build.remote(shards, max_ref, max_cat, dst, plus)


@app.local_entrypoint()
def build_rf(dst: str = "data_train2", per_ds: int = 60):
    _build_rf.remote(dst, per_ds)


@app.local_entrypoint()
def train(name: str, layers: int = 0, epochs: float = 1.0, bs: int = 16, lr: float = 1.5e-4, head_lr: float = 1e-3, maxside: int = 448,
          max_minutes: float = 70, max_steps: int = 0, model: str = "Qwen/Qwen3-VL-2B-Instruct",
          data: str = "data_train", head: str = "reg", jsonl: str = "train.jsonl", w_giou: float = 2.0, crop_aug: float = 0.0, workers: int = 6, big: bool = False, bs_unused: int = 0, grad_ckpt: bool = False):
    argv = ["--layers", str(layers), "--epochs", str(epochs), "--bs", str(bs), "--lr", str(lr), "--head-lr", str(head_lr),
            "--maxside", str(maxside), "--max-minutes", str(max_minutes), "--save-every", "300", "--model", model, "--head", head, "--jsonl", jsonl, "--w-giou", str(w_giou), "--crop-aug", str(crop_aug), "--workers", str(workers)]
    if max_steps:
        argv += ["--max-steps", str(max_steps)]
    if grad_ckpt:
        argv += ["--grad-ckpt"]
    (_train_big if big else _train).remote(name, argv, data)


@app.local_entrypoint()
def evaluate(tag: str, run: str, maxside: int = 448, limit: int = 0, bs: int = 32, layers: int = 0, model: str = "Qwen/Qwen3-VL-2B-Instruct", refine: int = 0, bench: str = "sb_bench.parquet", big: bool = False):
    (_eval_big if big else _eval).remote(tag, run, maxside, limit, bs, layers, model, refine, bench)


@app.local_entrypoint()
def zeroshot(tag: str, model: str = "Qwen/Qwen3-VL-2B-Instruct", maxside: int = 448, limit: int = 0, bs: int = 16, bench: str = "sb_bench.parquet", big: bool = False):
    (_zeroshot_big if big else _zeroshot).remote(tag, model, maxside, limit, bs, bench)
