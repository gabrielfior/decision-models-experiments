"""Single-box training / data build / prediction (see sb_model.py).

build   : RefCOCO train expressions (jxu124/refcoco, images from detection-datasets/coco shards, RefCOCO val/test image ids excluded)
          + COCO category queries on images with exactly one instance of the category -> DST/{train.jsonl, images/}.
          Row: {id, image, query, box=[l,t,r,b] fractions, src}. NO RF100-VL / ODinW / RefCOCO val-test images.
train   : python sb_train.py train --data DST --out OUT [--layers 16] ...
predict : python sb_train.py predict --items JSONL(image path rows) ... (library use: predict_items)
"""
import argparse, io, json, os, random, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sb_model as M


# ---------------- data ----------------
def _ids_of(repo, patterns):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    out = set()
    for f in HfApi().list_repo_files(repo, repo_type="dataset"):
        if f.endswith(".parquet") and any(p in f for p in patterns):
            out |= set(pq.read_table(hf_hub_download(repo, f, repo_type="dataset"), columns=["image_id"])["image_id"].to_pylist())
    return out


def build(dst, shards=4, max_ref=14000, max_cat=9000, seed=0, maxside=448):
    import pyarrow.parquet as pq
    from collections import defaultdict
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import data as D
    rng = random.Random(seed)
    os.makedirs(f"{dst}/images", exist_ok=True)
    excl = set()
    for repo, pats in [("jxu124/refcoco", ["test", "validation"]), ("jxu124/refcocoplus", ["test", "val"]), ("jxu124/refcocog", ["test", "val"])]:
        try:
            s = _ids_of(repo, pats); excl |= s; print(repo, "excluded image ids", len(s), flush=True)
        except Exception as e:
            print("excl load failed", repo, repr(e)[:100], flush=True)
    rf = [f for f in HfApi().list_repo_files("jxu124/refcoco", repo_type="dataset") if "train-" in f][0]
    t = pq.read_table(hf_hub_download("jxu124/refcoco", rf, repo_type="dataset"), columns=["image_id", "bbox", "captions", "raw_image_info"]).to_pylist()
    refs = defaultdict(list)
    for r in t:
        if r["image_id"] in excl:
            continue
        info = json.loads(r["raw_image_info"])
        refs[r["image_id"]].append((r["bbox"], r["captions"], info["width"], info["height"]))
    print("refcoco train images", len(refs), "expressions", sum(len(c[1]) for v in refs.values() for c in v), flush=True)
    names = sorted(f for f in HfApi().list_repo_files("detection-datasets/coco", repo_type="dataset") if f.startswith("data/train-"))[:shards]
    ds = load_dataset("detection-datasets/coco", data_files=names, split="train", streaming=True)
    rows, nref, ncat = [], 0, 0

    def save(x, iid):
        rel = f"images/{iid}.jpg"
        p = f"{dst}/{rel}"
        if not os.path.exists(p):
            im = x["image"]
            if isinstance(im, dict):
                im = Image.open(io.BytesIO(im["bytes"]))
            M.fit_image(im, maxside).save(p, quality=92)
        return rel
    for k, x in enumerate(ds):
        iid_num, w, h = x["image_id"], x["width"], x["height"]
        if iid_num in excl:
            continue
        if iid_num in refs and nref < max_ref:
            rel = save(x, f"coco-{iid_num}")
            exs = [(c, bbox, w_, h_) for bbox, caps, w_, h_ in refs[iid_num] for c in rng.sample(caps, min(2, len(caps)))]
            rng.shuffle(exs)
            for j, (c, bb, w_, h_) in enumerate(exs[:8]):
                box = [max(0, min(1, bb[0] / w_)), max(0, min(1, bb[1] / h_)), max(0, min(1, bb[2] / w_)), max(0, min(1, bb[3] / h_))]
                if box[2] - box[0] > 0.01 and box[3] - box[1] > 0.01:
                    rows.append(dict(id=f"ref-{iid_num}-{j}", image=rel, query=c.strip(), box=[round(v, 5) for v in box], src="refcoco")); nref += 1
        if ncat < max_cat:
            by = defaultdict(list)
            for b, c in zip(x["objects"]["bbox"], x["objects"]["category"]):
                by[c].append(b)
            single = [c for c, v in by.items() if len(v) == 1]
            if single and rng.random() < 0.75:
                c = rng.choice(single); b = by[c][0]
                box = [max(0, min(1, b[0] / w)), max(0, min(1, b[1] / h)), max(0, min(1, b[2] / w)), max(0, min(1, b[3] / h))]
                if box[2] - box[0] > 0.01 and box[3] - box[1] > 0.01:
                    rel = save(x, f"coco-{iid_num}")
                    rows.append(dict(id=f"cat-{iid_num}", image=rel, query=D.COCO80[c], box=[round(v, 5) for v in box], src="coco_cat")); ncat += 1
        if k % 1000 == 0:
            print(f"imgs {k} ref rows {nref} cat rows {ncat}", flush=True)
        if nref >= max_ref and ncat >= max_cat:
            break
    rng.shuffle(rows)
    with open(f"{dst}/train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"rows {len(rows)} refcoco {nref} coco_cat {ncat}", flush=True)


# ---------------- train ----------------
def train(argv=None, on_save=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=0); ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--maxside", type=int, default=448); ap.add_argument("--device", default="cuda"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true"); ap.add_argument("--model", default=M.MODEL)
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    torch.manual_seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "train.jsonl"))]
    if a.max_examples:
        rows = rows[:a.max_examples]
    proc, model = M.load(a.device, a.layers, model_id=a.model)
    if a.grad_ckpt:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.trunk.enable_input_require_grads()
    lora = [p for p in model.trunk.parameters() if p.requires_grad]
    heads = list(model.heads.parameters())
    print("trainable lora", sum(p.numel() for p in lora), "heads", sum(p.numel() for p in heads), flush=True)
    opt = torch.optim.AdamW([dict(params=lora, lr=a.lr), dict(params=heads, lr=a.head_lr)], weight_decay=0.0, betas=(0.9, 0.99))
    total = a.max_steps or int(a.epochs * len(rows) / a.bs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, s / total))) * 0.97 + 0.03))

    def collate(b):
        enc = M.encode(proc, [(Image.open(os.path.join(a.data, r["image"])).convert("RGB"), r["query"]) for r in b], a.maxside)
        enc["gt"] = torch.tensor([r["box"] for r in b], dtype=torch.float32)
        return enc

    dl = torch.utils.data.DataLoader(rows, batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(a.seed), num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    print(f"{len(rows)} examples, {total} steps, layers {model.layers}", flush=True)
    model.train()
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    t0, step, ema, done = time.time(), 0, None, False

    def save():
        model.trunk.save_pretrained(os.path.join(a.out, "adapter"))
        torch.save(model.heads.state_dict(), os.path.join(a.out, "heads.pt"))
        json.dump(dict(vars(a), step=step, sec=time.time() - t0, layers=model.layers), open(os.path.join(a.out, "run.json"), "w"))
        if on_save:
            on_save()
    while not done:
        for batch in dl:
            gt = batch.pop("gt").to(a.device)
            batch = {k: v.to(a.device) for k, v in batch.items()}
            with torch.autocast(a.device, dtype=torch.bfloat16):
                box, cl = model(batch)
            loss, parts = M.sb_loss(box.float(), cl.float(), gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora + heads, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            ema = parts["iou"] if ema is None else 0.97 * ema + 0.03 * parts["iou"]
            rec = dict(step=step, loss=float(loss), ema_iou=ema, sec=time.time() - t0, **parts)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 20 == 0 or step <= 3:
                print(json.dumps(rec), flush=True)
            stop = step >= total or (a.max_minutes and time.time() - t0 > a.max_minutes * 60)
            if step % a.save_every == 0 or stop:
                save()
            if stop:
                done = True; break
    print(f"done step={step} {time.time() - t0:.0f}s ema_iou={ema:.4f}", flush=True)


# ---------------- predict ----------------
def predict_items(proc, model, items, maxside=448, bs=32, device="cuda"):
    """items: iterable of dicts {id, image (PIL), query}. Yields {id, box [l,t,r,b] fractions, confidence}."""
    import torch
    model.eval()
    buf = []

    def flush():
        enc = M.encode(proc, [(x["image"], x["query"]) for x in buf], maxside)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            box, cl = model(enc)
        box = box.float().cpu(); conf = torch.sigmoid(cl.float()).cpu()
        for x, b, c in zip(buf, box.tolist(), conf.tolist()):
            yield dict(id=x["id"], box=[round(v, 5) for v in b], confidence=round(c, 5))
        buf.clear()
    for x in items:
        buf.append(x)
        if len(buf) == bs:
            yield from flush()
    if buf:
        yield from flush()


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "train":
        train(sys.argv[2:])
    elif c == "build":
        ap = argparse.ArgumentParser(); ap.add_argument("--dst", required=True); ap.add_argument("--shards", type=int, default=4)
        ap.add_argument("--max-ref", type=int, default=14000); ap.add_argument("--max-cat", type=int, default=9000)
        x = ap.parse_args(sys.argv[2:]); build(x.dst, x.shards, x.max_ref, x.max_cat)
