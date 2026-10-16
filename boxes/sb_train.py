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


def build(dst, shards=4, max_ref=14000, max_cat=9000, seed=0, maxside=448, repos=("jxu124/refcoco",), per_img=8):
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
    refs = defaultdict(list)
    for repo in repos:
        rf = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if "train-" in f][0]
        t = pq.read_table(hf_hub_download(repo, rf, repo_type="dataset"), columns=["image_id", "bbox", "captions", "raw_image_info"]).to_pylist()
        for r in t:
            if r["image_id"] in excl:
                continue
            info = json.loads(r["raw_image_info"])
            refs[r["image_id"]].append((r["bbox"], r["captions"], info["width"], info["height"], repo.split("/")[1]))
    print("ref train images", len(refs), "expressions", sum(len(c[1]) for v in refs.values() for c in v), flush=True)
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
            exs = [(c, bbox, w_, h_) for bbox, caps, w_, h_, _ in refs[iid_num] for c in rng.sample(caps, min(2, len(caps)))]
            rng.shuffle(exs)
            for j, (c, bb, w_, h_) in enumerate(exs[:per_img]):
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


def build_rf(dst, per_ds=60, seed=0, maxside=448, out_name="rf_train.jsonl"):
    """RF100-VL TRAIN split only (benchmark uses test split): per dataset up to per_ds images, one class with exactly one annotation as query."""
    import collections
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download as dl
    from PIL import Image
    repo = "probicheaux/rf100-vl"
    rng = random.Random(seed)
    os.makedirs(f"{dst}/images", exist_ok=True)
    meta = json.load(open(dl(repo, "dataset_metadata.json", repo_type="dataset")))
    names = {ds: {c["id"]: c["name"] for c in (v.get("train") or v.get("test") or next(iter(v.values())))["categories"]} for ds, v in meta["categories"].items() if v}
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("data/train-"))
    cand = collections.defaultdict(list)
    for si, f in enumerate(files):
        p = dl(repo, f, repo_type="dataset")
        t = pq.read_table(p, columns=["dataset_id", "annotations"]).to_pylist()
        for ri, r in enumerate(t):
            if r["dataset_id"] not in names:
                continue
            a = r["annotations"]
            cnt = collections.Counter(c for c, ic in zip(a["category_id"], a["iscrowd"]) if not ic)
            ones = sorted(c for c, n in cnt.items() if n == 1 and c in names[r["dataset_id"]])
            if ones:
                cand[r["dataset_id"]].append((si, ri, rng.choice(ones)))
    pick = collections.defaultdict(dict)
    for d in sorted(cand):
        for si, ri, c in rng.sample(cand[d], min(per_ds, len(cand[d]))):
            pick[si][ri] = c
    print("rf100 datasets", len(cand), "picked", sum(len(v) for v in pick.values()), flush=True)
    rows = []
    for si, f in enumerate(files):
        if si not in pick:
            continue
        pf = pq.ParquetFile(dl(repo, f, repo_type="dataset"))
        off = 0
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            want = [r - off for r in pick[si] if off <= r < off + n]
            if want:
                t = pf.read_row_group(g)
                for j in want:
                    r = t.slice(j, 1).to_pylist()[0]
                    c = pick[si][off + j]
                    a = r["annotations"]
                    k = [i for i, cc in enumerate(a["category_id"]) if cc == c and not a["iscrowd"][i]][0]
                    x, y, bw, bh = a["bbox"][k]
                    W, H = r["width"], r["height"]
                    box = [max(0, min(1, x / W)), max(0, min(1, y / H)), max(0, min(1, (x + bw) / W)), max(0, min(1, (y + bh) / H))]
                    if box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01:
                        continue
                    iid = f"rf-{r['dataset_id']}-{r['image_id']}"
                    rel = f"images/{iid}.jpg"
                    if not os.path.exists(f"{dst}/{rel}"):
                        M.fit_image(Image.open(io.BytesIO(r["image"]["bytes"])), maxside).save(f"{dst}/{rel}", quality=92)
                    rows.append(dict(id=f"{iid}|{c}", image=rel, query=names[r["dataset_id"]][c], box=[round(v, 5) for v in box], src="rf100vl_train"))
            off += n
    with open(f"{dst}/{out_name}", "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in rows)
    print("rf rows", len(rows), flush=True)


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
    ap.add_argument("--head", default="reg"); ap.add_argument("--jsonl", default="train.jsonl"); ap.add_argument("--w-giou", type=float, default=2.0)
    ap.add_argument("--crop-aug", type=float, default=0.0); ap.add_argument("--ce-w", type=float, default=1.0)
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    torch.manual_seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for j in a.jsonl.split(",") for l in open(os.path.join(a.data, j))]
    if a.max_examples:
        rows = rows[:a.max_examples]
    ad, start = None, 0
    if os.path.exists(f"{a.out}/run.json") and os.path.exists(f"{a.out}/adapter") and os.path.exists(f"{a.out}/heads.pt"):
        start = int(json.load(open(f"{a.out}/run.json"))["step"]); ad = f"{a.out}/adapter"
        print(f"RESUME from step {start}", flush=True)
    proc, model = M.load(a.device, a.layers, model_id=a.model, head=a.head, adapter=ad, train=True)
    if a.grad_ckpt:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.trunk.enable_input_require_grads()
    lora = [p for p in model.trunk.parameters() if p.requires_grad]
    heads = list(model.heads.parameters())
    print("trainable lora", sum(p.numel() for p in lora), "heads", sum(p.numel() for p in heads), flush=True)
    opt = torch.optim.AdamW([dict(params=lora, lr=a.lr), dict(params=heads, lr=a.head_lr)], weight_decay=0.0, betas=(0.9, 0.99))
    total = a.max_steps or int(a.epochs * len(rows) / a.bs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + start + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, (s + start) / total))) * 0.97 + 0.03))

    def collate(b):
        items, gts = [], []
        for r in b:
            im, box, up = Image.open(os.path.join(a.data, r["image"])).convert("RGB"), r["box"], False
            if a.crop_aug and random.random() < a.crop_aug:
                im, box = crop_around(im, box, random.uniform(1.2, 2.2), jitter=0.15)
            items.append((im, r["query"])); gts.append(box)
        enc = M.encode(proc, items, a.maxside, up=a.crop_aug > 0)
        enc["gt"] = torch.tensor(gts, dtype=torch.float32)
        return enc

    dl = torch.utils.data.DataLoader(rows, batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(a.seed + start), num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    print(f"{len(rows)} examples, {total} steps, layers {model.layers}", flush=True)
    model.train()
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    t0, step, ema, done = time.time(), start, None, start >= total

    def save():
        model.trunk.save_pretrained(os.path.join(a.out, "adapter"))
        torch.save(model.heads.state_dict(), os.path.join(a.out, "heads.pt"))
        json.dump(dict(vars(a), step=step, sec=time.time() - t0, layers=model.layers, head=a.head), open(os.path.join(a.out, "run.json"), "w"))
        if on_save:
            on_save()
    while not done:
        for batch in dl:
            gt = batch.pop("gt").to(a.device)
            batch = {k: v.to(a.device) for k, v in batch.items()}
            with torch.autocast(a.device, dtype=torch.bfloat16):
                out = model(batch)
            out = {k: (v.float() if v.is_floating_point() else v) for k, v in out.items()}
            loss, parts = M.sb_loss(out, gt, w=(5.0, a.w_giou, 1.0), ce_w=a.ce_w)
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
def crop_around(im, box, expand, jitter=0.0):
    """Crop PIL im around fractional ltrb box expanded by `expand` (center jittered by +-jitter*box size). Returns (crop, box in crop coords)."""
    w, h = im.size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = max(box[2] - box[0], 0.02), max(box[3] - box[1], 0.02)
    cx += random.uniform(-jitter, jitter) * bw; cy += random.uniform(-jitter, jitter) * bh
    x0, x1 = max(0.0, cx - bw * expand / 2), min(1.0, cx + bw * expand / 2)
    y0, y1 = max(0.0, cy - bh * expand / 2), min(1.0, cy + bh * expand / 2)
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return im, list(box)
    crop = im.crop((round(x0 * w), round(y0 * h), max(round(x1 * w), round(x0 * w) + 8), max(round(y1 * h), round(y0 * h) + 8)))
    # recompute exact fractional crop window from integer pixels
    X0, Y0, X1, Y1 = round(x0 * w) / w, round(y0 * h) / h, max(round(x1 * w), round(x0 * w) + 8) / w, max(round(y1 * h), round(y0 * h) + 8) / h
    nb = [(box[0] - X0) / (X1 - X0), (box[1] - Y0) / (Y1 - Y0), (box[2] - X0) / (X1 - X0), (box[3] - Y0) / (Y1 - Y0)]
    return crop, [min(1.0, max(0.0, v)) for v in nb]


def uncrop(box_c, win):
    X0, Y0, X1, Y1 = win
    return [X0 + box_c[0] * (X1 - X0), Y0 + box_c[1] * (Y1 - Y0), X0 + box_c[2] * (X1 - X0), Y0 + box_c[3] * (Y1 - Y0)]


def _run(proc, model, items, maxside, bs, device, up=False):
    import torch
    res = []
    for i in range(0, len(items), bs):
        buf = items[i:i + bs]
        enc = M.encode(proc, [(x["image"], x["query"]) for x in buf], maxside, up=up)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            out = model(enc)
        box = out["box"].float().cpu().tolist(); conf = (out["conf_prob"] if "conf_prob" in out else torch.sigmoid(out["conf_logit"].float())).float().cpu().tolist()
        mass = out["mass"].float().mean(-1).cpu().tolist() if "mass" in out else [None] * len(buf)
        res += [dict(id=x["id"], box=b, confidence=c, mass=m) for x, b, c, m in zip(buf, box, conf, mass)]
    return res


def predict_items(proc, model, items, maxside=448, bs=32, device="cuda", refine=0, expand=1.5):
    """items: iterable of dicts {id, image (PIL), query}. Returns list of {id, box [l,t,r,b] fractions, confidence, mass, [box1, confidence1]}.
    refine>0: that many extra passes, each cropping around the previous box expanded by `expand` (crop upscaled to maxside)."""
    model.eval()
    items = list(items)
    res = _run(proc, model, items, maxside, bs, device)
    for _ in range(refine):
        crops, wins = [], []
        for x, r in zip(items, res):
            c, _b = crop_around(x["image"], r["box"], expand)
            w, h = x["image"].size
            if c is x["image"]:
                wins.append((0.0, 0.0, 1.0, 1.0))
            else:
                # recover window via the same arithmetic as crop_around (jitter 0)
                cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
                bw, bh = max(r["box"][2] - r["box"][0], 0.02), max(r["box"][3] - r["box"][1], 0.02)
                x0, x1 = max(0.0, cx - bw * expand / 2), min(1.0, cx + bw * expand / 2)
                y0, y1 = max(0.0, cy - bh * expand / 2), min(1.0, cy + bh * expand / 2)
                X0, Y0 = round(x0 * w) / w, round(y0 * h) / h
                wins.append((X0, Y0, max(round(x1 * w), round(x0 * w) + 8) / w, max(round(y1 * h), round(y0 * h) + 8) / h))
            crops.append(dict(id=x["id"], image=c, query=x["query"]))
        res2 = _run(proc, model, crops, maxside, bs, device, up=True)
        for r, r2, win in zip(res, res2, wins):
            r["box1"], r["confidence1"] = r["box"], r["confidence"]
            r["box"], r["confidence"], r["mass"] = uncrop(r2["box"], win), r2["confidence"], r2["mass"]
    for r in res:
        r["box"] = [round(v, 5) for v in r["box"]]
    return res


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "train":
        train(sys.argv[2:])
    elif c == "build":
        ap = argparse.ArgumentParser(); ap.add_argument("--dst", required=True); ap.add_argument("--shards", type=int, default=4)
        ap.add_argument("--max-ref", type=int, default=14000); ap.add_argument("--max-cat", type=int, default=9000)
        x = ap.parse_args(sys.argv[2:]); build(x.dst, x.shards, x.max_ref, x.max_cat)
