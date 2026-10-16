"""p2b: short COCO-only LoRA retrains with the paper's recipe knobs (lr, dropout 0, WSD schedule) + bigger/higher-res/mixed data.

  build_shard : one COCO train parquet shard (of 40) -> DST/{images/, rows_<i>.jsonl} at --maxpix (same row format as std_train.build)
  merge       : concat DST/rows_*.jsonl (+ optional extra row files, mixing) -> DST/train.jsonl
  train       : train_lora loop copy with --sched wsd|cosine; same prompt/answer format as std_train (patches data.py)
NO ODinW images are used anywhere. Rows: query = list[str] categories, boxes = [[x1,y1,x2,y2,label]] on the 0-1000 grid.
"""
import argparse, glob, json, math, os, random, sys, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import std_eval as E
import std_train as S


def build_rows_from_objects(x_iter, dst, rng, dup2, id_prefix, cat_names, name_of, max_boxes=S.MAX_BOXES):
    """Shared row-maker: x_iter yields (image, w, h, [(bbox_xyxy_px, category_key)], image_id)."""
    rows = []
    for im, w, h, objs, image_id in x_iter:
        by = defaultdict(list)
        for b, c in objs:
            nb = D.norm_box(b, w, h)
            if nb:
                by[name_of(c)].append(nb)
        if not by:
            continue
        present = list(by); rng.shuffle(present)
        r = rng.random()
        if r < 0.08:
            chosen = []
        else:
            m = 1 if r < 0.30 else rng.randint(1, 6)
            chosen, tot = [], 0
            for c in present:
                if len(chosen) >= m:
                    break
                if tot + len(by[c]) <= max_boxes:
                    chosen.append(c); tot += len(by[c])
            if not chosen:
                continue
        absent = [c for c in cat_names if c not in by]
        nd = rng.choice([0, 0, 1, 2, 3, 5, 8]) if chosen else rng.randint(1, 8)
        cats = chosen + rng.sample(absent, min(nd, len(absent)))
        rng.shuffle(cats)
        objs2 = [b + [c] for c in chosen for b in by[c]]
        iid = f"{id_prefix}-{image_id}"
        rel = D.save_img(im, dst, iid)
        row = dict(id=iid, image=rel, query=cats, boxes=objs2, src=id_prefix, w=w, h=h)
        rows += [row] * (dup2 if len(objs2) >= 2 else 1)
    return rows


def build_shard(dst, shard, maxpix, dup2=2, seed=0):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    D.MAX_PIXELS = maxpix * maxpix
    os.makedirs(f"{dst}/images", exist_ok=True)
    names = sorted(f for f in HfApi().list_repo_files("detection-datasets/coco", repo_type="dataset") if f.startswith("data/train-"))
    ds = load_dataset("detection-datasets/coco", data_files=[names[shard]], split="train", streaming=True)

    def it():
        for k, x in enumerate(ds):
            yield x["image"], x["width"], x["height"], list(zip(x["objects"]["bbox"], x["objects"]["category"])), x["image_id"]
    rows = build_rows_from_objects(it(), dst, random.Random(seed * 1000 + shard), dup2, "coco", D.COCO80, lambda c: D.COCO80[c])
    with open(f"{dst}/rows_coco{shard:02d}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"shard {shard}: rows {len(rows)}", flush=True)


def build_obj365(dst, patch, maxpix, max_images=12000, dup2=2, seed=0):
    """Objects365 GT boxes (real labels, no pseudo-labelling): images from guozonghao96/objects365 patch<k>.tar.gz, boxes from
    jxu124/objects365 parquet (annotations only). Writes DST/rows_o365p<k>.jsonl. Crowd boxes dropped; names lower-cased."""
    import tarfile
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    D.MAX_PIXELS = maxpix * maxpix
    os.makedirs(f"{dst}/images", exist_ok=True)
    fix = {"bakset": "basket"}
    nm = lambda c: fix.get(c.strip().lower(), c.strip().lower())
    anns = {}
    for f in sorted(x for x in HfApi().list_repo_files("jxu124/objects365", repo_type="dataset") if x.startswith("data/train-")):
        t = pq.read_table(hf_hub_download("jxu124/objects365", f, repo_type="dataset"), columns=["image_path", "anns_info"])
        for ip, an in zip(t["image_path"].to_pylist(), t["anns_info"].to_pylist()):
            if f"/patch{patch}/" in ip:
                anns[os.path.basename(ip)] = [(a["bbox"], nm(a["category"])) for a in an if not a["iscrowd"]]
        print(f"anns after {f}: {len(anns)}", flush=True)
    names = sorted({c for v in anns.values() for _, c in v})
    print(f"{len(anns)} annotated images, {len(names)} categories", flush=True)
    tp = hf_hub_download("guozonghao96/objects365", f"patch{patch}.tar.gz", repo_type="dataset")

    def it():
        n = 0
        with tarfile.open(tp, "r|gz") as tf:
            for m in tf:
                bn = os.path.basename(m.name)
                if not m.isfile() or bn not in anns:
                    continue
                im = Image.open(tf.extractfile(m)); im.load()
                yield im, im.size[0], im.size[1], anns[bn], bn.split("_")[-1].split(".")[0]
                n += 1
                if n >= max_images:
                    return
    rows = build_rows_from_objects(it(), dst, random.Random(seed + 7 * patch), dup2, "o365", names, lambda c: c)
    with open(f"{dst}/rows_o365p{patch}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"obj365 patch {patch}: rows {len(rows)} boxes {sum(len(r['boxes']) for r in rows)}", flush=True)


def merge(dst, seed=0, extra=()):
    rows = []
    for p in sorted(glob.glob(f"{dst}/rows_*.jsonl")) + list(extra):
        rows += [json.loads(l) for l in open(p)]
    random.Random(seed).shuffle(rows)
    with open(f"{dst}/train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"merged {len(rows)} rows, boxes {sum(len(r['boxes']) for r in rows)}", flush=True)


def mix(dst, specs, seed=0):
    """specs: list of 'dirname:max_rows' (dirs under the same parent as DST, each with rows_*.jsonl or train.jsonl); image paths are
    rewritten to ../<dirname>/images/..; each source is subsampled to max_rows (0 = all). Writes DST/train.jsonl."""
    os.makedirs(dst, exist_ok=True)
    rng = random.Random(seed)
    parent, out = os.path.dirname(dst.rstrip("/")), []
    for sp in specs:
        d, n, *pat = sp.split(":")
        files = sorted(glob.glob(f"{parent}/{d}/{pat[0] if pat else 'rows_*.jsonl'}")) or [f"{parent}/{d}/train.jsonl"]
        rows = [json.loads(l) for f in files for l in open(f)]
        if int(n) and len(rows) > int(n):
            rows = rng.sample(rows, int(n))
        for r in rows:
            r["image"] = f"../{d}/{r['image']}"
        print(f"{d}: {len(rows)} rows, boxes {sum(len(r['boxes']) for r in rows)}", flush=True)
        out += rows
    rng.shuffle(out)
    with open(f"{dst}/train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(f"mixed {len(out)} rows", flush=True)


def lr_lambda(sched, total):
    warm = max(1, int(0.05 * total))
    if sched == "wsd":            # warmup 5%, constant to 70%, linear decay to 0
        def f(s):
            w = min(1.0, (s + 1) / warm)
            return w * (1.0 if s < 0.7 * total else max(0.0, (total - s) / (0.3 * total)))
        return f
    return lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, s / total))) * 0.95 + 0.05)


def train_main(argv=None, on_save=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=1450); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0); ap.add_argument("--sched", default="wsd")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save-every", type=int, default=300); ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    import train_lora as T
    S.patch()
    torch.manual_seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows = D.load_jsonl(os.path.join(a.data, "train.jsonl"))
    proc, model = T.load_model(a.device, a.rank, a.alpha, a.dropout, True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    total = a.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.sched, total))

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]
    dl = torch.utils.data.DataLoader(DS(), batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                                     num_workers=a.workers, collate_fn=lambda b: T.encode(proc, b, a.data), drop_last=True,
                                     persistent_workers=True)
    print(f"{len(rows)} examples, {total} total steps, sched {a.sched} lr {a.lr} dropout {a.dropout}", flush=True)
    model.train()
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    t0, step, ema, done = time.time(), 0, None, False
    while not done:
        for batch in dl:
            batch = {k: v.to(a.device) for k, v in batch.items()}
            with torch.autocast(a.device, dtype=torch.bfloat16):
                loss = T.answer_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            l = float(loss); ema = l if ema is None else 0.95 * ema + 0.05 * l
            rec = dict(step=step, loss=l, ema=ema, lr=sched.get_last_lr()[0], sec=time.time() - t0)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 20 == 0 or step <= 3:
                print(json.dumps(rec), flush=True)
            stop = step >= total or (a.max_minutes and time.time() - t0 > a.max_minutes * 60)
            if step % a.save_every == 0 or stop:
                model.save_pretrained(os.path.join(a.out, "adapter"))
                json.dump(dict(vars(a), step=step, sec=time.time() - t0), open(os.path.join(a.out, "run.json"), "w"))
                if on_save:
                    on_save()
            if stop:
                done = True; break
    print(f"done step={step} {time.time() - t0:.0f}s ema_loss={ema:.4f}", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "train":
        train_main(sys.argv[2:])
    elif c == "build_shard":
        ap = argparse.ArgumentParser(); ap.add_argument("--dst"); ap.add_argument("--shard", type=int); ap.add_argument("--maxpix", type=int, default=448)
        x = ap.parse_args(sys.argv[2:]); build_shard(x.dst, x.shard, x.maxpix)
    elif c == "build_o365":
        ap = argparse.ArgumentParser(); ap.add_argument("--dst"); ap.add_argument("--patch", type=int); ap.add_argument("--maxpix", type=int, default=448)
        ap.add_argument("--max-images", type=int, default=12000)
        x = ap.parse_args(sys.argv[2:]); build_obj365(x.dst, x.patch, x.maxpix, x.max_images)
    elif c == "mix":
        mix(sys.argv[2], sys.argv[3:])
    elif c == "merge":
        merge(sys.argv[2], extra=sys.argv[3:])
