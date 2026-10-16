"""Single-box benchmark (exactly one GT box per query) + metrics.

Row format (dict): id (str, unique), image (encoded bytes, JPEG/PNG), w, h, query (str), gt_box [x1,y1,x2,y2] absolute px,
source ('rf100vl' | 'refcocom' | 'odinw1'), context (dataset name; for rf100vl/odinw1 the sub-dataset, for refcocom '').
RF100-VL has no per-dataset instruction text in the HF release, so `context` (dataset name) is the only optional extra.

Python API
  rows = sb_bench.load_cache(path=DEFAULT_CACHE)       # list of rows from the sampled cache (parquet, default S/sb/sb_bench.parquet)
  rows = sb_bench.build(sources=("rf100vl","refcocom","odinw1"), seed=0, rf_per_ds=15, rf_max_ds=100, odinw_per_ds=60)
  sb_bench.save_cache(rows, path)                       # parquet; gt_box stored as list<double>
  m = sb_bench.score(rows, preds)                       # preds: {id: {"box":[x1,y1,x2,y2] or None, "confidence": float}}
  m["overall"], m["per_source"], m["per_dataset"]       # each: n, acc50, acc75, miou, auroc, ece, no_box_rate
  sb_bench.iou(a, b)

Metrics: Acc@0.5, Acc@0.75, mean IoU (missing box = IoU 0), confidence AUROC vs (IoU>=0.5), ECE (15 equal-width bins, vs IoU>=0.5).
Missing box / missing confidence: IoU 0; confidence 0 if absent. Rows with no prediction at all count as missing.

CLI
  python boxes/sb_bench.py build [--out S/sb/sb_bench.parquet] [--seed 0]        (needs pyarrow, huggingface_hub, pillow, numpy)
  python boxes/sb_bench.py score PREDS.jsonl [--cache path] [--json out.json]   PREDS lines: {"id","box":[x1,y1,x2,y2],"confidence"}
  (run with: uv run --with pyarrow --with huggingface_hub --with pillow --with numpy python boxes/sb_bench.py ...)
Sampling is deterministic given the seed. RF100-VL: test split, per image take the classes with exactly one annotation (iscrowd=0),
choose one such class (seeded) as the query; datasets with >= 1 eligible image are capped at rf_per_ds images.
"""
import argparse, collections, io, json, os, random, sys

SCRATCH = "/private/tmp/claude-501/-Users-gabrielfior-code-decision-models-experiments/b8ea6d86-5e02-47be-973c-85cff7ff530f/scratchpad/bm"
DEFAULT_CACHE = os.path.join(SCRATCH, "sb", "sb_bench.parquet")
ODINW = os.path.join(SCRATCH, "odinw.parquet")


# ---------------------------------------------------------------- loaders
def _size(b):
    from PIL import Image
    return Image.open(io.BytesIO(b)).size


def load_rf100vl(seed=0, per_ds=15, max_ds=100):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download as dl
    repo = "probicheaux/rf100-vl"
    meta = json.load(open(dl(repo, "dataset_metadata.json", repo_type="dataset")))
    names = {ds: {c["id"]: c["name"] for c in (v.get("test") or v.get("train") or next(iter(v.values())))["categories"]} for ds, v in meta["categories"].items() if v}  # dataset 77 has no category metadata -> skipped
    shards = [dl(repo, f"data/test-{i:05d}-of-00011.parquet", repo_type="dataset") for i in range(11)]
    cand = collections.defaultdict(list)  # dataset_id -> [(shard, row, cat_id)]
    rng = random.Random(seed)
    for si, p in enumerate(shards):
        t = pq.read_table(p, columns=["dataset_id", "annotations"]).to_pylist()
        for ri, r in enumerate(t):
            a = r["annotations"]
            cnt = collections.Counter(c for c, ic in zip(a["category_id"], a["iscrowd"]) if not ic)
            if r["dataset_id"] not in names:
                continue
            ones = sorted(c for c, n in cnt.items() if n == 1 and c in names[r["dataset_id"]])
            if ones:
                cand[r["dataset_id"]].append((si, ri, rng.choice(ones)))
    dsids = sorted(cand)
    rng.shuffle(dsids)
    dsids = sorted(dsids[:max_ds])
    pick = collections.defaultdict(dict)  # shard -> {row: cat}
    for d in dsids:
        for si, ri, c in rng.sample(cand[d], min(per_ds, len(cand[d]))):
            pick[si][ri] = c
    rows = []
    for si, p in enumerate(shards):
        if si not in pick:
            continue
        f = pq.ParquetFile(p)
        off = 0
        for g in range(f.num_row_groups):
            n = f.metadata.row_group(g).num_rows
            want = [r - off for r in pick[si] if off <= r < off + n]
            if want:
                t = f.read_row_group(g)
                for j in want:
                    r = t.slice(j, 1).to_pylist()[0]
                    c = pick[si][off + j]
                    a = r["annotations"]
                    k = [i for i, cc in enumerate(a["category_id"]) if cc == c and not a["iscrowd"][i]][0]
                    x, y, w, h = a["bbox"][k]
                    rows.append(dict(id=f"rf_{r['image_id']}_{c}", image=r["image"]["bytes"], w=int(r["width"]), h=int(r["height"]),
                                     query=names[r["dataset_id"]][c], gt_box=[x, y, x + w, y + h], source="rf100vl",
                                     context=meta["datasets"][r["dataset_id"]]["name"]))
            off += n
    rows.sort(key=lambda r: r["id"])
    return rows


def load_refcocom(seed=0):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download as dl
    rng = random.Random(seed)
    rows = []
    for i in range(2):
        t = pq.read_table(dl("moondream/refcoco-m", f"data/validation-0000{i}-of-00002.parquet", repo_type="dataset"),
                          columns=["image", "image_id", "samples"]).to_pylist()
        for r in t:
            w, h = _size(r["image"]["bytes"])
            for s in r["samples"]:
                if not s["sentences"]:
                    continue
                x, y, bw, bh = s["bbox"]
                rows.append(dict(id=f"rcm_{r['image_id']}_{s['id']}", image=r["image"]["bytes"], w=w, h=h,
                                 query=rng.choice(s["sentences"]), gt_box=[x, y, x + bw, y + bh], source="refcocom", context=""))
    rows.sort(key=lambda r: r["id"])
    return rows


def load_odinw1(seed=0, per_ds=60, parquet=ODINW):
    import pyarrow.parquet as pq
    rng = random.Random(seed)
    t = pq.read_table(parquet, columns=["image", "dataset_name", "bboxes", "labels"]).to_pylist()
    by = collections.defaultdict(list)
    for i, r in enumerate(t):
        if len(r["bboxes"]) == 1:
            by[r["dataset_name"]].append(i)
    rows = []
    for d in sorted(by):
        for i in sorted(rng.sample(by[d], min(per_ds, len(by[d])))):
            r = t[i]
            w, h = _size(r["image"]["bytes"])
            rows.append(dict(id=f"od_{d}_{i}", image=r["image"]["bytes"], w=w, h=h, query=r["labels"][0],
                             gt_box=[float(v) for v in r["bboxes"][0]], source="odinw1", context=d))
    return rows


def build(sources=("rf100vl", "refcocom", "odinw1"), seed=0, rf_per_ds=15, rf_max_ds=100, odinw_per_ds=60):
    rows = []
    if "rf100vl" in sources:
        rows += load_rf100vl(seed, rf_per_ds, rf_max_ds)
    if "refcocom" in sources:
        rows += load_refcocom(seed)
    if "odinw1" in sources:
        rows += load_odinw1(seed, odinw_per_ds)
    return rows


def save_cache(rows, path=DEFAULT_CACHE):
    import pyarrow as pa, pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table({k: [r[k] for r in rows] for k in
                             ["id", "image", "w", "h", "query", "gt_box", "source", "context"]}), path, row_group_size=200)


def load_cache(path=DEFAULT_CACHE):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


# ---------------------------------------------------------------- metrics
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank = [0.0] * len(scores)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, l in zip(rank, labels) if l)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ece(conf, correct, nb=15):
    n = len(conf)
    tot = 0.0
    for b in range(nb):
        idx = [i for i, c in enumerate(conf) if (c > b / nb or b == 0) and c <= (b + 1) / nb]
        if idx:
            tot += len(idx) / n * abs(sum(correct[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return tot


def _agg(items):
    ious = [x[0] for x in items]
    conf = [min(max(x[1], 0.0), 1.0) for x in items]
    ok = [1 if v >= 0.5 else 0 for v in ious]
    n = len(items)
    return dict(n=n, acc50=sum(ok) / n, acc75=sum(v >= 0.75 for v in ious) / n, miou=sum(ious) / n,
                auroc=auroc(conf, ok), ece=ece(conf, ok), no_box_rate=sum(x[2] for x in items) / n)


def score(rows, preds):
    per = []
    for r in rows:
        p = preds.get(r["id"])
        box = p.get("box") if p else None
        c = p.get("confidence") if p else None
        per.append((iou(box, r["gt_box"]) if box else 0.0, float(c) if c is not None and box else 0.0, 0 if box else 1, r))
    out = dict(overall=_agg(per))
    for key, name in (("source", "per_source"), ("context", "per_dataset")):
        g = collections.defaultdict(list)
        for x in per:
            g[x[3][key] if key == "source" else f"{x[3]['source']}/{x[3]['context']}"].append(x)
        out[name] = {k: _agg(v) for k, v in sorted(g.items())}
    return out


def fmt(m):
    L = [f"{'':14s} {'n':>5s} {'Acc50':>6s} {'Acc75':>6s} {'mIoU':>6s} {'AUROC':>6s} {'ECE':>6s} {'nobox':>6s}"]
    for k, v in [("overall", m["overall"])] + list(m["per_source"].items()):
        a = "  n/a" if v["auroc"] is None else f"{v['auroc']:.3f}"
        L.append(f"{k:14s} {v['n']:5d} {v['acc50']:.3f} {v['acc75']:.3f} {v['miou']:.3f} {a:>6s} {v['ece']:.3f} {v['no_box_rate']:.3f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--out", default=DEFAULT_CACHE)
    b.add_argument("--seed", type=int, default=0)
    s = sp.add_parser("score")
    s.add_argument("preds")
    s.add_argument("--cache", default=DEFAULT_CACHE)
    s.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "build":
        rows = build(seed=a.seed)
        save_cache(rows, a.out)
        print(collections.Counter(r["source"] for r in rows), "->", a.out)
    else:
        rows = load_cache(a.cache)
        preds = {}
        for l in open(a.preds):
            if l.strip():
                d = json.loads(l)
                preds[d["id"]] = d
        rows = [r for r in rows if r["id"] in preds] if len(preds) < len(rows) and "--all" not in sys.argv else rows
        m = score(rows, preds)
        print(fmt(m))
        if a.json:
            json.dump(m, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
