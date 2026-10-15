"""COCO-only multi-category LoRA training (NO ODinW images). Reuses train_lora.py via monkeypatching (prompt/answer format).

build : COCO (detection-datasets/coco, first N train shards) -> DST/{train.jsonl, images/}. One row per image: a random category
        list (present cats subset + absent distractors, sometimes absent-only => answer []), answer = all instances of all listed
        categories as JSON sorted raster-wise. Rows with >=2 boxes are duplicated (--dup2, = count_train plain1 recipe).
train : same recipe as count_modal.train plain1 (rank32/alpha64, merger LoRA, bs8, lr2e-4, grad-ckpt).
Row format: query = list[str] of categories, boxes = [[x1,y1,x2,y2,label],...] on the 0-1000 grid.
"""
import argparse, json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import std_eval as E

MAX_BOXES = 30


def answer_text(cats, objs):
    objs = sorted(objs, key=lambda o: (o[1], o[0]))
    return json.dumps([{"bbox_2d": o[:4], "label": o[4]} for o in objs])


def patch():
    D.chat_prefix = lambda cats: E.chat_prefix(cats)
    D.answer_text = answer_text


def build(dst, shards, dup2, seed=0, per_shard=100000):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    os.makedirs(f"{dst}/images", exist_ok=True)
    rng = random.Random(seed)
    names = sorted(f for f in HfApi().list_repo_files("detection-datasets/coco", repo_type="dataset") if f.startswith("data/train-"))[:shards]
    ds = load_dataset("detection-datasets/coco", data_files=names, split="train", streaming=True)
    rows, nimg = [], 0
    for k, x in enumerate(ds):
        w, h = x["width"], x["height"]
        by = defaultdict(list)
        for b, c in zip(x["objects"]["bbox"], x["objects"]["category"]):
            nb = D.norm_box(b, w, h)
            if nb:
                by[D.COCO80[c]].append(nb)
        if not by:
            continue
        present = list(by); rng.shuffle(present)
        r = rng.random()
        if r < 0.08:                                   # absent-only list -> []
            chosen = []
        else:
            m = 1 if r < 0.30 else rng.randint(1, 6)
            chosen = []
            tot = 0
            for c in present:
                if len(chosen) >= m:
                    break
                if tot + len(by[c]) <= MAX_BOXES:
                    chosen.append(c); tot += len(by[c])
            if not chosen:
                continue
        absent = [c for c in D.COCO80 if c not in by]
        nd = rng.choice([0, 0, 1, 2, 3, 5, 8]) if chosen else rng.randint(1, 8)
        cats = chosen + rng.sample(absent, nd)
        rng.shuffle(cats)
        objs = [b + [c] for c in chosen for b in by[c]]
        iid = f"coco-{x['image_id']}"
        rel = D.save_img(x["image"], dst, iid)
        row = dict(id=iid, image=rel, query=cats, boxes=objs, src="coco", w=w, h=h)
        rows += [row] * (dup2 if len(objs) >= 2 else 1)
        nimg += 1
        if nimg % 1000 == 0:
            print(f"coco imgs {nimg} rows {len(rows)}", flush=True)
    rng.shuffle(rows)
    with open(f"{dst}/train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    nb = sum(len(r["boxes"]) for r in rows)
    print(f"images {nimg} rows {len(rows)} boxes {nb} empty {sum(not r['boxes'] for r in rows)} mean_cats {sum(len(r['query']) for r in rows)/len(rows):.2f}")
    return rows


def main(argv=None, on_save=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train"]); ap.add_argument("--dst", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--shards", type=int, default=4); ap.add_argument("--dup2", type=int, default=2)
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "build":
        build(a.dst, a.shards, a.dup2)
    else:
        patch()
        import train_lora as T
        T.main(["--data", a.dst, "--out", a.out, *rest], on_save=on_save)


if __name__ == "__main__":
    main()
