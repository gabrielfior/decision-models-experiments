"""Multi-box grounding dataset: one example per (image, queried category) with ALL GT boxes of that category.

Boxes are ints on a 0-1000 grid (Qwen-VL style). Images are pre-resized to <= MAX_PIXELS with both sides a
multiple of 32 so the processor leaves them alone (patch 16 x merge 2).

Splits (no leakage between train and the final eval):
  * kcz358/ODinW-13 only ships a `test` split. We partition it BY SOURCE IMAGE: the Roboflow file name
    `<src>.rf.<hash>.jpg` identifies the source photo, so augmented copies of one photo share a group, and a group is
    assigned to the eval fold (hash % 10 < EVAL_FOLD_TENTHS) or the train fold. The eval slice (images with 2-4 boxes,
    capped per dataset) is drawn ONLY from the eval fold. Train never sees an eval-fold group.
  * Optional COCO (detection-datasets/coco, streamed from the first N parquet shards) multi-instance examples.

Usage:  uv run python boxes/data.py build --out DIR [--odinw PATH] [--coco-shards 2] [--limit N]
Output: DIR/train.jsonl, DIR/eval.jsonl, DIR/images/*.jpg. Each row:
  {id, image, query, boxes: [[x1,y1,x2,y2]...], src, w, h (original size), n_img_boxes}
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
from collections import defaultdict

MAX_PIXELS = 448 * 448
EVAL_FOLD_TENTHS = 4          # 40% of source-image groups go to the eval fold
EVAL_CAP_PER_DATASET = 50     # images with 2-4 boxes per ODinW dataset in the eval slice
MAX_BOXES = 30                # drop training examples with more instances than this (token budget)

COCO80 = [w.replace("_", " ") for w in ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant "
          "stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag "
          "tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard "
          "tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog "
          "pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone "
          "microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush").split()]
assert len(COCO80) == 80


def prompt_for(cat: str) -> str:
    """Same wording as the zero-shot probe (S/probe_boxes.py)."""
    return (f"Locate every instance of '{cat}' in the image. "
            "Output the bounding box of each as JSON: [{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}], "
            "coordinates relative to a 0-1000 grid.")


def chat_prefix(cat: str) -> str:
    """Prompt text up to and including the empty-think prefill; the model continues with the JSON."""
    return (f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt_for(cat)}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def answer_text(cat: str, boxes: list[list[int]]) -> str:
    """Raster order (top, then left) so the target is a deterministic function of the boxes."""
    bs = sorted(boxes, key=lambda b: (b[1], b[0]))
    return json.dumps([{"bbox_2d": b, "label": cat} for b in bs])


def resized_size(w: int, h: int) -> tuple[int, int]:
    s = min(1.0, (MAX_PIXELS / (w * h)) ** 0.5)
    return max(64, int(w * s) // 32 * 32), max(64, int(h * s) // 32 * 32)


def norm_box(b, w, h) -> list[int] | None:
    x1, y1, x2, y2 = b
    v = [round(max(0, min(1, x1 / w)) * 1000), round(max(0, min(1, y1 / h)) * 1000),
         round(max(0, min(1, x2 / w)) * 1000), round(max(0, min(1, y2 / h)) * 1000)]
    return v if v[2] - v[0] >= 2 and v[3] - v[1] >= 2 else None


def group_key(path: str) -> str:
    return re.split(r"\.rf\.", path or "")[0]


def in_eval_fold(dataset: str, path: str) -> bool:
    h = int(hashlib.md5(f"{dataset}/{group_key(path)}".encode()).hexdigest(), 16)
    return h % 10 < EVAL_FOLD_TENTHS


def save_img(im, out_dir: str, name: str) -> str:
    rel = f"images/{name}.jpg"
    p = os.path.join(out_dir, rel)
    if not os.path.exists(p):
        if isinstance(im, dict):          # undecoded {"bytes": ...} from the parquet shards
            from PIL import Image
            im = Image.open(io.BytesIO(im["bytes"]))
        w, h = resized_size(*im.size)
        im.convert("RGB").resize((w, h)).save(p, quality=92)
    return rel


def _examples_for_image(rows_cats: dict[str, list], all_cats: list[str], rng: random.Random, neg_p: float):
    """(query, boxes) pairs: each present category, plus an absent category with prob neg_p (empty answer)."""
    out = [(c, bs) for c, bs in rows_cats.items()]
    absent = [c for c in all_cats if c not in rows_cats]
    if absent and rng.random() < neg_p:
        out.append((rng.choice(absent), []))
    return out


def build_odinw(path: str, out_dir: str, rng: random.Random, limit: int = 0, train_cap: int = 1500):
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(path)
    n = t.num_rows if not limit else min(limit, t.num_rows)
    tr, ev = [], []
    per_ds_train = defaultdict(int)
    per_ds_eval_imgs = defaultdict(int)
    for i in range(n):
        r = t.slice(i, 1).to_pylist()[0]
        ds, ipath = r["dataset_name"], r["image"]["path"]
        im = Image.open(io.BytesIO(r["image"]["bytes"]))
        w, h = im.size
        by_cat = defaultdict(list)
        for b, l in zip(r["bboxes"], r["labels"]):
            nb = norm_box(b, w, h)
            if nb:
                by_cat[l].append(nb)
        nbox = sum(len(v) for v in by_cat.values())
        iid = f"odinw-{i}"
        if in_eval_fold(ds, ipath):
            if 2 <= nbox <= 4 and per_ds_eval_imgs[ds] < EVAL_CAP_PER_DATASET:
                per_ds_eval_imgs[ds] += 1
                rel = save_img(im, out_dir, iid)
                for c, bs in by_cat.items():
                    ev.append(dict(id=f"{iid}|{c}", image=rel, query=c, boxes=bs, src=f"odinw/{ds}", w=w, h=h, n_img_boxes=nbox,
                                   first=(c == r["labels"][0]), row=i))
        else:
            if per_ds_train[ds] >= train_cap:
                continue
            exs = [(c, bs) for c, bs in _examples_for_image(by_cat, r["categories"], rng, 0.25) if len(bs) <= MAX_BOXES]
            if not exs:
                continue
            rel = save_img(im, out_dir, iid)
            for c, bs in exs:
                per_ds_train[ds] += 1
                tr.append(dict(id=f"{iid}|{c}", image=rel, query=c, boxes=bs, src=f"odinw/{ds}", w=w, h=h, n_img_boxes=nbox))
        if i % 500 == 0:
            print(f"odinw {i}/{n} train={len(tr)} eval={len(ev)}", flush=True)
    return tr, ev


def build_coco(out_dir: str, rng: random.Random, shards: int, imgs_per_shard: int = 3000, cats_per_img: int = 2):
    """Multi-instance COCO train examples, streamed from the first `shards` parquet shards."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    names = sorted(f for f in HfApi().list_repo_files("detection-datasets/coco", repo_type="dataset") if f.startswith("data/train-"))[:shards]
    ds = load_dataset("detection-datasets/coco", data_files=names, split="train", streaming=True)
    tr = []
    for k, x in enumerate(ds):
        if k >= shards * imgs_per_shard:
            break
        w, h = x["width"], x["height"]
        by_cat = defaultdict(list)
        for b, c in zip(x["objects"]["bbox"], x["objects"]["category"]):
            nb = norm_box(b, w, h)    # detection-datasets/coco boxes are xyxy
            if nb:
                by_cat[COCO80[c]].append(nb)
        if not by_cat:
            continue
        cats = list(by_cat)
        rng.shuffle(cats)
        # favour the multi-instance categories: sort so the most populated come first with some noise
        cats.sort(key=lambda c: -len(by_cat[c]) + rng.random())
        pick = {c: by_cat[c] for c in cats[:cats_per_img] if len(by_cat[c]) <= MAX_BOXES}
        exs = _examples_for_image(pick, COCO80, rng, 0.2)
        if not exs:
            continue
        iid = f"coco-{x['image_id']}"
        rel = save_img(x["image"], out_dir, iid)
        for c, bs in exs:
            tr.append(dict(id=f"{iid}|{c}", image=rel, query=c, boxes=bs, src="coco", w=w, h=h,
                           n_img_boxes=sum(len(v) for v in by_cat.values())))
        if k % 1000 == 0:
            print(f"coco {k} train={len(tr)}", flush=True)
    return tr


def build(out_dir: str, odinw: str | None, coco_shards: int, limit: int, seed: int = 0):
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    rng = random.Random(seed)
    if odinw is None:
        from huggingface_hub import hf_hub_download
        odinw = hf_hub_download("kcz358/ODinW-13", "data/test-00000-of-00001.parquet", repo_type="dataset")
    tr, ev = build_odinw(odinw, out_dir, rng, limit)
    if coco_shards:
        tr += build_coco(out_dir, rng, coco_shards, imgs_per_shard=(limit or 3000))
    rng.shuffle(tr)
    for name, rows in (("train", tr), ("eval", ev)):
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    stats = defaultdict(lambda: [0, 0, 0])
    for r in tr:
        s = stats[r["src"]]; s[0] += 1; s[1] += len(r["boxes"]); s[2] += not r["boxes"]
    print("train", len(tr), {k: v for k, v in stats.items()})
    print("eval", len(ev), "images", len({r["image"] for r in ev}))


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--odinw", default=None)
    ap.add_argument("--coco-shards", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap rows read per source")
    a = ap.parse_args()
    build(a.out, a.odinw, a.coco_shards, a.limit)
