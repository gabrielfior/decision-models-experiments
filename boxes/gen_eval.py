"""Batched greedy generation on the held-out ODinW 2-4-box eval slice (data.py eval.jsonl), then metrics.

Writes:
  OUT/preds_all.jsonl      one row per (image, category) example: {ex_id, id (parquet row), query, first, text, boxes (px), gt (px)}
  OUT/preds_boxeval.jsonl  only the labels[0] query per image, in boxeval.py's format ({"id": parquet row, "boxes": px, "text"}),
                           scoreable with `python boxeval.py OUT/preds_boxeval.jsonl` (that scores against ALL image boxes).
Metrics printed (and OUT/metrics.json): category-specific (GT = boxes of the queried category) via boxeval.metrics.

  python boxes/gen_eval.py --data DIR --adapter DIR/adapter --out OUT [--limit N] [--no-adapter] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import train_lora as T  # noqa: E402

BOXEVAL_DIRS = ["/private/tmp/claude-501/-Users-gabrielfior-code-decision-models-experiments/b8ea6d86-5e02-47be-973c-85cff7ff530f/scratchpad/bm"]


def import_boxeval():
    for d in [os.path.dirname(os.path.abspath(__file__))] + BOXEVAL_DIRS:
        if os.path.exists(os.path.join(d, "boxeval.py")):
            sys.path.insert(0, d)
            import boxeval
            return boxeval
    return None


_NUM = r"(-?\d+(?:\.\d+)?)"
_BOX = re.compile(r"\[\s*" + r"\s*,\s*".join([_NUM] * 4) + r"\s*\]")


def parse_boxes(text, w, h, grid=1000):
    """Same behaviour as boxeval.parse_boxes (kept here because boxeval.py is not shipped to Modal)."""
    out = []
    for m in _BOX.finditer(text or ""):
        v = [float(x) for x in m.groups()]
        b = [v[0] / grid * w, v[1] / grid * h, v[2] / grid * w, v[3] / grid * h]
        b = [min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)]
        if b[2] > b[0] and b[3] > b[1]:
            out.append(b)
    return out


def minimal_metrics(preds, gts, thr=0.5):
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
        return i / u if u > 0 else 0.0
    tp = npred = ngt = 0
    for p, g in zip(preds, gts):
        used = set()
        for b in p:
            best = max(((iou(b, x), j) for j, x in enumerate(g) if j not in used), default=(0, -1))
            if best[0] >= thr:
                used.add(best[1]); tp += 1
        npred += len(p); ngt += len(g)
    r, pr = tp / max(1, ngt), tp / max(1, npred)
    return dict(n_images=len(gts), recall=r, precision=pr, f1=2*r*pr/max(1e-9, r+pr), mean_pred=npred/max(1, len(gts)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--no-adapter", action="store_true", help="zero-shot base model on the same slice")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    os.makedirs(a.out, exist_ok=True)
    rows = D.load_jsonl(os.path.join(a.data, "eval.jsonl"))
    if a.limit:
        # keep whole images; stratify across datasets
        by = {}
        for r in rows:
            by.setdefault(r["src"], []).append(r)
        rows = [r for k in sorted(by) for r in by[k][: max(1, a.limit // len(by))]]
    proc = AutoProcessor.from_pretrained(T.MODEL)
    if a.no_adapter:
        model = AutoModelForImageTextToText.from_pretrained(T.MODEL, dtype=torch.bfloat16).to(a.device)
    else:
        _, model = T.load_model(a.device, 0, 0, 0, False, adapter=a.adapter)
        model = model.merge_and_unload()
    model.eval()
    proc.tokenizer.padding_side = "left"
    res, t0 = [], time.time()
    for s in range(0, len(rows), a.bs):
        chunk = rows[s:s + a.bs]
        enc = T.encode(proc, chunk, a.data, with_answer=False)
        enc = {k: v.to(a.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
        texts = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(chunk, texts):
            res.append((r, t))
        print(f"{len(res)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)

    be = import_boxeval()
    parse = parse_boxes
    all_p, bx_p, P, G, Pf, Gf = [], [], [], [], [], []
    for r, t in res:
        pb = parse(t, r["w"], r["h"])
        gt = [[b[0] / 1000 * r["w"], b[1] / 1000 * r["h"], b[2] / 1000 * r["w"], b[3] / 1000 * r["h"]] for b in r["boxes"]]
        row = dict(ex_id=r["id"], id=r["row"], query=r["query"], first=r["first"], src=r["src"], text=t, boxes=pb, gt=gt)
        all_p.append(row)
        P.append(pb); G.append(gt)
        if r["first"]:
            bx_p.append(dict(id=r["row"], boxes=pb, text=t))
    with open(os.path.join(a.out, "preds_all.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in all_p)
    with open(os.path.join(a.out, "preds_boxeval.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in bx_p)
    m = (be.metrics if be else minimal_metrics)(P, G)
    per = {}
    for src in sorted({r["src"] for r, _ in res}):
        idx = [i for i, (r, _) in enumerate(res) if r["src"] == src]
        per[src] = (be.metrics if be else minimal_metrics)([P[i] for i in idx], [G[i] for i in idx])
    json.dump(dict(overall=m, per_dataset=per, n_examples=len(res), sec=time.time() - t0), open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("OVERALL", json.dumps(m))
    for k, v in per.items():
        print(f"{k:32s} n={v['n_images']:3d} recall={v['recall']:.3f} precision={v['precision']:.3f} f1={v['f1']:.3f}")


if __name__ == "__main__":
    main()
