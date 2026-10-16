"""Standard-protocol ODinW-13 eval (std_*): ALL test images of the 13 datasets, per image the dataset's FULL category list
in one prompt, COCO mAP@[.5:.95] (pycocotools, 101-pt, per-category AP) per dataset, then mean over the 13 datasets.

Category list: kcz358/ODinW-13 ships a per-row `categories` column = the dataset's full category list (equals the union of
labels in every dataset); we use it as is (not the official GLIP/ODinW json; raw Roboflow names such as 'CoW').
Box score = geo-mean token prob over the tokens of the generated JSON object (box + label). Greedy decoding.
Items are batch-ordered by (#categories, #GT) purely for scheduling efficiency; predictions don't use GT. LEFT padding forced.

  gen   : python std_eval.py gen --parquet P --out preds.jsonl [--adapter DIR] [--shard i --nshards n] [--limit N] [--bs 32]
  score : uv run --with pycocotools --with pyarrow --with pillow python boxes/std_eval.py score P preds1.jsonl [preds2.jsonl ...] [--names a,b]
          (several shard files of one run: pass them comma-joined as one argument)
"""
import argparse, io, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MAX_NEW = 1024


def prompt_for(cats):
    return ("Locate every instance of the following categories in the image: " + ", ".join(cats) + ". "
            "Output the bounding box of every instance as JSON: [{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"<category>\"}], "
            "coordinates relative to a 0-1000 grid. Use only the listed category names. Output [] if none are present.")


def chat_prefix(cats):
    return (f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt_for(cats)}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


_NUM = r"(-?\d+(?:\.\d+)?)"
_OBJ = re.compile(r"\{\s*\"bbox_2d\"\s*:\s*\[\s*" + r"\s*,\s*".join([_NUM] * 4) + r"\s*\]\s*(?:,\s*\"label\"\s*:\s*\"([^\"]*)\")?")
_norm = lambda s: re.sub(r"[\s_\-]+", " ", s.strip().lower())


def load_items(parquet):
    import pyarrow.parquet as pq
    from PIL import Image
    rows = pq.read_table(parquet).to_pylist()
    for i, r in enumerate(rows):
        r["id"] = i
        r["w"], r["h"] = Image.open(io.BytesIO(r["image"]["bytes"])).size
    return rows


def parse(text, offs, lps, cats, w, h):
    """-> (dets [(box_px, cat, score)], n_bad_label). offs: char (start,end) per generated token (text = concat)."""
    cmap = {_norm(c): c for c in cats}
    out, bad = [], 0
    for m in _OBJ.finditer(text):
        v = [float(x) for x in m.groups()[:4]]
        lab = m.group(5)
        c = cmap.get(_norm(lab)) if lab is not None else None
        if c is None:
            if len(cats) == 1:
                c = cats[0]
            else:
                bad += 1; continue
        b = [v[0] / 1000 * w, v[1] / 1000 * h, v[2] / 1000 * w, v[3] / 1000 * h]
        b = [min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)]
        if not (b[2] > b[0] and b[3] > b[1]):
            continue
        ls = [l for (s, e), l in zip(offs, lps) if s < m.end() and e > m.start()]
        out.append((b, c, math.exp(sum(ls) / max(1, len(ls)))))
    return out, bad


def gen_main(argv=None, on_progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--rep-pen", type=float, default=1.0, help="repetition penalty on GENERATED tokens only (prompt/labels unpenalised)")
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--ids-file", default="", help="json list of item ids to restrict to (e.g. baseline-truncated items)")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import LogitsProcessor, LogitsProcessorList
    import data as D
    import train_lora as T

    items = load_items(a.parquet)
    items.sort(key=lambda r: (len(r["categories"]), len(r["bboxes"]), r["id"]))
    if a.limit:                                    # stratified smoke subset: every k-th item of the sorted order
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    if a.ids_file:
        keep = set(json.load(open(a.ids_file))); items = [r for r in items if r["id"] in keep]
    items = items[a.shard::a.nshards]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    items = [r for r in items if r["id"] not in done]
    print(f"shard {a.shard}/{a.nshards}: {len(items)} items to do ({len(done)} done)", flush=True)

    if a.adapter:
        proc, model = T.load_model(a.device, 0, 0, 0, False, adapter=a.adapter)
        model = model.merge_and_unload()
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(T.MODEL)
        model = AutoModelForImageTextToText.from_pretrained(T.MODEL, dtype=torch.bfloat16).to(a.device)
    model = model.eval()
    tok = proc.tokenizer
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.pad_token_id}

    class LP(LogitsProcessor):                      # greedy => chosen-token logprob = max logprob (avoids storing [B,T,248k] scores)
        def __init__(self): self.v = []
        def __call__(self, ids, scores):
            s = scores.float()
            self.v.append((-torch.logsumexp(s - s.max(-1, keepdim=True).values, -1)).cpu())
            return scores

    class RP(LogitsProcessor):                      # HF's repetition_penalty also penalises prompt tokens (= the label words): generated-only here
        def __init__(self, n0, pen): self.n0, self.pen = n0, pen
        def __call__(self, ids, scores):
            g = ids[:, self.n0:]
            if g.shape[1] == 0: return scores
            sel = scores.gather(1, g)
            scores.scatter_(1, g, torch.where(sel > 0, sel / self.pen, sel * self.pen))
            return scores

    f = open(a.out, "a")
    t0 = time.time()
    for s in range(0, len(items), a.bs):
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            print("max-minutes reached, stopping", flush=True); break
        ch = items[s:s + a.bs]
        texts = [chat_prefix(r["categories"]) for r in ch]
        ims = []
        for r in ch:
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            ims.append(im.resize(D.resized_size(*im.size)))
        tok.padding_side = "left"; proc.tokenizer.padding_side = "left"
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
        assert (enc["attention_mask"][:, -1] == 1).all(), "padding is not left"
        enc = {k: v.to(a.device) for k, v in enc.items()}
        lp = LP()
        procs = ([RP(enc["input_ids"].shape[1], a.rep_pen)] if a.rep_pen != 1.0 else []) + [lp]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new or MAX_NEW, do_sample=False, logits_processor=LogitsProcessorList(procs))
        seq = out[:, enc["input_ids"].shape[1]:].cpu()
        lpm = torch.stack(lp.v, 1) if lp.v else torch.zeros(len(ch), 0)
        for r, ids, l in zip(ch, seq, lpm):
            pieces, lps, ended = [], [], False
            for i, t in enumerate(ids.tolist()):
                if t in eos:
                    ended = True; break
                pieces.append(tok.decode([t])); lps.append(float(l[i]))
            offs, c = [], 0
            for p in pieces:
                offs.append((c, c + len(p))); c += len(p)
            text = "".join(pieces)
            dets, bad = parse(text, offs, lps, r["categories"], r["w"], r["h"])
            f.write(json.dumps(dict(id=r["id"], ds=r["dataset_name"], text=text, dets=dets, bad_label=bad, ntok=len(pieces),
                                    truncated=not ended)) + "\n")
        f.flush()
        print(f"{s + len(ch)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        if on_progress and (s // a.bs) % 10 == 9:
            on_progress()
    f.close()
    if on_progress:
        on_progress()


# ---------------------------------------------------------------- scoring
def score(parquet, pred_files, quiet=False):
    import contextlib
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import pyarrow.parquet as pq
    from PIL import Image
    cols = ["dataset_name", "categories", "bboxes", "labels", "image"]
    t = pq.read_table(parquet).to_pylist()
    items = {}
    for i, r in enumerate(t):
        items[i] = dict(ds=r["dataset_name"], cats=r["categories"], boxes=r["bboxes"], labels=r["labels"],
                        wh=Image.open(io.BytesIO(r["image"]["bytes"])).size)
    del t
    preds = {}
    for pf in pred_files:
        for l in open(pf):
            d = json.loads(l); preds[d["id"]] = d
    res, stats = {}, {}
    for ds in sorted({v["ds"] for v in items.values()}):
        ids = [i for i, v in items.items() if v["ds"] == ds and i in preds]
        n_all = sum(1 for v in items.values() if v["ds"] == ds)
        cats = next(items[i]["cats"] for i in ids) if ids else []
        cid = {c: k + 1 for k, c in enumerate(cats)}
        images, anns, dets = [], [], []
        for i in ids:
            v = items[i]
            images.append(dict(id=i, width=v["wh"][0], height=v["wh"][1]))
            for b, l in zip(v["boxes"], v["labels"]):
                w, h = b[2] - b[0], b[3] - b[1]
                anns.append(dict(id=len(anns) + 1, image_id=i, category_id=cid[l], bbox=[b[0], b[1], w, h], area=w * h, iscrowd=0))
            for b, c, s in preds[i]["dets"]:
                dets.append(dict(image_id=i, category_id=cid[c], bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], score=s))
        gt = COCO()
        gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=k, name=c) for c, k in cid.items()])
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
            if dets:
                dt = gt.loadRes(dets)
                E = COCOeval(gt, dt, "bbox"); E.evaluate(); E.accumulate(); E.summarize()
                m, a50 = E.stats[0], E.stats[1]
            else:
                m = a50 = 0.0
        m, a50 = max(m, 0.0) * 100, max(a50, 0.0) * 100
        res[ds] = (m, a50)
        P = [preds[i] for i in ids]
        stats[ds] = dict(n=len(ids), n_all=n_all, gt=len(anns), pred=len(dets), bad_label=sum(p["bad_label"] for p in P),
                         trunc=sum(p["truncated"] for p in P), ncat=len(cats))
    mean = (sum(v[0] for v in res.values()) / len(res), sum(v[1] for v in res.values()) / len(res))
    return res, mean, stats


def score_main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("preds", nargs="+"); ap.add_argument("--names", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    names = a.names.split(",") if a.names else [p.split(",")[0] for p in a.preds]
    allres = {}
    for n, p in zip(names, a.preds):
        res, mean, st = score(a.parquet, p.split(","))
        allres[n] = dict(per_ds=res, mean=mean, stats=st)
    dss = sorted(next(iter(allres.values()))["per_ds"])
    print("| dataset (imgs) | " + " | ".join(f"{n} mAP / AP50" for n in names) + " |"); print("|---|" + "---|" * len(names))
    for d in dss:
        n = next(iter(allres.values()))["stats"][d]
        print(f"| {d} ({n['n']}/{n['n_all']}) | " + " | ".join(f"{allres[k]['per_ds'][d][0]:.1f} / {allres[k]['per_ds'][d][1]:.1f}" for k in names) + " |")
    print("| **mean of 13** | " + " | ".join(f"**{allres[k]['mean'][0]:.1f} / {allres[k]['mean'][1]:.1f}**" for k in names) + " |")
    for k in names:
        st = allres[k]["stats"]
        print(f"# {k}: images {sum(s['n'] for s in st.values())}, dets {sum(s['pred'] for s in st.values())}, bad_label {sum(s['bad_label'] for s in st.values())}, truncated {sum(s['trunc'] for s in st.values())}")
    if a.json:
        json.dump(allres, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    (gen_main if cmd == "gen" else score_main)(sys.argv[2:])
