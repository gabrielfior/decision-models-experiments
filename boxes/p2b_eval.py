"""p2b: richer ODinW-13 standard-protocol generation (per-token digit/label distributions) + offline re-scoring variants.

  gen     : python p2b_eval.py gen --parquet P --out raw.jsonl [--adapter DIR] [--maxpix 448] [--shard i --nshards n] [--bs 32]
            Same prompt/greedy decode as std_eval, but stores per detected object: box, label, token logprobs, the 10-way digit
            distribution at every coordinate-digit position and the top-5 first-label-token distribution.
  rescore : python p2b_eval.py rescore P raw0.jsonl[,raw1.jsonl..] --variants v1,v2,... [--outdir DIR]   (CPU; needs pycocotools)
Variants = <coord>+<score>[+alt]; coord in {greedy, ind, tail2}; score in {geo, label, geolabel, min, prod}; alt = also emit runner-up classes.
Left padding is asserted at generate time; every sequence must end with EOS (<|im_end|>) or is counted as truncated.
"""
import argparse, io, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import std_eval as E

MAX_NEW = 1024
_NUM = r"(-?\d+(?:\.\d+)?)"
_OBJ = re.compile(r"\{\s*\"bbox_2d\"\s*:\s*\[\s*" + r"\s*,\s*".join([_NUM] * 4) + r"\s*\]\s*(?:,\s*\"label\"\s*:\s*\"([^\"]*)\")?")


def extract(text, offs, lps, dig, topv, topi, tok):
    """-> list of raw object dicts with the distributions needed for re-scoring."""
    def toks(s, e):
        return [i for i, (a, b) in enumerate(offs) if a < e and b > s]
    objs = []
    for m in _OBJ.finditer(text):
        coords = []
        for g in range(1, 5):
            ti = toks(m.start(g), m.end(g))
            pieces = [text[offs[i][0]:offs[i][1]] for i in ti]
            if all(len(p) == 1 and p.isdigit() for p in pieces) and ti:     # pure single-digit tokens
                coords.append(dict(v=int(m.group(g)), probs=[[round(x, 4) for x in dig[i]] for i in ti]))
            else:
                coords.append(dict(v=float(m.group(g)), probs=None))
        lab = m.group(5)
        top = None
        if lab is not None:
            ti = toks(m.start(5), m.end(5))
            if ti:
                i = ti[0]
                top = [(tok.decode([int(t)]), round(float(p), 4)) for t, p in zip(topi[i], topv[i])]
        ml = toks(m.start(), m.end())
        objs.append(dict(c=coords, lab=lab, top=top, lp=[round(lps[i], 4) for i in ml],
                         lablp=round(lps[toks(m.start(5), m.end(5))[0]], 4) if lab is not None and toks(m.start(5), m.end(5)) else None))
    return objs


def gen_main(argv=None, on_progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--maxpix", type=int, default=448, help="max side; area cap = maxpix^2")
    ap.add_argument("--base-model", default="")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import LogitsProcessor, LogitsProcessorList
    import data as D
    import train_lora as T
    D.MAX_PIXELS = a.maxpix * a.maxpix

    items = E.load_items(a.parquet)
    items.sort(key=lambda r: (len(r["categories"]), len(r["bboxes"]), r["id"]))
    if a.limit:
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    items = items[a.shard::a.nshards]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    items = [r for r in items if r["id"] not in done]
    print(f"shard {a.shard}/{a.nshards}: {len(items)} items ({len(done)} done)", flush=True)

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
    dig_ids = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    assert all(isinstance(i, int) and i >= 0 for i in dig_ids)

    class LP(LogitsProcessor):
        def __init__(self): self.d, self.tv, self.ti = [], [], []
        def __call__(self, ids, scores):
            p = torch.softmax(scores.float(), -1)
            tv, ti = p.topk(5, -1)
            self.d.append(p[:, dig_ids].cpu()); self.tv.append(tv.cpu()); self.ti.append(ti.cpu())
            return scores

    f = open(a.out, "a")
    t0 = time.time()
    for s in range(0, len(items), a.bs):
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            print("max-minutes reached", flush=True); break
        ch = items[s:s + a.bs]
        texts = [E.chat_prefix(r["categories"]) for r in ch]
        ims = []
        for r in ch:
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            ims.append(im.resize(D.resized_size(*im.size)))
        tok.padding_side = "left"; proc.tokenizer.padding_side = "left"
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
        assert tok.padding_side == "left" and (enc["attention_mask"][:, -1] == 1).all(), "padding is not left"
        enc = {k: v.to(a.device) for k, v in enc.items()}
        lp = LP()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, logits_processor=LogitsProcessorList([lp]))
        seq = out[:, enc["input_ids"].shape[1]:].cpu()
        D_, TV, TI = torch.stack(lp.d, 1), torch.stack(lp.tv, 1), torch.stack(lp.ti, 1)
        for bi, (r, ids) in enumerate(zip(ch, seq)):
            pieces, lps, ended = [], [], False
            for i, t in enumerate(ids.tolist()):
                if t in eos:
                    ended = True; break
                pieces.append(tok.decode([t])); lps.append(math.log(max(float(TV[bi, i, 0]), 1e-12)))
            offs, c = [], 0
            for p in pieces:
                offs.append((c, c + len(p))); c += len(p)
            text = "".join(pieces)
            objs = extract(text, offs, lps, D_[bi].tolist(), TV[bi].tolist(), TI[bi].tolist(), tok)
            f.write(json.dumps(dict(id=r["id"], ds=r["dataset_name"], w=r["w"], h=r["h"], cats=r["categories"], text=text,
                                    objs=objs, ntok=len(pieces), truncated=not ended)) + "\n")
        f.flush()
        print(f"{s + len(ch)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        if on_progress and (s // a.bs) % 10 == 9:
            on_progress()
    f.close()
    if on_progress:
        on_progress()


# ------------------------------------------------------------ re-scoring
def coord_value(c, mode):
    if c["probs"] is None or mode == "greedy":
        return float(c["v"])
    n = len(c["probs"]); s = str(int(c["v"]))
    if len(s) != n:                              # leading zeros etc.
        return float(c["v"])
    ev = [sum(d * p for d, p in enumerate(ps)) / max(sum(ps), 1e-9) for ps in c["probs"]]
    gd = [int(ch) for ch in s]
    if mode == "ind":
        return sum(e * 10 ** (n - 1 - k) for k, e in enumerate(ev))
    if mode == "tail2":                           # greedy leading digits, expectation only over the last two digits
        return sum((ev[k] if k >= n - 2 else gd[k]) * 10 ** (n - 1 - k) for k in range(n))
    raise ValueError(mode)


def _norm(s): return re.sub(r"[\s_\-]+", " ", s.strip().lower())


def alt_classes(o, cats):
    """[(cat, prob)] for first-label-token candidates: chosen class + other cats whose first token is in the top-5."""
    out = []
    if not o["top"]:
        return out
    for piece, p in o["top"]:
        ms = [c for c in cats if _norm(c).startswith(_norm(piece)) and piece.strip()]
        if len(ms) == 1:
            out.append((ms[0], p))
    return out


def box_score(o, mode):
    lp = o["lp"]
    geo = math.exp(sum(lp) / max(1, len(lp)))
    lab = math.exp(o["lablp"]) if o["lablp"] is not None else 1.0
    return dict(geo=geo, label=lab, geolabel=geo * lab, min=math.exp(min(lp)) if lp else 0.0, prod=math.exp(sum(lp)))[mode]


def variant_preds(raw, variant):
    parts = variant.split("+")
    cm, sm, alt = parts[0], parts[1], len(parts) > 2
    out = {}
    for d in raw:
        cats, w, h = d["cats"], d["w"], d["h"]
        cmap = {_norm(c): c for c in cats}
        dets, bad = [], 0
        for o in d["objs"]:
            v = [coord_value(c, cm) for c in o["c"]]
            c = cmap.get(_norm(o["lab"])) if o["lab"] is not None else None
            if c is None:
                if len(cats) == 1: c = cats[0]
                else: bad += 1; continue
            b = [v[0] / 1000 * w, v[1] / 1000 * h, v[2] / 1000 * w, v[3] / 1000 * h]
            b = [min(max(x, 0), w if i % 2 == 0 else h) for i, x in enumerate(b)]
            if not (b[2] > b[0] and b[3] > b[1]):
                continue
            sc = box_score(o, sm)
            dets.append((b, c, sc))
            if alt:                                        # runner-up classes, score scaled by relative first-token prob
                ac = alt_classes(o, cats)
                top = max((p for k, p in ac if k == c), default=None)
                if top:
                    for k, p in ac:
                        if k != c and p > 0.05:
                            dets.append((b, k, sc * p / top))
        out[d["id"]] = dict(id=d["id"], ds=d["ds"], dets=dets, bad_label=bad, truncated=d["truncated"])
    return out


def rescore_main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("raw")
    ap.add_argument("--variants", default="greedy+geo"); ap.add_argument("--outdir", default="."); ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    raw = [json.loads(l) for p in a.raw.split(",") for l in open(p)]
    print(f"{len(raw)} images, truncated {sum(d['truncated'] for d in raw)}", flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    allres = {}
    for v in a.variants.split(","):
        pf = os.path.join(a.outdir, f"pred_{v.replace('+', '_')}.jsonl")
        with open(pf, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in variant_preds(raw, v).values())
        res, mean, st = E.score(a.parquet, [pf])
        allres[v] = dict(per_ds=res, mean=mean)
        print(f"{v}: mean mAP {mean[0]:.2f} / AP50 {mean[1]:.2f}", flush=True)
    names = list(allres)
    print("| dataset | " + " | ".join(names) + " |"); print("|---|" + "---|" * len(names))
    for d in sorted(next(iter(allres.values()))["per_ds"]):
        print(f"| {d} | " + " | ".join(f"{allres[k]['per_ds'][d][0]:.1f} / {allres[k]['per_ds'][d][1]:.1f}" for k in names) + " |")
    print("| **mean** | " + " | ".join(f"**{allres[k]['mean'][0]:.1f} / {allres[k]['mean'][1]:.1f}**" for k in names) + " |")
    if a.json:
        json.dump(allres, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    (gen_main if sys.argv[1] == "gen" else rescore_main)(sys.argv[2:])
