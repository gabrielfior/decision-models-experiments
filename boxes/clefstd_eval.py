"""ODinW-13 standard-protocol eval for Cloudflare/clef-flash (9.4B). New file; reuses std_eval prompt/loader/scorer.
Differences vs std_eval.gen_main: Clef model id; explicit eos ids ([<|im_end|>, eos]) passed to generate; per-row stop at first '}]';
left padding asserted at generate time; optional answer prefill; max image area configurable (--max-side); stores per-token logprobs
and piece lengths so BOTH the strict (std_eval.parse) and lenient parsers are computed (dets_strict / dets_lenient).
  gen   : python clefstd_eval.py gen --parquet P --out preds.jsonl [--adapter DIR] [--prefill 1] [--max-side 448] [--shard i --nshards n]
  score : python clefstd_eval.py score P "a.jsonl,b.jsonl" [--mode strict|lenient]   (needs pycocotools pyarrow pillow)
"""
import argparse, io, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import std_eval as E

MODEL = "Cloudflare/clef-flash"
PREFILL = '[{"bbox_2d": ['
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def cut(text):
    i = text.find("}]")
    return text if i < 0 else text[:i + 2]


def lenient(text, offs, lps, cats, w, h):
    """first 4 numbers (outside quoted strings) of every '{...' segment; label = first quoted non-key string matching a category
    (normalised), else longest category contained in the segment, else the only category. -> (dets, n_bad)"""
    cmap = {E._norm(c): c for c in cats}
    starts = [m.start() for m in re.finditer(r"\{", text)]
    out, bad = [], 0
    for k, s0 in enumerate(starts):
        s1 = starts[k + 1] if k + 1 < len(starts) else len(text)
        seg = text[s0:s1]
        masked = re.sub(r'"[^"]*"?', lambda m: " " * len(m.group(0)), seg)
        nums = _NUM.findall(masked)[:4]
        if len(nums) < 4:
            continue
        v = [float(x) for x in nums]
        c = None
        for q in re.finditer(r'"([^"]*)"(\s*:)?', seg):
            if q.group(2):
                continue
            c = cmap.get(E._norm(q.group(1)))
            if c:
                break
        if c is None:
            low = E._norm(seg)
            hit = [n for n in cmap if n and n in low]
            c = cmap[max(hit, key=len)] if hit else (cats[0] if len(cats) == 1 else None)
        if c is None:
            bad += 1; continue
        b = [v[0] / 1000 * w, v[1] / 1000 * h, v[2] / 1000 * w, v[3] / 1000 * h]
        b = [min(max(x, 0), w if i % 2 == 0 else h) for i, x in enumerate(b)]
        if not (b[2] > b[0] and b[3] > b[1]):
            continue
        ls = [l for (a, e), l in zip(offs, lps) if a < s1 and e > s0]
        out.append((b, c, math.exp(sum(ls) / max(1, len(ls)))))
    return out, bad


_KV = re.compile(r'"([^"]+)"\s*:\s*\[\s*' + r"\s*,\s*".join(["(-?\\d+(?:\\.\\d+)?)"] * 4) + r"\s*\]")


def kv(text, offs, lps, cats, w, h):
    """lenient+: also accepts {"<category>": [x1,y1,x2,y2], ...} dict-style output (keys matched to categories ignoring spaces/case);
    falls back to `lenient` when no kv match exists."""
    sq = lambda s: re.sub(r"[\s_\-]+", "", s.lower())
    cmap = {sq(c): c for c in cats}
    out = []
    for m in _KV.finditer(text):
        c = cmap.get(sq(m.group(1)))
        if c is None:
            continue
        v = [float(x) for x in m.groups()[1:5]]
        b = [v[0] / 1000 * w, v[1] / 1000 * h, v[2] / 1000 * w, v[3] / 1000 * h]
        b = [min(max(x, 0), w if i % 2 == 0 else h) for i, x in enumerate(b)]
        if not (b[2] > b[0] and b[3] > b[1]):
            continue
        ls = [l for (a, e), l in zip(offs, lps) if a < m.end() and e > m.start()]
        out.append((b, c, math.exp(sum(ls) / max(1, len(ls)))))
    if out:
        return out, 0
    return lenient(text, offs, lps, cats, w, h)


def strict(text, offs, lps, cats, w, h):
    return E.parse(text, offs, lps, cats, w, h)


def reparse(d, cats, w, h):
    """text (already cut at first '}]', includes prefill) + plens/lps (generated tokens; offsets start at len(prefill))."""
    text, off, offs = d["text"], d["prefill_len"], []
    c = off
    for n in d["plens"]:
        offs.append((c, c + n)); c += n
    return text, offs, d["lps"]


def gen_main(argv=None, on_progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--prefill", type=int, default=0); ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--no-stop", type=int, default=0, help="disable the '}]' stop (to verify <|im_end|> termination)")
    ap.add_argument("--max-new", type=int, default=1024)
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
    import data as D
    import train_lora as T
    T.MODEL = MODEL
    D.MAX_PIXELS = a.max_side * a.max_side
    pre = PREFILL if a.prefill else ""

    items = E.load_items(a.parquet)
    items.sort(key=lambda r: (len(r["categories"]), len(r["bboxes"]), r["id"]))
    if a.limit:
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    items = items[a.shard::a.nshards]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    items = [r for r in items if r["id"] not in done]
    print(f"shard {a.shard}/{a.nshards}: {len(items)} items to do ({len(done)} done) adapter={a.adapter!r} prefill={a.prefill} max_side={a.max_side}", flush=True)

    if a.adapter:
        proc, model = T.load_model(a.device, 0, 0, 0, False, adapter=a.adapter)
        model = model.merge_and_unload()
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(MODEL)
        model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device)
    model = model.eval()
    print("model class", type(model).__name__, flush=True)
    tok = proc.tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [im_end] + ([tok.eos_token_id] if tok.eos_token_id not in (None, im_end) else [])
    eos = set(eos_ids) | ({tok.pad_token_id} if tok.pad_token_id is not None else set())
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    print("eos ids", eos_ids, "pad", pad_id, flush=True)

    class LP(LogitsProcessor):
        def __init__(self): self.v = []
        def __call__(self, ids, scores):
            s = scores.float()
            self.v.append((-torch.logsumexp(s - s.max(-1, keepdim=True).values, -1)).cpu())
            return scores

    class StopBrace(StoppingCriteria):               # per-row: stop once the generated text contains '}]'
        def __init__(self, n0): self.n0 = n0; self.flag = None
        def __call__(self, ids, scores, **kw):
            g = ids[:, self.n0:]
            if self.flag is None:
                self.flag = torch.zeros(g.shape[0], dtype=torch.bool, device=ids.device)
            if g.shape[1] >= 2:
                tails = tok.batch_decode(g[:, -3:])
                self.flag |= torch.tensor(["}]" in t for t in tails], device=ids.device)
            return self.flag.clone()

    f = open(a.out, "a")
    t0 = time.time()
    for s in range(0, len(items), a.bs):
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            print("max-minutes reached, stopping", flush=True); break
        ch = items[s:s + a.bs]
        texts = [E.chat_prefix(r["categories"]) + pre for r in ch]
        ims = []
        for r in ch:
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            ims.append(im.resize(D.resized_size(*im.size)))
        tok.padding_side = "left"; proc.tokenizer.padding_side = "left"
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
        assert tok.padding_side == "left" and (enc["attention_mask"][:, -1] == 1).all(), "padding is not left"
        enc = {k: v.to(a.device) for k, v in enc.items()}
        n0 = enc["input_ids"].shape[1]
        lp = LP()
        sc = StoppingCriteriaList([] if a.no_stop else [StopBrace(n0)])
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, logits_processor=LogitsProcessorList([lp]),
                                 stopping_criteria=sc, eos_token_id=eos_ids, pad_token_id=pad_id)
        seq = out[:, n0:].cpu()
        lpm = torch.stack(lp.v, 1) if lp.v else torch.zeros(len(ch), 0)
        for r, ids, l in zip(ch, seq, lpm):
            pieces, lps, ended = [], [], False
            for i, t in enumerate(ids.tolist()):
                if t in eos:
                    ended = True; break
                pieces.append(tok.decode([t])); lps.append(round(float(l[i]), 4))
            raw = pre + "".join(pieces)
            text = cut(raw)
            plens = [len(p) for p in pieces]
            d = dict(id=r["id"], ds=r["dataset_name"], text=text, raw_len=len(raw), plens=plens, lps=lps, prefill_len=len(pre),
                     ended_eos=ended, ended_brace="}]" in raw, ntok=len(pieces), truncated=not (ended or "}]" in raw))
            for name, fn in (("strict", strict), ("lenient", lenient)):
                text_, offs, lps_ = reparse(d, r["categories"], r["w"], r["h"])
                dets, bad = fn(text_, offs, lps_, r["categories"], r["w"], r["h"])
                d["dets_" + name] = dets; d["bad_" + name] = bad
            f.write(json.dumps(d) + "\n")
        f.flush()
        print(f"{s + len(ch)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        if on_progress and (s // a.bs) % 10 == 9:
            on_progress()
    f.close()
    if on_progress:
        on_progress()


def score_main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("preds", nargs="+")
    ap.add_argument("--names", default=""); ap.add_argument("--mode", default="strict"); ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    names = a.names.split(",") if a.names else [p.split(",")[0] for p in a.preds]
    import tempfile
    allres = {}
    for n, p in zip(names, a.preds):
        for mode in a.mode.split(","):
            tmp = []
            if mode == "kv":
                import pyarrow.parquet as pq, io as _io
                from PIL import Image
                meta = {i: r for i, r in enumerate(pq.read_table(a.parquet, columns=["categories", "image"]).to_pylist())}
            for pf in p.split(","):
                t = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
                for l in open(pf):
                    d = json.loads(l)
                    if mode == "kv":
                        r = meta[d["id"]]; w_, h_ = Image.open(_io.BytesIO(r["image"]["bytes"])).size
                        d["dets"], d["bad_label"] = kv(*reparse(d, r["categories"], w_, h_), r["categories"], w_, h_)
                    else:
                        d["dets"] = d["dets_" + mode]; d["bad_label"] = d["bad_" + mode]
                    t.write(json.dumps(d) + "\n")
                t.close(); tmp.append(t.name)
            res, mean, st = E.score(a.parquet, tmp)
            allres[f"{n}-{mode}"] = dict(per_ds=res, mean=mean, stats=st)
            P = [json.loads(l) for pf in p.split(",") for l in open(pf)]
            allres[f"{n}-{mode}"]["term"] = dict(n=len(P), ended_eos=sum(d["ended_eos"] for d in P), ended_brace=sum(d["ended_brace"] for d in P),
                                                 truncated=sum(d["truncated"] for d in P))
    names = list(allres)
    dss = sorted(next(iter(allres.values()))["per_ds"])
    print("| dataset | " + " | ".join(f"{n} mAP / AP50" for n in names) + " |"); print("|---|" + "---|" * len(names))
    for d in dss:
        print(f"| {d} | " + " | ".join(f"{allres[k]['per_ds'][d][0]:.1f} / {allres[k]['per_ds'][d][1]:.1f}" for k in names) + " |")
    print("| **mean of 13** | " + " | ".join(f"**{allres[k]['mean'][0]:.1f} / {allres[k]['mean'][1]:.1f}**" for k in names) + " |")
    for k in names:
        st = allres[k]["stats"]
        print(f"# {k}: images {sum(s['n'] for s in st.values())}, dets {sum(s['pred'] for s in st.values())}, bad_label {sum(s['bad_label'] for s in st.values())}, term {allres[k]['term']}")
    if a.json:
        json.dump(allres, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    (gen_main if sys.argv[1] == "gen" else score_main)(sys.argv[2:])
