"""Generation variants on the held-out eval fold (data eval.jsonl, 241 examples) with per-box confidence.
Variants (comma list): base | long | prefill | hint | hintprefill | cnt (count adapters: free) | cnt1 (count>=1 forced) | cntlong
Writes OUT/cgen_<variant>/preds.jsonl: ex_id,id,query,first,src,text,boxes(px),scores(geo-mean token prob over box tokens),
lp_sum,gt(px),w,h,ntok,truncated,count_probs. Scoring is done locally by count_score.py (boxeval is not shipped to Modal)."""
import argparse, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import train_lora as T

PREFILL = '[{"bbox_2d": ['
_NUM = r"(-?\d+(?:\.\d+)?)"
_BOX = re.compile(r"\[\s*" + r"\s*,\s*".join([_NUM] * 4) + r"\s*\]")
ORIG_PROMPT = D.prompt_for


def hint_prompt(cat):
    return ORIG_PROMPT(cat).replace("in the image.", "in the image (there are between 1 and 4).", 1)


def enc_rows(proc, rows, prefills, data_root):
    import torch
    from PIL import Image
    texts = [D.chat_prefix(r["query"]) + p for r, p in zip(rows, prefills)]
    ims = [Image.open(os.path.join(data_root, r["image"])).convert("RGB") for r in rows]
    proc.tokenizer.padding_side = "left"
    return proc(text=texts, images=ims, return_tensors="pt", padding=True)


def run_generate(model, proc, enc, max_new, dev):
    import torch
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, output_scores=True, return_dict_in_generate=True)
    plen = enc["input_ids"].shape[1]
    seq = out.sequences[:, plen:]
    tok_lp = torch.stack([torch.log_softmax(s.float(), -1).gather(1, seq[:, t:t + 1]).squeeze(1)
                          for t, s in enumerate(out.scores)], 1).cpu()      # per step: avoids a [B,T,248k] tensor
    return seq.cpu(), tok_lp, None


def score_one(tok, ids, lp, eos_ids, w, h, prefill):
    pieces, lps = [], []
    ended = False
    for i, t in enumerate(ids.tolist()):
        if t in eos_ids:
            ended = True
            break
        pieces.append(tok.decode([t])); lps.append(float(lp[i]))
    offs, c = [], len(prefill)
    for p in pieces:
        offs.append((c, c + len(p))); c += len(p)
    text = prefill + "".join(pieces)
    boxes, scores, sums = [], [], []
    for m in _BOX.finditer(text):
        v = [float(x) for x in m.groups()]
        b = [v[0] / 1000 * w, v[1] / 1000 * h, v[2] / 1000 * w, v[3] / 1000 * h]
        b = [min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)]
        if not (b[2] > b[0] and b[3] > b[1]):
            continue
        ls = [l for (s, e), l in zip(offs, lps) if s < m.end() and e > m.start()]
        boxes.append(b); sums.append(sum(ls)); scores.append(math.exp(sum(ls) / max(1, len(ls))))
    return text, boxes, scores, sums, len(pieces), not ended


def main(argv=None, on_done=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", required=True); ap.add_argument("--variants", default="base")
    ap.add_argument("--bs", type=int, default=24); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    import torch
    rows = D.load_jsonl(os.path.join(a.data, "eval.jsonl"))
    if a.limit:
        rows = rows[:a.limit]
    proc, model = T.load_model(a.device, 0, 0, 0, False, adapter=a.adapter)
    model = model.merge_and_unload().eval()
    tok = proc.tokenizer
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.pad_token_id}
    digit_ids = [tok.convert_tokens_to_ids(str(d)) for d in range(1, 10)]
    all_digit = [tok.convert_tokens_to_ids(str(d)) for d in range(0, 10)]
    for var in a.variants.split(","):
        t0 = time.time()
        D.prompt_for = hint_prompt if var.startswith("hint") else ORIG_PROMPT
        count_model = var.startswith("cnt")
        max_new = 768 if var in ("long", "cntlong") else 320 if count_model else 256
        pre = PREFILL if var in ("prefill", "hintprefill") else ""
        res = []
        for s in range(0, len(rows), a.bs):
            ch = rows[s:s + a.bs]
            cprobs = [None] * len(ch)
            prefills = [pre] * len(ch)
            if count_model:
                base_pre = "count: "
                if var in ("cnt1", "cntlong1"):
                    enc = enc_rows(proc, ch, [base_pre] * len(ch), a.data)
                    enc = {k: v.to(a.device) for k, v in enc.items()}
                    with torch.no_grad():
                        lg = model(**enc).logits[:, -1].float()
                    lp = torch.log_softmax(lg, -1).cpu()
                    dig = lp[:, all_digit].exp()
                    cprobs = [d.tolist() for d in dig]
                    pick = lp[:, digit_ids].argmax(-1) + 1
                    prefills = [base_pre + str(int(p)) for p in pick]
                else:
                    prefills = [base_pre] * len(ch)
            enc = enc_rows(proc, ch, prefills, a.data)
            seq, tlp, _ = run_generate(model, proc, enc, max_new, a.device)
            for r, ids, l, p, cp in zip(ch, seq, tlp, prefills, cprobs):
                text, bx, sc, sm, nt, trunc = score_one(tok, ids, l, eos, r["w"], r["h"], p)
                gt = [[b[0] / 1000 * r["w"], b[1] / 1000 * r["h"], b[2] / 1000 * r["w"], b[3] / 1000 * r["h"]] for b in r["boxes"]]
                res.append(dict(ex_id=r["id"], id=r["row"], query=r["query"], first=r["first"], src=r["src"], text=text, boxes=bx,
                                scores=sc, lp_sum=sm, gt=gt, w=r["w"], h=r["h"], ntok=nt, truncated=trunc, count_probs=cp))
            print(var, len(res), len(rows), f"{time.time() - t0:.0f}s", flush=True)
        od = os.path.join(a.out, f"cgen_{var}")
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "preds.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in res)
        print("DONE", var, "mean_pred", sum(len(x["boxes"]) for x in res) / len(res), "trunc", sum(x["truncated"] for x in res), flush=True)
        if on_done:
            on_done()


if __name__ == "__main__":
    main()
