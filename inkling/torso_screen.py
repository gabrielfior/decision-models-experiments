"""Zero-shot torso screen: any HF chat model, frozen, read as a decision model (no training, no generation).

    uvx modal run inkling/modal_app.py::job --script inkling/torso_screen.py --name zs-gemma4-26b --gpu H100 \
        --args "--model-id google/gemma-4-26B-A4B-it"

Same rows and option layout as the Inkling harness (common.build_body), wrapped in the model's own chat template
(generation prompt, thinking off). The decision is the next-token distribution restricted to the option-code
tokens at the end of the prompt; one forward pass per row (batch 1, so no padding effects). Per-type temperatures
are fitted on dev and applied to hard-dev and JevBench. Writes <out>/screen.json and <out>/preds.json (dev,
harddev, jev logits by order) for offline ensembling with an Inkling artefact.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from inkling import common as C
from inkling import jev_official as J
from inkling.train import family_acc


def load(model_id: str):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = dict(dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    except (ValueError, KeyError):
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    return tok, model


def make_encode(tok):
    def wrap(content: str) -> list[int]:
        msgs = [{"role": "user", "content": content}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok.encode(s, add_special_tokens=False)

    def encode(tok_, row, codes, order="identity", rng=None):
        perm = C.perm_for(row, order, rng)
        state = C._trunc(tok, row["state"], C.MAX_STATE_TOKENS)
        body, _ = C.build_body(tok, row, codes, perm, False)
        body = body[: -len(C.TAIL)]
        ids = wrap("<state>\n" + state + "\n</state>\n" + body)
        label = None if row["label"] is None else perm.index(row["label"])
        return {"ids": ids, "prefix_len": 0, "label": label, "n": row["n_options"], "perm": perm,
                "qtype": row["qtype"], "id": row["id"]}
    return encode, wrap


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dev-n", type=int, default=1000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tok, model = load(a.model_id)
    print(f"loaded {a.model_id} in {time.time() - t0:.0f}s", flush=True)
    codes, code_ids = C.option_codes(tok)
    cid = torch.tensor(code_ids, device="cuda")
    encode, wrap = make_encode(tok)
    print("prompt tail:", repr(tok.decode(wrap("<state>\nx\n</state>\nQ")[-12:])), flush=True)

    def score(m, batch):
        z = m(input_ids=batch["ids"], attention_mask=batch["attn"], logits_to_keep=1, use_cache=False).logits[:, -1, :]
        return z.float()[:, cid[: batch["nmax"]]]

    dv = C.load_rows("dev")
    dv = [dv[i] for i in np.random.default_rng(123).choice(len(dv), min(a.dev_n, len(dv)), replace=False)]
    hd, jev = C.load_rows("harddev"), C.jevbench_rows()
    run = lambda rows, orders=("identity",): C.predict(model, tok, rows, codes, score, orders=orders, batch_size=1, encode_fn=encode)
    rep, preds = {"model_id": a.model_id}, {}
    dp = run(dv)
    temps = C.fit_temps(dp)
    rep["temps"] = temps
    for split, rows, sp in (("dev", dv, dp), ("harddev", hd, None)):
        sp = sp if sp is not None else run(rows)
        rep[f"{split}_plain"] = C.metrics(sp, temps)
        rep[f"{split}_by_family"] = family_acc(rows, sp, temps)
        preds[split] = sp
        print(split, json.dumps(rep[f"{split}_plain"]), flush=True)
    jp = run(jev, ("identity", "reversed"))
    preds["jev"] = jp
    plain = [{**p, "logits_by_order": p["logits_by_order"][:1]} for p in jp]
    rep["jev_official_plain"] = J.official_score(jev, plain, temps, a.out, "plain")
    rep["jev_official_tta2"] = J.official_score(jev, jp, temps, a.out, "tta2", port=8898)
    rep["wall_s"] = time.time() - t0
    ser = {k: [{**p, "logits_by_order": [(pp, np.asarray(z).tolist()) for pp, z in p["logits_by_order"]]} for p in v]
           for k, v in preds.items()}
    json.dump(ser, open(os.path.join(a.out, "preds.json"), "w"))
    json.dump(rep, open(os.path.join(a.out, "screen.json"), "w"), indent=1, default=str)
    print("SCREEN", json.dumps({"model": a.model_id, "dev": rep["dev_plain"]["n_correct"], "harddev": rep["harddev_plain"]["n_correct"],
                                "jev_plain": rep["jev_official_plain"]["n_correct"], "jev_tta2": rep["jev_official_tta2"]["n_correct"]}), flush=True)


if __name__ == "__main__":
    main()
