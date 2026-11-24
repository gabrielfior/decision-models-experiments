"""Re-score a finished run (saved LoRA adapter + head) on extra splits, without retraining.

    uvx modal run inkling/modal_app.py::job --script inkling/score_run.py --name score-r-a0 --gpu H100 \
        --args "--run /vol/runs/r-a0 --splits harddev"

Loads the base model, applies the variant's prepare_model, attaches LoRA and copies the run's adapter in exactly
(lora_io.load_adapter_exact; unmerged, so logits match the run's own evaluation), loads head.pt, and scores each split
with the run's own temperatures. Writes <out>/scores.json and also <run>/extra_scores.json for hillclimb/ingest.py.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import types

import torch

from inkling import common as C
from inkling.train import attach_lora, evaluate, family_acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="harddev")
    a = ap.parse_args(argv)
    m = json.load(open(os.path.join(a.run, "metrics.json")))
    va = types.SimpleNamespace(**{**m["args"], "zero_shot": bool(m["args"].get("zero_shot"))})
    vmod = importlib.import_module(f"inkling.variants.{va.variant}")
    tok, model = C.load_model(loop_passes=va.loop_passes)
    if hasattr(vmod, "prepare_model"):
        model = vmod.prepare_model(model, va) or model
    codes, code_ids = C.option_codes(tok)
    if va.zero_shot:
        pm = model
    else:
        from inkling.lora_io import load_adapter_exact
        for p in model.parameters():
            p.requires_grad_(False)
        pm = attach_lora(model, va.rank, experts=not va.no_expert_lora)
        print("adapter tensors", load_adapter_exact(pm, os.path.join(a.run, "lora")), flush=True)
    variant = vmod.build(pm, tok, codes, code_ids, va)
    if not va.zero_shot:
        variant.load_state_dict(torch.load(os.path.join(a.run, "head.pt"), map_location="cuda"))
    temps = m["temps"]
    rep, allp = {}, {}
    for split in a.splits.split(","):
        rows = C.load_rows(split)
        preds = evaluate(pm, tok, variant, codes, rows, ("identity",), 8)
        rep[f"{split}_plain"] = C.metrics(preds, temps)
        allp[split] = [{**p, "logits_by_order": [(pp, z.tolist()) for pp, z in p["logits_by_order"]]} for p in preds]
        rep[f"{split}_by_family"] = family_acc(rows, preds, temps)
        print(split, json.dumps(rep[f"{split}_plain"]), json.dumps(rep[f"{split}_by_family"]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    for p in (os.path.join(a.out, "scores.json"), os.path.join(a.run, "extra_scores.json")):
        json.dump(rep, open(p, "w"), indent=1, default=str)
    json.dump(allp, open(os.path.join(a.run, "extra_preds.json"), "w"))
    print("SCORES", json.dumps({k: (v.get("acc") if isinstance(v, dict) and "acc" in v else v) for k, v in rep.items()}))


if __name__ == "__main__":
    main()
