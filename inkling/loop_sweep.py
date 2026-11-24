"""Inference-only sweep of Inkling's loop passes on an exported decision-only artefact (no retraining).

    uvx modal run inkling/modal_app.py::job --script inkling/loop_sweep.py --name sweep-soup --gpu B200 \
        --args "--artefact /vol/runs/soup-e-pure-3 --passes 3,4,5,6"

For each pass count: dev (the same 1,000 rows as train.py) and hard-dev (selection), then official JevBench plain/tta2.
Writes <out>/sweep.json and per-pass selection preds (for hillclimb/compare.py-style paired tests).
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import numpy as np
import torch

from inkling import common as C
from inkling import jev_official as J
from inkling.export import DecisionOnlyInkling
from inkling.train import family_acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--artefact", required=True)
    ap.add_argument("--passes", default="3,4,5,6")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dv = C.load_rows("dev")
    dv = [dv[i] for i in np.random.default_rng(123).choice(len(dv), min(1000, len(dv)), replace=False)]
    hd, jev = C.load_rows("harddev"), C.jevbench_rows()
    rep = {}
    for k in [int(x) for x in a.passes.split(",")]:
        d = DecisionOnlyInkling(a.artefact, loop_passes=k)
        fn = lambda m, b: m.logits(b)
        r, preds = {}, {}
        for split, rows in (("dev", dv), ("harddev", hd)):
            sp = C.predict(d, d.tok, rows, d.codes, fn, orders=("identity",), encode_fn=d.encode)
            r[f"{split}_plain"] = C.metrics(sp, d.temps)
            r[f"{split}_by_family"] = family_acc(rows, sp, d.temps)
            preds[split] = [{**p, "logits_by_order": [(pp, np.asarray(z).tolist()) for pp, z in p["logits_by_order"]]} for p in sp]
        jp = C.predict(d, d.tok, jev, d.codes, fn, orders=("identity", "reversed"), encode_fn=d.encode)
        plain = [{**p, "logits_by_order": p["logits_by_order"][:1]} for p in jp]
        r["jev_official_plain"] = J.official_score(jev, plain, d.temps, a.out, f"p{k}-plain")
        r["jev_official_tta2"] = J.official_score(jev, jp, d.temps, a.out, f"p{k}-tta2", port=8898)
        preds["jev"] = [{**p, "logits_by_order": [(pp, np.asarray(z).tolist()) for pp, z in p["logits_by_order"]]} for p in jp]
        json.dump(preds, open(os.path.join(a.out, f"preds_p{k}.json"), "w"))
        rep[k] = r
        print("PASSES", k, json.dumps({"dev": r["dev_plain"]["n_correct"], "harddev": r["harddev_plain"]["n_correct"],
                                        "jev_plain": r["jev_official_plain"]["n_correct"],
                                        "jev_tta2": r["jev_official_tta2"]["n_correct"]}), flush=True)
        json.dump(rep, open(os.path.join(a.out, "sweep.json"), "w"), indent=1, default=str)
        del d
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
