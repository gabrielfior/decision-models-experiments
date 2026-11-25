"""Cross-torso ensemble of two decision models from saved per-item logits (no GPU, decision-only).

    uv run python hillclimb/ensemble.py --a A_preds.json --a-temps A_decider.json \
        --b B_preds.json --b-temps B_screen.json --name ens-soup-gemma4-26b --out hillclimb/jevbench/ens-...

Each preds file holds {"dev"|"dev_preds": [...], "harddev"|"harddev_preds": [...], "jev": [...]} rows with
logits_by_order (inkling/loop_sweep.py preds_p*.json, inkling/torso_screen.py preds.json). Per model the option
distribution is the temperature-scaled softmax averaged over the orders used; the ensemble is w*pA + (1-w)*pB.
w is chosen on dev + hard-dev accuracy (ties: lower NLL), never on JevBench, which is then scored once with the
stock harness (plain = identity order only; tta2 = both orders).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling import common as C  # noqa: E402
from inkling import jev_official as J  # noqa: E402


def load(path, temps_path):
    d = json.load(open(path))
    t = json.load(open(temps_path))
    temps = t.get("temps", t)
    out = {}
    for split in ("dev", "harddev", "jev"):
        rows = d.get(split) or d.get(f"{split}_preds")
        out[split] = {r["id"]: r for r in rows}
    return out, temps


def probs(r, temps, orders):
    T = temps.get(r["qtype"], 1.0)
    lo = r["logits_by_order"][:orders]
    return np.mean([C.canon(C.softmax_t(np.asarray(z), T), perm) for perm, z in lo], axis=0)


def score(A, B, ta, tb, split, w, orders):
    ok, nll, n = 0, 0.0, 0
    for i, ra in A[split].items():
        rb = B[split][i]
        if ra["label"] is None:
            continue
        p = w * probs(ra, ta, orders) + (1 - w) * probs(rb, tb, orders)
        ok += int(np.argmax(p) == ra["label"]); nll -= math.log(max(1e-12, p[ra["label"]])); n += 1
    return ok, nll / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--a-temps", required=True)
    ap.add_argument("--b", required=True); ap.add_argument("--b-temps", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, ta = load(a.a, a.a_temps)
    B, tb = load(a.b, a.b_temps)
    grid = [round(x, 2) for x in np.linspace(0, 1, 11)]
    sel = []
    for w in grid:
        d, dn = score(A, B, ta, tb, "dev", w, 1)
        h, hn = score(A, B, ta, tb, "harddev", w, 1)
        sel.append({"w": w, "dev": d, "harddev": h, "sum": d + h, "nll": dn + hn})
        print(f"w={w:.1f} dev={d} harddev={h} nll={dn + hn:.4f}", flush=True)
    best = max(sel, key=lambda s: (s["sum"], -s["nll"]))
    w = best["w"]
    rows = C.jevbench_rows()
    rep = {"a": a.a, "b": a.b, "selection": sel, "w": w}
    for tag, orders in (("plain", 1), ("tta2", 2)):
        preds = []
        for r in rows:
            p = w * probs(A["jev"][r["id"]], ta, orders) + (1 - w) * probs(B["jev"][r["id"]], tb, orders)
            preds.append({"id": r["id"], "qtype": r["qtype"], "label": r["label"],
                          "logits_by_order": [(list(range(len(p))), np.log(np.maximum(p, 1e-12)))]})
        rep[f"jev_official_{tag}"] = J.official_score(rows, preds, {}, a.out, f"{a.name}-{tag}", port=8897 if tag == "plain" else 8896)
    for wf in (0.0, 1.0):
        rep[f"jev_local_w{wf}"] = sum(int(np.argmax(wf * probs(A["jev"][r["id"]], ta, 1) + (1 - wf) * probs(B["jev"][r["id"]], tb, 1)) == r["label"])
                                       for r in rows if r["label"] is not None)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "ensemble.json"), "w"), indent=1, default=str)
    print("ENSEMBLE", json.dumps({"w_inkling": w, "dev": best["dev"], "harddev": best["harddev"],
                                  "jev_plain": rep["jev_official_plain"]["n_correct"], "jev_tta2": rep["jev_official_tta2"]["n_correct"],
                                  "jev_local_only_a": rep["jev_local_w1.0"], "jev_local_only_b": rep["jev_local_w0.0"]}))


if __name__ == "__main__":
    main()
