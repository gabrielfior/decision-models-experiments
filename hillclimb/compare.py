"""Paired keep/revert test between two runs on the selection splits (dev + hard-dev), never JevBench.

    uv run python hillclimb/compare.py --a f-c3-nosynth-s0 --b <candidate>

Per-item correctness (argmax of the identity-order logits) comes from each run's preds.json (dev, harddev) and,
when present, extra_preds.json (hard-dev scored afterwards by inkling/score_run.py). Reports exact McNemar
(two-sided binomial on the discordant pairs) per split and pooled. Keep rule: pooled b - a > 0 with p < 0.1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile

import numpy as np


def fetch(run: str) -> dict:
    d = tempfile.mkdtemp()
    out = {}
    for f in ("preds.json", "extra_preds.json", "preds_sel.json"):
        r = subprocess.run(["uvx", "modal", "volume", "get", "inkling-data", f"runs/{run}/{f}", os.path.join(d, f)],
                           capture_output=True)
        if r.returncode == 0:
            for k, v in json.load(open(os.path.join(d, f))).items():
                if v:
                    out[k.removesuffix("_preds")] = v       # preds_sel.json (export --verify): dev_preds, harddev_preds
    return out


def correct(preds: list[dict]) -> dict:
    res = {}
    for p in preds:
        if p["label"] is None:
            continue
        perm, z = p["logits_by_order"][0]
        z = np.asarray(z)
        canon = np.empty_like(z)
        canon[np.asarray(perm)] = z[: len(perm)]
        res[p["id"]] = int(int(np.argmax(canon)) == p["label"])
    return res


def mcnemar(b01: int, b10: int) -> float:
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="incumbent run")
    ap.add_argument("--b", required=True, help="candidate run")
    ap.add_argument("--splits", default="dev,harddev")
    x = ap.parse_args()
    A, B = fetch(x.a), fetch(x.b)
    tot = [0, 0, 0]
    for s in x.splits.split(","):
        if s not in A or s not in B:
            print(f"{s}: missing in {'a' if s not in A else 'b'}")
            continue
        ca, cb = correct(A[s]), correct(B[s])
        ids = sorted(set(ca) & set(cb))
        b10 = sum(ca[i] and not cb[i] for i in ids)   # a right, b wrong
        b01 = sum(cb[i] and not ca[i] for i in ids)
        tot[0] += len(ids); tot[1] += b01; tot[2] += b10
        print(f"{s}: n={len(ids)} a={sum(ca[i] for i in ids)} b={sum(cb[i] for i in ids)} "
              f"b_only={b01} a_only={b10} p={mcnemar(b01, b10):.3f}")
    p = mcnemar(tot[1], tot[2])
    keep = tot[1] > tot[2] and p < 0.1
    print(json.dumps({"n": tot[0], "delta": tot[1] - tot[2], "p": round(p, 4), "keep": keep}))


if __name__ == "__main__":
    main()
