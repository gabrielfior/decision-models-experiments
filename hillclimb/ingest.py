"""Ingest a finished Modal training run into the hillclimb log (hillclimb/jevbench/<round>/).

    uv run python hillclimb/ingest.py --run r-a0 --round v1 --desc "A readout, full states" [--target code]

Pulls metrics.json + preds.json from the inkling-data volume and writes, in the eval-hillclimb layout:
  <round>/summary.json   description, run args, official JevBench (plain/tta2), dev, hard-dev, wall-clock, $ estimate
  <round>/results.jsonl  one row per JevBench item: grade {correct, brier}, tags [split, family, qtype], probs
  <round>/traces/<id>_rep0.json  the item as the model saw it (prompt rows) + the option distribution it returned
JevBench is the held-out TEST set: the analyzer never reads these traces; selection uses dev + hard-dev.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from inkling import common as C  # noqa: E402

FLOW = os.path.join(ROOT, "hillclimb", "jevbench")
B200_PER_H = 6.25


def fetch(run: str, name: str, d: str) -> str | None:
    out = os.path.join(d, name)
    r = subprocess.run(["uvx", "modal", "volume", "get", "--force", "inkling-data", f"runs/{run}/{name}", out],
                       capture_output=True, text=True)
    return out if r.returncode == 0 and os.path.exists(out) else None


def family(row) -> str:
    if row.get("split") != "hard":
        return row.get("split", "-")
    return re.sub(r"^hard-[a-z]+-[a-z]-|-\d+$", "", row.get("group") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--round", required=True)
    ap.add_argument("--desc", required=True)
    ap.add_argument("--target", default="code")
    a = ap.parse_args()
    out = os.path.join(FLOW, a.round)
    os.makedirs(os.path.join(out, "traces"), exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        m = json.load(open(fetch(a.run, "metrics.json", d)))
        pr = json.load(open(fetch(a.run, "preds.json", d)))
        ex = fetch(a.run, "extra_scores.json", d)
        m.update({k: v for k, v in (json.load(open(ex)) if ex else {}).items() if not m.get(k)})
    rows = {r["id"]: r for r in C.jevbench_rows()}
    temps = m.get("temps", {})
    n_ok = 0
    with open(os.path.join(out, "results.jsonl"), "w") as f:
        for p in pr["jev"]:
            r = rows[p["id"]]
            perm, z = p["logits_by_order"][0]
            probs = C.canon(C.softmax_t(np.array(z), temps.get(r["qtype"], 1.0)), perm)
            ok = int(int(np.argmax(probs)) == r["label"]) if r["label"] is not None else None
            onehot = np.eye(len(probs))[r["label"]] if r["label"] is not None else None
            brier = float(np.sum((probs - onehot) ** 2)) if onehot is not None else None
            n_ok += ok or 0
            opts = [k for k, _ in r["options"]]
            f.write(json.dumps({"prompt_id": p["id"], "rep": 0,
                                "prompt": f"[{r['qtype']}] {r['instructions']}",
                                "tags": [r["split"], family(r), r["qtype"]],
                                "grade": {"correct": ok, "brier": brier},
                                "model": f"inkling-decider:{a.run}",
                                "meta": {"probs": dict(zip(opts, [round(float(x), 4) for x in probs])),
                                         "label": opts[r["label"]] if r["label"] is not None else None}}) + "\n")
            json.dump([{"role": "user", "content": json.dumps({"state": r["state"], "instructions": r["instructions"],
                                                                "options": r["options"]}, default=str)[:20000]},
                       {"role": "assistant", "content": json.dumps({"probs": dict(zip(opts, [round(float(x), 4) for x in probs]))})}],
                      open(os.path.join(out, "traces", f"{p['id']}_rep0.json"), "w"))
    summ = {"description": a.desc, "target": a.target, "run": a.run, "args": m.get("args"),
            "jev_official_plain": (m.get("jev_official_plain") or {}).get("n_correct"),
            "jev_official_tta2": (m.get("jev_official_tta2") or {}).get("n_correct"),
            "jev_local_argmax_plain": n_ok,
            "dev_plain_acc": (m.get("dev_plain") or {}).get("acc"),
            "harddev_plain_acc": (m.get("harddev_plain") or {}).get("acc"),
            "harddev_by_family": m.get("harddev_by_family"),
            "wall_h": m.get("wall_h"), "est_cost_usd": round((m.get("wall_h") or 0) * B200_PER_H, 2)}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summ, default=str))


if __name__ == "__main__":
    main()
