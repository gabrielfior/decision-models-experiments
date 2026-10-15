"""Local scoring of cgen_*/preds.jsonl with boxeval.metrics (needs scratchpad boxeval.py). Usage: count_score.py DIR... [--nms .7] [--thr t]
Prints a markdown row per run: recall precision f1 count_acc ap50 map mean_pred (+ confidence-threshold sweep with --sweep)."""
import argparse, json, sys
sys.path.insert(0, "/private/tmp/claude-501/-Users-gabrielfior-code-decision-models-experiments/b8ea6d86-5e02-47be-973c-85cff7ff530f/scratchpad/bm")
import boxeval as B


def load(p):
    return [json.loads(l) for l in open(p)]


def nms(dets, thr):
    keep = []
    for b, s in sorted(dets, key=lambda d: -d[1]):
        if all(B.iou(b, k[0]) < thr for k in keep):
            keep.append((b, s))
    return keep


def evaluate(rows, nms_thr=None, score_thr=0.0, key="scores", topk=None):
    P, G = [], []
    for r in rows:
        d = list(zip(r["boxes"], r[key]))
        if nms_thr:
            d = nms(d, nms_thr)
        d = [x for x in d if x[1] >= score_thr]
        if topk is not None:
            d = sorted(d, key=lambda x: -x[1])[:topk]
        P.append(d); G.append(r["gt"])
    return B.metrics(P, G)


COLS = ["recall", "precision", "f1", "count_acc", "ap50", "map", "mean_pred"]
def fmt(name, m):
    return f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in COLS) + " |"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="+"); ap.add_argument("--nms", type=float, default=0)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    print("| variant | " + " | ".join(COLS) + " |"); print("|---|" + "---|" * len(COLS))
    for p in a.paths:
        rows = load(p)
        print(fmt(p.split("/")[-2] if p.endswith(".jsonl") else p, evaluate(rows, a.nms or None)))
        if a.sweep:
            for t in (0.3, 0.5, 0.7, 0.8, 0.9):
                print(fmt(f"  thr>={t}", evaluate(rows, a.nms or None, t)))
