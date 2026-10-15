"""Count-aware LoRA training (new files only; reuses train_lora/data unchanged via monkeypatching).

Answer format (--fmt count):  "count: N\n" + the usual JSON list.   --fmt plain: unchanged answer (oversample-only ablation).
Oversampling: train rows with >=2 boxes are repeated (--dup2 for 2-3 boxes, --dup4 for >=4); --drop-neg drops empty answers.
Writes DATA_OUT/{train.jsonl, eval.jsonl -> source, images -> symlink}; eval fold is never touched or used for training.
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import train_lora as T


def count_header(n: int) -> str:
    return f"count: {n}\n"


def patch_answer(fmt: str):
    orig = D.answer_text
    if fmt == "count":
        D.answer_text = lambda cat, boxes: count_header(len(boxes)) + orig(cat, boxes)


def make_data(src, dst, dup2, dup4, drop_neg, seed=0):
    os.makedirs(dst, exist_ok=True)
    for n in ("images", "eval.jsonl"):
        if not os.path.exists(f"{dst}/{n}"):
            os.symlink(f"{src}/{n}", f"{dst}/{n}")
    rows = D.load_jsonl(f"{src}/train.jsonl")
    out = []
    for r in rows:
        n = len(r["boxes"])
        if n == 0 and drop_neg:
            continue
        out += [r] * (1 if n < 2 else dup2 if n < 4 else dup4)
    random.Random(seed).shuffle(out)
    with open(f"{dst}/train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print("train rows", len(rows), "->", len(out), flush=True)


def main(argv=None, on_save=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fmt", choices=["count", "plain"], default="count")
    ap.add_argument("--dup2", type=int, default=2); ap.add_argument("--dup4", type=int, default=2)
    ap.add_argument("--drop-neg", action="store_true")
    a, rest = ap.parse_known_args(argv)
    patch_answer(a.fmt)
    make_data(a.src, a.dst, a.dup2, a.dup4, a.drop_neg)
    T.main(["--data", a.dst, "--out", a.out, *rest], on_save=on_save)


if __name__ == "__main__":
    main()
