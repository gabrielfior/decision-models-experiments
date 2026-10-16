"""COCO-only LoRA for Qwen3-VL (same data builder/rows as std_train: data_std_coco, 2x oversampling of >=2-box rows, r32/a64, lr2e-4).
Answer = native fenced format "```json\n[{bbox_2d,label},...]\n```" + <|im_end|>; prompt = Qwen3-VL native grounding prompt (qvl_eval).
Generation: qvl_eval (left padding asserted per batch in std_eval.gen_main; stops at <|im_end|>)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import qvl_eval as Q
import std_train as S


def answer_text(cats, objs):
    return "```json\n" + json.dumps([{"bbox_2d": o[:4], "label": o[4]} for o in sorted(objs, key=lambda o: (o[1], o[0]))], indent=1) + "\n```"


def main(argv, on_save=None):
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct"); ap.add_argument("--dst", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maxpx", type=int, default=448 * 448)
    a, rest = ap.parse_known_args(argv)
    Q.patch(a.model, a.maxpx)
    D.answer_text = answer_text
    import train_lora as T
    T.main(["--data", a.dst, "--out", a.out, *rest], on_save=on_save)
