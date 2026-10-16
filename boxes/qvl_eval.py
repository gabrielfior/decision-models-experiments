"""Qwen3-VL (Instruct) on the standard ODinW-13 protocol: reuses std_eval.py (harness/scoring) with the model's NATIVE grounding
prompt (cookbook 2d_grounding: "Locate every instance that belongs to the following categories: 'a, b'. Report bbox coordinates in
JSON format.") and native 0-1000 relative coordinates; output is the usual ```json [{"bbox_2d":[..],"label":..}] ``` (parsed by the
same regex). No think block (Instruct). Resolution = D.MAX_PIXELS (env QVL_MAXPX, default 448*448).
  python qvl_eval.py gen --model Qwen/Qwen3-VL-2B-Instruct --maxpx 589824 --parquet P --out preds.jsonl [std_eval gen flags]
Scoring: std_eval.py score (unchanged)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import std_eval as E
import train_lora as T


def native_prompt(cats):
    return ("Locate every instance that belongs to the following categories: '" + ", ".join(cats) + "'. "
            "Report bbox coordinates in JSON format.")


def chat_prefix(cats):
    return f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{native_prompt(cats)}<|im_end|>\n<|im_start|>assistant\n"


def patch(model, maxpx):
    T.MODEL = model
    D.MAX_PIXELS = maxpx
    E.chat_prefix = chat_prefix
    D.chat_prefix = chat_prefix


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a[0] == "gen"
    rest, model, maxpx = [], "Qwen/Qwen3-VL-2B-Instruct", 448 * 448
    i = 1
    while i < len(a):
        if a[i] == "--model": model = a[i + 1]; i += 2
        elif a[i] == "--maxpx": maxpx = int(a[i + 1]); i += 2
        else: rest.append(a[i]); i += 1
    patch(model, maxpx)
    E.gen_main(rest)
