"""Same recipe as train_lora.py / gen_eval.py but on Cloudflare/clef-flash (Qwen3_5 9.4B, merged LoRA, lm_head present).
Existing files are untouched: we only rebind train_lora.MODEL. Usage: clef_train.py {train|eval} <args of train_lora/gen_eval>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora as T  # noqa: E402

T.MODEL = "Cloudflare/clef-flash"

_enc = T.encode


def _encode_left(proc, rows, root, with_answer=True, device="cpu"):
    """gen_eval sets padding_side=left but T.encode resets it to right (HF warns); for generation force left."""
    if with_answer:
        return _enc(proc, rows, root, with_answer, device)
    import torch
    from PIL import Image
    import data as D
    import os
    tok = proc.tokenizer
    tok.padding_side = "left"
    texts = [D.chat_prefix(r["query"]) for r in rows]
    ims = [Image.open(os.path.join(root, r["image"])).convert("RGB") for r in rows]
    return proc(text=texts, images=ims, return_tensors="pt", padding=True)


T.encode = _encode_left

if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "train":
        T.main(rest)
    else:
        import gen_eval
        gen_eval.main(rest)
