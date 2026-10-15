"""LoRA fine-tune of Qwen3.5-2B-Base (full multimodal model, vision tower frozen) to emit Qwen-VL-style JSON boxes.

Loss is on the assistant answer tokens only (JSON + <|im_end|>); the prompt and the empty <think></think> prefill are
context. Custom loop (bf16 base, fp32 adapters), cosine LR, adapter checkpoints every --save-every steps and at the end.

Local smoke:  uv run --with pillow --with torchvision==0.23.0 --with pyarrow python boxes/train_lora.py \
                 --data DIR --out OUT --max-examples 8 --max-steps 3 --bs 2 --device mps
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

MODEL = "Qwen/Qwen3.5-2B-Base"
LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"
MERGER_TARGETS = r".*visual\.merger\.linear_fc[12]"


def load_model(device: str, rank: int, alpha: int, dropout: float, merger: bool, adapter: str | None = None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)          # vision tower + everything frozen; only LoRA trains
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                         target_modules="(" + LM_TARGETS + (")|(" + MERGER_TARGETS if merger else "") + ")")
        model = get_peft_model(model, cfg)
    return proc, model.to(device)


def encode(proc, rows: list[dict], root: str, with_answer: bool = True, device: str = "cpu"):
    """Right-padded batch; labels = -100 except the answer tokens (+ <|im_end|>)."""
    import torch
    from PIL import Image
    tok = proc.tokenizer
    texts, ims, ans_lens = [], [], []
    for r in rows:
        ans = D.answer_text(r["query"], r["boxes"]) if with_answer else ""
        texts.append(D.chat_prefix(r["query"]) + ans + ("<|im_end|>" if with_answer else ""))
        ims.append(Image.open(os.path.join(root, r["image"])).convert("RGB"))
        ans_lens.append(len(tok(ans, add_special_tokens=False)["input_ids"]) + 1)   # + <|im_end|>
    tok.padding_side = "right"
    enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
    labels = torch.full_like(enc["input_ids"], -100)
    if with_answer:
        for i, n in enumerate(ans_lens):
            L = int(enc["attention_mask"][i].sum())
            labels[i, L - n:L] = enc["input_ids"][i, L - n:L]
        enc["labels"] = labels
    return enc


def answer_loss(model, batch):
    """CE on answer tokens only. Runs the backbone, then lm_head on just the labelled positions: the full
    [B, T, 248k] fp32 logits (HF's default) are several GB and OOM a 40 GB card on 30-box answers."""
    import torch
    labels = batch.pop("labels")
    inner = model.get_base_model()
    hs = inner.model(**batch).last_hidden_state[:, :-1]
    tgt = labels[:, 1:]
    m = tgt != -100
    logits = inner.lm_head(hs[m]).float()
    batch["labels"] = labels
    return torch.nn.functional.cross_entropy(logits, tgt[m])


def main(argv=None, on_save=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--merger", action="store_true", help="also LoRA the vision merger MLP")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--max-minutes", type=float, default=0, help="hard wall-clock stop (adapter is saved)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    torch.manual_seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows = D.load_jsonl(os.path.join(a.data, "train.jsonl"))
    if a.max_examples:
        rows = rows[:a.max_examples]
    proc, model = load_model(a.device, a.rank, a.alpha, a.dropout, a.merger)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps_per_epoch = math.ceil(len(rows) / a.bs)
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, s / total))) * 0.95 + 0.05))

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]
    gen = torch.Generator().manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(DS(), batch_size=a.bs, shuffle=True, generator=gen, num_workers=a.workers,
                                     collate_fn=lambda b: encode(proc, b, a.data), drop_last=len(rows) >= a.bs,
                                     persistent_workers=a.workers > 0)
    print(f"{len(rows)} examples, {steps_per_epoch} steps/epoch, {total} total steps", flush=True)
    model.train()
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    t0, step, ema = time.time(), 0, None
    done = False
    while not done:
        for batch in dl:
            batch = {k: v.to(a.device) for k, v in batch.items()}
            with torch.autocast(a.device if a.device != "mps" else "cpu", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                loss = answer_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            l = float(loss)
            ema = l if ema is None else 0.95 * ema + 0.05 * l
            rec = dict(step=step, loss=l, ema=ema, lr=sched.get_last_lr()[0], sec=time.time() - t0,
                       ex_per_s=step * a.bs / (time.time() - t0))
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 10 == 0 or step <= 3:
                print(json.dumps(rec), flush=True)
            stop = step >= total or (a.max_minutes and time.time() - t0 > a.max_minutes * 60)
            if step % a.save_every == 0 or stop:
                model.save_pretrained(os.path.join(a.out, "adapter"))
                json.dump(dict(vars(a), step=step, sec=time.time() - t0), open(os.path.join(a.out, "run.json"), "w"))
                if on_save:                            # modal_train passes a volume-commit callback
                    on_save()
            if stop:
                done = True
                break
    print(f"done step={step} {time.time() - t0:.0f}s ema_loss={ema:.4f}", flush=True)


if __name__ == "__main__":
    main()
