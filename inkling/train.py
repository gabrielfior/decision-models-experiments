"""Shared trainer for Inkling-2-Mini decision variants.

A variant is a module in inkling/variants/ exposing

    def build(model, tok, codes, code_ids, args) -> Variant

where Variant has
    .score(model, batch) -> (B, nmax) logits (masked with -inf beyond n options)
    .parameters() -> extra trainable tensors (head weights etc.)
    .state_dict() / .load_state_dict(sd)
    optional .add_args(ap) is a module-level function adding variant flags
    optional .prepare_model(model, args) module-level hook run BEFORE LoRA is attached
       (e.g. cut layers, change loop passes).

Everything else (data, LoRA, optimiser, schedule, dev eval, temperatures, JevBench scoring via
the stock harness, metrics.json) is shared, so variants differ only by architecture.

    python inkling/train.py --out /vol/runs/x --variant a_readout --seed 0 [--rows train9k9,open] [--epochs 1]
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import time

import numpy as np
import torch

from inkling import common as C
from inkling import jev_official as J


def lora_targets(model) -> list[str]:
    """Attention + MLP-gate projection leaves inside the decoder (not lm_head, not routers)."""
    leaves = set()
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and ".layers." in n:
            leaves.add(n.split(".")[-1])
    return sorted(leaves)


def attach_lora(model, rank: int, experts: bool):
    from peft import LoraConfig, get_peft_model
    kw = dict(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=lora_targets(model))
    if experts:
        kw["target_parameters"] = ["experts.gate_up_proj", "experts.down_proj"]
    pm = get_peft_model(model, LoraConfig(**kw))
    pm.print_trainable_parameters()
    return pm


def family_acc(rows, preds, temps) -> dict:
    fam = {r["id"]: r.get("family") or "?" for r in rows}
    by = {}
    for p in preds:
        perm, z = p["logits_by_order"][0]
        pr = C.canon(C.softmax_t(np.asarray(z), temps.get(p["qtype"], 1.0)), perm)
        by.setdefault(fam.get(p["id"], "?"), []).append(int(np.argmax(pr)) == p["label"])
    return {f: f"{sum(v)}/{len(v)}" for f, v in sorted(by.items())}


def evaluate(pm, tok, variant, codes, rows, orders, bs):
    pm.eval()
    preds = C.predict(pm, tok, rows, codes, variant.score, orders=orders, batch_size=bs,
                      encode_fn=getattr(variant, "encode", None))
    pm.train()
    return preds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="a_readout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", default="train9k9,open")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--no-expert-lora", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16, help="rows per optimiser step")
    ap.add_argument("--micro", type=int, default=16, help="rows per forward")
    ap.add_argument("--max-tokens", type=int, default=16000, help="token budget per micro-batch (rows x padded len)")
    ap.add_argument("--dev-n", type=int, default=1000)
    ap.add_argument("--harddev-n", type=int, default=1500, help="held-out hard-family rows scored for selection (0 = skip)")
    ap.add_argument("--eval-every", type=int, default=0, help="steps; 0 = only at end")
    ap.add_argument("--loop-passes", type=int, default=None)
    ap.add_argument("--zero-shot", action="store_true", help="no training: evaluate the variant as built")
    ap.add_argument("--save-adapter", action="store_true")
    ap.add_argument("--soft-weight", type=float, default=0.0,
                    help="rows with teacher_probs: loss = (1-w)*CE(label) + w*CE(teacher_probs) (distillation soft targets)")
    ap.add_argument("--time-limit-h", type=float, default=20.0)
    ap.add_argument("--hints", action="store_true",
                    help="append inkling/hints.py's <computed> date/time/amount block to every prompt "
                         "(train, dev, hard-dev and JevBench alike; recorded in metrics args, honoured by export)")
    a0, _ = ap.parse_known_args(argv)
    vmod = importlib.import_module(f"inkling.variants.{a0.variant}")
    if hasattr(vmod, "add_args"):
        vmod.add_args(ap)
    a = ap.parse_args(argv)
    C.HINTS = a.hints                                # every C.encode / variant encode below follows this switch
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t_start = time.time()

    tok, model = C.load_model(loop_passes=a.loop_passes)
    if hasattr(vmod, "prepare_model"):
        model = vmod.prepare_model(model, a) or model
    codes, code_ids = C.option_codes(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    rows = []
    for s in a.rows.split(","):                      # "split" or "split:N" (deterministic N-row sample of that split)
        name, _, cap = s.partition(":")
        part = C.load_rows(name)
        if cap and int(cap) < len(part):
            sel = np.random.default_rng(20261124).choice(len(part), int(cap), replace=False)
            part = [part[i] for i in sorted(sel)]
        rows += part
    rows = [r for r in rows if r["label"] is not None]
    if a.max_rows:
        rows = [rows[i] for i in rng.choice(len(rows), min(a.max_rows, len(rows)), replace=False)]
    dev = C.load_rows("dev")
    dev = [dev[i] for i in np.random.default_rng(123).choice(len(dev), min(a.dev_n, len(dev)), replace=False)]
    jev = C.jevbench_rows()
    print(f"train rows {len(rows)}, dev {len(dev)}, jev {len(jev)}", flush=True)

    if a.zero_shot:
        pm = model
        variant = vmod.build(pm, tok, codes, code_ids, a)
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        pm = attach_lora(model, a.rank, experts=not a.no_expert_lora)
        pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        pm.enable_input_require_grads()
        variant = vmod.build(pm, tok, codes, code_ids, a)
        lora_params = [p for p in pm.parameters() if p.requires_grad]
        head_params = [p for p in variant.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}],
                                weight_decay=0.0, betas=(0.9, 0.95))
        n_steps = int(math.ceil(len(rows) * a.epochs / a.batch))
        warm = max(1, int(0.03 * n_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps)))) if s >= warm
            else (s + 1) / warm)
        order = np.concatenate([rng.permutation(len(rows)) for _ in range(int(math.ceil(a.epochs)))])[: n_steps * a.batch]
        log = open(os.path.join(a.out, "train_log.jsonl"), "a")
        pm.train()
        t0 = time.time()
        for step in range(n_steps):
            idx = order[step * a.batch:(step + 1) * a.batch]
            encs = [getattr(variant, "encode", C.encode)(tok, rows[i], codes, "shuffle", rng) for i in idx]
            for e, i in zip(encs, idx):
                tp = rows[i].get("teacher_probs")
                e["soft"] = [float(tp[j]) for j in e["perm"]] if (tp and a.soft_weight > 0) else None
            encs.sort(key=lambda e: len(e["ids"]))
            # micro-batches under a token budget
            mbs, cur = [], []
            for e in encs:
                if cur and (len(cur) >= a.micro or (len(cur) + 1) * len(e["ids"]) > a.max_tokens):
                    mbs.append(cur); cur = []
                cur.append(e)
            mbs.append(cur)
            tot = 0.0
            for mb in mbs:
                batch = C.collate(mb, pad)
                z = variant.score(pm, batch)
                ce = torch.nn.functional.cross_entropy(z.float(), batch["labels"], reduction="none")
                if a.soft_weight > 0 and any(e.get("soft") for e in mb):
                    logp = torch.log_softmax(z.float(), -1).masked_fill(~batch["omask"], 0.0)
                    soft = torch.zeros_like(logp)
                    has = torch.zeros(len(mb), dtype=torch.bool, device=z.device)
                    for b, e in enumerate(mb):
                        if e.get("soft"):
                            t = torch.tensor(e["soft"], device=z.device)
                            soft[b, : len(t)] = t / t.sum()
                            has[b] = True
                    sce = -(soft * logp).sum(-1)
                    ce = torch.where(has, (1 - a.soft_weight) * ce + a.soft_weight * sce, ce)
                loss = ce.sum() / len(encs)
                loss.backward()
                tot += float(loss)
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if step % 10 == 0 or step == n_steps - 1:
                el = time.time() - t0
                rec = {"step": step, "n_steps": n_steps, "loss": tot, "lr": sched.get_last_lr()[0], "elapsed_s": el,
                       "eta_s": el / (step + 1) * (n_steps - step - 1), "mem_gb": torch.cuda.max_memory_allocated() / 1e9}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if a.eval_every and step and step % a.eval_every == 0:
                dp = evaluate(pm, tok, variant, codes, dev[:300], ("identity",), 8)
                rec = {"step": step, "dev300": C.metrics(dp)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if (time.time() - t_start) / 3600 > a.time_limit_h:
                print("time limit reached, stopping training early", flush=True)
                break
        if a.save_adapter:
            pm.save_pretrained(os.path.join(a.out, "lora"))
        torch.save(variant.state_dict(), os.path.join(a.out, "head.pt"))

    # ---- evaluation: dev (temps) -> JevBench public via the stock harness
    dpreds = evaluate(pm, tok, variant, codes, dev, ("identity", "reversed"), 8)
    temps = C.fit_temps([{**p, "logits_by_order": p["logits_by_order"][:1]} for p in dpreds])
    hd = C.load_rows("harddev")[: a.harddev_n] if a.harddev_n else []
    hpreds = evaluate(pm, tok, variant, codes, hd, ("identity",), 8) if hd else []
    t_j = time.time()
    jpreds = evaluate(pm, tok, variant, codes, jev, ("identity", "reversed"), 8)
    jev_s_per_item = (time.time() - t_j) / (2 * len(jev))
    plain = [{**p, "logits_by_order": p["logits_by_order"][:1]} for p in jpreds]
    name = os.path.basename(a.out.rstrip("/"))
    rep = {
        "variant": a.variant, "args": vars(a), "train_rows": len(rows), "temps": temps,
        "dev_plain": C.metrics([{**p, "logits_by_order": p["logits_by_order"][:1]} for p in dpreds], temps),
        "dev_tta2": C.metrics(dpreds, temps),
        "harddev_plain": C.metrics(hpreds, temps) if hpreds else None,
        "harddev_by_family": family_acc(hd, hpreds, temps) if hpreds else None,
        "jev_plain": C.metrics(plain, temps), "jev_tta2": C.metrics(jpreds, temps),
        "jev_official_plain": J.official_score(jev, plain, temps, a.out, name + "-plain"),
        "jev_official_tta2": J.official_score(jev, jpreds, temps, a.out, name + "-tta2", port=8898),
        "jev_s_per_item": jev_s_per_item, "wall_h": (time.time() - t_start) / 3600,
        "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    json.dump(rep, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=str)
    with open(os.path.join(a.out, "preds.json"), "w") as f:
        json.dump({"harddev": [{**p, "logits_by_order": [(pp, z.tolist()) for pp, z in p["logits_by_order"]]} for p in hpreds],
                   "dev": [{**p, "logits_by_order": [(pp, z.tolist()) for pp, z in p["logits_by_order"]]} for p in dpreds],
                   "jev": [{**p, "logits_by_order": [(pp, z.tolist()) for pp, z in p["logits_by_order"]]} for p in jpreds]}, f)
    print("RESULT", json.dumps({k: rep[k] for k in ("dev_plain", "harddev_plain", "jev_official_plain", "jev_official_tta2", "temps", "wall_h")}, default=str))


if __name__ == "__main__":
    main()
