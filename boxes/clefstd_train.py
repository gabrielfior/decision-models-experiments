"""Resumable COCO-only LoRA training for Clef-flash (copy of train_lora.main + resume; train_lora.py untouched).
Resume: if OUT/run.json + OUT/adapter exist (e.g. after a Modal preemption restart) or --init-adapter/--init-step are given, load the adapter
(trainable), fast-forward the LR schedule to that step and continue to `total`. Adam moments restart from zero (short re-warm of moments only)."""
import argparse, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import train_lora as T
import std_train


def main(argv=None, on_save=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.2); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05); ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default=""); ap.add_argument("--init-step", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    from peft import PeftModel
    std_train.patch(); T.MODEL = "Cloudflare/clef-flash"
    out = a.out; os.makedirs(out, exist_ok=True)
    ad, start = a.init_adapter, a.init_step
    if os.path.exists(f"{out}/run.json") and os.path.exists(f"{out}/adapter"):
        r = json.load(open(f"{out}/run.json")); ad, start = f"{out}/adapter", int(r["step"])
    torch.manual_seed(a.seed + start); random.seed(a.seed + start)
    rows = D.load_jsonl(os.path.join(a.data, "train.jsonl"))
    proc, model = T.load_model("cuda", a.rank, a.alpha, a.dropout, True)
    if ad:
        from safetensors.torch import load_file
        sd = load_file(f"{ad}/adapter_model.safetensors")
        sd = {k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight"): v for k, v in sd.items()}
        res = model.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys[:3]
        assert not [k for k in res.missing_keys if "lora_" in k], res.missing_keys[:3]
        print(f"resumed adapter {ad} at step {start}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    for n, p in model.named_parameters():
        if "lora_" in n: p.requires_grad_(True); p.data = p.data.float()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    spe = math.ceil(len(rows) / a.bs); total = int(spe * a.epochs); warm = max(1, int(0.05 * total))
    f = lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, s / total))) * 0.95 + 0.05)
    lr_at = lambda s: a.lr * f(s)
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]
    gen = torch.Generator().manual_seed(a.seed + start)
    dl = torch.utils.data.DataLoader(DS(), batch_size=a.bs, shuffle=True, generator=gen, num_workers=4,
                                     collate_fn=lambda b: T.encode(proc, b, a.data), drop_last=True, persistent_workers=True)
    print(f"{len(rows)} examples, total {total} steps, start {start}", flush=True)
    model.train(); log = open(f"{out}/train_log.jsonl", "a"); t0, step, ema = time.time(), start, None
    def save(done_flag=False):
        model.save_pretrained(f"{out}/adapter")
        json.dump(dict(vars(a), step=step, sec=time.time() - t0, total=total), open(f"{out}/run.json", "w"))
        if on_save: on_save()
    while step < total:
        for batch in dl:
            for g in opt.param_groups: g["lr"] = lr_at(step)
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = T.answer_loss(model, batch)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            step += 1; l = float(loss.detach()); ema = l if ema is None else 0.95 * ema + 0.05 * l
            log.write(json.dumps(dict(step=step, loss=l, ema=ema, lr=lr_at(step), sec=time.time() - t0)) + "\n"); log.flush()
            if step % 10 == 0: print(json.dumps(dict(step=step, loss=l, ema=ema, lr=lr_at(step), sec=time.time() - t0)), flush=True)
            stop = step >= total or (a.max_minutes and time.time() - t0 > a.max_minutes * 60)
            if step % a.save_every == 0 or stop: save()
            if stop: step = total if step >= total else step; break
        else:
            continue
        break
    print(f"done step={step} ema={ema}", flush=True)
