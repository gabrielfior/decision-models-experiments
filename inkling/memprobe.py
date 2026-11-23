"""Peak memory + step time of LoRA training for given settings (no eval)."""
import argparse, json, time
import numpy as np, torch
from inkling import common as C
from inkling.train import attach_lora

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--no-expert-lora", action="store_true")
ap.add_argument("--sizes", default="4,8,16")
a = ap.parse_args()
tok, model = C.load_model()
for p in model.parameters():
    p.requires_grad_(False)
pm = attach_lora(model, a.rank, experts=not a.no_expert_lora)
pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
pm.enable_input_require_grads(); pm.train()
codes, code_ids = C.option_codes(tok)
ro = C.TokenReadout(pm, code_ids, trainable=True)
params = [p for p in pm.parameters() if p.requires_grad] + ro.parameters()
opt = torch.optim.AdamW(params, lr=1e-5)
print("after setup GB", torch.cuda.memory_allocated() / 1e9, flush=True)
train = C.load_rows("train9k9")
rng = np.random.default_rng(0)
res = []
for bs in [int(x) for x in a.sizes.split(",")]:
    for L in ("short", "long"):
        try:
            torch.cuda.reset_peak_memory_stats()
            rows = [train[i] for i in rng.choice(len(train), 64, replace=False)]
            encs = sorted([C.encode(tok, r, codes, "shuffle", rng) for r in rows], key=lambda e: len(e["ids"]))
            encs = encs[:bs] if L == "short" else encs[-bs:]
            batch = C.collate(encs, tok.pad_token_id or 0)
            ts = []
            for it in range(3):
                torch.cuda.synchronize(); t = time.time()
                z = ro(C.last_hidden(pm, batch), batch["omask"])
                loss = torch.nn.functional.cross_entropy(z, batch["labels"]); loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); ts.append(time.time() - t)
            r = {"bs": bs, "seq": int(batch["ids"].shape[1]), "tokens": bs * int(batch["ids"].shape[1]), "s": min(ts),
                 "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "loss": float(loss)}
        except torch.OutOfMemoryError:
            r = {"bs": bs, "L": L, "oom": True}
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        print(json.dumps(r), flush=True); res.append(r)
json.dump(res, open(f"{a.out}/memprobe.json", "w"))
