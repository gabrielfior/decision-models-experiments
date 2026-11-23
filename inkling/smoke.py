"""Phase 0 smoke test: load, memory, LoRA targets, one train step, zero-shot JevBench + dev.

    uvx modal run inkling/modal_app.py::job --script inkling/smoke.py --name smoke
"""
import argparse
import json
import time

import numpy as np
import torch

from inkling import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-n", type=int, default=400)
    ap.add_argument("--skip-train", action="store_true")

    a = ap.parse_args()
    rep = {}
    t0 = time.time()
    tok, model = C.load_model()
    torch.cuda.synchronize()
    rep["load_s"] = time.time() - t0
    rep["mem_after_load_gb"] = torch.cuda.memory_allocated() / 1e9
    rep["n_params_b"] = sum(p.numel() for p in model.parameters()) / 1e9
    print(json.dumps(rep), flush=True)
    print(type(model), model.config.loop_num_passes if hasattr(model.config, "loop_num_passes") else "?")
    names = [(n, tuple(p.shape)) for n, p in model.named_parameters() if ".layers.6." in n]
    print("layer6 params:", json.dumps(names, indent=0)[:4000])
    lin = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)})
    rep["linear_leaf_names"] = lin
    print("linear leaves:", lin)
    print("experts impl:", getattr(model.config, "_experts_implementation", None))

    codes, code_ids = C.option_codes(tok)
    readout = C.TokenReadout(model, code_ids, trainable=False)

    def score_fn(m, b):
        return readout(C.last_hidden(m, b), b["omask"])

    # --- sanity: prompt text and the full-LM argmax at the readout position
    jb = C.jevbench_rows()
    e = C.encode(tok, jb[0], codes)
    print("PROMPT:\n" + tok.decode(e["ids"]))
    b = C.collate([e], tok.pad_token_id or 0)
    with torch.no_grad():
        h = C.last_hidden(model, b)
        full = C.find_lm_head(model)(h).float()
    top = torch.topk(full[0], 10)
    rep["top10_next"] = [(tok.decode([i]), round(float(v), 2)) for v, i in zip(top.values, top.indices)]
    print("top10 next tokens:", rep["top10_next"])

    # --- zero-shot JevBench public (identity + reversed), timing
    t1 = time.time()
    preds = C.predict(model, tok, jb, codes, score_fn, orders=("identity", "reversed"), batch_size=8)
    rep["jev_wall_s"] = time.time() - t1
    rep["zeroshot_jev_plain"] = C.metrics([{**p, "logits_by_order": p["logits_by_order"][:1]} for p in preds])
    rep["zeroshot_jev_tta2"] = C.metrics(preds)
    print("zero-shot JevBench:", rep["zeroshot_jev_plain"], rep["zeroshot_jev_tta2"], flush=True)
    dev = C.load_rows("dev")
    rng = np.random.default_rng(0)
    dev = [dev[i] for i in rng.choice(len(dev), a.dev_n, replace=False)]
    dpreds = C.predict(model, tok, dev, codes, score_fn, orders=("identity",), batch_size=8)
    rep["zeroshot_dev"] = C.metrics(dpreds)
    temps = C.fit_temps(dpreds)
    rep["zeroshot_jev_tta2_dev_temps"] = {**C.metrics(preds, temps), "temps": temps}
    print("zero-shot dev:", rep["zeroshot_dev"], rep["zeroshot_jev_tta2_dev_temps"], flush=True)
    rep["max_mem_infer_gb"] = torch.cuda.max_memory_allocated() / 1e9

    if not a.skip_train:
        # --- LoRA: attention/MLP-gate linears + expert stacks via target_parameters
        from peft import LoraConfig, get_peft_model
        torch.cuda.reset_peak_memory_stats()
        exp = sorted({n for n, p in model.named_parameters() if n.endswith("experts.gate_up_proj") or n.endswith("experts.down_proj")})
        rep["expert_param_examples"] = exp[:3]
        targets = [n for n in lin if n not in ("lm_head",)]
        try:
            cfg = LoraConfig(r=16, lora_alpha=32, target_modules=targets, target_parameters=["experts.gate_up_proj", "experts.down_proj"])
            pm = get_peft_model(model, cfg)
            rep["lora_experts"] = True
        except Exception as ex:   # noqa: BLE001
            print("expert LoRA failed:", repr(ex)[:500])
            rep["lora_experts"] = f"failed: {ex!r}"[:300]
            cfg = LoraConfig(r=16, lora_alpha=32, target_modules=targets)
            pm = get_peft_model(model, cfg)
        pm.print_trainable_parameters()
        pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        pm.enable_input_require_grads()
        ro = C.TokenReadout(model, code_ids, trainable=True)
        params = [p for p in pm.parameters() if p.requires_grad] + ro.parameters()
        opt = torch.optim.AdamW(params, lr=1e-4)
        train = C.load_rows("train9k9")
        steps = []
        for bs in (4, 8):
            for it in range(3):
                rows = [train[i] for i in rng.choice(len(train), bs, replace=False)]
                encs = [C.encode(tok, r, codes, "shuffle", rng) for r in rows]
                batch = C.collate(encs, tok.pad_token_id or 0)
                torch.cuda.synchronize(); ts = time.time()
                z = ro(C.last_hidden(pm, batch), batch["omask"])
                loss = torch.nn.functional.cross_entropy(z, batch["labels"])
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                steps.append({"bs": bs, "it": it, "s": time.time() - ts, "loss": float(loss), "seq": int(batch["ids"].shape[1])})
                print(steps[-1], flush=True)
        rep["train_steps"] = steps
        rep["max_mem_train_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(rep, open(f"{a.out}/smoke.json", "w"), indent=1, default=str)
    print("SMOKE", json.dumps({k: v for k, v in rep.items() if k not in ("linear_leaf_names",)}, default=str)[:3000])


if __name__ == "__main__":
    main()
