import argparse, json, os, types, importlib
import numpy as np, torch
from inkling import common as C, export as X
from inkling.train import attach_lora
from inkling.lora_io import load_adapter_exact
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", required=True); a = ap.parse_args()
va = types.SimpleNamespace(**{**X.run_args(a.run), "zero_shot": False})
vmod = importlib.import_module(f"inkling.variants.{va.variant}")
tok, model = C.load_model(loop_passes=va.loop_passes)
if hasattr(vmod, "prepare_model"): model = vmod.prepare_model(model, va) or model
for p in model.parameters(): p.requires_grad_(False)
pm = attach_lora(model, va.rank, experts=not va.no_expert_lora)
print("copied", load_adapter_exact(pm, os.path.join(a.run, "lora")))
pm.eval()
codes, code_ids = C.option_codes(tok)
var = vmod.build(pm, tok, codes, code_ids, va); var.load_state_dict(torch.load(os.path.join(a.run, "head.pt")))
rows = C.jevbench_rows()[:24]
enc = getattr(var, "encode", None)
def run(): return [np.array(p["logits_by_order"][0][1]) for p in C.predict(pm, tok, rows, codes, var.score, encode_fn=enc)]
ref = {p["id"]: np.array(p["logits_by_order"][0][1]) for p in json.load(open(os.path.join(a.run, "preds.json")))["jev"]}
R = [ref[r["id"]] for r in rows]
u = run(); print("exact-loaded unmerged vs run preds: max", max(np.abs(x - y).max() for x, y in zip(u, R)))
u2 = run(); print("repeat run vs first run (determinism):", max(np.abs(x - y).max() for x, y in zip(u2, u)))
u3 = run(); print("third run vs first:", max(np.abs(x - y).max() for x, y in zip(u3, u)))
# per-row batch-size effect: batch 1
def run1(): return [np.array(p["logits_by_order"][0][1]) for p in C.predict(pm, tok, rows, codes, var.score, encode_fn=enc, batch_size=1)]
b1 = run1(); print("batch1 vs batch8:", max(np.abs(x - y).max() for x, y in zip(b1, u)))
b1b = run1(); print("batch1 repeat:", max(np.abs(x - y).max() for x, y in zip(b1b, b1)))
w = [p for n, p in pm.named_parameters() if n.endswith("experts.base_layer.gate_up_proj") or n.endswith("experts.gate_up_proj")]
print("expert base param names sample:", [n for n, p in pm.named_parameters() if "experts" in n and "lora" not in n][:3])
from peft.tuners.lora import ParamWrapper
lin = [m for m in pm.modules() if hasattr(m, "merge") and hasattr(m, "lora_A") and not isinstance(m, ParamWrapper) and len(m.lora_A)]
pw = [m for m in pm.modules() if isinstance(m, ParamWrapper)]
for m in lin: m.merge()
m1 = run(); print("after merging Linear lora:", max(np.abs(x - y).max() for x, y in zip(m1, u)))
for m in pw: m.merge()
m2 = run(); print("after merging ParamWrapper (experts):", max(np.abs(x - y).max() for x, y in zip(m2, u)))
# manual expert delta check on one module
m = pw[0]
print("ParamWrapper attrs:", [x for x in dir(m) if "delta" in x or "param" in x.lower()][:20])
