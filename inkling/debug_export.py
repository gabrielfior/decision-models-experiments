"""Where does the exported model diverge from the trained run? unmerged LoRA vs merged vs reloaded."""
import argparse, json, os, types, importlib
import numpy as np, torch
from inkling import common as C
from inkling import export as X
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", required=True); ap.add_argument("--export", required=True)
a = ap.parse_args()
va = types.SimpleNamespace(**{**X.run_args(a.run), "zero_shot": False})
vmod = importlib.import_module(f"inkling.variants.{va.variant}")
tok, model = C.load_model(loop_passes=va.loop_passes)
if hasattr(vmod, "prepare_model"): model = vmod.prepare_model(model, va) or model
codes, code_ids = C.option_codes(tok)
rows = C.jevbench_rows()[:24]
from peft import PeftModel
pm = PeftModel.from_pretrained(model, os.path.join(a.run, "lora"))
pm.eval()
var = vmod.build(pm, tok, codes, code_ids, va); var.load_state_dict(torch.load(os.path.join(a.run, "head.pt")))
def run(m, fn, enc):
    return [np.array(p["logits_by_order"][0][1]) for p in C.predict(m, tok, rows, codes, fn, encode_fn=enc)]
enc = getattr(var, "encode", None)
ref = {p["id"]: np.array(p["logits_by_order"][0][1]) for p in json.load(open(os.path.join(a.run, "preds.json")))["jev"]}
R = [ref[r["id"]] for r in rows]
u = run(pm, var.score, enc)
print("unmerged vs run preds:", max(np.abs(x - y).max() for x, y in zip(u, R)))
# which lora layers exist, by kind
kinds = {}
for n, m in pm.named_modules():
    if hasattr(m, "lora_A") and len(getattr(m, "lora_A", {})):
        kinds[type(m).__name__] = kinds.get(type(m).__name__, 0) + 1
print("lora layer types:", kinds)
merged = pm.merge_and_unload()
mm = run(merged, var.score, enc)
print("merged-in-memory vs unmerged:", max(np.abs(x - y).max() for x, y in zip(mm, u)))
d = X.DecisionOnlyInkling(a.export)
rl = [np.array(p["logits_by_order"][0][1]) for p in C.predict(d, d.tok, rows, d.codes, lambda m, b: m.logits(b), encode_fn=d.encode)]
print("reloaded vs merged:", max(np.abs(x - y).max() for x, y in zip(rl, mm)))
sd_mem = C.text_model(merged).state_dict(); sd_ld = d.decoder.state_dict()
bad = [(k, float((sd_mem[k].float().cpu() - sd_ld[k].float().cpu()).abs().max())) for k in sd_mem if k in sd_ld and sd_mem[k].shape == sd_ld[k].shape and not torch.equal(sd_mem[k].cpu(), sd_ld[k].cpu())]
print("param mismatches mem vs loaded:", len(bad), bad[:10])
print("dtype mem vs loaded:", {str(v.dtype) for v in sd_mem.values()}, {str(v.dtype) for v in sd_ld.values()})
print("missing in loaded:", [k for k in sd_mem if k not in sd_ld][:10])
