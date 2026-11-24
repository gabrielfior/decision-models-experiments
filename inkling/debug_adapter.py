import argparse, json, os, collections
import torch
from safetensors import safe_open
from inkling import common as C
from inkling.train import attach_lora
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", required=True); a = ap.parse_args()
f = safe_open(os.path.join(a.run, "lora", "adapter_model.safetensors"), "pt")
keys = list(f.keys())
print("saved keys", len(keys), "sconv:", sum("sconv" in k for k in keys), "experts:", sum("experts" in k for k in keys))
print("saved sconv examples:", [k for k in keys if "sconv" in k][:6])
print(json.load(open(os.path.join(a.run, "lora", "adapter_config.json"))))
tok, model = C.load_model()
for p in model.parameters(): p.requires_grad_(False)
pm = attach_lora(model, 64, experts=True)
names = [n for n, p in pm.named_parameters() if p.requires_grad]
print("trainable lora params", len(names), "sconv:", sum("sconv" in n for n in names))
print("fresh sconv examples:", [n for n in names if "sconv" in n][:6])
# which module objects are shared (same id under two names)?
seen = collections.defaultdict(list)
for n, m in pm.named_modules(remove_duplicate=False):
    seen[id(m)].append(n)
dups = [v for v in seen.values() if len(v) > 1 and any("weight_proj" in x for x in v)]
print("shared weight_proj modules:", dups[:4])
# merge exactness per layer type on random input
from peft.tuners.lora import ParamWrapper
import peft
n_checked = 0
for n, m in pm.named_modules():
    if isinstance(m, ParamWrapper) and n_checked < 1:
        print("ParamWrapper", n, type(m.base_layer).__name__, m.parameter_name if hasattr(m, "parameter_name") else "")
        n_checked += 1
