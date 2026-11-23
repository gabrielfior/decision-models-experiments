"""Where does training memory go? Peak per phase + profiler top ops by CUDA memory."""
import argparse, json, time
import numpy as np, torch
from inkling import common as C
from inkling.train import attach_lora

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--gc", type=int, default=1)
a = ap.parse_args()
tok, model = C.load_model()
for p in model.parameters(): p.requires_grad_(False)
pm = attach_lora(model, 16, experts=False)
if a.gc:
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
pm.enable_input_require_grads()
tm = C.text_model(pm)
print("gc flags:", getattr(tm, "gradient_checkpointing", None), sum(getattr(l, "gradient_checkpointing", False) for l in tm.layers))
codes, code_ids = C.option_codes(tok)
ro = C.TokenReadout(pm, code_ids, trainable=True)
train = C.load_rows("train9k9")
encs = [C.encode(tok, r, codes) for r in train[:2]]
batch = C.collate(encs, 0)
print("seq", batch["ids"].shape)
base = torch.cuda.memory_allocated()
def gb(x): return round(x / 1e9, 2)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    C.last_hidden(pm, batch)
print("nograd fwd peak extra", gb(torch.cuda.max_memory_allocated() - base))
torch.cuda.reset_peak_memory_stats()
h = C.last_hidden(pm, batch)
print("grad fwd: held", gb(torch.cuda.memory_allocated() - base), "peak extra", gb(torch.cuda.max_memory_allocated() - base))
loss = ro(h, batch["omask"]).logsumexp(-1).sum()
loss.backward()
print("bwd peak extra", gb(torch.cuda.max_memory_allocated() - base))
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as prof:
    h = C.last_hidden(pm, batch); ro(h, batch["omask"]).logsumexp(-1).sum().backward()
print(prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_memory_usage", row_limit=25, max_name_column_width=50, max_shapes_column_width=80))
