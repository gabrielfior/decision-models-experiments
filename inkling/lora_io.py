"""Exact LoRA adapter loading for Inkling (PEFT's loader drops the `sconv.weight_proj` adapters)."""
from __future__ import annotations

import os
import re

import torch
from safetensors.torch import load_file


def load_adapter_exact(pm, adapter_dir: str, adapter_name: str = "default") -> int:
    """Copy every saved LoRA tensor into the PEFT model by explicit key mapping; raise if any is unmatched."""
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    params = dict(pm.named_parameters())
    n = 0
    missing = []
    for k, v in sd.items():
        t = re.sub(r"\.(lora_[AB])\.weight$", rf".\1.{adapter_name}.weight", k)
        t = re.sub(r"\.(lora_[AB])\.(?!" + adapter_name + r"\.)", rf".\1.{adapter_name}.", t) if t == k else t
        if t not in params:
            missing.append(k)
            continue
        with torch.no_grad():
            params[t].copy_(v.to(params[t].device, params[t].dtype))
        n += 1
    lora_params = [p for p in params if ".lora_" in p and f".{adapter_name}." in p]
    if missing or n != len(lora_params):
        raise RuntimeError(f"adapter load mismatch: copied {n}, model has {len(lora_params)}, unmatched {missing[:5]}")
    return n
