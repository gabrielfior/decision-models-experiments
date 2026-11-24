"""Variant F: K learned "pause" positions between the question and the readout, on top of a base variant.

The remaining JevBench errors are near misses on multi-step arithmetic and date reasoning (the correct option is the
model's second choice in 23 of 30 errors). A decision-only model cannot write a chain of thought, but it can get extra
sequence positions to compute in. F appends K copies of one reserved token (<|unused_200007|>) after the prompt tail
and reads the decision at the last of them. The embedding of every pause position is a trainable vector
(K x H, initialised from the embedding of the newline token plus small noise per slot), injected by a forward hook
on embed_tokens, so the pause positions are not tied to the untrained reserved-token row. The rest of the model,
the LoRA and the readout come from the base variant (--f-base a_readout | c_midlayer | e_pointer).

The pause vectors are part of the head state (exported with it). They carry no vocabulary meaning and add no
generation path: the artefact still only returns option probabilities.
"""
from __future__ import annotations

import importlib

import torch

from inkling import common as C

PAUSE_TOKEN = "<|unused_200007|>"


def add_args(ap):
    ap.add_argument("--f-base", default="a_readout", help="base variant whose head/readout is used")
    ap.add_argument("--f-k", type=int, default=16, help="number of pause positions")
    a0, _ = ap.parse_known_args()
    base = importlib.import_module(f"inkling.variants.{a0.f_base}")
    if hasattr(base, "add_args"):
        base.add_args(ap)


def _base(args):
    return importlib.import_module(f"inkling.variants.{args.f_base}")


def prepare_model(model, args):
    b = _base(args)
    return b.prepare_model(model, args) if hasattr(b, "prepare_model") else model


class Variant:
    def __init__(self, model, tok, codes, code_ids, args):
        self.base = _base(args).build(model, tok, codes, code_ids, args)
        self.k = args.f_k
        self.pause_id = tok.convert_tokens_to_ids(PAUSE_TOKEN)
        tm = C.text_model(model)
        emb = tm.embed_tokens
        nl = tok.encode("\n", add_special_tokens=False)[0]
        g = torch.Generator().manual_seed(20261124)
        base_vec = emb.weight[nl].detach().float().cpu()
        init = base_vec.unsqueeze(0).repeat(self.k, 1) + 0.02 * base_vec.std() * torch.randn(self.k, base_vec.numel(), generator=g)
        self.pause = torch.nn.Parameter(init.to(emb.weight.device))
        self._hook = emb.register_forward_hook(self._inject)
        self._ids = None
        base_encode = getattr(self.base, "encode", None) or C.encode

        def encode(tok_, row, codes_, order="identity", rng=None):
            e = base_encode(tok_, row, codes_, order, rng)
            e = dict(e)
            e["ids"] = list(e["ids"]) + [self.pause_id] * self.k
            return e
        self.encode = encode

    def _inject(self, module, inputs, out):
        ids = inputs[0]
        m = ids == self.pause_id
        if not m.any():
            return out
        # slot index of each pause position within its row: 0..k-1
        slot = torch.cumsum(m.long(), dim=1) - 1
        vec = self.pause.to(out.dtype)[slot.clamp(min=0, max=self.k - 1)]
        return torch.where(m.unsqueeze(-1), vec, out)

    def score(self, model, batch):
        return self.base.score(model, batch)

    def parameters(self):
        return [*self.base.parameters(), self.pause]

    def state_dict(self):
        return {"base": self.base.state_dict(), "pause": self.pause.detach().cpu()}

    def load_state_dict(self, sd):
        self.base.load_state_dict(sd["base"])
        with torch.no_grad():
            self.pause.copy_(sd["pause"].to(self.pause.device))


def build(model, tok, codes, code_ids, args):
    return Variant(model, tok, codes, code_ids, args)
