"""Variant F: K learned "pause" positions between the question and the readout, on top of a base variant.

The remaining JevBench errors are near misses on multi-step arithmetic and date reasoning (the correct option is the
model's second choice in 23 of 30 errors). A decision-only model cannot write a chain of thought, but it can get extra
sequence positions to compute in. F inserts K copies of one reserved token (<|unused_200007|>) just before the model-turn tail
(--f-where before_tail, default; the decision is still read at the final <|content_text|>) or after it (--f-where end). The embedding of every pause position is a trainable vector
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
    ap.add_argument("--f-where", default="before_tail", choices=["before_tail", "end"],
                    help="before_tail: pauses go before <|end_message|><|message_model|><|content_text|>, so the readout "
                         "stays on the token the pretrained model answers at; end: after it (readout on the last pause)")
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
        self._grad_logged = 0

        def _log_grad(g):
            if self._grad_logged < 3:
                self._grad_logged += 1
                print(f"[f_pause] pause.grad norm {g.float().norm().item():.3e}", flush=True)
            return g
        self.pause.register_hook(_log_grad)
        self._ids = None
        base_encode = getattr(self.base, "encode", None) or C.encode
        tail_ids = tok.encode(C.TAIL, add_special_tokens=False)
        where = args.f_where
        assert self.pause_id is not None and self.pause_id != tok.unk_token_id, "pause token missing from vocab"

        def encode(tok_, row, codes_, order="identity", rng=None):
            e = base_encode(tok_, row, codes_, order, rng)
            e = dict(e)
            ids = list(e["ids"])
            if where == "end":
                e["ids"] = ids + [self.pause_id] * self.k
            else:
                assert ids[-len(tail_ids):] == tail_ids, "f_pause: prompt does not end with TAIL"
                e["ids"] = ids[:-len(tail_ids)] + [self.pause_id] * self.k + tail_ids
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
