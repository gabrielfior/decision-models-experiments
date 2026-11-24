"""Variant E — option pointer head (Strands Decider v1 / our v1 design) on Inkling-2-Mini.

Same prompt and ids as common.encode. For each presented option we record `opt_pos`: the token that
covers the '\n' terminating its "<CODE>. key: desc" line (the line break after the last option is the
one before "</options>"), so the key has read the whole option and is the same token type ('\n') for
every option. Positions come from ONE tokenisation of the body with offsets, checked against
common.encode's ids, so cross-line BPE merges cannot misalign them. Absolute column = pad_left + opt_pos.

Head (no LM head at inference):
    q   = LN(h_last)           h = text model's last_hidden_state (normalised), last column
    k_j = LN(h_opt_j)          one shared LayerNorm
    z_j = <W_q q, W_k k_j> / sqrt(width)                     (pure pointer, default)
    z_j = pointer_j + readout_j                              (--e-hybrid; readout = TokenReadout on h_last,
                                                              255 option-code rows copied once at build)
masked with -inf beyond n options. In hybrid mode W_q starts at zero, so step 0 equals the zero-shot
token readout.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from inkling import common as C


def add_args(ap):
    ap.add_argument("--e-width", type=int, default=256, help="pointer projection width")
    ap.add_argument("--e-hybrid", action="store_true", help="score = pointer + trainable token readout")


# ----------------------------------------------------------------------------- encode
def _body_and_spans(tok, row: dict, codes: list[str], perm: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """The body string exactly as common.encode builds it, plus each option line's char span in it."""
    instr = C._trunc(tok, row["instructions"], C.MAX_INSTR_TOKENS)
    lines = []
    for slot, j in enumerate(perm):
        key, desc = row["options"][j]
        lines.append(C.option_line(row["qtype"], codes[slot], key, C._trunc(tok, desc, C.MAX_OPT_TOKENS) if desc else None))
    head = f'<question type="{row["qtype"]}">\n{C.TYPE_LINE[row["qtype"]]}\n{instr}\n<options>\n'
    spans, c = [], len(head)
    for ln in lines:
        spans.append((c, c + len(ln)))
        c += len(ln) + 1                      # the joining '\n' (or the '\n' before </options>)
    body = head + "\n".join(lines) + "\n</options>\nAnswer with the code of one option.\n</question>" + C.TAIL
    return body, spans


def encode(tok, row: dict, codes: list[str], order: str = "identity", rng=None) -> dict:
    e = C.encode(tok, row, codes, order, rng)          # draws the shuffle exactly once; reuse e["perm"]
    body, spans = _body_and_spans(tok, row, codes, e["perm"])
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    body_ids = list(enc["input_ids"])
    assert body_ids == e["ids"][e["prefix_len"]:], f"e_pointer: body re-tokenisation differs from common.encode ({row['id']})"
    offs = enc["offset_mapping"]
    pos, t = [], 0
    for _, end in spans:                               # end = index of the line's terminating '\n'
        while t + 1 < len(offs) and offs[t + 1][0] <= end:
            t += 1
        assert offs[t][0] <= end < max(offs[t][1], offs[t][0] + 1), f"e_pointer: no token covers line end ({row['id']})"
        pos.append(e["prefix_len"] + t)
    e["opt_pos"] = pos
    return e


# ----------------------------------------------------------------------------- head
class PointerHead(nn.Module):
    def __init__(self, d: int, width: int, zero_q: bool):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, width, bias=False)
        self.k = nn.Linear(d, width, bias=False)
        if zero_q:
            nn.init.zeros_(self.q.weight)
        self.scale = 1.0 / math.sqrt(width)

    def forward(self, h_last, h_opts):
        q = self.q(self.norm(h_last))                  # (B, w)
        k = self.k(self.norm(h_opts))                  # (B, K, w)
        return torch.einsum("bw,bkw->bk", q, k) * self.scale


def gather(model, batch):
    """(B, H) last-column state and (B, nmax, H) states at the option line ends, both float32."""
    tm = C.text_model(model)
    hs = tm(input_ids=batch["ids"], attention_mask=batch["attn"], position_ids=batch["pos"], use_cache=False).last_hidden_state
    B, L = batch["ids"].shape
    nmax = batch["omask"].shape[1]
    pos = torch.zeros((B, nmax), dtype=torch.long)
    for b, e in enumerate(batch["encs"]):
        pos[b, : e["n"]] = torch.tensor(e["opt_pos"], dtype=torch.long)          # right padding: no offset
    pos = pos.to(hs.device)
    h_opts = hs[torch.arange(B, device=hs.device)[:, None], pos]
    return C.take_last(hs, batch).float(), h_opts.float()


class Variant:
    def __init__(self, model, code_ids, width: int, hybrid: bool):
        tm = C.text_model(model)
        d = tm.config.hidden_size
        dev = next(tm.parameters()).device
        with torch.random.fork_rng(devices=[]):   # seed-independent head init, so seed soups can average heads
            torch.manual_seed(20261124)
            self.head = PointerHead(d, width, zero_q=hybrid)
        self.head = self.head.to(device=dev, dtype=torch.float32)
        self.readout = C.TokenReadout(model, code_ids, trainable=True) if hybrid else None

    encode = staticmethod(encode)

    def score(self, model, batch):
        h_last, h_opts = gather(model, batch)
        z = self.head(h_last, h_opts)
        if self.readout is not None:
            z = z + self.readout(h_last, batch["omask"])
        return z.masked_fill(~batch["omask"], float("-inf"))

    def parameters(self):
        return list(self.head.parameters()) + (self.readout.parameters() if self.readout is not None else [])

    def state_dict(self):
        sd = {"head": {k: v.detach().cpu() for k, v in self.head.state_dict().items()}}
        if self.readout is not None:
            sd["readout"] = self.readout.state_dict()
        return sd

    def load_state_dict(self, sd):
        self.head.load_state_dict(sd["head"])
        if self.readout is not None and "readout" in sd:
            self.readout.load_state_dict(sd["readout"])


def build(model, tok, codes, code_ids, args):
    return Variant(model, code_ids, getattr(args, "e_width", 256), getattr(args, "e_hybrid", False))
