"""Variant A — Strands Decider v2 token readout.

The LM head is replaced by a trainable (255, H) matrix initialised from the lm_head rows of the
option-code tokens (A, B, ...). Logits at the last prompt position = softcap(h @ W^T), masked to the
question's options; softmax over those is the decision. Causal attention, all 3 loop passes.
"""
from inkling import common as C


class Variant:
    def __init__(self, model, code_ids):
        self.readout = C.TokenReadout(model, code_ids, trainable=True)

    def score(self, model, batch):
        return self.readout(C.last_hidden(model, batch), batch["omask"])

    def parameters(self):
        return self.readout.parameters()

    def state_dict(self):
        return self.readout.state_dict()

    def load_state_dict(self, sd):
        self.readout.load_state_dict(sd)


def build(model, tok, codes, code_ids, args):
    return Variant(model, code_ids)
