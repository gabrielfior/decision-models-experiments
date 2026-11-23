"""Variant B — token readout (as in A) + prefix-bidirectional attention (Strands Decider v2).

The prompt prefix (chat header + "<state>...</state>\\n", i.e. columns [pad_left, prefix_end) of a
collated batch) is encoded with bidirectional attention: every prefix token attends to every other
prefix token, never to the question. Question tokens attend causally to the whole prefix and to the
question before them (optionally bidirectionally within the question, --b-question-bidir). The
decision is read at the last token with the trainable option-code readout of variant A.

Masks are built per batch and handed to Inkling2LoopTextModel.forward as the dict it accepts:
    full_attention     (B, 1, L, L) additive, dtype of the embeddings: 0 = attend, finfo.min = blocked
    sliding_attention  same, causal part limited to q - k < sliding_window_size (1024); inside the
                       bidirectional block the window is dropped, as in Strands (--b-keep-window keeps
                       a symmetric |q - k| < W window there instead)
    linear_attention   the 2D padding mask (None without padding): zeroes pad states before the convs
This is exactly what transformers' eager create_causal_mask / create_sliding_window_causal_mask /
create_recurrent_attention_mask produce for the causal case; with the block disabled
(prefix_end := pad_left) the same builder must reproduce them bit for bit (checked by --b-selftest).

Caveats of bidirectional attention in Inkling (see b_prefix_bidir.md):
  * Inkling2LoopRelativePositionBias gives bias 0 to keys with negative distance (future keys) and to
    distances >= rel_extent. The model has no RoPE, so inside the block a future key at any distance
    looks like a "far" key to the positional bias; only content and the causal convs carry order.
  * The k/v short convolutions (kernel 4) and the post-attention / post-MLP convolutions are causal.
    They stay causal: a forward-attended key carries its own backward-local context, and nothing can
    flow from question to state through them.
  * Inkling2LoopLogScale scales queries by 1 + 0.1 * log(max((pos + 1) / 8192, 1)); rows are at most
    2560 tokens, so it is identically 1 here and the extra visible keys do not interact with it.
"""
from __future__ import annotations

import json
import os

from inkling import common as C


def add_args(ap):
    ap.add_argument("--b-selftest", action="store_true",
                    help="before training/eval: check the mask path against the stock causal masks and logits")
    ap.add_argument("--b-question-bidir", action="store_true",
                    help="question tokens also attend bidirectionally within the question")
    ap.add_argument("--b-keep-window", action="store_true",
                    help="keep a symmetric sliding window inside the bidirectional blocks (default: drop it)")


def build_masks(tm, batch, enabled: bool = True, question_bidir: bool = False, keep_window: bool = False) -> dict:
    """Attention-mask dict for Inkling2LoopTextModel. enabled=False -> prefix length 0 (plain causal)."""
    import torch
    attn = batch["attn"]
    B, L = attn.shape
    dev = attn.device
    dtype = tm.embed_tokens.weight.dtype
    W = int(tm.config.sliding_window_size)
    idx = torch.arange(L, device=dev)
    qi, ki = idx[:, None], idx[None, :]
    causal = (ki <= qi)[None]                                     # (1, L, L)
    window = (ki > qi - W)[None]                                  # stock sliding overlay
    keyok = attn.bool()[:, None, :]                               # (B, 1, L) padding on the key axis
    start = batch["pad_left"][:, None]
    end = (batch["prefix_end"] if enabled else batch["pad_left"])[:, None]
    inblock = (idx[None] >= start) & (idx[None] < end)            # (B, L)
    block = inblock[:, :, None] & inblock[:, None, :]             # (B, L, L)
    if enabled and question_bidir:
        inq = (idx[None] >= end) & attn.bool()
        block = block | (inq[:, :, None] & inq[:, None, :])
    sblock = block & ((qi - ki).abs() < W)[None] if keep_window else block
    full = (causal | block) & keyok
    sliding = ((causal & window) | sblock) & keyok
    zero = torch.zeros((), device=dev, dtype=dtype)
    neg = torch.finfo(dtype).min
    return {
        "full_attention": torch.where(full[:, None], zero, neg),
        "sliding_attention": torch.where(sliding[:, None], zero, neg),
        "linear_attention": None if bool(attn.all()) else attn.contiguous(),
    }


class Variant:
    def __init__(self, model, code_ids, args):
        self.readout = C.TokenReadout(model, code_ids, trainable=True)
        self.question_bidir = bool(getattr(args, "b_question_bidir", False))
        self.keep_window = bool(getattr(args, "b_keep_window", False))

    def masks(self, model, batch, enabled: bool = True):
        return build_masks(C.text_model(model), batch, enabled, self.question_bidir, self.keep_window)

    def score(self, model, batch):
        return self.readout(C.last_hidden(model, batch, attention_mask=self.masks(model, batch)), batch["omask"])

    def parameters(self):
        return self.readout.parameters()

    def state_dict(self):
        return self.readout.state_dict()

    def load_state_dict(self, sd):
        self.readout.load_state_dict(sd)


# ----------------------------------------------------------------------------- self-test
def selftest(model, tok, codes, variant, out_dir: str | None = None, n_scan: int = 400) -> dict:
    """1) prefix length 0 through build_masks == stock eager masks (torch.equal) and logits (max abs diff
    <= 1e-3, next to a default-vs-default noise floor), on a left-padded batch with a row longer than
    the sliding window; 2) with the block on: perturbing a question token leaves every prefix position's
    hidden state unchanged, perturbing a mid-state token changes earlier prefix positions (bidirectional
    is live). Raises SystemExit on failure; writes b_selftest.json into out_dir."""
    import torch
    from transformers.masking_utils import (create_causal_mask, create_recurrent_attention_mask,
                                            create_sliding_window_causal_mask)
    tm = C.text_model(model)
    dev = next(tm.parameters()).device
    W = int(tm.config.sliding_window_size)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    was_training = model.training
    model.eval()
    rep, fails = {"sliding_window": W}, []

    rows = C.load_rows("dev")[:n_scan]
    encs = sorted((C.encode(tok, r, codes) for r in rows), key=lambda e: len(e["ids"]))
    pick = [encs[0], encs[len(encs) // 2], encs[-2], encs[-1]]
    lens = [len(e["ids"]) for e in pick]
    rep["batch_lens"], rep["batch_prefix_lens"] = lens, [e["prefix_len"] for e in pick]
    if max(lens) <= W or min(lens) == max(lens):
        fails.append(f"self-test batch must be left-padded and contain a row longer than the window: {lens}")
    batch = C.collate(pick, pad, dev)
    L = batch["ids"].shape[1]
    om = batch["omask"]

    def logits(m):
        return variant.readout(C.last_hidden(model, batch, attention_mask=m), om)

    with torch.no_grad():
        # 1a) masks
        kw = dict(config=tm.config, inputs_embeds=tm.embed_tokens(batch["ids"]), attention_mask=batch["attn"],
                  cache=None, position_ids=torch.arange(L, device=dev)[None])
        ref = {"full_attention": create_causal_mask(**kw), "sliding_attention": create_sliding_window_causal_mask(**kw),
               "linear_attention": create_recurrent_attention_mask(**kw)}
        off = variant.masks(model, batch, enabled=False)
        for k in ("full_attention", "sliding_attention"):
            ok = ref[k] is not None and ref[k].dtype == off[k].dtype and torch.equal(ref[k], off[k])
            rep[f"mask_equal_{k}"] = bool(ok)
            if not ok:
                fails.append(f"{k} mask differs from the stock eager mask")
        lin_ok = (ref["linear_attention"] is None and off["linear_attention"] is None) or (
            ref["linear_attention"] is not None and off["linear_attention"] is not None
            and torch.equal(ref["linear_attention"], off["linear_attention"]))
        rep["mask_equal_linear_attention"] = bool(lin_ok)
        if not lin_ok:
            fails.append("linear_attention mask differs")
        rep["mask_dtype"], rep["mask_shape"] = str(off["full_attention"].dtype), list(off["full_attention"].shape)
        # the window term is exercised: sliding != full for the long row
        rep["window_active"] = bool((ref["sliding_attention"] != ref["full_attention"]).any())
        if not rep["window_active"]:
            fails.append("sliding window not exercised by the self-test batch")

        # 1b) logits: default path vs mask path with prefix length 0
        z_def = logits(None)
        z_def2 = logits(None)
        z_off = logits(off)
        z_on = logits(variant.masks(model, batch, enabled=True))
        d = lambda a, b: float((a.float() - b.float())[om].abs().max())  # noqa: E731
        rep["logit_diff_default_vs_default"] = d(z_def, z_def2)
        rep["logit_diff_prefix0_vs_default"] = d(z_off, z_def)
        rep["logit_diff_bidir_vs_default"] = d(z_on, z_def)
        rep["argmax_default"] = z_def.argmax(-1).tolist()
        rep["argmax_bidir"] = z_on.argmax(-1).tolist()
        if rep["logit_diff_prefix0_vs_default"] > 1e-3:
            fails.append(f"prefix-0 mask path does not reproduce default logits: {rep['logit_diff_prefix0_vs_default']}")

        # 2) leakage / liveness on one unpadded row
        e = pick[1]
        P = e["prefix_len"]
        alt = tok.encode(" zebra", add_special_tokens=False)[0]

        def perturbed(pos):
            ids = list(e["ids"])
            ids[pos] = alt if ids[pos] != alt else alt + 1
            return {**e, "ids": ids}

        p_q, p_s = P + 8, P // 2
        single = {"orig": C.collate([e], pad, dev), "q": C.collate([perturbed(p_q)], pad, dev),
                  "s": C.collate([perturbed(p_s)], pad, dev)}

        def hid(b, bidir):
            m = variant.masks(model, b, enabled=True) if bidir else b["attn"]
            return tm(input_ids=b["ids"], attention_mask=m, use_cache=False).last_hidden_state[0].float()

        for mode in ("causal", "bidir"):
            h0, hq, hs = (hid(single[k], mode == "bidir") for k in ("orig", "q", "s"))
            rep[f"{mode}_prefix_change_when_question_perturbed"] = float((hq[:P] - h0[:P]).abs().max())
            rep[f"{mode}_question_change_when_question_perturbed"] = float((hq[p_q:] - h0[p_q:]).abs().max())
            rep[f"{mode}_earlier_prefix_change_when_state_perturbed"] = float((hs[:p_s] - h0[:p_s]).abs().max())
        leak, floor = rep["bidir_prefix_change_when_question_perturbed"], rep["causal_prefix_change_when_question_perturbed"]
        if leak > 3 * floor + 1e-3:
            fails.append(f"question leaks into the prefix: {leak} (causal floor {floor})")
        live, lfloor = rep["bidir_earlier_prefix_change_when_state_perturbed"], rep["causal_earlier_prefix_change_when_state_perturbed"]
        if live < 10 * lfloor + 1e-2:
            fails.append(f"bidirectional block not live: {live} (causal floor {lfloor})")

    if was_training:
        model.train()
    rep["fails"] = fails
    rep["ok"] = not fails
    print("B_SELFTEST " + json.dumps(rep), flush=True)
    if out_dir:
        with open(os.path.join(out_dir, "b_selftest.json"), "w") as f:
            json.dump(rep, f, indent=1)
    if fails:
        raise SystemExit("b_prefix_bidir self-test FAILED: " + "; ".join(fails))
    return rep


def build(model, tok, codes, code_ids, args):
    v = Variant(model, code_ids, args)
    if getattr(args, "b_selftest", False):
        selftest(model, tok, codes, v, getattr(args, "out", None))
    return v
