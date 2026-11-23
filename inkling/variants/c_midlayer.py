"""Variant C: intermediate-layer readout with the layers above the read point cut off.

Inkling-2-Mini runs 48 layer applications per forward: pre-loop layers 0-5, the loop core 6-17
three times (messages between passes), then post-loop layers 18-23, then `final_input` (a learned
block-attention residual over the block states) and `norm`. Between layers `hidden_states` is only
the partial sum of the current 6-layer block; the full representation at any depth is
`final_input(block_states, hidden_states)`. So the read point keeps `final_input` + `norm` and only
drops depth:

  * `--post-keep k` deletes post-loop layers 18+k..23 from `layers`. The stock forward then runs an
    empty (or shorter) post-loop and applies final_input + norm to the state it reached, which is
    exactly "read the intermediate state". k=0 reads right after the loop core's last pass
    (cut (i), 42 of 48 layer applications); k=6 is the uncut model (control, = variant A).
  * cut (ii), reading after the 2nd loop pass, is `--post-keep 0` plus the shared
    `--loop-passes 2` flag (30 of 48 applications).

  * `--last-pass-layers n` (opt-in, needs --post-keep 0) stops the LAST loop pass after its first n
    loop layers. The loop layers are shared across passes, so nothing can be deleted; instead the
    text model's forward is replaced (instance attribute, see `_forward_last_pass_cut`) by a no-cache
    copy of the stock forward that ends the last pass early and reads final_input + norm there.
    n=6 reads after layer 11 of pass 3 (36 of 48 applications). Unlike reading after pass 2, whose
    output the full model only consumes as messages, this state is one the full model consumes as a
    block state.

The readout is a TokenReadout (255 x H) initialised from the lm_head rows of the option-code tokens.
After it is built, the vocabulary head is replaced by a stub that raises, so the model cannot emit
free text; the deleted layers are gone from memory and from LoRA. The final block-mixing query
(`final_input.query`, 2,304 floats) now mixes a different set of entries than it was trained on: 4 at
--post-keep 0, or 5 at --post-keep 3 with the last one a half-finished block. With
`--train-mix 1` it is unfrozen and trains in the LoRA parameter group (lr --lr). A trainable norm
gain would add nothing: a diagonal scale before a trainable W folds into W.
"""
import sys
import types

import torch

from inkling import common as C


def add_args(ap):
    ap.add_argument("--post-keep", type=int, default=0,
                    help="post-loop layers (18..23) kept above the loop core; 0 = read right after the last loop pass")
    ap.add_argument("--last-pass-layers", type=int, default=0,
                    help="opt-in: run only the first n loop layers in the last loop pass and read there "
                         "(needs --post-keep 0); 0 = full last pass")
    ap.add_argument("--train-mix", type=int, default=1,
                    help="1 = unfreeze final_input.query (block-mixing query at the read point), trained with LoRA")


def layer_applications(cfg, post_keep: int, last_pass_layers: int = 0) -> int:
    loop = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    last = last_pass_layers or loop
    return cfg.loop_layer_index_start + (cfg.loop_num_passes - 1) * loop + last + post_keep


def _forward_last_pass_cut(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                           use_cache=None, cache=None, **kwargs):
    """Stock Inkling2LoopTextModel.forward (transformers 5.24.0) without the KV cache, with the last loop
    pass stopped after `self._c_last_pass_layers` loop layers and no post-loop layers."""
    if use_cache or cache is not None:
        raise ValueError("variant C cut forward has no KV cache")
    M = sys.modules[type(self).__module__]
    cfg = self.config
    emb = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    if position_ids is None:
        position_ids = torch.arange(emb.shape[1], device=emb.device).unsqueeze(0)
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": attention_mask, "cache": None,
          "position_ids": position_ids}
    masks = {"full_attention": M.create_causal_mask(**mk),
             "sliding_attention": M.create_sliding_window_causal_mask(**mk),
             "linear_attention": M.create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": M.get_relative_distance(emb, None, is_sliding=False),
           "sliding_attention": M.get_relative_distance(emb, None, is_sliding=True)}

    def run(layer, h, bs, *messages):
        out = layer(h, bs, *messages, attention_mask=masks[layer.attention_type],
                    relative_distance=rel[layer.attention_type], conv_mask=masks["linear_attention"],
                    cache=None, position_ids=position_ids, **kwargs)
        if layer.is_block_boundary:
            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
        return out, bs

    s, e, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
    h, bs = emb, emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1])
    for layer in self.layers[:s]:
        h, bs = run(layer, h, bs)
    pre_h, pre_bs = h, bs
    n_pre = bs.shape[-2]
    for p in range(passes):
        loop = self.layers[s:e] if p < passes - 1 else self.layers[s:s + self._c_last_pass_layers]
        if p == 0:
            for layer in loop:
                h, bs = run(layer, h, bs)
        else:
            prev_bs, prev_h = bs[..., n_pre + 1:, :], h        # +1 skips the block appended at layer s
            h, bs = pre_h, pre_bs
            for i, layer in enumerate(loop):
                h, bs = run(layer, h, bs, self.message_input(prev_bs, prev_h, i))
    assert len(self.layers) == e, "post-loop layers must be cut (--post-keep 0)"
    h = self.norm(self.final_input(bs, h)[0]).to(emb.dtype)
    return M.MoeModelOutputWithPast(last_hidden_state=h)


def prepare_model(model, args):
    """Cut the decoder stack above the read point (runs before LoRA, so cut layers get no adapters)."""
    tm = C.text_model(model)
    cfg = tm.config
    n_post = cfg.num_hidden_layers - cfg.loop_layer_index_end
    n_loop = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    if not 0 <= args.post_keep <= n_post:
        raise ValueError(f"--post-keep must be in [0, {n_post}]")
    if not 0 <= args.last_pass_layers <= n_loop or (args.last_pass_layers and args.post_keep):
        raise ValueError(f"--last-pass-layers must be in [0, {n_loop}] and needs --post-keep 0")
    keep = cfg.loop_layer_index_end + args.post_keep
    n_before = sum(p.numel() for p in model.parameters())
    del tm.layers[keep:]
    torch.cuda.empty_cache()
    n_after = sum(p.numel() for p in model.parameters())
    if args.last_pass_layers:
        tm._c_last_pass_layers = args.last_pass_layers
        tm.forward = types.MethodType(_forward_last_pass_cut, tm)
    print(f"[c_midlayer] kept layers 0..{keep - 1} ({len(tm.layers)} modules), loop passes {cfg.loop_num_passes}, "
          f"last pass layers {args.last_pass_layers or n_loop}, "
          f"layer applications {layer_applications(cfg, args.post_keep, args.last_pass_layers)}/48, "
          f"params {n_before / 1e9:.2f}B -> {n_after / 1e9:.2f}B", flush=True)
    return model


class _NoVocabHead(torch.nn.Module):
    """Stands in for lm_head: the decision model has no vocabulary projection and cannot generate."""

    def forward(self, *a, **k):
        raise RuntimeError("variant C has no vocabulary head")


def drop_vocab_head(model):
    n = 0
    for m in list(model.modules()):
        if "lm_head" in m._modules and not isinstance(m._modules["lm_head"], _NoVocabHead):
            m._modules["lm_head"] = _NoVocabHead()
            n += 1
    torch.cuda.empty_cache()
    left = [name for name, _ in model.named_parameters() if "lm_head" in name]
    assert n == 1 and not left, (n, left)
    print(f"[c_midlayer] vocab head removed; params now {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B",
          flush=True)


class Variant:
    def __init__(self, model, code_ids, train_mix: bool):
        self.readout = C.TokenReadout(model, code_ids, trainable=True)   # lm_head rows used as init only
        drop_vocab_head(model)
        self.mix = C.text_model(model).final_input.query
        if train_mix:
            # requires_grad is set after train.py froze the base and attached LoRA, and before it collects
            # trainable params, so the query joins the LoRA group. It is not returned by parameters()
            # (that would put it in two optimiser groups).
            self.mix.requires_grad_(True)

    def score(self, model, batch):
        return self.readout(C.last_hidden(model, batch), batch["omask"])

    def parameters(self):
        return self.readout.parameters()

    def state_dict(self):
        return {**self.readout.state_dict(), "final_input_query": self.mix.detach().cpu()}

    def load_state_dict(self, sd):
        self.readout.load_state_dict(sd)
        if "final_input_query" in sd:
            self.mix.data.copy_(sd["final_input_query"].to(self.mix.device))


def build(model, tok, codes, code_ids, args):
    return Variant(model, code_ids, train_mix=bool(args.train_mix) and not args.zero_shot)
