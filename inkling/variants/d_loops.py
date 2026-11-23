"""Variant D — fewer loop passes (adaptive-compute question).

Inkling-2-Mini runs decoder layers 6..17 (the "core") `loop_num_passes` times, 3 by default:
6 pre + 12 x passes + 6 post = 48 / 36 / 24 layer applications for 3 / 2 / 1 passes. The
TextModel forward reads `self.config.loop_num_passes` at call time; nothing built at construction
depends on it (only cache extension and output recording, both runtime), so a post-load override
is equivalent to a pre-load one.

Head: variant A's token readout unchanged (255 code rows of lm_head, trainable, softcapped,
masked softmax). The full-vocabulary lm_head is never called.

Run with the shared `--loop-passes N`. This module
  * prepare_model: prints the value as loaded (did the shared flag survive from_pretrained? the
    checkpoint's config.json carries loop_config.num_passes=3, which __post_init__ would re-apply
    if the config were rebuilt from a dict), then re-asserts N on the text model's config,
    model.config and any surviving loop_config dict;
  * build: counts decoder-layer calls in one real forward (hooks sit outside the gradient
    checkpoint, so one call per application) and aborts unless it equals 24 + 12 * (N - 1).
"""
from __future__ import annotations

import torch

from inkling import common as C
from inkling.variants.a_readout import Variant


def _set_passes(cfg, n: int):
    cfg.loop_num_passes = n
    lc = getattr(cfg, "loop_config", None)
    if isinstance(lc, dict) and "num_passes" in lc:
        lc["num_passes"] = n


def prepare_model(model, args):
    tm = C.text_model(model)
    loaded = tm.config.loop_num_passes
    lc = getattr(tm.config, "loop_config", None)
    print(f"[d_loops] as loaded: text_config.loop_num_passes={loaded}, model.config.loop_num_passes="
          f"{getattr(model.config, 'loop_num_passes', None)}, loop_config={lc}, requested --loop-passes={args.loop_passes}",
          flush=True)
    if args.loop_passes is not None:
        if loaded != args.loop_passes:
            print(f"[d_loops] WARNING shared --loop-passes did not survive load ({loaded} != {args.loop_passes}); "
                  f"re-asserting on the loaded config", flush=True)
        for cfg in {id(tm.config): tm.config, id(model.config): model.config}.values():
            _set_passes(cfg, args.loop_passes)
    return model


def count_layer_calls(model, tok) -> int:
    """Decoder-layer applications in one forward of a short prompt."""
    tm = C.text_model(model)
    n = [0]

    def hook(*_):
        n[0] += 1

    hooks = [layer.register_forward_hook(hook) for layer in tm.layers]
    ids = torch.tensor([tok.encode(C.HEAD + "<state>\nx\n</state>" + C.TAIL, add_special_tokens=False)],
                       device=next(tm.parameters()).device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            tm(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return n[0]


def build(model, tok, codes, code_ids, args):
    cfg = C.text_model(model).config
    P = cfg.loop_num_passes
    core = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    expected = cfg.num_hidden_layers + (P - 1) * core
    calls = count_layer_calls(model, tok)
    print(f"[d_loops] built: loop_num_passes={P}, core layers {cfg.loop_layer_index_start}..{cfg.loop_layer_index_end - 1}, "
          f"decoder layer applications per forward={calls} (expected {expected}; 3 passes = "
          f"{cfg.num_hidden_layers + 2 * core})", flush=True)
    if args.loop_passes is not None and P != args.loop_passes:
        raise SystemExit(f"[d_loops] loop_num_passes {P} != requested {args.loop_passes}")
    if calls != expected:
        raise SystemExit(f"[d_loops] layer applications {calls} != expected {expected}")
    return Variant(model, code_ids)
