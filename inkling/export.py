"""Export a DECISION-ONLY Inkling decider: no vocabulary head, no MTP head, no generate().

    python inkling/export.py --out /vol/runs/export-x --runs /vol/runs/r1,/vol/runs/r2 [--verify]

The variant and its flags are read from each run's metrics.json (all runs must share them).

Export:
  1. load Inkling, apply the variant's prepare_model (e.g. variant C deletes layers above its read point);
  2. weight soup of the runs' LoRA adapters: W0 + mean_i(delta_i), exact (each adapter is merged in turn
     with its scaling multiplied by 1/k; a LoRA delta does not depend on the base weights);
  3. build the variant on the merged model and load the AVERAGED head state (heads must share their init:
     A/C init from lm_head rows, E's pointer head uses a fixed seed); temperatures = geometric mean;
  4. save the decoder state dict WITHOUT lm_head (the 200,058 x 2304 vocabulary projection) plus the head.
     The artefact cannot produce vocabulary logits, so it cannot generate text.

DecisionOnlyInkling (below) loads the artefact: decoder + head only, returns option probabilities.
"""
from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
import types

import numpy as np
import torch

from inkling import common as C


def run_args(run: str) -> dict:
    return json.load(open(os.path.join(run, "metrics.json")))["args"]


def soup_and_merge(model, runs: list[str], rank: int, experts: bool):
    """W0 + mean_i(delta_i): attach a fresh LoRA, copy run i's tensors in exactly (PEFT's own loader drops the
    sconv.weight_proj adapters), scale by 1/k and merge; repeat. A LoRA delta does not depend on the base
    weights, so sequential merging is exact up to bf16 rounding."""
    from inkling.lora_io import load_adapter_exact
    from inkling.train import attach_lora
    k = len(runs)
    for r in runs:
        for p in model.parameters():
            p.requires_grad_(False)
        pm = attach_lora(model, rank, experts=experts)
        n = load_adapter_exact(pm, os.path.join(r, "lora"))
        m_scaled = 0
        for m in pm.modules():
            if hasattr(m, "scale_layer") and hasattr(m, "scaling") and m.scaling:
                m.scale_layer(1.0 / k)
                m_scaled += 1
        print(f"merging {r} ({n} tensors copied, {m_scaled} lora layers scaled by 1/{k})", flush=True)
        model = pm.merge_and_unload()
    return model


def average_state(sds):
    if isinstance(sds[0], dict):
        return {k: average_state([sd[k] for sd in sds]) for k in sds[0]}
    return torch.stack([t.float() for t in sds]).mean(0)


def head_kind(variant: str) -> str:
    return "pointer" if variant.startswith("e_") else "readout"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--verify", action="store_true", help="re-score dev (first 300 rows) + JevBench with the artefact")
    a = ap.parse_args(argv)
    runs = a.runs.split(",")
    args = [run_args(r) for r in runs]
    keys = ("variant", "loop_passes", "post_keep", "last_pass_layers", "e_width", "e_hybrid", "rank", "no_expert_lora")
    for ar in args[1:]:
        assert all(ar.get(k) == args[0].get(k) for k in keys), "runs must share variant flags"
        assert bool(ar.get("hints")) == bool(args[0].get("hints")), "runs must share --hints (runs before it had none)"
    va = types.SimpleNamespace(**{**args[0], "zero_shot": False})
    vmod = importlib.import_module(f"inkling.variants.{va.variant}")

    tok, model = C.load_model(loop_passes=va.loop_passes)
    if hasattr(vmod, "prepare_model"):
        model = vmod.prepare_model(model, va) or model
    model = soup_and_merge(model, runs, va.rank, experts=not va.no_expert_lora)
    codes, code_ids = C.option_codes(tok)
    variant = vmod.build(model, tok, codes, code_ids, va)
    variant.load_state_dict(average_state([torch.load(os.path.join(r, "head.pt"), map_location="cpu") for r in runs]))
    temps_list = [json.load(open(os.path.join(r, "metrics.json")))["temps"] for r in runs]
    temps = {t: float(np.exp(np.mean([np.log(tt[t]) for tt in temps_list if t in tt]))) for t in temps_list[0]}

    tm = C.text_model(model)
    sd = {k: v.detach().to("cpu").contiguous() for k, v in tm.state_dict().items()}
    assert not [k for k in sd if "lm_head" in k]
    os.makedirs(a.out, exist_ok=True)
    from safetensors.torch import save_file
    save_file(sd, os.path.join(a.out, "decoder.safetensors"))
    tm.config.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    head = variant.state_dict()
    torch.save(head, os.path.join(a.out, "decider_head.pt"))
    meta = {"decision_only": True, "variant": va.variant, "head_kind": head_kind(va.variant), "runs": runs, "temps": temps,
            "loop_passes": va.loop_passes, "n_layers_kept": len(tm.layers), "e_width": getattr(va, "e_width", None),
            "e_hybrid": bool(getattr(va, "e_hybrid", False)), "hints": bool(getattr(va, "hints", False)),
            "n_params_decoder_b": sum(v.numel() for v in sd.values()) / 1e9,
            "note": "No vocabulary head is saved; the artefact returns option probabilities only."}
    json.dump(meta, open(os.path.join(a.out, "decider.json"), "w"), indent=1)
    print("EXPORT", json.dumps(meta))

    if a.verify:
        ref = {"dev": None, "jev": None}
        if len(runs) == 1:                       # single-run export must reproduce the run's own logits
            pr = json.load(open(os.path.join(runs[0], "preds.json")))
            ref = {s: {p["id"]: p["logits_by_order"][0] for p in pr[s]} for s in ("dev", "jev")}
        del model, variant, tm
        torch.cuda.empty_cache()
        d = DecisionOnlyInkling(a.out)
        from inkling import jev_official as J
        jev = C.jevbench_rows()
        jp = C.predict(d, d.tok, jev, d.codes, lambda m, b: m.logits(b), orders=("identity", "reversed"), encode_fn=d.encode)
        plain = [{**p, "logits_by_order": p["logits_by_order"][:1]} for p in jp]
        from inkling.train import family_acc
        sel = {}
        dv = C.load_rows("dev")
        dv = [dv[i] for i in np.random.default_rng(123).choice(len(dv), min(1000, len(dv)), replace=False)]  # = train.py dev
        for split, rows in (("dev", dv), ("harddev", C.load_rows("harddev"))):
            sp = C.predict(d, d.tok, rows, d.codes, lambda m, b: m.logits(b), orders=("identity",), encode_fn=d.encode)
            sel[f"{split}_plain"] = C.metrics(sp, d.temps)
            sel[f"{split}_by_family"] = family_acc(rows, sp, d.temps)
            sel[f"{split}_preds"] = [{**p, "logits_by_order": [(pp, np.asarray(z).tolist()) for pp, z in p["logits_by_order"]]} for p in sp]
        json.dump({k: v for k, v in sel.items() if k.endswith("_preds")}, open(os.path.join(a.out, "preds_sel.json"), "w"))
        rep = {**{k: v for k, v in sel.items() if not k.endswith("_preds")},
               "jev_official_plain": J.official_score(jev, plain, d.temps, a.out, "export-plain"),
               "jev_official_tta2": J.official_score(jev, jp, d.temps, a.out, "export-tta2", port=8898),
               "has_lm_head": any("lm_head" in n for n, _ in d.decoder.named_parameters())}
        if ref["jev"]:
            diffs = [float(np.max(np.abs(np.array(p["logits_by_order"][0][1]) - np.array(ref["jev"][p["id"]][1]))))
                     for p in jp if p["id"] in ref["jev"]]
            rep["max_abs_logit_diff_vs_run"] = max(diffs)
            rep["mean_abs_logit_diff_vs_run"] = float(np.mean(diffs))
        json.dump(rep, open(os.path.join(a.out, "verify.json"), "w"), indent=1, default=str)
        print("VERIFY", json.dumps({k: (v.get("n_correct") if isinstance(v, dict) else v) for k, v in rep.items()}))


class DecisionOnlyInkling:
    """Loads an exported artefact: Inkling text decoder (no LM head) + decision head. No generate()."""

    def __init__(self, path: str, device: str = "cuda", loop_passes: int | None = None):
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoTokenizer, Inkling2LoopTextModel
        meta = json.load(open(os.path.join(path, "decider.json")))
        self.meta, self.temps = meta, meta["temps"]
        self.tok = AutoTokenizer.from_pretrained(path)
        cfg = AutoConfig.from_pretrained(path)
        cfg._attn_implementation = "eager"
        if loop_passes or meta.get("loop_passes"):
            cfg.loop_num_passes = loop_passes or meta["loop_passes"]   # loop_passes: inference-time override
        with torch.device("meta"):
            dec = Inkling2LoopTextModel(cfg)
        del dec.layers[meta["n_layers_kept"]:]
        sd = load_file(os.path.join(path, "decoder.safetensors"))
        dec.load_state_dict(sd, strict=True, assign=True)
        self.decoder = dec.to(device=device).eval()     # keep saved dtypes (router / residual queries are fp32)
        # buffers created on meta that are not in the state dict would be unusable; fail loudly
        assert not any(t.is_meta for t in list(self.decoder.parameters()) + list(self.decoder.buffers()))
        self.codes, _ = C.option_codes(self.tok)
        head = torch.load(os.path.join(path, "decider_head.pt"), map_location=device)
        self.kind = meta["head_kind"]
        self.softcap = float(getattr(cfg, "final_logit_softcapping", 30.0) or 0)
        if self.kind == "readout":
            self.W = head["W"].to(device).float()
            self.encode = C.encode
        else:
            from inkling.variants import e_pointer as E
            self.ph = E.PointerHead(cfg.hidden_size, meta["e_width"], zero_q=meta["e_hybrid"]).to(device).float()
            self.ph.load_state_dict(head["head"])
            self.ph.eval()
            self.W = head["readout"]["W"].to(device).float() if "readout" in head else None
            self.encode = E.encode
        # an artefact trained with --hints encodes with the <computed> block; bound here, not via the global C.HINTS
        self.encode = functools.partial(self.encode, hints=bool(meta.get("hints", False)))
        self.layers = self.decoder.layers      # so common.text_model() resolves to the decoder

    def _readout(self, h, omask):
        z = h.float() @ self.W[: omask.shape[1]].T
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        return z

    @torch.no_grad()
    def logits(self, batch):
        hs = self.decoder(input_ids=batch["ids"], attention_mask=batch["attn"], position_ids=batch["pos"], use_cache=False).last_hidden_state
        omask = batch["omask"]
        if self.kind == "readout":
            z = self._readout(C.take_last(hs, batch), omask)
        else:
            B, L = batch["ids"].shape
            pos = torch.zeros((B, omask.shape[1]), dtype=torch.long)
            for b, e in enumerate(batch["encs"]):
                pos[b, : e["n"]] = torch.tensor(e["opt_pos"])
            pos = pos.to(hs.device)
            h_opts = hs[torch.arange(B, device=hs.device)[:, None], pos].float()
            h_last = C.take_last(hs, batch)
            z = self.ph(h_last.float(), h_opts)
            if self.W is not None:
                z = z + self._readout(h_last, omask)
        return z.masked_fill(~omask, float("-inf"))

    def decide(self, state, question: dict) -> dict:
        import serve as S
        row = C.P.question_to_row(state, question)
        e = self.encode(self.tok, row, self.codes)
        z = self.logits(C.collate([e], self.tok.pad_token_id or 0))[0, : row["n_options"]].float().cpu().numpy()
        p = C.canon(C.softmax_t(z, self.temps.get(row["qtype"], 1.0)), e["perm"])
        return S.build_answer(row["qtype"], row["options"], p)


if __name__ == "__main__":
    main()
