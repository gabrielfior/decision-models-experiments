"""Export a DECISION-ONLY Inkling decider: no vocabulary head, no MTP head, no generate().

    python inkling/export.py --out /vol/runs/export-x --runs /vol/runs/r1,/vol/runs/r2,... --variant a_readout

- Each run dir needs lora/ (train.py --save-adapter), head.pt and metrics.json (temps).
- Several runs = weight soup: the LoRA DELTAS (B·A) are averaged exactly (peft "cat" combination with
  weights 1/k), as Strands v2 averages three seeds; readout matrices and temperatures are averaged too.
- The merged decoder is saved WITHOUT lm_head (the 200,058 x 2304 vocabulary projection), so the
  artefact cannot produce token logits over the vocabulary, hence cannot generate text. Only the
  (255, 2304) option-code readout ships, in decider_head.pt.
- `DecisionOnlyInkling` (below) is the loader: text decoder + readout + temperatures, one method
  `decide(state, question) -> probabilities`. It never constructs an LM head.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from inkling import common as C


def soup_and_merge(model, runs: list[str]):
    """W0 + mean_i(delta_i): merge each adapter in turn with its scaling multiplied by 1/k. A LoRA delta
    (scaling * B @ A) does not depend on the base weights, so sequential merging is exact."""
    from peft import PeftModel
    k = len(runs)
    for r in runs:
        pm = PeftModel.from_pretrained(model, os.path.join(r, "lora"))
        n = 0
        for m in pm.modules():
            if hasattr(m, "scale_layer") and hasattr(m, "scaling") and m.scaling:
                m.scale_layer(1.0 / k)
                n += 1
        print(f"merging {r} ({n} lora layers scaled by 1/{k})", flush=True)
        model = pm.merge_and_unload()
    return model


def strip_vocab_head(model):
    """Remove the vocabulary projection so no token logits can ever be produced."""
    if hasattr(model, "lm_head"):
        del model.lm_head
    model.lm_head = None
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", required=True, help="comma-separated run dirs")
    ap.add_argument("--variant", default="a_readout")
    ap.add_argument("--loop-passes", type=int, default=None)
    ap.add_argument("--verify", action="store_true", help="re-score JevBench with the exported artefact")
    a = ap.parse_args(argv)
    runs = a.runs.split(",")
    tok, model = C.load_model(loop_passes=a.loop_passes)
    heads = [torch.load(os.path.join(r, "head.pt"), map_location="cpu") for r in runs]
    temps_list = [json.load(open(os.path.join(r, "metrics.json")))["temps"] for r in runs]
    merged = soup_and_merge(model, runs)
    head = {k: torch.stack([h[k].float() for h in heads]).mean(0) for k in heads[0]}
    temps = {t: float(np.exp(np.mean([np.log(tt[t]) for tt in temps_list if t in tt]))) for t in temps_list[0]}
    text = C.text_model(merged)
    os.makedirs(a.out, exist_ok=True)
    text.save_pretrained(os.path.join(a.out, "decoder"), safe_serialization=True)   # TextModel only: no lm_head inside
    tok.save_pretrained(os.path.join(a.out, "decoder"))
    torch.save(head, os.path.join(a.out, "decider_head.pt"))
    meta = {"decision_only": True, "variant": a.variant, "runs": runs, "temps": temps, "loop_passes": a.loop_passes,
            "readout_rows": int(next(iter(head.values())).shape[0]),
            "note": "No vocabulary head is saved; the artefact returns option probabilities only."}
    json.dump(meta, open(os.path.join(a.out, "decider.json"), "w"), indent=1)
    keys = [k for k in text.state_dict() if "lm_head" in k]
    print("export done; lm_head keys in decoder:", keys)
    assert not keys
    if a.verify:
        del merged, model
        torch.cuda.empty_cache()
        d = DecisionOnlyInkling(a.out)
        from inkling import jev_official as J
        jev = C.jevbench_rows()
        preds = C.predict(d, d.tok, jev, d.codes, lambda m, b: m.logits(b), orders=("identity", "reversed"))
        plain = [{**p, "logits_by_order": p["logits_by_order"][:1]} for p in preds]
        rep = {"jev_official_plain": J.official_score(jev, plain, d.temps, a.out, "export-plain"),
               "jev_official_tta2": J.official_score(jev, preds, d.temps, a.out, "export-tta2", port=8898),
               "has_lm_head": any("lm_head" in n for n, _ in d.decoder.named_parameters())}
        json.dump(rep, open(os.path.join(a.out, "verify.json"), "w"), indent=1, default=str)
        print("VERIFY", json.dumps({k: (v.get("n_correct") if isinstance(v, dict) else v) for k, v in rep.items()}))


class DecisionOnlyInkling:
    """Loader for the exported artefact. Has no LM head and no generate(); returns option logits only."""

    def __init__(self, path: str, device: str = "cuda"):
        from transformers import AutoTokenizer, Inkling2LoopTextModel
        meta = json.load(open(os.path.join(path, "decider.json")))
        self.temps = meta["temps"]
        self.tok = AutoTokenizer.from_pretrained(os.path.join(path, "decoder"))
        self.decoder = Inkling2LoopTextModel.from_pretrained(os.path.join(path, "decoder"), dtype=torch.bfloat16,
                                                             device_map=device, attn_implementation="eager").eval()
        self.codes, _ = C.option_codes(self.tok)
        head = torch.load(os.path.join(path, "decider_head.pt"), map_location=device)
        self.W = head["W"].to(device)
        self.softcap = float(getattr(self.decoder.config, "final_logit_softcapping", 30.0) or 0)

    @torch.no_grad()
    def logits(self, batch):
        h = self.decoder(input_ids=batch["ids"], attention_mask=batch["attn"], use_cache=False).last_hidden_state[:, -1]
        z = h.float() @ self.W[: batch["omask"].shape[1]].T
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        return z.masked_fill(~batch["omask"], float("-inf"))

    def decide(self, state, question: dict) -> dict:
        import serve as S
        row = C.P.question_to_row(state, question)
        e = C.encode(self.tok, row, self.codes)
        z = self.logits(C.collate([e], self.tok.pad_token_id or 0))[0, : row["n_options"]].float().cpu().numpy()
        p = C.canon(C.softmax_t(z, self.temps.get(row["qtype"], 1.0)), e["perm"])
        return S.build_answer(row["qtype"], row["options"], p)


if __name__ == "__main__":
    main()
