"""Shared harness for decision models on thinkingmachines/Inkling-2-Mini.

One prompt, one data loader, one readout API and one scorer, so that the architecture variants
(inkling/variants/*.py) differ only in what they override: the head, the attention mask or the
loop configuration.

Prompt (Strands-v2-style "state / question / options" inside Inkling's chat template):

    <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
    <|message_user|><|content_text|><state>
    ...state...
    </state>
    <question type="choice">
    Select exactly one option.
    ...instructions...
    <options>
    A. key: description
    B. ...
    </options>
    [<computed> ... </computed>]          only with hints on (HINTS / encode(hints=True)), see inkling/hints.py
    Answer with the code of one option.
    </question><|end_message|><|message_model|><|content_text|>

The decision is read at the LAST token (<|content_text|> of the model turn): the model would
emit the option code next. Option codes are spreadsheet-style (A..Z, AA.., skipping the two
codes the tokenizer splits), each a single token, so a decision is one forward pass.
`prefix_len` (tokens up to and including "</state>\n") is recorded for prefix-bidirectional
attention (variant B).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import prepare as P  # noqa: E402  (rows, splits, scoring helpers from the earlier sessions)

MODEL_ID = os.environ.get("INKLING_ID", "thinkingmachines/Inkling-2-Mini")
MAX_STATE_TOKENS = 6000       # JevBench hard long_policy states reach ~3.8k tokens (was 1024: truncated 37 items)
MAX_INSTR_TOKENS = 512
MAX_OPT_TOKENS = 48          # per option description
MAX_ROW_TOKENS = 7168
HINTS = False                # computed-hints block in the prompt (inkling/hints.py); train.py --hints sets this
HINTS_MAX_TOKENS = 400       # hard cap on that block

HEAD = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
TAIL = "<|end_message|><|message_model|><|content_text|>"
TYPE_LINE = {"choice": "Select exactly one option.",
             "noul": "Answer yes or no.",
             "score": "Select the one level that best applies."}


def spreadsheet_code(i: int) -> str:
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def option_codes(tok, n: int = 255) -> tuple[list[str], list[int]]:
    """First n spreadsheet codes that are a single token in this tokenizer (Inkling splits BZ and FZ)."""
    codes, ids, i = [], [], 0
    while len(codes) < n:
        c = spreadsheet_code(i)
        enc = tok.encode(c, add_special_tokens=False)
        if len(enc) == 1:
            codes.append(c)
            ids.append(enc[0])
        i += 1
    return codes, ids


def _trunc(tok, text: str, n: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    return text if len(ids) <= n else tok.decode(ids[:n]) + " …"


def option_line(qtype: str, code: str, key: str, desc: str | None) -> str:
    if qtype == "score":
        return f"{code}. level {key}" + (f": {desc}" if desc else "")
    return f"{code}. {key}" + (f": {desc}" if desc else "")


def perm_for(row: dict, order: str = "identity", rng=None) -> list[int]:
    """Presented order of options. Choice options are permuted; noul/score keep their order."""
    n = row["n_options"]
    perm = list(range(n))
    if row["qtype"] != "choice":
        return perm
    if order == "shuffle":
        perm = [int(i) for i in (rng or np.random.default_rng()).permutation(n)]
    elif order == "reversed":
        perm = perm[::-1]
    elif order.startswith("shift:"):
        k = int(order.split(":")[1]) % n
        perm = perm[k:] + perm[:k]
    return perm


def hints_block(tok, row: dict) -> str:
    """inkling/hints.py's <computed> block for the row, at most HINTS_MAX_TOKENS tokens (whole lines are dropped by
    asking for a smaller budget; never cut mid-line, so </computed> always closes it). "" when nothing applies."""
    from inkling.hints import TARGET_TOKENS, compute_hints
    budget = TARGET_TOKENS
    for _ in range(8):
        h = compute_hints(row, budget)
        if not h or len(tok.encode(h, add_special_tokens=False)) <= HINTS_MAX_TOKENS:
            return h
        budget = budget * 3 // 4
    return ""


def build_body(tok, row: dict, codes: list[str], perm: list[int], hints: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """The question body (everything after </state>) and each option line's char span in it. The hints block, when
    on, sits between the instructions and <options>, so every option token (where E's pointer head reads) can attend
    to it; the spans are computed after it, so they stay exact."""
    instr = _trunc(tok, row["instructions"], MAX_INSTR_TOKENS)
    lines = []
    for slot, j in enumerate(perm):
        key, desc = row["options"][j]
        lines.append(option_line(row["qtype"], codes[slot], key, _trunc(tok, desc, MAX_OPT_TOKENS) if desc else None))
    hb = hints_block(tok, row) if hints else ""
    head = f'<question type="{row["qtype"]}">\n{TYPE_LINE[row["qtype"]]}\n{instr}\n' + (hb + "\n" if hb else "") + "<options>\n"
    spans, c = [], len(head)
    for ln in lines:
        spans.append((c, c + len(ln)))
        c += len(ln) + 1                      # the joining '\n' (or the '\n' before </options>)
    body = (head + "\n".join(lines) + "\n</options>\n"
            + "Answer with the code of one option.\n</question>" + TAIL)
    return body, spans


def encode(tok, row: dict, codes: list[str], order: str = "identity", rng=None, hints: bool | None = None) -> dict:
    """Token ids of one row + the label in presented order + prefix_len (state block length).
    hints=None follows the module switch HINTS (train.py --hints); an explicit bool overrides it."""
    perm = perm_for(row, order, rng)
    state = _trunc(tok, row["state"], MAX_STATE_TOKENS)
    prefix = HEAD + "<state>\n" + state + "\n</state>\n"
    body, _ = build_body(tok, row, codes, perm, HINTS if hints is None else hints)
    pre_ids = tok.encode(prefix, add_special_tokens=False)
    body_ids = tok.encode(body, add_special_tokens=False)
    if len(pre_ids) + len(body_ids) > MAX_ROW_TOKENS:      # long option lists: shrink the state
        keep = max(64, MAX_ROW_TOKENS - len(body_ids))
        pre_ids = pre_ids[:keep]
    ids = pre_ids + body_ids
    label = None if row["label"] is None else perm.index(row["label"])
    return {"ids": ids, "prefix_len": len(pre_ids), "label": label, "n": row["n_options"], "perm": perm,
            "qtype": row["qtype"], "id": row["id"]}


def collate(encs: list[dict], pad_id: int, device: str = "cuda"):
    """RIGHT-pad. Inkling's short convolutions / recurrent controllers run over pad tokens, so left padding
    changed a row's logits by up to 3 depending on its batch. With right padding a causal model never sees
    the pads before the readout; each row is read at its own last real token (batch["last"])."""
    import torch
    L = max(len(e["ids"]) for e in encs)
    ids = torch.full((len(encs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(encs), L), dtype=torch.long)
    for b, e in enumerate(encs):
        ids[b, : len(e["ids"])] = torch.tensor(e["ids"])
        attn[b, : len(e["ids"])] = 1
    nmax = max(e["n"] for e in encs)
    omask = torch.zeros((len(encs), nmax), dtype=torch.bool)
    for b, e in enumerate(encs):
        omask[b, : e["n"]] = True
    labels = torch.tensor([(-100 if e["label"] is None else e["label"]) for e in encs])
    pos = torch.arange(L).unsqueeze(0).expand(len(encs), L).contiguous()
    last = torch.tensor([len(e["ids"]) - 1 for e in encs])
    pad_left = torch.zeros(len(encs), dtype=torch.long)          # kept for variants that use it (always 0 now)
    prefix_end = torch.tensor([e["prefix_len"] for e in encs])
    return {"ids": ids.to(device), "attn": attn.to(device), "omask": omask.to(device), "labels": labels.to(device),
            "pad_left": pad_left.to(device), "prefix_end": prefix_end.to(device), "nmax": nmax, "encs": encs,
            "pos": pos.to(device), "last": last.to(device)}


def take_last(hs, batch):
    """(B, L, H) -> (B, H) at each row's last real token."""
    import torch
    return hs[torch.arange(hs.shape[0], device=hs.device), batch["last"]]


# ----------------------------------------------------------------------------- data
OPEN_DATA = ROOT / "data" / "open"          # built by inkling/build_open_data.py (variant-independent)
SYNTH_DATA = ROOT / "data" / "synth"        # code-labelled reasoning rows, built by inkling/build_synth_data.py


def load_rows(split: str) -> list[dict]:
    """'train9k9' = train + held-out families (the 171 recipe); 'dev' = the committed 2,000-row dev split;
    'open' = openly licensed extra rows (data/open/train.jsonl, same row layout)."""
    if split == "train9k9":
        return P.load_split("train") + P.load_split("heldout")
    if split in ("open", "synth", "harddev", "distill", "distill_dev"):
        p = {"open": OPEN_DATA / "train.jsonl", "synth": SYNTH_DATA / "train.jsonl",
             "harddev": ROOT / "data" / "harddev" / "train.jsonl",   # held-out synthetic rows (seed 20261125), selection only
             "distill": ROOT / "data" / "distill" / "train.jsonl",   # DeepSeek-written, teacher-labelled rows
             "distill_dev": ROOT / "data" / "distill" / "dev.jsonl"}[split]
        return [json.loads(l) for l in open(p)] if p.exists() else []
    return P.load_split(split)


def jevbench_rows() -> list[dict]:
    rows = []
    for f in ("original", "easy", "hard"):
        for line in open(ROOT / "jevbench" / "datasets" / "public" / f"{f}.jsonl"):
            t = json.loads(line)
            r = P.question_to_row(t["state"], t["question"], rid=t["id"])
            keys = [k for k, _ in r["options"]]
            exp = t["expected"]
            r["label"] = keys.index(str(exp)) if str(exp) in keys else None
            r["split"] = f
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- model
def load_model(model_id: str = MODEL_ID, loop_passes: int | None = None, attn_impl: str = "eager"):
    """Text-only Inkling (vision tower not loaded), bf16, experts dequantised at load."""
    import torch
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    tcfg = getattr(cfg, "text_config", cfg)
    if loop_passes is not None:
        tcfg.loop_num_passes = loop_passes
    kw = dict(dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn_impl)
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(model_id, config=tcfg, experts_implementation="grouped_mm", **kw)
    except TypeError:
        model = Inkling2LoopForCausalLM.from_pretrained(model_id, config=tcfg, **kw)
    return tok, model


def text_model(model):
    """The decoder stack (returns normalised last hidden states, what lm_head consumes)."""
    m = model
    for attr in ("base_model", "model"):        # peft wrapper -> CausalLM -> TextModel
        while hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    return m


def last_hidden(model, batch, attention_mask=None):
    """(B, H) normalised hidden state at the readout position (each row's last real token)."""
    tm = text_model(model)
    out = tm(input_ids=batch["ids"], attention_mask=batch["attn"] if attention_mask is None else attention_mask,
             position_ids=batch["pos"], use_cache=False)
    return take_last(out.last_hidden_state, batch)


def find_lm_head(model):
    for n, m in model.named_modules():
        if n.split(".")[-1] == "lm_head":
            return m
    raise ValueError("no lm_head")


class TokenReadout:
    """Strands v2 readout: rows of lm_head for the option codes, trainable, softcapped, masked softmax."""

    def __init__(self, model, code_ids: list[int], trainable: bool = True):
        import torch
        lm = find_lm_head(model)
        W = lm.weight.detach()[torch.tensor(code_ids, device=lm.weight.device)].float().clone()
        self.W = torch.nn.Parameter(W, requires_grad=trainable)
        cfg = model.config
        self.softcap = float(getattr(getattr(cfg, "text_config", cfg), "final_logit_softcapping", 30.0) or 0)

    def parameters(self):
        return [self.W]

    def __call__(self, h, omask):
        import torch
        z = h.float() @ self.W[: omask.shape[1]].T
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        return z.masked_fill(~omask, float("-inf"))

    def state_dict(self):
        return {"W": self.W.detach().cpu()}

    def load_state_dict(self, sd):
        self.W.data.copy_(sd["W"].to(self.W.device))


# ----------------------------------------------------------------------------- scoring
def softmax_t(z: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def canon(p: np.ndarray, perm: list[int]) -> np.ndarray:
    out = np.empty_like(p)
    out[np.asarray(perm)] = p
    return out


def metrics(preds: list[dict], temps: dict | None = None) -> dict:
    """preds: [{qtype, label (canonical), logits_by_order: [(perm, logits)]}]. Accuracy, n_correct, Brier
    (sum over options of (p - onehot)^2, the JevBench definition), per type."""
    temps = temps or {}
    acc, brier, by = [], [], {}
    for p in preds:
        if p["label"] is None:
            continue
        T = temps.get(p["qtype"], 1.0)
        prob = np.mean([canon(softmax_t(z, T), perm) for perm, z in p["logits_by_order"]], axis=0)
        onehot = np.zeros_like(prob); onehot[p["label"]] = 1
        ok = int(np.argmax(prob) == p["label"])
        acc.append(ok); brier.append(float(((prob - onehot) ** 2).sum()))
        by.setdefault(p["qtype"], []).append(ok)
    n = len(acc)
    return {"n": n, "n_correct": int(sum(acc)), "acc": float(np.mean(acc)) if n else 0.0,
            "brier": float(np.mean(brier)) if n else 0.0,
            "by_type": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}}


def fit_temps(preds: list[dict]) -> dict:
    """Per-question-type temperature minimising NLL on the given (dev) predictions."""
    out = {}
    for qt in ("noul", "choice", "score"):
        ps = [p for p in preds if p["qtype"] == qt and p["label"] is not None]
        if not ps:
            continue
        best = (1e9, 1.0)
        for lt in np.linspace(math.log(0.05), math.log(20), 300):
            T = math.exp(lt)
            nll = -np.mean([math.log(max(1e-12, np.mean([canon(softmax_t(z, T), perm) for perm, z in p["logits_by_order"]], axis=0)[p["label"]])) for p in ps])
            best = min(best, (nll, T))
        out[qt] = best[1]
    return out


def predict(model, tok, rows, codes, score_fn, orders=("identity",), batch_size: int = 8, device: str = "cuda",
            encode_fn=None, max_tokens: int = 8192) -> list[dict]:
    """score_fn(model, batch) -> (B, nmax) logits. Returns preds for metrics()/fit_temps()."""
    import torch
    preds = [{"id": r["id"], "qtype": r["qtype"], "label": r["label"], "logits_by_order": []} for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for order in orders:
        encs = [(encode_fn or encode)(tok, r, codes, order) for r in rows]
        idx = sorted(range(len(encs)), key=lambda i: len(encs[i]["ids"]))
        groups, cur = [], []
        for i in idx:                      # token budget: long rows (eager attention is O(L^2)) go in small batches
            if cur and (len(cur) >= batch_size or (len(cur) + 1) * len(encs[i]["ids"]) > max_tokens):
                groups.append(cur); cur = []
            cur.append(i)
        if cur:
            groups.append(cur)
        for g in groups:
            chunk = [encs[i] for i in g]
            batch = collate(chunk, pad, device)
            with torch.no_grad():
                z = score_fn(model, batch).float().cpu().numpy()
            for k, i in enumerate(g):
                if row_order_applies(rows[i], order):
                    preds[i]["logits_by_order"].append((encs[i]["perm"], z[k, : encs[i]["n"]]))
    return preds


def row_order_applies(row: dict, order: str) -> bool:
    return order == "identity" or row["qtype"] == "choice"
