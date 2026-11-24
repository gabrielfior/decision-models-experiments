"""inkling/build_distill_data.py -- seeds and final assembly of the DeepSeek teacher-distillation rows (data/distill/).

    # 1. seeds (author-call jobs), drawn in code; the dev/train split is fixed here, before any generation
    uv run --no-project --with numpy --with transformers==5.24.0 python inkling/build_distill_data.py seeds \
        --out data/distill/runs/pilot1/jobs.jsonl --train 40 --dev 10 --offset 0
    # 2. generation on Modal: inkling/distill_modal.py::generate (author pass + 3 solver passes per item)
    # 3. assemble rows from one or more runs (filters, contamination gate, split files, manifest, logs)
    uv run --no-project --with numpy --with transformers==5.24.0 python inkling/build_distill_data.py finalize \
        --runs data/distill/runs/pilot1 data/distill/runs/full1

Row layout = data/synth rows ("id","group","family","qtype","state","instructions","options","label","n_options"),
plus "teacher_probs" (solver vote distribution, add-0.25 smoothed, aligned with options) and, for probability items
whose author gave consistent exact probabilities, "gold_probs". A row is kept only when the solver majority (>= 2 of 3
independent thinking-mode samples, none of which saw the author's answer) equals the author's intended answer.

Filters at assembly: Inkling-tokenizer limits (state <= 5,800, instructions <= 512, each option description <= 48),
the contamination Gate of inkling/build_open_data.py (lowercased whitespace 8-grams shared with JevBench public items
or the committed dev split, plus its normalised / short-state extras; same use as build_synth_data.py), duplicate
states, and train rows that near-duplicate a dev row (>= 30 % of their state 8-grams occur in dev states).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inkling.distill_pipeline import FAMILY_DESC, STATE_FORMATS, SUBTOPICS  # noqa: E402

OUT = ROOT / "data" / "distill"
LOGDIR = ROOT / "hillclimb" / "jevbench" / "distill"
FAMILY_SHARE = {"temporal_numeric": 0.25, "judge": 0.15, "multi_hop": 0.15, "long_policy": 0.20, "probability": 0.07,
                "tradeoff": 0.08, "ambiguous": 0.05, "adversarial": 0.05}
QTYPE_MIX = {"temporal_numeric": {"choice": 0.7, "noul": 0.2, "score": 0.1}, "judge": {"noul": 1.0},     # overall ~62/28/10
             "multi_hop": {"choice": 0.8, "noul": 0.08, "score": 0.12}, "long_policy": {"choice": 0.6, "noul": 0.15, "score": 0.25},
             "probability": {"choice": 0.8, "noul": 0.2}, "tradeoff": {"choice": 0.85, "noul": 0.1, "score": 0.05},
             "ambiguous": {"choice": 1.0}, "adversarial": {"choice": 0.65, "noul": 0.25, "score": 0.1}}
DOMAINS = ["parcel logistics", "B2B software (SaaS)", "municipal services", "hotel operations", "grocery retail",
           "contract manufacturing", "clinic administration (scheduling and billing only)", "university administration",
           "commercial construction", "electricity utility", "property and casualty insurance", "retail banking operations",
           "mobile telecom", "airport ground handling", "agricultural cooperative", "book publishing", "charitable grants",
           "online gaming platform", "residential property management", "container shipping", "rail freight",
           "museum and archives", "amateur sports league", "film and TV production", "cloud infrastructure",
           "security operations centre", "payroll and HR", "law firm practice management", "food delivery marketplace",
           "car rental", "veterinary practice administration", "research laboratory operations", "music festival",
           "coworking spaces", "water utility", "airline loyalty programme", "e-commerce marketplace", "public library network",
           "payments processing", "industrial equipment leasing", "school transport", "event ticketing", "recycling services",
           "specialty coffee roasting", "dental practice administration (billing only)", "translation agency", "marina operations",
           "data centre colocation", "furniture e-commerce", "regional bus operator"]
SEED_BASE = 20261124


def _pick(r, seq):
    return seq[r.randrange(len(seq))]


def _weighted(r, d: dict):
    x, acc = r.random(), 0.0
    for k, w in d.items():
        acc += w
        if x < acc:
            return k
    return list(d)[-1]


def _words(r, fam: str) -> int:
    if fam == "long_policy":            # Inkling tokenizer ~1.6 tokens/word: 3,300 words ~ 5,350 of the 5,800-token cap
        return r.randrange(1800, 3301, 50)
    if fam == "multi_hop":
        return r.randrange(1000, 2201, 50) if r.random() < 0.4 else r.randrange(300, 901, 25)
    if fam == "temporal_numeric":
        return r.randrange(900, 1801, 50) if r.random() < 0.2 else r.randrange(200, 901, 25)
    lo, hi = {"judge": (120, 700), "probability": (300, 1400), "tradeoff": (250, 1200), "ambiguous": (200, 900),
              "adversarial": (300, 1500)}[fam]
    return r.randrange(lo, hi + 1, 25)


def make_job(split: str, fam: str, i: int) -> dict:
    from inkling.build_synth_data import CURRENCIES, org, orgs, people, towns   # fictional name lists (code-defined)
    r = random.Random(f"{SEED_BASE}|distill|{split}|{fam}|{i}")
    q = _weighted(r, QTYPE_MIX[fam])
    n = 2 if q == "noul" else (_weighted(r, {3: 0.25, 4: 0.5, 5: 0.25}) if q == "score"
                               else _weighted(r, {3: 0.15, 4: 0.40, 5: 0.30, 6: 0.15}))
    target = None
    if q == "noul":
        target = _pick(r, ["yes", "no"])
    elif q == "score":
        target = str(r.randrange(n))
    elif fam == "ambiguous":
        target = _pick(r, ["cannot_decide", "decided"])
    if fam == "judge":
        target = _pick(r, ["yes", "no"])
    import datetime as dt
    d = dt.date(2023, 1, 1) + dt.timedelta(days=r.randrange(5 * 365))
    seed = {"subtopic": _pick(r, SUBTOPICS[fam]), "domain": _pick(r, DOMAINS), "org": org(r), "orgs": orgs(r, 2),
            "people": people(r, r.randrange(3, 7)), "places": towns(r, 2), "currency": _pick(r, CURRENCIES),
            "date": d.isoformat(), "format": _pick(r, STATE_FORMATS), "words": _words(r, fam)}
    sid = int(hashlib.sha1(f"{split}|{fam}|{i}".encode()).hexdigest()[:7], 16)
    return {"id": f"dj/{split}/{fam}/{i}", "split": split, "family": fam, "qtype": q, "n_options": n, "target": target,
            "seed": seed, "seed_int": sid}


def plan(n_total: int) -> dict[str, int]:
    out = {f: int(n_total * s) for f, s in FAMILY_SHARE.items()}
    for f in sorted(FAMILY_SHARE, key=lambda f: -(n_total * FAMILY_SHARE[f] - out[f]))[: n_total - sum(out.values())]:
        out[f] += 1
    return out


def cmd_seeds(a) -> None:
    """Jobs [offset, offset + n) per family and split (indices are per family, so later batches never repeat seeds)."""
    weights = json.loads(a.family_weights) if a.family_weights else None
    jobs = []
    for split, n in (("train", a.train), ("dev", a.dev)):
        if not n:
            continue
        if weights:
            tot = sum(weights.values())
            per = {f: round(n * w / tot) for f, w in weights.items()}
        else:
            per = plan(n)
        off = json.loads(a.offsets) if a.offsets else {}
        for fam, k in per.items():
            o = off.get(f"{split}/{fam}", a.offset)
            jobs += [make_job(split, fam, o + i) for i in range(k)]
    random.Random(f"{SEED_BASE}|order|{a.out}").shuffle(jobs)
    jobs.sort(key=lambda j: j["split"] != "dev")          # stable: dev first, each split stays shuffled
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} jobs -> {a.out}", Counter((j["split"], j["family"]) for j in jobs))


# ----------------------------------------------------------------------------- assembly
ALPHA = 0.25


def teacher_probs(votes: list, keys: list[str]) -> list[float]:
    c = Counter(v for v in votes if v is not None)
    tot = sum(c.values()) + ALPHA * len(keys)
    return [round((c[k] + ALPHA) / tot, 6) for k in keys]


def load_runs(runs: list[str]) -> tuple[list[dict], list[str]]:
    items, calls = {}, []
    for r in runs:
        p = Path(r)
        for line in open(p / "items.jsonl"):
            it = json.loads(line)
            if it.get("split") == "eval":             # teacher accuracy checks on harddev rows, never rows
                continue
            items[it["id"]] = it                      # a resumed run may re-record an id; keep the last
        if (p / "calls.jsonl").exists():
            calls.append(str(p / "calls.jsonl"))
    return list(items.values()), calls


def cmd_finalize(a) -> None:
    from inkling.build_open_data import NGRAM, Gate, _ntoks, _toks
    from inkling.build_synth_data import MAX_INSTR_TOKENS, MAX_OPT_TOKENS, MAX_STATE_TOKENS, Tok
    global OUT, LOGDIR
    OUT, LOGDIR = Path(a.out_dir), Path(a.log_dir)
    items, call_files = load_runs(a.runs)
    tok = Tok(a.tokenizer)
    gate = Gate()
    stats = Counter()
    fam_stats: dict[str, Counter] = defaultdict(Counter)
    cand = []
    for it in items:
        fam = it["family"]
        fs = fam_stats[fam]
        fs["jobs"] += 1
        fs[f"status_{it['status']}"] += 1
        if it["status"] == "author_invalid":
            continue
        fs["items"] += 1
        votes = it["votes"]
        fs["solver_calls"] += len(votes)
        fs["solver_unparsed"] += sum(v is None for v in votes)
        fs["solver_votes_agree"] += sum(v == it["item"]["answer"] for v in votes)
        if it["status"] != "kept":
            continue
        fs["kept_by_vote"] += 1
        fs[f"kept_unanimous_{sum(v == it['item']['answer'] for v in votes) == 3}"] += 1
        cand.append(it)
    # token limits
    st = tok.count([c["item"]["state"] for c in cand])
    ins = tok.count([c["item"]["instructions"] for c in cand])
    od = tok.count([d for c in cand for _, d in c["item"]["options"]])
    j, ok = 0, []
    for c, s, n in zip(cand, st, ins):
        m = max(od[j:j + len(c["item"]["options"])])
        j += len(c["item"]["options"])
        why = ("state_tokens" if s > MAX_STATE_TOKENS else "instruction_tokens" if n > MAX_INSTR_TOKENS
               else "option_tokens" if m > MAX_OPT_TOKENS else None)
        if why:
            stats[f"dropped_{why}"] += 1
            fam_stats[c["family"]][f"dropped_{why}"] += 1
            continue
        c["_state_tokens"] = s
        ok.append(c)
    # contamination + duplicates (dev first so a duplicate pair keeps its dev copy)
    ok.sort(key=lambda c: (c["split"] != "dev", c["id"]))
    seen, rows = set(), {"dev": [], "train": []}
    dev_grams = set()
    for c in ok:
        it = c["item"]
        row = {"state": it["state"], "instructions": it["instructions"], "options": it["options"]}
        why = gate.verdict(row)
        if why:
            stats["dropped_contamination"] += 1
            fam_stats[c["family"]]["dropped_contamination"] += 1
            for w in why:
                stats[f"dropped_{w}"] += 1
            continue
        k = hashlib.sha1((" ".join(_ntoks(it["state"])) + "\x00" + " ".join(_ntoks(it["instructions"]))).encode()).hexdigest()
        if k in seen:
            stats["dropped_duplicate_state"] += 1
            fam_stats[c["family"]]["dropped_duplicate_state"] += 1
            continue
        t = _toks(it["state"])
        grams = {" ".join(t[i:i + NGRAM]) for i in range(len(t) - NGRAM + 1)}
        if c["split"] == "dev":
            dev_grams |= grams
        elif grams and len(grams & dev_grams) >= 0.3 * len(grams):
            stats["dropped_train_near_dev"] += 1
            fam_stats[c["family"]]["dropped_train_near_dev"] += 1
            continue
        seen.add(k)
        rows[c["split"]].append(c)
    out = {}
    for split, cs in rows.items():
        rng = random.Random(f"{SEED_BASE}|distill|final|{split}")
        cs.sort(key=lambda c: c["id"])
        rng.shuffle(cs)
        prefix = "distill" if split == "train" else "distill_dev"
        cnt = Counter()
        rs = []
        for c in cs:
            it, fam = c["item"], c["family"]
            rid = f"{prefix}/{fam}/{cnt[fam]}"
            cnt[fam] += 1
            keys = [k for k, _ in it["options"]]
            row = {"id": rid, "group": rid, "family": f"distill_{fam}", "qtype": it["qtype"], "state": it["state"],
                   "instructions": it["instructions"], "options": [[k, d] for k, d in it["options"]],
                   "label": keys.index(it["answer"]), "n_options": len(keys),
                   "teacher_probs": teacher_probs(c["votes"], keys)}
            if "gold_probs" in it:
                row["gold_probs"] = [round(float(p), 6) for p in it["gold_probs"]]
            row["_job"] = c["id"]
            row["_tokens"] = c["_state_tokens"]
            rs.append(row)
        out[split] = rs
    # write atomically (modal_app.py mounts data/distill into training images)
    OUT.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train.jsonl"), ("dev", "dev.jsonl")):
        tmp = OUT / (name + ".tmp")
        with open(tmp, "w") as f:
            for r in out[split]:
                f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
        os.replace(tmp, OUT / name)
    write_manifest(a, items, out, stats, fam_stats, call_files)


def _unanimous(r: dict) -> bool:
    return max(r["teacher_probs"]) == round((3 + ALPHA) / (3 + ALPHA * r["n_options"]), 6)


def _share(c: Counter) -> dict:
    n = sum(c.values()) or 1
    return {k: round(v / n, 3) for k, v in sorted(c.items())}


CANNOT = re.compile(r"insufficient|clarif|no_clear|cannot|undetermin|not_enough|unclear|ambiguous|indetermin")


def write_manifest(a, items, out, stats, fam_stats, call_files) -> None:
    """Streams the call logs once: token/latency tallies, the combined data/distill/calls.jsonl, the readable sample."""
    log_items = {}
    for r in a.log_only_runs or []:
        for line in open(Path(r) / "items.jsonl"):
            it = json.loads(line)
            log_items[it["id"]] = it
        call_files = call_files + [str(Path(r) / "calls.jsonl")]
    fam_of = {it["id"]: it["family"] for it in list(items) + list(log_items.values())}
    status = {it["id"]: it["status"] for it in items}
    status.update({i: "pilot_" + it["status"] for i, it in log_items.items()})
    # sample: every call of items drawn per (family, outcome), up to 200 calls (pilot items excluded)
    rng = random.Random(f"{SEED_BASE}|sample")
    ids = sorted(status)
    rng.shuffle(ids)
    want, per = set(), Counter()
    for i in ids:
        if status[i].startswith("pilot_") or per[(fam_of[i], status[i])] >= 5:
            continue
        want.add(i)
        per[(fam_of[i], status[i])] += 1
    tok_role, lat, sample = defaultdict(Counter), defaultdict(list), defaultdict(list)
    n_calls = 0
    with open(OUT / "calls.jsonl.tmp", "w") as allf:
        for f in call_files:
            run = Path(f).parent.name
            for line in open(f):
                c = json.loads(line)
                n_calls += 1
                u = c.get("usage") or {}
                k = c["role"]
                fam = fam_of.get(c["item_id"]) or (c["item_id"].split("/")[2] if c["item_id"].startswith("eval/") else "?")
                for key in (k, f"{k}/{fam}"):
                    tok_role[key]["calls"] += 1
                    tok_role[key]["prompt_tokens"] += u.get("prompt_tokens", 0)
                    tok_role[key]["completion_tokens"] += u.get("completion_tokens", 0)
                    tok_role[key]["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
                tok_role[k][f"finish_{c.get('finish_reason')}"] += 1
                lat[k].append(c.get("latency_s") or 0)
                allf.write(json.dumps({"run": run, **c}, ensure_ascii=False) + "\n")
                if c["item_id"] in want:
                    sample[c["item_id"]].append(c)
    os.replace(OUT / "calls.jsonl.tmp", OUT / "calls.jsonl")
    agree = {}
    for fam, fs in sorted(fam_stats.items()):
        agree[fam] = {"jobs": fs["jobs"], "author_valid": fs["items"],
                      "kept_by_vote": fs["kept_by_vote"],
                      "keep_rate_of_valid_items": round(fs["kept_by_vote"] / max(1, fs["items"]), 3),
                      "solver_vote_agreement": round(fs["solver_votes_agree"] / max(1, fs["solver_calls"]), 3),
                      "unanimous_share_of_kept": round(fs["kept_unanimous_True"] / max(1, fs["kept_by_vote"]), 3),
                      "author_invalid": fs["status_author_invalid"],
                      "drops": {k: v for k, v in fs.items() if k.startswith("dropped_")}}
    allrows = out["train"] + out["dev"]
    noul = defaultdict(Counter)
    for r in allrows:
        if r["qtype"] == "noul":
            noul[r["family"]][r["options"][r["label"]][0]] += 1
    amb = Counter()
    for r in allrows:
        if r["family"] == "distill_ambiguous":
            amb["cannot_decide_gold" if CANNOT.search(r["options"][r["label"]][0]) else "concrete_gold"] += 1
    results = []
    for r in list(a.runs) + list(a.log_only_runs or []):
        for f in sorted(Path(r).glob("result_*.json")):
            results.append({"run": Path(r).name, **json.loads(f.read_text())})
    man = {"builder": "inkling/build_distill_data.py (+ inkling/distill_pipeline.py, inkling/distill_modal.py)",
           "teacher": a.teacher, "engine": a.engine,
           "labelling": ("DeepSeek teacher authors each item from a code-drawn seed and a family description (no JevBench "
                         "text); 3 independent thinking-mode solver samples answer without the intended answer; kept iff "
                         "the solver majority equals the author's answer; label = that option; teacher_probs = solver "
                         f"votes, add-{ALPHA} smoothed. No Claude/Anthropic model wrote or labelled any row."),
           "runs_used_for_rows": [Path(r).name for r in a.runs],
           "runs_logged_only": [Path(r).name for r in (a.log_only_runs or [])],
           "rows": {s: len(r) for s, r in out.items()},
           "by_family": {s: dict(sorted(Counter(r["family"] for r in rs).items())) for s, rs in out.items()},
           "by_qtype": {s: dict(sorted(Counter(r["qtype"] for r in rs).items())) for s, rs in out.items()},
           "by_family_qtype": {s: dict(sorted(Counter(f"{r['family']}/{r['qtype']}" for r in rs).items())) for s, rs in out.items()},
           "share_by_qtype": {s: _share(Counter(r["qtype"] for r in rs)) for s, rs in out.items()},
           "label_position": {s: {q: dict(sorted(Counter(r["label"] for r in rs if r["qtype"] == q).items()))
                                  for q in ("choice", "noul", "score")} for s, rs in out.items()},
           "noul_gold_by_family": {f: dict(c) for f, c in sorted(noul.items())},
           "ambiguous_gold_kind": dict(amb),
           "unanimous_share": {s: round(sum(max(r["teacher_probs"]) == round((3 + ALPHA) / (3 + ALPHA * r["n_options"]), 6)
                                            for r in rs) / max(1, len(rs)), 3) for s, rs in out.items()},
           # rows kept on a 2-of-3 vote (low margin); the harddev check found the teacher's errors are mostly unanimous,
           # so this flags only part of the risky rows (long_policy especially)
           "non_unanimous_rows": {s: {"count_by_family": dict(sorted(Counter(r["family"] for r in rs if not _unanimous(r)).items())),
                                      "ids": [r["id"] for r in rs if not _unanimous(r)]} for s, rs in out.items()},
           "state_tokens": {s: _tok_summary([r["_tokens"] for r in rs]) for s, rs in out.items()},
           "agreement_by_family": agree,
           "drops": dict(sorted(stats.items())),
           "author_invalid_reasons": dict(Counter(w for it in items for w in it.get("author_fail", []))),
           "tokens": {k: dict(v) for k, v in sorted(tok_role.items())},
           "jobs": len(items), "calls": n_calls, "run_results": results,
           "cost_usd": json.loads(a.cost) if a.cost else None,
           "limits": {"state_tokens": 5800, "instruction_tokens": 512, "option_tokens": 48}}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    LOGDIR.mkdir(parents=True, exist_ok=True)
    stats_out = {k: man[k] for k in ("teacher", "engine", "runs_used_for_rows", "runs_logged_only", "rows", "by_family",
                                     "by_qtype", "agreement_by_family", "noul_gold_by_family", "ambiguous_gold_kind",
                                     "drops", "tokens", "jobs", "calls", "run_results", "cost_usd")}
    stats_out["latency_s"] = {k: _tok_summary(v) for k, v in lat.items()}
    (LOGDIR / "stats.json").write_text(json.dumps(stats_out, indent=1))
    keep = ("item_id", "family", "item_status", "role", "call_idx", "model", "engine", "params", "latency_s", "usage",
            "finish_reason", "messages", "reasoning", "content", "ts")
    nc = 0
    with open(LOGDIR / "calls_sample.jsonl", "w") as f:
        for i in sorted(sample, key=lambda i: (fam_of[i], status[i], i)):
            cs = sample[i]
            if nc + len(cs) > 200:
                continue
            for c in sorted(cs, key=lambda c: (c["role"] != "author", c["call_idx"])):
                c = {**c, "item_status": status[i], "family": fam_of[i]}
                f.write(json.dumps({k: c.get(k) for k in keep}, ensure_ascii=False) + "\n")
            nc += len(cs)
    print(json.dumps({k: man[k] for k in ("rows", "by_family", "by_qtype", "drops")}, indent=1))
    print(json.dumps(agree, indent=1))


def _tok_summary(v: list) -> dict:
    if not v:
        return {"n": 0}
    v = sorted(v)
    return {"n": len(v), "min": v[0], "p10": v[len(v) // 10], "median": v[len(v) // 2], "p90": v[int(len(v) * 0.9)],
            "max": v[-1], "mean": round(sum(v) / len(v), 1)}


def cmd_inspect(a) -> None:
    """Quick look at runs: status by family, vote patterns, tokens and latency per role/family, finish reasons."""
    items, call_files = load_runs(a.runs)
    fam_of = {it["id"]: it["family"] for it in items}
    st = defaultdict(Counter)
    for it in items:
        st[it["family"]][it["status"]] += 1
        st["ALL"][it["status"]] += 1
        if "votes" in it:
            ans = it["item"]["answer"]
            st[it["family"]]["votes:" + "".join("A" if v == ans else ("-" if v is None else "x") for v in it["votes"])] += 1
        for w in it.get("author_fail", []):
            st[it["family"]]["fail:" + w] += 1
    for f, c in sorted(st.items()):
        print(f, dict(sorted(c.items())))
    tok = defaultdict(list)
    lat = defaultdict(list)
    fin = defaultdict(Counter)
    for f in call_files:
        for line in open(f):
            c = json.loads(line)
            u = c.get("usage") or {}
            k = f"{c['role']}/{fam_of.get(c['item_id'], '?')}"
            tok[k].append(u.get("completion_tokens", 0))
            tok[c["role"] + "/prompt"].append(u.get("prompt_tokens", 0))
            lat[c["role"]].append(c.get("latency_s") or 0)
            fin[c["role"]][str(c.get("finish_reason"))] += 1
    for k, v in sorted(tok.items()):
        print(f"{k:28s} n={len(v):4d} mean={sum(v) / max(1, len(v)):7.0f} p50={sorted(v)[len(v) // 2] if v else 0:6d} max={max(v) if v else 0}")
    for k, v in lat.items():
        print(f"latency {k}: {_tok_summary(v)}")
    print({k: dict(v) for k, v in fin.items()})


def cmd_evalreport(a) -> None:
    """Teacher accuracy on code-labelled data/harddev rows (eval jobs): per family, majority-of-3 and per-sample."""
    rows = [json.loads(l) for l in open(Path(a.run) / "items.jsonl")]
    rows = [r for r in rows if r.get("split") == "eval"]
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
        by["ALL"].append(r)
        by[f"qtype:{r['qtype']}"].append(r)
    out = {}
    for f, rs in sorted(by.items()):
        maj_ok, vote_ok, nv, unan, unan_ok, unparsed = 0, 0, 0, 0, 0, 0
        for r in rs:
            c = Counter(v for v in r["votes"] if v is not None)
            top, n = (c.most_common(1)[0] if c else (None, 0))
            maj_ok += int(n >= 2 and top == r["gold"])
            vote_ok += sum(v == r["gold"] for v in r["votes"])
            nv += len(r["votes"])
            unparsed += sum(v is None for v in r["votes"])
            if n == 3:
                unan += 1
                unan_ok += int(top == r["gold"])
        out[f] = {"n": len(rs), "majority_acc": round(maj_ok / len(rs), 3), "per_sample_acc": round(vote_ok / max(1, nv), 3),
                  "unanimous_share": round(unan / len(rs), 3), "acc_when_unanimous": round(unan_ok / max(1, unan), 3),
                  "unparsed_votes": unparsed}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"source": "data/harddev/train.jsonl (code-labelled, seed 20261125)", "teacher": a.teacher,
                                       "protocol": "3 thinking-mode solver samples per row, same solver prompt/effort as the distill labelling",
                                       "results": out}, indent=1))
    for f, v in out.items():
        print(f"{f:22s} {v}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seeds")
    s.add_argument("--out", required=True)
    s.add_argument("--train", type=int, default=0)
    s.add_argument("--dev", type=int, default=0)
    s.add_argument("--offset", type=int, default=0, help="first per-family job index (later batches use fresh indices)")
    s.add_argument("--offsets", default=None, help='JSON {"train/<family>": first index} overriding --offset')
    s.add_argument("--family-weights", default=None, help="JSON {family: weight} instead of the target shares")
    f = sub.add_parser("finalize")
    f.add_argument("--runs", nargs="+", required=True)
    f.add_argument("--log-only-runs", nargs="*", default=[], help="runs whose calls are logged but whose items are not used")
    f.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER", "thinkingmachines/Inkling-2-Mini"))
    f.add_argument("--teacher", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    f.add_argument("--engine", default="vLLM v0.34.0 (self-hosted on Modal)")
    f.add_argument("--cost", default=None, help="JSON with the Modal spend of this task")
    f.add_argument("--out-dir", default=str(OUT))
    f.add_argument("--log-dir", default=str(LOGDIR))
    i = sub.add_parser("inspect")
    i.add_argument("--runs", nargs="+", required=True)
    e = sub.add_parser("evalreport")
    e.add_argument("--run", required=True)
    e.add_argument("--out", default=str(LOGDIR / "harddev_teacher_eval.json"))
    e.add_argument("--teacher", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    a = ap.parse_args(argv)
    {"seeds": cmd_seeds, "finalize": cmd_finalize, "inspect": cmd_inspect, "evalreport": cmd_evalreport}[a.cmd](a)


if __name__ == "__main__":
    main()
