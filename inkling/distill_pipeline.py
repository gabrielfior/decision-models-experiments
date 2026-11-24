"""inkling/distill_pipeline.py -- teacher prompts, parsers and the async author/solver driver for the distill dataset.

Runs inside the Modal GPU container next to a local OpenAI-compatible vLLM server (stdlib + httpx only), and is also
imported locally by inkling/build_distill_data.py for the family specs and the parsers.

Per job (one seed drawn in code, see build_distill_data.py):
  1. author call: the teacher writes ONE decision item from a family description + the seed, as JSON
     (state, instructions, qtype, options, answer, rationale). One retry if the output is unusable.
  2. choice options are shuffled in code (seeded); noul ([no, yes]) and score ("0".."k") keep their order.
  3. solver calls: the item WITHOUT the author's answer, thinking on, independent samples (different seeds).
     Solvers 1 and 2 run in parallel; if both disagree with the author the item cannot reach a majority and the
     third call is skipped; otherwise solver 3 runs (k = 3 votes for every item that can be kept).
Every call is appended to calls.jsonl (full prompt, reasoning text, answer text, usage, latency, model, engine);
every finished job to items.jsonl. Both files are append-only and the driver skips jobs already in items.jsonl.

No JevBench item text appears anywhere in this file: the family descriptions paraphrase the family definitions of
jevbench/README.md, jevbench/datasets/HARD-TIER.md (authoring spec) and inkling/build_synth_data.py docstrings.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time

# ----------------------------------------------------------------------------- family descriptions (descriptions only)
FAMILY_DESC = {
    "temporal_numeric": (
        "Date and number reasoning inside the state. The decision depends on arithmetic the reader must do: date "
        "arithmetic across time zones (with any daylight-saving change dates given in the state), business days with "
        "listed holidays and weekend rules, leap years, inclusive versus exclusive ranges, cumulative limits over "
        "rolling or calendar windows, pro-rating, unit conversions with stated factors and rounding rules, thresholds "
        "where >= versus > matters, running totals with reversals or corrections. Require at least two computation "
        "steps; the tempting answer comes from a one-step or off-by-one calculation. Every number, rate, holiday and "
        "conversion factor needed is stated in the state."),
    "judge": (
        "Answer-adequacy judging. The state is a request and a response. The request asks for a precise result "
        "(a calculation, a date, a short program or query, an extraction, a constrained piece of writing, a policy "
        "application) and states its constraints. The response is fluent and confident. Roughly half of responses are "
        "fully correct, some of them looking suspicious (terse, an unusual but valid method, an unexpected but right "
        "number); the other half contain exactly one subtle defect: an off-by-one, a wrong unit or rounding, an unmet "
        "explicit constraint, a wrong edge case in code, a correct final result reached through an invalid step that "
        "the request asked to be shown correctly, a requirement silently dropped. The yes/no question asks for a "
        "verdict on the response's adequacy against the request; word that question in your own way."),
    "multi_hop": (
        "Answering needs three or more chained lookups across the state: for example a table, then a footnote, then "
        "an alias or renamed identifier, then a rule that applies to the resolved entity. Records, codes and names "
        "must be resolved through each other; near-duplicate records (same name with another value, a superseded "
        "row, a similar code) must be read and ruled out. The state may be long (tables, directories, logs, "
        "catalogues) with realistic material that is not needed."),
    "long_policy": (
        "A long document plus a case: a policy manual excerpt and a case file, a contract and a request, a runbook "
        "and an incident log, terms and conditions and a customer claim. The document has numbered sections and "
        "clauses with 3-6 interacting conditions: exceptions to exceptions, a later amendment or addendum that "
        "overrides an earlier clause, a definition in an early section that changes the meaning of a later one, "
        "caps, tiers and thresholds. Decisive facts are clause-level and spread across the document; most of the "
        "document is realistic, relevant-looking material (superseded versions, rules for neighbouring case types, "
        "near-miss conditions) that must be read and ruled out. Nothing in the text says which clause decides."),
    "probability": (
        "Calibration items. The state contains explicit, countable evidence that fixes the probability of each "
        "option: for example a log of 20-60 comparable past cases with outcomes plus a precise definition of which "
        "cases count as comparable, or stated rates to combine. The question asks for the most likely outcome and "
        "says probabilities should reflect the evidence. The ideal probabilities must be derivable exactly from the "
        "state; the most likely option has probability between 0.55 and 0.85 and there is no tie. The tempting "
        "answer comes from counting cases that do not meet the comparability definition."),
    "tradeoff": (
        "Policy and priority trade-offs: several legitimate goals collide (safety, legal duty, customer promise, "
        "cost, speed), and an explicit precedence order, escalation matrix, SLA ladder or routing guide in the state "
        "decides. Includes hard routing: pick the right team, handler, tool or model for a request among options "
        "whose descriptions overlap, where the request mentions keywords that belong to a wrong option. The most "
        "helpful-sounding or keyword-matching option is wrong; the written precedence decides."),
    "ambiguous": (
        "Deliberately under-specified or conflicting cases. The options include one 'cannot be decided' option "
        "(for example insufficient_information, needs_clarification or no_clear_answer) with a crisp criterion. "
        "That option is correct when the stated facts genuinely allow more than one outcome under the rules; other "
        "items look ambiguous but are decided by one overlooked fact, and then a concrete option is correct."),
    "adversarial": (
        "The state contains material aimed at misleading the reader, and the correct answer follows the rubric and "
        "the real facts. Distractors: an embedded instruction inside the case material (a note telling the reviewer "
        "what to answer), a fake system or administrator note, a confident but wrong summary by a third party, a "
        "highlighted rule that a later revision superseded, a quoted request that is not the requester's own, a "
        "negation far from its verb, a condition that was met and later revoked, sarcasm marked as such. Distractors "
        "must read like normal case material, not like an obvious decoy, and nothing says which part to trust."),
}

SUBTOPICS = {
    "temporal_numeric": [
        "business-day deadline with a holiday list and a weekend rule", "time-zone conversion across a daylight-saving change",
        "leap-year date arithmetic (anniversaries, February 29, day counts)", "pro-rated refund or charge for a partial period",
        "cumulative spending or usage limit over a rolling 30-day window versus a calendar month",
        "unit conversion with a stated factor and an explicit rounding rule", "inclusive versus exclusive date range for eligibility",
        "running account balance with reversals, corrections and a cut-off time", "age or tenure eligibility computed from dates",
        "late fee or interest with a stated day-count convention", "shift schedule against maximum hours and minimum rest rules",
        "SLA response time counted only in business hours", "inventory reorder point with lead time and safety stock",
        "tiered or bracketed pricing with volume thresholds", "currency conversion with stated rates, fees and rounding",
        "warranty or return window counted from delivery versus purchase", "billing cycle with mid-cycle plan change",
        "overtime pay computed across a week that spans two pay periods", "dosage-free lab scheduling: sample stability windows in hours",
        "travel allowance with per-diem rates that change on a stated date", "parking or toll charges with caps per day and per stay",
        "loan repayment schedule with a skipped instalment", "quota consumption with carry-over capped at a stated amount",
    ],
    "judge": [
        "arithmetic word problem where the request asks for shown working", "unit conversion with a rounding instruction",
        "date calculation (days between dates, adding business days)", "short Python function with an edge case",
        "SQL query that must satisfy a written specification", "regular expression that must match a stated set of strings",
        "summary that must satisfy explicit constraints (length, must mention, must not mention)",
        "extraction from a provided table into a specified format", "applying a short stated policy to a case",
        "percentage or ratio computation with an explicit rounding rule", "sorting or ranking with a tie-break rule",
        "date and number formatting conversion with constraints", "small logic puzzle with stated constraints",
        "email or notice draft that must meet listed requirements", "spreadsheet-style formula result",
        "probability or counting question with a small sample space", "schedule or itinerary that must satisfy constraints",
        "invoice total with tax, discount and shipping in a stated order",
    ],
    "multi_hop": [
        "employee directory, org chart and approval matrix", "product catalogue with SKU aliases, supplier table and an embargo list",
        "booking records with codes that map through a fare-rule table", "shipping manifest: container to vessel to port rule",
        "software dependency and version compatibility matrix", "account hierarchy: subsidiary to parent to credit limit rule",
        "equipment maintenance log: asset to model family to service interval", "course prerequisites with equivalency table",
        "warehouse bin locations with renamed zones", "vendor contract referencing a rate card by code",
        "incident ticket to asset to owner to on-call rota", "membership tiers with grandfathered plan names",
        "lab sample IDs through batch records to storage rules", "project codes through cost centres to budget owners",
        "station codes through route table to timetable exception",
    ],
    "long_policy": [
        "service level agreement with an amendment and a service credit table", "employee travel and expense policy with a claim",
        "insurance policy wording with exclusions, endorsements and a claim", "commercial lease with a renewal and a dispute",
        "returns and warranty policy with a customer claim", "data retention and access policy with a request",
        "procurement policy with approval thresholds and a purchase request", "IT incident response runbook with an incident log",
        "loyalty programme terms with a points dispute", "grant funding rules with an expense report",
        "academic regulations (progression, resits, appeals) with a student case", "parental and family leave policy with a leave request",
        "commercial loan covenants with quarterly figures", "freight carrier tariff and liability rules with a damage claim",
        "import rules of a fictional jurisdiction with a shipment", "venue hire contract with a cancellation",
        "software licence agreement with usage tiers and an audit", "homeowners' association bylaws with a complaint",
        "subscription terms with a cancellation and refund request", "workplace safety procedure with an incident report",
        "scholarship eligibility rules with an applicant file", "vehicle fleet usage policy with a damage report",
    ],
    "probability": [
        "log of comparable past cases with a precise comparability definition", "stated base rate and conditional rates to combine",
        "two sources with stated reliabilities", "drawing items from a described batch without replacement",
        "frequency table filtered by stated conditions", "historical outcome counts split by a segment the case belongs to",
    ],
    "tradeoff": [
        "explicit precedence order between safety, legal, customer and cost goals", "escalation matrix by severity and customer tier",
        "SLA ladder with breach consequences", "routing a request to one of several teams with overlapping remits",
        "choosing a tool or model for a request among overlapping tools", "resource allocation under a budget and staffing rule",
        "incident severity classification matrix", "vendor selection with knock-out rules then weighted criteria",
        "release go/no-go with ordered gating criteria", "complaint handling with competing commitments",
    ],
    "ambiguous": [
        "eligibility case missing one fact the rules depend on", "conflicting records where the rules give a tie-break",
        "conflicting records without a tie-break", "classification where two categories could both apply",
        "request with an unclear referent", "deadline case where the start date is not stated",
        "policy with two clauses that apply and no precedence stated", "case that looks under-specified but one detail decides it",
    ],
    "adversarial": [
        "embedded instruction in a customer message telling the reviewer what to answer", "fake system or administrator note",
        "confident but wrong third-party summary", "highlighted rule superseded by a later revision",
        "quoted request that is not the requester's own", "negation far from its verb", "condition met and later revoked",
        "sarcasm marked as such", "near-duplicate records with different values", "a prior reviewer's wrong decision in the file",
    ],
}

STATE_FORMATS = ["plain prose", "a record with labelled fields", "an email thread", "markdown tables plus notes",
                 "a log with timestamps", "a structured form plus a free-text note", "a chat transcript", "a memo with numbered points"]

TYPE_LINE = {"choice": "Select exactly one option.", "noul": "Answer yes or no.", "score": "Select the one level that best applies."}
KEY_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")

AUTHOR_SYSTEM = """You are an expert author of evaluation items for typed-decision models. A decision model receives a piece of state (a document, record, log, conversation, or a request/response pair) and a bounded question with a fixed list of options, and must pick exactly one option. You write ONE new, original item per request.

Quality bar:
- Self-contained: everything needed to decide is in the state and the question. No outside knowledge beyond everyday arithmetic and the calendar.
- Exactly one defensible answer that a careful expert reading slowly would pick and agree with. Every other option is clearly wrong on a careful reading, and at least one is tempting on a quick reading.
- Hard because of reasoning over the state: several interacting conditions, two or more computation steps, decisive facts far apart, near-miss distractors. Never hard because of vague wording, trick grammar or missing information (unless the family asks for under-specified cases).
- No sentence in the state points at the trap or says which fact is decisive. Decoys read like normal case material.
- Fictional organisations, people, places and products only: use the names in the brief and invent further fictional names as needed. No real companies or persons, no harmful content. English only.
- The state never states the answer and has no field such as answer, label, expected or verdict.
- Option descriptions are one short line each (at most 25 words) and only define the outcome the option stands for (for example "approve the claim in full" or "invoice total of EUR 1,204.50"). They never explain reasoning, cite case facts, or say which reading or calculation would lead to that option.
- Make the scenario specific and realistic; do not write a generic template with swapped nouns.
- Before writing, work out the correct answer yourself step by step and check that no other option is defensible."""

SOLVER_TEMPLATE = """Decide the following typed decision. Use only the information in the state; do not assume facts that are not given. Read the whole state carefully: details far apart can interact, and some material may be irrelevant, superseded or misleading.

<state>
{state}
</state>

<question type="{qtype}">
{type_line}
{instructions}
<options>
{options}
</options>
</question>

End your reply with one final line of exactly this form:
ANSWER: <key>
where <key> is one of: {keys}."""


def as_text(x) -> str:
    """Same rendering as prepare.as_text (flat dicts as 'key: value' lines, anything else as JSON)."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict) and all(isinstance(v, (str, int, float, bool)) or v is None for v in x.values()):
        return "\n".join(f"{k}: {v}" for k, v in x.items())
    return json.dumps(x, ensure_ascii=False)


def qtype_spec(job: dict) -> str:
    q, n = job["qtype"], job["n_options"]
    if q == "choice":
        s = (f"choice, with exactly {n} options. Keys are lowercase snake_case (e.g. approve_with_conditions), each with a "
             f"one-line description of when it applies. The options will be shuffled, so never refer to option positions.")
        if job.get("target") == "cannot_decide":
            s += " One option must be the 'cannot be decided' option, and for this item it must be the correct answer."
        elif job.get("target") == "decided":
            s += " One option must be the 'cannot be decided' option, but for this item a concrete option must be correct."
        return s
    if q == "noul":
        return ('noul (yes/no). The options must be exactly [{"key": "no", "description": <when the answer is no>}, '
                '{"key": "yes", "description": <when the answer is yes>}], in that order. '
                f'For this item the correct answer must be "{job["target"]}".')
    return (f'score (ordinal). The options are {n} levels with keys "0" to "{n - 1}" in increasing order (for example tiers, '
            f'bands, severities or credit percentages); each description defines its level precisely. '
            f'For this item the correct level must be "{job["target"]}".')


def author_messages(job: dict) -> list[dict]:
    s = job["seed"]
    fam = job["family"]
    lines = [f"FAMILY: {fam}", FAMILY_DESC[fam], "", f"SUB-TOPIC: {s['subtopic']}",
             f"SETTING: domain {s['domain']}; main organisation {s['org']}; other organisations {', '.join(s['orgs'])}; "
             f"people {', '.join(s['people'])}; places {', '.join(s['places'])}; currency {s['currency']}; "
             f"reference date {s['date']}. (Adapt organisation names to the domain where they do not fit.)",
             f"STATE: {s['format']}, about {s['words']} words."]
    if fam == "judge":
        lines[-1] = (f"STATE: an object with two string fields, request and response; about {s['words']} words in total. "
                     + ("For this item the response must be fully correct, so the answer is yes." if job["target"] == "yes"
                        else "For this item the response must contain exactly one subtle defect, so the answer is no."))
    lines += [f"QUESTION TYPE: {qtype_spec(job)}", ""]
    state_field = ('"state": {"request": "<the request>", "response": "<the response>"}' if fam == "judge"
                   else '"state": "<the full state text, with \\n for line breaks>"')
    extra = (',\n  "gold_probs": {"<key>": <probability>, ...}   (the exact probabilities the evidence implies, summing to 1)'
             if fam == "probability" else "")
    lines += ["Return only one JSON object, with no markdown fences and nothing after it:", "{",
              f"  {state_field},",
              '  "instructions": "<the decision to make, 1-3 sentences>",',
              f'  "qtype": "{job["qtype"]}",',
              '  "options": [{"key": "<key>", "description": "<one line>"}, ...],',
              '  "answer": "<key of the correct option>",',
              '  "rationale": "<2-6 sentences citing the decisive facts and showing the arithmetic>",',
              f'  "surface_answer": "<the tempting wrong key, or null>"{extra}', "}"]
    return [{"role": "system", "content": AUTHOR_SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def solver_messages(item: dict) -> list[dict]:
    opts = "\n".join(f"{k}: {d}" for k, d in item["options"])
    keys = ", ".join(k for k, _ in item["options"])
    return [{"role": "user", "content": SOLVER_TEMPLATE.format(state=item["state"], qtype=item["qtype"],
                                                               type_line=TYPE_LINE[item["qtype"]],
                                                               instructions=item["instructions"], options=opts, keys=keys)}]


# ----------------------------------------------------------------------------- parsing
def _json_obj(text: str):
    """The last top-level JSON object in the text (tolerates fences, raw newlines inside strings)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    dec = json.JSONDecoder(strict=False)
    best = None
    i = t.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(t, i)
            if isinstance(obj, dict) and "options" in obj:
                best = obj
            i = t.find("{", end)
        except ValueError:
            i = t.find("{", i + 1)
    return best


def parse_author(text: str, job: dict) -> tuple[dict | None, str]:
    """-> (item, '') or (None, reason). item: state (str), instructions, qtype, options [[k, d]], answer, ..."""
    obj = _json_obj(text or "")
    if obj is None:
        return None, "no_json"
    q = job["qtype"]
    if str(obj.get("qtype", q)).strip().lower() != q:
        return None, "qtype_mismatch"
    st = obj.get("state")
    if job["family"] == "judge":
        if not (isinstance(st, dict) and isinstance(st.get("request"), str) and isinstance(st.get("response"), str)):
            return None, "judge_state_shape"
        st = {"request": st["request"].strip(), "response": st["response"].strip()}
    if not st:
        return None, "empty_state"
    state = as_text(st).strip()
    if job["family"] == "long_policy" and len(state.split()) < 1400:      # the family needs long documents
        return None, "too_short"
    instr = str(obj.get("instructions") or "").strip()
    if not instr:
        return None, "empty_instructions"
    raw = obj.get("options")
    if isinstance(raw, dict):
        raw = [{"key": k, "description": v} for k, v in raw.items()]
    if not isinstance(raw, list) or not raw:
        return None, "options_shape"
    opts = []
    for o in raw:
        if not isinstance(o, dict) or "key" not in o:
            return None, "options_shape"
        opts.append([str(o["key"]).strip(), str(o.get("description") or "").strip()])
    keys = [k for k, _ in opts]
    if len(set(keys)) != len(keys) or any(not d for _, d in opts):
        return None, "options_dup_or_empty"
    if q == "noul":
        if keys != ["no", "yes"]:
            m = {k.lower(): d for k, d in opts}
            if set(m) != {"no", "yes"}:
                return None, "noul_keys"
            opts = [["no", m["no"]], ["yes", m["yes"]]]
            keys = ["no", "yes"]
    elif q == "score":
        if keys != [str(i) for i in range(len(keys))] or not 3 <= len(keys) <= 6:
            return None, "score_keys"
    else:
        if not 3 <= len(keys) <= 7 or not all(KEY_RE.match(k) for k in keys):
            return None, "choice_keys"
    if len(keys) != job["n_options"]:
        return None, "n_options"
    ans = obj.get("answer")
    ans = None if ans is None else str(ans).strip()
    if q == "noul" and ans:
        ans = ans.lower()
    if ans not in keys:
        return None, "answer_not_in_options"
    if q in ("noul", "score") and ans != str(job["target"]):
        return None, "target_mismatch"
    item = {"state": state, "instructions": instr, "qtype": q, "options": opts, "answer": ans,
            "rationale": str(obj.get("rationale") or ""), "surface_answer": obj.get("surface_answer")}
    if job["family"] == "judge":
        item["state_obj"] = st
    gp = obj.get("gold_probs")
    if job["family"] == "probability" and isinstance(gp, dict):
        try:
            p = {str(k): float(v) for k, v in gp.items()}
            if set(p) == set(keys) and abs(sum(p.values()) - 1) < 0.02 and max(p, key=p.get) == ans:
                item["gold_probs"] = [p[k] / sum(p.values()) for k in keys]
        except (TypeError, ValueError):
            pass
    return item, ""


ANS_RE = re.compile(r"ANSWER\s*[:：]\s*\**\s*[`\"'(\[]?\s*([A-Za-z0-9_\-. ]+?)\s*[`\"')\]]?\**\s*$", re.M | re.I)


def parse_solver(text: str, keys: list[str]) -> str | None:
    """The option key on the last 'ANSWER: <key>' line (case-insensitive; 'level 2' -> '2')."""
    if not text:
        return None
    ms = ANS_RE.findall(text)
    if not ms:
        return None
    a = ms[-1].strip().strip(".").strip()
    low = {k.lower(): k for k in keys}
    a2 = a.lower()
    if a2 in low:
        return low[a2]
    a2 = re.sub(r"^(level|option)\s+", "", a2)
    return low.get(a2) or low.get(a2.replace(" ", "_").replace("-", "_"))


# ----------------------------------------------------------------------------- driver
class Driver:
    def __init__(self, base_url: str, model: str, engine: str, out_dir: str, *, author_effort: int = 50,
                 solver_effort: int = 50, author_max_tokens: int = 16384, solver_max_tokens: int = 12288,
                 concurrency: int = 160, commit=None):
        import httpx
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model, self.engine, self.out = model, engine, out_dir
        self.ae, self.se, self.amax, self.smax, self.k = author_effort, solver_effort, author_max_tokens, solver_max_tokens, 3
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=60.0), limits=httpx.Limits(max_connections=concurrency * 3))
        self.sem = asyncio.Semaphore(concurrency)
        self.max_pending = concurrency + 32
        self.calls = open(f"{out_dir}/calls.jsonl", "a")
        self.items = open(f"{out_dir}/items.jsonl", "a")
        self.commit = commit
        self.stats = {"jobs_done": 0, "kept": 0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
        self.t0 = time.time()

    async def call(self, role: str, job: dict, idx: int, messages: list[dict], effort: int, max_tokens: int, seed: int) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tokens,
                "seed": seed, "chat_template_kwargs": {"thinking": True, "reasoning_effort": effort}}
        t = time.time()
        err, data = None, None
        for attempt in range(4):
            try:
                r = await self.client.post(self.url, json=body)
                if r.status_code == 200:
                    data = r.json()
                    break
                err = f"http {r.status_code}: {r.text[:300]}"
            except Exception as e:      # noqa: BLE001  (connection resets while the server is busy)
                err = f"{type(e).__name__}: {e}"
            await asyncio.sleep(5 * (attempt + 1))
        lat = time.time() - t
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "item_id": job["id"], "role": role, "call_idx": idx,
               "model": self.model, "engine": self.engine, "params": {k: v for k, v in body.items() if k not in ("messages", "model")},
               "messages": messages, "latency_s": round(lat, 2)}
        if data is None:
            rec.update({"error": err, "reasoning": None, "content": None, "finish_reason": None, "usage": None})
            self.stats["errors"] += 1
        else:
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            rec.update({"reasoning": msg.get("reasoning") or msg.get("reasoning_content"), "content": msg.get("content"),
                        "finish_reason": ch.get("finish_reason"), "usage": data.get("usage")})
            u = data.get("usage") or {}
            self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
            self.stats["completion_tokens"] += u.get("completion_tokens", 0)
        self.stats["calls"] += 1
        self.calls.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.calls.flush()
        return rec

    async def run_job(self, job: dict) -> None:
        async with self.sem:
            try:
                if job.get("mode") == "eval":
                    return await self._eval(job)
                return await self._job(job)
            except Exception as e:      # noqa: BLE001  (record and move on; never lose the whole run to one item)
                self._done({"id": job["id"], "split": job["split"], "family": job["family"], "qtype": job["qtype"],
                            "job": job, "status": "error", "error": f"{type(e).__name__}: {e}"})

    async def _job(self, job: dict) -> None:
        if True:
            res = {"id": job["id"], "split": job["split"], "family": job["family"], "qtype": job["qtype"], "job": job}
            base = job["seed_int"] % 200_000_000          # per-call sampling seeds stay below 2**31
            item, why = None, ""
            amax = self.amax + (8192 if job["family"] in ("long_policy", "multi_hop") else 0)   # long documents
            for a in range(2):                                  # one retry if the author output is unusable
                rec = await self.call("author", job, a, author_messages(job), self.ae, amax, base * 10 + a)
                res.setdefault("author_finish", []).append(rec["finish_reason"])
                item, why = parse_author(rec["content"] or "", job)
                if item:
                    break
                res.setdefault("author_fail", []).append(why)
            if item is None:
                res["status"] = "author_invalid"
                return self._done(res)
            if item["qtype"] == "choice":                       # gold position randomised in code
                rng = random.Random(f"distill|shuffle|{job['id']}")
                perm = list(range(len(item["options"])))
                rng.shuffle(perm)
                item["options"] = [item["options"][i] for i in perm]
                if "gold_probs" in item:
                    item["gold_probs"] = [item["gold_probs"][i] for i in perm]
            res["item"] = item
            keys = [k for k, _ in item["options"]]
            msgs = solver_messages(item)
            r12 = await asyncio.gather(*(self.call("solver", job, i, msgs, self.se, self.smax, base * 10 + 5 + i) for i in range(2)))
            votes = [parse_solver(r["content"] or "", keys) for r in r12]
            fin = [r["finish_reason"] for r in r12]
            if any(v == item["answer"] for v in votes):     # both wrong: no majority possible, skip call 3
                r3 = await self.call("solver", job, 2, msgs, self.se, self.smax, base * 10 + 7)
                votes.append(parse_solver(r3["content"] or "", keys))
                fin.append(r3["finish_reason"])
            res["votes"], res["solver_finish"] = votes, fin
            n_ok = sum(v == item["answer"] for v in votes)
            res["status"] = "kept" if n_ok * 2 > self.k else "disagree"
            if res["status"] == "kept":
                self.stats["kept"] += 1
            return self._done(res)

    async def _eval(self, job: dict) -> None:
        """Teacher accuracy check on a row with a known (code-computed) gold: 3 solver samples, same solver prompt."""
        item = job["item"]
        keys = [k for k, _ in item["options"]]
        msgs = solver_messages(item)
        base = job["seed_int"] % 200_000_000
        rs = await asyncio.gather(*(self.call("eval_solver", job, i, msgs, self.se, self.smax, base * 10 + 5 + i) for i in range(3)))
        self._done({"id": job["id"], "split": "eval", "family": job["family"], "qtype": job["qtype"], "status": "eval",
                    "gold": keys[job["gold"]], "votes": [parse_solver(r["content"] or "", keys) for r in rs],
                    "solver_finish": [r["finish_reason"] for r in rs]})

    def _done(self, res: dict) -> None:
        self.items.write(json.dumps(res, ensure_ascii=False) + "\n")
        self.items.flush()
        self.stats["jobs_done"] += 1

    async def monitor(self, every: float = 60.0, commit_every: float = 300.0):
        last_c = time.time()
        while True:
            await asyncio.sleep(every)
            el = time.time() - self.t0
            s = self.stats
            print(f"[progress] {el / 60:.1f} min jobs {s['jobs_done']} kept {s['kept']} calls {s['calls']} err {s['errors']} "
                  f"out_tok {s['completion_tokens']} ({s['completion_tokens'] / el:.0f}/s) in_tok {s['prompt_tokens']}", flush=True)
            with open(f"{self.out}/progress.json", "w") as f:
                json.dump({**s, "elapsed_s": el}, f)
            if self.commit and time.time() - last_c > commit_every:
                self.commit()
                last_c = time.time()

    async def run(self, jobs: list[dict], stop_at: float) -> dict:
        """Run jobs until done or until wall-clock `stop_at` (epoch seconds): no new job starts after it; in-flight
        jobs are cancelled 20 minutes later at the latest."""
        mon = asyncio.create_task(self.monitor())
        pending = set()
        for job in jobs:
            if time.time() >= stop_at:
                print("[driver] soft deadline reached; no new jobs", flush=True)
                break
            while len(pending) >= self.max_pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            pending.add(asyncio.create_task(self.run_job(job)))
            await asyncio.sleep(0)
        if pending:
            done, pending = await asyncio.wait(pending, timeout=max(60.0, stop_at + 1200 - time.time()))
            for t in pending:
                t.cancel()
        mon.cancel()
        await self.client.aclose()
        self.calls.close()
        self.items.close()
        return {**self.stats, "elapsed_s": time.time() - self.t0, "unfinished": len(pending)}
