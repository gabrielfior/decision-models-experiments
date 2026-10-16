"""Roboflow hosted-inference baselines on the single-box benchmark (boxes/sb_bench.py).

  run    : python boxes/sb_roboflow.py run MODEL --n 40 --out preds_MODEL.jsonl [--cache sb_bench.parquet] [--per-source]
           MODEL in yolo_world | grounding_dino | owlv2 | sam3 | lmm:<model_id>
           Samples n queries (stratified across sources, seed 0; --skip-first-k to continue after an earlier run),
           takes the highest-confidence box per query, appends {id, box(xyxy px), confidence, n_dets, time} to the JSONL
           (resumable; ids already present are skipped). One HTTP call per query.
  score  : python boxes/sb_roboflow.py score preds_MODEL.jsonl [more.jsonl ...]   -> metrics via sb_bench.score
ROBOFLOW_API_KEY is read from the environment or the repo .env; never printed.
Thresholds are set very low so that a box is nearly always returned (we take top-1 anyway): yolo_world confidence .001,
grounding_dino box_threshold/text_threshold .01, owlv2 confidence .001, sam3 output_prob_thresh .01 (mask polygon -> bbox).
"""
import argparse, base64, collections, io, json, os, random, sys, time, urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sb_bench

BASE = "https://infer.roboflow.com"
MAX_SIDE = 1600


def api_key():
    k = os.environ.get("ROBOFLOW_API_KEY")
    if not k:
        env = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
        for l in open(env):
            if l.startswith("ROBOFLOW_API_KEY="):
                k = l.split("=", 1)[1].strip().strip("'\"")
    return k


def prep(row):
    """-> (base64 jpeg, scale) ; image downscaled if longest side > MAX_SIDE; boxes returned must be divided by scale."""
    from PIL import Image
    im = Image.open(io.BytesIO(row["image"])).convert("RGB")
    s = 1.0
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return base64.b64encode(b.getvalue()).decode(), s


def post(path, body, key, retries=3):
    for a in range(retries):
        req = urllib.request.Request(f"{BASE}{path}?api_key={key}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:200]
            if e.code in (429, 500, 502, 503, 504) and a < retries - 1:
                time.sleep(3 * (a + 1)); continue
            return {"_error": f"{e.code} {msg}"}
        except Exception as e:
            if a < retries - 1:
                time.sleep(3); continue
            return {"_error": str(e)[:200]}


def _cxcywh(p):
    return [p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2]


def _poly_box(masks):
    xs, ys = [], []
    for poly in masks:
        for pt in poly:
            xs.append(pt[0]); ys.append(pt[1])
    return [min(xs), min(ys), max(xs), max(ys)] if xs else None


def call(model, b64, query, key):
    """-> list of (box_xyxy in sent-image px, conf) or ('error', msg)."""
    img = {"type": "base64", "value": b64}
    if model == "yolo_world":
        r = post("/yolo_world/infer", {"image": img, "text": [query], "yolo_world_version_id": "l", "confidence": 0.001}, key)
    elif model == "grounding_dino":
        r = post("/grounding_dino/infer", {"image": img, "text": [query], "box_threshold": 0.01, "text_threshold": 0.01}, key)
    elif model == "owlv2":
        r = post("/owlv2/infer", {"image": img, "training_data": [], "text": [query], "confidence": 0.001}, key)
    elif model == "sam3":
        r = post("/sam3/concept_segment", {"image": img, "prompts": [{"type": "text", "text": query}], "output_prob_thresh": 0.01,
                                           "format": "polygon"}, key)
        if "_error" in r:
            return r["_error"]
        out = []
        for pr in r.get("prompt_results", []):
            for p in pr.get("predictions", []):
                m = p["masks"]
                bx = _poly_box(m) if isinstance(m, list) else None
                if bx:
                    out.append((bx, p["confidence"]))
        return out
    else:
        raise SystemExit("unknown model " + model)
    if "_error" in r:
        return r["_error"]
    return [(_cxcywh(p), p["confidence"]) for p in r.get("predictions", [])]


def sample(rows, n, seed=0, skip=0):
    """n queries stratified over sources (round robin), deterministic; skip the first `skip` of each stream."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    srcs = sorted(by)
    out, i = [], skip
    while len(out) < n and any(i < len(by[s]) for s in srcs):
        for s in srcs:
            if i < len(by[s]) and len(out) < n:
                out.append(by[s][i])
        i += 1
    return out


def run(a):
    key = api_key()
    rows = sb_bench.load_cache(a.cache)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    todo = [r for r in sample(rows, a.n, skip=a.skip_first_k) if r["id"] not in done]
    calls = errs = 0
    with open(a.out, "a") as f:
        for r in todo:
            b64, s = prep(r)
            t0 = time.time()
            res = call(a.model, b64, r["query"], key)
            calls += 1
            if isinstance(res, str):
                errs += 1
                rec = dict(id=r["id"], box=None, confidence=0.0, n_dets=0, error=res)
            elif not res:
                rec = dict(id=r["id"], box=None, confidence=0.0, n_dets=0)
            else:
                bx, c = max(res, key=lambda x: x[1])
                rec = dict(id=r["id"], box=[v / s for v in bx], confidence=float(c), n_dets=len(res))
            rec["time"] = round(time.time() - t0, 2)
            f.write(json.dumps(rec) + "\n"); f.flush()
    print(f"{a.model}: {calls} calls, {errs} errors -> {a.out}")


def score(a):
    rows = {r["id"]: r for r in sb_bench.load_cache(a.cache)}
    preds = {}
    for p in a.preds:
        for l in open(p):
            if l.strip():
                d = json.loads(l); preds[d["id"]] = d
    sub = [rows[i] for i in preds if i in rows]
    m = sb_bench.score(sub, preds)
    print(sb_bench.fmt(m))
    if a.json:
        json.dump(m, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("model"); r.add_argument("--n", type=int, default=40); r.add_argument("--out", required=True)
    r.add_argument("--cache", default=sb_bench.DEFAULT_CACHE); r.add_argument("--skip-first-k", type=int, default=0)
    s = sp.add_parser("score"); s.add_argument("preds", nargs="+"); s.add_argument("--cache", default=sb_bench.DEFAULT_CACHE)
    s.add_argument("--json")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)
