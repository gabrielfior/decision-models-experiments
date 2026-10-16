"""Progress page generator for the single-box experiments (reusable: re-run after every milestone).

  uv run --with pyarrow --with pillow python boxes/sb_report.py --out PAGE.html [--fetch] [--cache DIR]

Inputs
  boxes/sb_runlog.json   {"metered": float, "stop": float, "updated": str, "log": [{date, step, what, cost, status}],
                          "models": [{key, label, kind: "ref"|"run", color, main: tag|null, rl4: tag|null, note?}]}
  boxes/sb_fixed12.json  the FIXED query set (6 RF100-VL + 6 Ref-L4). Created once on first run (seeded), never changed afterwards.
  boxes/sb_results/<tag>_score.json  and  <cache>/<tag>.jsonl  predictions (absolute px boxes; fetched from the Modal volume with --fetch)
Models with missing scores/predictions are shown as 'pending' (rows) or as empty tiles; the 12 queries are always shown."""
import argparse, base64, io, json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SCR = "/private/tmp/sbl/sb_bench.parquet"
RL4 = "/private/tmp/sbl/rl4/sb_refl4.parquet"
GT = (46, 170, 90)
PALETTE = ["#d9780f", "#3b6ee6", "#8e44ad", "#c0392b", "#0d9aa0", "#b8860b", "#e0559a", "#6b7a1a"]
GROUPS = [("overall", "Main benchmark (3,809)"), ("rf100vl", "RF100-VL"), ("refl4", "Ref-L4 (2,000)"), ("refcocom", "RefCOCO-M"), ("odinw1", "ODinW-1")]


def fetch(tag, cache, what=("jsonl", "score")):
    for w in what:
        name = f"{tag}.jsonl" if w == "jsonl" else f"{tag}_score.json"
        dst = os.path.join(cache, name) if w == "jsonl" else os.path.join(HERE, "sb_results", name)
        if not os.path.exists(dst) or os.path.getsize(dst) == 0:
            subprocess.run(["uvx", "modal", "volume", "get", "boxes-data", f"boxes/sb/preds/{name}", dst, "--force"], capture_output=True)


def load_json(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


# ---------------- fixed set ----------------
def make_fixed(cache):
    """Seeded once. 6 RF100-VL (main bench) + 6 Ref-L4; stores ids, query, geometry and a <=640px JPEG per image in cache/fixed12."""
    import pyarrow.parquet as pq
    from PIL import Image
    out = []
    for path, src, k, seed in [(SCR, "rf100vl", 6, 12), (RL4, "refl4", 6, 12)]:
        t = pq.read_table(path, columns=["id", "source", "context", "query", "w", "h", "gt_box"]).to_pylist()
        t = sorted((r for r in t if r["source"] == src), key=lambda r: r["id"])
        pick = random.Random(seed).sample(t, k)
        ids = [r["id"] for r in pick]
        full = {r["id"]: r for r in pq.read_table(path, filters=[("id", "in", ids)]).to_pylist()}
        os.makedirs(f"{cache}/fixed12", exist_ok=True)
        for r in pick:
            im = Image.open(io.BytesIO(full[r["id"]]["image"])).convert("RGB")
            s = min(1.0, 640 / max(im.size)); im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))))
            im.save(f"{cache}/fixed12/{r['id']}.jpg", quality=88)
            out.append(dict(id=r["id"], source=src, context=r["context"], query=r["query"], w=r["w"], h=r["h"], gt_box=r["gt_box"]))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def thumb(q, pred, color, cache):
    from PIL import Image, ImageDraw
    im = Image.open(f"{cache}/fixed12/{q['id']}.jpg").convert("RGB")
    s = min(1.0, 320 / max(im.size)); im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))))
    k = im.size[0] / q["w"]; d = ImageDraw.Draw(im)
    d.rectangle([c * k for c in q["gt_box"]], outline=GT, width=3)
    v, conf, hit = None, None, None
    if pred and pred.get("box"):
        d.rectangle([c * k for c in pred["box"]], outline=tuple(int(color[i:i + 2], 16) for i in (1, 3, 5)), width=3)
        v, conf = iou(pred["box"], q["gt_box"]), pred.get("confidence") or 0.0
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    return base64.b64encode(b.getvalue()).decode(), v, conf


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def cell(m):
    if not m:
        return '<span class="pend">pending</span>'
    return " / ".join(f3(m.get(k)) for k in ("acc50", "acc75", "miou", "auroc"))


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def build(out, cache, do_fetch):
    rl = load_json(os.path.join(HERE, "sb_runlog.json"))
    os.makedirs(cache, exist_ok=True)
    fx_path = os.path.join(HERE, "sb_fixed12.json")
    fixed = load_json(fx_path)
    if not fixed:
        fixed = make_fixed(cache); json.dump(fixed, open(fx_path, "w"), indent=1)
    if not os.path.exists(f"{cache}/fixed12/{fixed[0]['id']}.jpg"):
        raise SystemExit("fixed12 image cache missing; rebuild requires the bench parquets (SCR/RL4 paths)")
    models = rl["models"]
    for i, m in enumerate(models):
        m.setdefault("color", PALETTE[i % len(PALETTE)])
        if do_fetch:
            for t in (m.get("main"), m.get("rl4")):
                if t:
                    fetch(t, cache)
    preds = {}
    scores = {}
    for m in models:
        p = {}
        for t in (m.get("main"), m.get("rl4")):
            f = f"{cache}/{t}.jsonl" if t else None
            if f and os.path.exists(f):
                for l in open(f):
                    if l.strip():
                        d = json.loads(l); p[d["id"]] = d
        preds[m["key"]] = p
        s = {}
        for grp, t in (("main", m.get("main")), ("rl4", m.get("rl4"))):
            if t:
                s[grp] = load_json(os.path.join(HERE, "sb_results", f"{t}_score.json"))
        scores[m["key"]] = s

    # ---- metrics table
    rows = []
    for m in models:
        s = scores[m["key"]]
        mn, r4 = s.get("main"), s.get("rl4")
        cells = {"overall": mn and mn["overall"], "rf100vl": mn and mn["per_source"].get("rf100vl"), "refcocom": mn and mn["per_source"].get("refcocom"),
                 "odinw1": mn and mn["per_source"].get("odinw1"), "refl4": r4 and r4["overall"]}
        tds = "".join(f'<td class="n">{cell(cells[g])}</td>' for g, _ in GROUPS)
        cls = "ref" if m["kind"] == "ref" else "run"
        note = f' <span class="sub">{esc(m["note"])}</span>' if m.get("note") else ""
        rows.append(f'<tr class="{cls}"><td><span class="dot" style="background:{m["color"]}"></span>{esc(m["label"])}{note}</td>{tds}</tr>')
    for x in rl.get("extra_rows", []):
        rows.append(f'<tr class="ref"><td>{esc(x["label"])} <span class="sub">{esc(x.get("note", ""))}</span></td>' + "".join(f'<td class="n">{esc(x["cells"].get(g, "–"))}</td>' for g, _ in GROUPS) + "</tr>")
    head = "".join(f'<th class="n">{esc(n)}</th>' for _, n in GROUPS)
    table = f'<div class="tablewrap"><table><thead><tr><th>Run</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'

    # ---- run log
    logrows = "".join(f'<tr><td class="mono">{esc(e["date"])}</td><td>{esc(e["step"])}</td><td>{esc(e["what"])}</td><td class="n">{esc(e.get("cost", ""))}</td><td>{esc(e["status"])}</td></tr>' for e in reversed(rl["log"]))
    logt = f'<div class="tablewrap"><table><thead><tr><th>Date</th><th>Step</th><th>What ran</th><th class="n">Cost</th><th>Status</th></tr></thead><tbody>{logrows}</tbody></table></div>'

    # ---- small multiples
    cards = []
    for q in fixed:
        tiles = []
        for m in models:
            p = preds[m["key"]].get(q["id"])
            hasrun = (m.get("main") if q["source"] != "refl4" else m.get("rl4"))
            b64, v, conf = thumb(q, p, m["color"], cache)
            if v is None:
                cap = '<span class="miss">no box</span>' if (p is not None or preds[m["key"]]) else '<span class="pend">pending</span>'
            else:
                h = v >= 0.5
                cap = f'IoU {v:.2f} · conf {conf:.2f} · <span class="{"hit" if h else "miss"}">{"hit" if h else "miss"}</span>'
            tiles.append(f'<figure><img alt="{esc(m["label"])}: {esc(q["query"])}" src="data:image/jpeg;base64,{b64}"><figcaption><span class="dot" style="background:{m["color"]}"></span>{esc(m["label"])}<br>{cap}</figcaption></figure>')
        src = {"rf100vl": "RF100-VL", "refl4": "Ref-L4"}[q["source"]]
        cards.append(f'<article class="qcard"><div class="q">“{esc(q["query"])}”</div><div class="meta">{src}{(" · " + esc(q["context"])) if q["context"] else ""} · {q["w"]}×{q["h"]}px</div><div class="tiles">{"".join(tiles)}</div></article>')
    legend = '<span class="l-gt">True box</span>' + "".join(f'<span style="--c:{m["color"]}" class="l-m">{esc(m["label"])}</span>' for m in models)

    tpl = open(os.path.join(HERE, "sb_report_tpl.html")).read()
    html = (tpl.replace("__UPDATED__", esc(rl["updated"])).replace("__METERED__", f'{rl["metered"]:.1f}').replace("__STOP__", f'{rl["stop"]:.0f}')
            .replace("__LOG__", logt).replace("__TABLE__", table).replace("__LEGEND__", legend).replace("__CARDS__", "".join(cards))
            .replace("__NMODELS__", str(len(models))))
    open(out, "w").write(html)
    print("wrote", out, f"{len(html) / 1e6:.2f} MB", "models", [m["key"] for m in models])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--cache", default="/private/tmp/sbl/rcache"); ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    build(a.out, a.cache, a.fetch)
