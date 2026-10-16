"""Ref-L4 loader for the single-box benchmark (JierunChen/Ref-L4 test split; one target box per expression).
Rows use the sb_bench format (source='refl4', context=''). Cache: parquet via sb_bench.save_cache.
  uv run --with pyarrow --with huggingface_hub --with pillow python boxes/sb_refl4.py build --out OUT.parquet [--n 2000] [--seed 0]
Eval on Modal: put the parquet at /vol/boxes/sb/sb_refl4.parquet (modal volume put boxes-data OUT.parquet boxes/sb/sb_refl4.parquet)."""
import argparse, io, json, os, random, sys, tarfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sb_bench


def load_refl4(n=2000, seed=0):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download as dl
    t = pq.read_table(dl("JierunChen/Ref-L4", "ref-l4-test.parquet", repo_type="dataset")).to_pylist()
    rng = random.Random(seed)
    t = rng.sample(t, min(n, len(t)))
    want = {}
    for r in t:
        want.setdefault(r["file_name"], []).append(r)
    imgs = {}
    with tarfile.open(dl("JierunChen/Ref-L4", "images.tar.gz", repo_type="dataset"), "r|gz") as tf:
        for m in tf:
            bn = os.path.basename(m.name)
            if m.isfile() and bn in want and bn not in imgs:
                imgs[bn] = tf.extractfile(m).read()
                if len(imgs) == len(want):
                    break
    rows = []
    for fn, rs in want.items():
        if fn not in imgs:
            continue
        for r in rs:
            x, y, w, h = json.loads(r["bbox"]) if isinstance(r["bbox"], str) else r["bbox"]
            rows.append(dict(id=f"rl4_{r['id']}", image=imgs[fn], w=int(float(r["width"])), h=int(float(r["height"])), query=r["caption"],
                             gt_box=[x, y, x + w, y + h], source="refl4", context=""))
    rows.sort(key=lambda r: r["id"])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = load_refl4(a.n, a.seed)
    sb_bench.save_cache(rows, a.out)
    print(len(rows), "rows ->", a.out)
