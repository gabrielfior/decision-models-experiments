"""Score precomputed JevBench predictions with the STOCK JevBench harness (typesafe adapter).

The model runs once (common.predict on jevbench_rows); here a tiny local server replays those
probabilities on /v1/systemone, keyed by (state, instructions), and `jevbench.cli run/summarize`
produce the official summary.json. Same harness invocation as scripts/jevbench.sh.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from inkling import common as C

sys.path.insert(0, str(C.ROOT))
import serve as S  # noqa: E402  build_answer


def _key(state, instructions) -> str:
    return json.dumps([C.P.as_text(state), C.P.as_text(instructions)])


def official_score(rows: list[dict], preds: list[dict], temps: dict, out_dir: str, name: str, port: int = 8899) -> dict:
    by_id = {p["id"]: p for p in preds}
    table = {}
    for r in rows:
        p = by_id[r["id"]]
        T = temps.get(r["qtype"], 1.0)
        prob = np.mean([C.canon(C.softmax_t(z, T), perm) for perm, z in p["logits_by_order"]], axis=0)
        table[_key(r["state"], r["instructions"])] = S.build_answer(r["qtype"], r["options"], prob)

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            q = body["questions"]["decision"]
            ans = table.get(_key(body.get("state"), q.get("instructions")))
            code, obj = (200, {"answers": {"decision": ans}, "model": name, "usage": {}}) if ans else (400, {"error": "unknown item"})
            data = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = Path(out_dir) / "jevbench" / name
    out.mkdir(parents=True, exist_ok=True)
    tasks = out / "tasks.jsonl"
    with open(tasks, "w") as f:
        for s in ("original", "easy", "hard"):
            f.write((C.ROOT / "jevbench/datasets/public" / f"{s}.jsonl").read_text())
    env = {**os.environ, "PYTHONPATH": str(C.ROOT / "jevbench")}
    py = sys.executable
    subprocess.run([py, "-m", "jevbench.cli", "run", "--tasks", str(tasks), "--adapter", "typesafe",
                    "--endpoint", f"http://127.0.0.1:{port}", "--key-env", "", "--model", name,
                    "--results", str(out / "results.jsonl"), "--raw-dir", str(out / "raw"), "--ledger", str(out / "ledger.jsonl"),
                    "--cost-basis", "no_billable_account_public_endpoint", "--reserve-usd", "0",
                    "--manifest", str(out / "manifest.json")], check=True, env=env, capture_output=True)
    subprocess.run([py, "-m", "jevbench.cli", "summarize", "--tasks", str(tasks), "--results", str(out / "results.jsonl"),
                    "--public-export", str(out / "summary.json")], check=True, env=env, capture_output=True)
    srv.shutdown()
    s = json.load(open(out / "summary.json"))
    keys = ["accuracy", "n_correct", "n_scorable", "brier_mean", "ece", "schema_validity"]
    return {k: s.get(k) for k in keys}
