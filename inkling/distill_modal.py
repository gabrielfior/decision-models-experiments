"""Modal driver for the DeepSeek teacher-distillation dataset (workspace fior-labs, app `inkling-distill`).

The teacher (an open-weight DeepSeek checkpoint, MIT) is self-hosted with vLLM inside this app's GPU container; the
generation pipeline (inkling/distill_pipeline.py) runs in the same container against the local OpenAI-compatible server
with high concurrency (continuous batching). Nothing here touches the `inkling-decider` app or its volume.

    uvx modal run inkling/distill_modal.py::fetch                       # weights -> volume (CPU only)
    uvx modal run inkling/distill_modal.py::generate --jobs <jsonl> --name pilot1 --max-hours 1.5
    uvx modal volume get inkling-distill runs/pilot1 data/distill/runs/

Volume `inkling-distill` (v2): /vol/models/<repo> (weights), /vol/cache (vLLM / FlashInfer / DeepGEMM caches, so the
autotune runs once), /vol/runs/<name>/ (jobs.jsonl, items.jsonl, calls.jsonl, server.log).
Budget: this task may spend at most $150 of Modal compute; guard() refuses to launch past the global stop.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import modal

GLOBAL_STOP = 790.0 + 13.65          # compute (metered - volumes) at which nothing may launch
TEACHER = os.environ.get("DISTILL_TEACHER", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
REVISIONS = {"deepseek-ai/DeepSeek-V4.1-Flash-1017": "08c8657f02291e11b6f6b63e0e16014f8e748518",
             "deepseek-ai/DeepSeek-V4-Flash-0731": "7872f01b1d1fe23eabc4c98b48bffcef5a386062"}
GPU = os.environ.get("DISTILL_GPU", "B300:2")
V = "/vol"
VOL = modal.Volume.from_name("inkling-distill", create_if_missing=True, version=2)

dl_image = (modal.Image.debian_slim(python_version="3.12")
            .pip_install("huggingface-hub[hf_xet]>=0.34")
            .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}))

VLLM_IMAGE = "vllm/vllm-openai:v0.34.0"          # >= 0.31.0 is required for DeepseekV41ForCausalLM
vllm_image = (modal.Image.from_registry(VLLM_IMAGE, add_python=None)
              .entrypoint([])
              .run_commands("ln -sf $(command -v python3) /usr/local/bin/python")      # the image only ships python3
              .run_commands("python -m pip install 'httpx>=0.27'")
              .env({"VLLM_ENGINE_READY_TIMEOUT_S": "5400", "VLLM_USE_RUST_FRONTEND": "1",
                    "VLLM_CACHE_ROOT": f"{V}/cache/vllm", "FLASHINFER_WORKSPACE_BASE": f"{V}/cache/flashinfer",
                    "DG_JIT_CACHE_DIR": f"{V}/cache/deepgemm", "TRITON_CACHE_DIR": f"{V}/cache/triton",
                    "XDG_CACHE_HOME": f"{V}/cache/xdg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
              .add_local_file("inkling/distill_pipeline.py", "/root/distill_pipeline.py"))

app = modal.App("inkling-distill")


def compute_spend() -> dict:
    j = json.loads(subprocess.check_output(["uvx", "modal", "billing", "summary", "--json"]).decode())
    b = j.get("metered_cost_breakdown", {})
    return {"compute": float(j["metered_cost"]) - float(b.get("volumes", 0)), "llm_tokens": float(b.get("llm_tokens", 0))}


def app_spend(name: str = "inkling-distill") -> float:
    """This task's spend: hourly billing rows (complete hours only, so it lags <= 1 h) of apps named `name`."""
    out = subprocess.check_output(["uvx", "modal", "billing", "report", "--start", "2026-11-24", "-r", "h", "--json"]).decode()
    return sum(float(r["cost"]) for r in json.loads(out) if r.get("description") == name)


def guard(task_cap: float = 150.0):
    s = compute_spend()
    mine = app_spend()
    print(f"[budget] workspace compute ${s['compute']:.2f} (global stop ${GLOBAL_STOP:.2f}); inkling-distill so far ${mine:.2f} of ${task_cap:.0f}")
    if s["compute"] >= GLOBAL_STOP:
        raise SystemExit("STOP: global compute stop reached")
    if mine >= task_cap:
        raise SystemExit("STOP: task budget reached")


# ----------------------------------------------------------------------------- weights
@app.function(image=dl_image, volumes={V: VOL}, cpu=16, memory=32768, timeout=4 * 3600, retries=0)
def download(repo: str, revision: str):
    from huggingface_hub import snapshot_download
    t0 = time.time()
    p = snapshot_download(repo, revision=revision, local_dir=f"{V}/models/{repo}", max_workers=32,
                          allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.py", "*.md", "encoding/*", "inference/*"])
    VOL.commit()
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)
    print(f"[download] {repo}@{revision[:8]} -> {p}: {size / 1e9:.1f} GB in {time.time() - t0:.0f}s")
    return size


@app.local_entrypoint()
def fetch(repo: str = TEACHER):
    guard()
    print(download.remote(repo, REVISIONS[repo]))


# ----------------------------------------------------------------------------- generation (server + driver in one container)
GPU_RATE = {"B300:2": 2 * 7.10, "B200:4": 4 * 6.25, "B200:2": 2 * 6.25, "B300:1": 7.10, "B300": 7.10, "H200:8": 8 * 4.54}


def _server_cmd(model_dir: str, served: str, tp: int, max_num_seqs: int, autotune: bool) -> list[str]:
    if "V4.1" in served:
        return ["vllm", "serve", model_dir, "--served-model-name", served, "--tokenizer-mode", "deepseek_v41",
                "--tensor-parallel-size", str(tp),
                "--attention-config", '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}',
                "--kv-cache-dtype", "fp8", "--max-num-seqs", str(max_num_seqs), "--engram-config", '{"cpu_offload":true}',
                "--reasoning-parser", "deepseek_v41", "--language-model-only", "--max-model-len", "40960",
                "--kernel-config", json.dumps({"enable_flashinfer_autotune": autotune}),
                "--cpu-distributed-timeout-seconds", "7200", "--gpu-memory-utilization", "0.92",
                "--host", "127.0.0.1", "--port", "8000"]
    raise ValueError(served)


@app.function(image=vllm_image, gpu=GPU, volumes={V: VOL}, cpu=16, memory=262144, timeout=12 * 3600, retries=0)
def generate(name: str, jobs: list[dict], deadline: float, author_effort: int = 50, solver_effort: int = 50,
             max_num_seqs: int = 256, concurrency: int = 200, autotune: bool = False, smoke_only: bool = False,
             gpu: str = GPU) -> dict:
    import asyncio
    import threading
    import urllib.request

    sys.path.insert(0, "/root")
    from distill_pipeline import Driver

    t_start = time.time()
    max_hours = (deadline - t_start) / 3600          # absolute deadline: a restarted input never gets a fresh budget
    if max_hours < 0.6:
        print(f"[generate] deadline too close ({max_hours:.2f} h left); not starting", flush=True)
        return {"ready": False, "skipped": True}
    out = f"{V}/runs/{name}"
    os.makedirs(out, exist_ok=True)
    done = set()
    if os.path.exists(f"{out}/items.jsonl"):
        done = {json.loads(l)["id"] for l in open(f"{out}/items.jsonl")}
    with open(f"{out}/jobs.jsonl", "a") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    todo = [j for j in jobs if j["id"] not in done]
    print(f"[generate] {name}: {len(jobs)} jobs, {len(done)} already done, {len(todo)} to run; max {max_hours} h", flush=True)
    for d in ("vllm", "flashinfer", "deepgemm", "triton", "xdg"):
        os.makedirs(f"{V}/cache/{d}", exist_ok=True)

    tp = int(gpu.split(":")[1]) if ":" in gpu else 1
    cmd = _server_cmd(f"{V}/models/{TEACHER}", TEACHER, tp, max_num_seqs, autotune)
    print("[server] " + " ".join(cmd), flush=True)
    logf = open(f"{out}/server.log", "a")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in proc.stdout:
            logf.write(line)
            logf.flush()
            if any(s in line for s in ("ERROR", "Error", "rror:", "Loading", "loaded", "KV cache", "Maximum concurrency",
                                       "Application startup", "autotun", "CUDA graph", "Traceback", "memory", "took")):
                print("[vllm] " + line.rstrip()[:400], flush=True)

    threading.Thread(target=pump, daemon=True).start()
    ready = False
    while time.time() - t_start < min(100 * 60, max_hours * 3600 - 600):
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            ready = True
            break
        except Exception:  # noqa: BLE001
            time.sleep(10)
    t_ready = time.time() - t_start
    print(f"[server] ready={ready} after {t_ready / 60:.1f} min (rc={proc.poll()})", flush=True)
    VOL.commit()
    if not ready:
        proc.kill()
        VOL.commit()
        return {"ready": False, "startup_s": t_ready}

    engine = f"vLLM v0.34.0 OpenAI server, TP{tp} on {gpu} (Modal, self-hosted), flashinfer autotune {'on' if autotune else 'off'}"
    stop_at = deadline - 25 * 60
    drv = Driver("http://127.0.0.1:8000", TEACHER, engine, out, author_effort=author_effort, solver_effort=solver_effort,
                 concurrency=concurrency, commit=VOL.commit)
    if smoke_only:
        todo = todo[:2]
    res = asyncio.run(drv.run(todo, stop_at))
    res.update({"ready": True, "startup_s": t_ready, "wall_s": time.time() - t_start,
                "est_gpu_cost": (time.time() - t_start) / 3600 * GPU_RATE.get(gpu, 0)})
    print(f"[generate] done: {json.dumps(res)}", flush=True)
    with open(f"{out}/result_{int(time.time())}.json", "w") as f:
        json.dump(res, f)
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
    VOL.commit()
    return res


@app.local_entrypoint()
def run_jobs(jobs: str, name: str, max_hours: float = 1.5, author_effort: int = 50, solver_effort: int = 50,
             max_num_seqs: int = 256, concurrency: int = 200, autotune: bool = False, smoke_only: bool = False,
             gpu: str = GPU):
    guard()
    js = [json.loads(l) for l in open(jobs)]
    fn = generate.with_options(gpu=gpu, timeout=int(max_hours * 3600) + 600)     # hard wall-clock cap = spend cap
    deadline = time.time() + max_hours * 3600
    print(f"[run_jobs] {name}: {len(js)} jobs on {gpu}, max {max_hours} h (~${max_hours * GPU_RATE.get(gpu, 0):.0f} GPU), "
          f"deadline {time.strftime('%H:%M:%S', time.localtime(deadline))}")
    print(fn.remote(name, js, deadline, author_effort, solver_effort, max_num_seqs, concurrency, autotune, smoke_only, gpu))


@app.function(image=vllm_image, volumes={V: VOL}, cpu=2, memory=8192, timeout=900)
def probe_image() -> str:
    """CPU-only check of the serving image (vLLM version, model files on the volume) before paying for GPUs."""
    import importlib.metadata as md
    out = [f"vllm {md.version('vllm')}", f"torch {md.version('torch')}", f"httpx {md.version('httpx')}"]
    d = f"{V}/models/{TEACHER}"
    if os.path.isdir(d):
        fs = os.listdir(d)
        out.append(f"{d}: {len(fs)} entries, {sum(f.endswith('.safetensors') for f in fs)} safetensors")
    sys.path.insert(0, "/root")
    import distill_pipeline  # noqa: F401
    return "; ".join(out)


@app.local_entrypoint()
def probe():
    print(probe_image.remote())
