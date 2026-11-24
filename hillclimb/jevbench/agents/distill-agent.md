# distill-agent notes

Running log of the DeepSeek teacher-distillation dataset (data/distill/). Times are -03 (2026-11-24).

## Spend checkpoints
| time | workspace compute (metered - volumes) | inkling-distill app spend | note |
|---|---|---|---|
| 07:41 | $277.72 (metered 331.36, volumes 53.63, llm_tokens 0) | $0 | baseline before any launch; other inkling-decider jobs are running, so my spend is metered per app (`modal billing report -r h`, description `inkling-distill`) plus a client-side GPU-hour tally |

## Teacher and engine
- Found that Modal sells `deepseek-ai/DeepSeek-V4.1-Flash-1017` as a per-token Model API (shared endpoint, $0.25 / $1.00 per MTok in/out). That would have been cheaper and safer than self-hosting, but creating it needs a workspace proxy token, and creating credentials was denied by the permission system. So: self-host, as the brief says.
- Self-host plan: weights (510 GB, MIT, rev 08c8657f) into volume `inkling-distill` with a CPU function; serve with vLLM v0.34.0 (recipe: >= 0.31, `--tokenizer-mode deepseek_v41`, TP2 + Engram CPU offload on Blackwell, reasoning parser `deepseek_v41`). GPU: 2x B300 ($14.20/h). The recipe warns of a 75-90 min FlashInfer autotune on first boot (seen on GB300), so caches live on the volume.
- Fallback if V4.1 will not serve: `deepseek-ai/DeepSeek-V4-Flash-0731` (MIT, 167 GB) with SGLang on 1x B300, the configuration of Modal's own example.

## Sources for family descriptions
Descriptions only, paraphrased: jevbench/README.md, jevbench/IMPLEMENTATION.md, docstrings of inkling/build_synth_data.py, and the authoring spec section of jevbench/datasets/HARD-TIER.md (a description of the families, not item text; not one of the three files the brief named, logged here). No JevBench item text is ever put into a teacher prompt.

## Log
- 07:45 launched `fetch` (CPU download of V4.1-Flash-1017 into the volume), app ap-xBGWVjjIjEmGeNEAT118Ud.
- 07:50-08:00 wrote inkling/distill_pipeline.py (family descriptions, author/solver prompts, parsers, async driver), inkling/build_distill_data.py (seeds + assembly), inkling/distill_modal.py (download, vLLM server + driver in one GPU container with a hard wall-clock cap). Checked the vLLM 0.34.0 source: DeepseekV41ForCausalLM is native; `--kernel-config '{"enable_flashinfer_autotune": false}'` skips the long FlashInfer autotune; reasoning text comes back in `message.reasoning`; thinking and effort go in `chat_template_kwargs` (`thinking`, `reasoning_effort` 1-100).
- Protocol details decided in code: qtype, n_options and the gold for noul (yes/no 50/50) and score (uniform level) are drawn in the seed and the author is told the target; choice options are shuffled in code after authoring (gold position uniform); solvers 1+2 run in parallel and solver 3 is skipped only when both disagree with the author (then no majority is possible), so every keepable item gets k=3 votes.
- 08:05 first build of the serving image failed (`vllm/vllm-openai:v0.34.0` ships only `python3`); fixed with a symlink. CPU probe: vllm 0.34.0, torch 2.14.0. Download at 24/48 shards after ~25 min.
- 08:27 download done: 510.3 GB in 2,162 s. inkling-distill spend so far $0.30 (download, probes).
- 08:28 pilot1 launched: 52 jobs (44 train, 8 dev), 2x B300, vLLM TP2 + Engram CPU offload, autotune off, author/solver effort 50, hard cap 1.25 h (~$21 incl. CPU/RAM). Workspace compute $321.38 at launch (others are spending too).
- 08:44 pilot1 done: server ready in 9.8 min (weights 214 s, engine init 262 s), 52 jobs in 5.6 min, 49 kept (2 solver-majority disagreements, 1 author output unusable after retry), 0 errors. Output tokens: author mean ~9.5k (long_policy ~14.7k, of which ~10k thinking; 5 of 56 author calls hit the 16k cap), solver mean ~0.8k. Peak ~2.4k output tok/s at ~50 concurrent jobs. Est. cost 930 s x ~$17/h = ~$4.4.
- Pilot review: items are realistic and multi-step; one disagreement was a real author slip (judge item whose response broke the requested date format; the solvers said no), so the filter works. Problems fixed before the full run: (1) option descriptions spelled out the reasoning path ("total if old plan covers 1-13 Sep ...") -> prompt now requires outcome-only descriptions; (2) long authors truncated -> author max_tokens 24k for long_policy/multi_hop; (3) 5 of 49 kept rows hit the JevBench 8-gram gate, 3 of them judge instructions echoing "does the response fully and correctly satisfy the request" (my judge description paraphrased the HARD-TIER spec too closely) -> judge description reworded; every prompt string and 300 rendered author prompts now checked against the Gate: 0 hits; (4) Inkling tokenizer is ~1.6-1.9 tokens/word, so long_policy requests are 1,800-3,300 words (3,300 words ~ 5,350 tokens) with a 1,400-word floor in the parser; (5) the time cap is now an absolute deadline passed from the client. Pilot rows are NOT used in train/dev (old option rule); their calls stay in the log.
