---
name: box-model-workflow
description: Continue the decision-models-experiments work on image bounding-box models (single-box and multi-box heads on Qwen3-VL, Qwen3.5 or Cloudflare Clef-flash, scored on RF100-VL, Ref-L4, RefCOCO-M and ODinW-13). Use whenever the user mentions boxes, bounding boxes, grounding, referring expressions, Jev Box, Typesafe Box, Clef-flash fine-tuning, plain bins, sb_bench, the boxes/ folder, RF100-VL, Ref-L4, Roboflow inference baselines or the box progress page, even if they do not name this skill. It carries the repo state, run commands, budget rules and pitfalls so a fresh session can resume without rediscovery.
---

# Box model workflow (decision-models-experiments)

Goal of the project: a Jev-style model that reads an image plus a query and returns exactly one box and a calibrated confidence in one forward pass. Best result so far: Clef-flash 9B with a "plain bins" head, in-domain RF100-VL data and a crop-refine pass (main benchmark Acc@0.5 .812, Ref-L4 .858; not zero-shot). The user cares about honest comparison against zero-shot Qwen-VL baselines, calibrated confidence, and a small compute bill.

## Orient before doing anything (about 5 minutes)

1. Read `docs/box-handoff.md` (state, commands, rules, pitfalls), then `docs/single-box-results.md` for numbers. `docs/box-development-log.md` has the timeline and commit hashes; `docs/single-box-options.md` has architecture options and benchmarks.
2. Check the money before planning GPU work: `modal profile current` must print `fior-labs` (else `modal profile activate fior-labs`), then `uvx modal billing summary --json | grep metered_cost`. The $300 allowance started from a metered baseline of 329.69; the last reading was about 567.8. Ask the user for more budget before planning anything that could cross the remaining margin. Agents' own cost estimates have run 1.5 to 2 times under the metered bill, so leave margin.
3. `git log --oneline | head` and `git status` to see anything newer than the docs.

## Working agreements (they come from the user's explicit requests)

- Chat replies short and plain. Run long work through background subagents and report results, not process. When the user needs to judge something visually, build an HTML page (Artifact tool) with the actual output boxes, not only tables.
- Commit after every finished step: `git add` specific paths, never `.agents/`, `.claude/` (except a skill file added on purpose), `blog/` or `skills-lock.json`. End the message with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Zero-shot discipline: no benchmark test images in training. A variant that trains on RF100-VL train images is "in-domain" and must be labelled "not zero-shot" wherever it appears.
- Roboflow hosted models are comparison baselines only. The key is `ROBOFLOW_API_KEY` in the repo `.env`; never print or store it. Credit use per call is unknown, so keep calls small.
- Write results to `docs/` as you go, so the next session starts from the files, not from chat history.

## How to run things

All GPU work goes through `boxes/sb_modal.py` (Modal app `boxes-sb`, volume `boxes-data`, add `--big` for 8-9B trunks on A100-80GB). The entrypoints are `build`, `build_rf`, `train`, `evaluate` and `zeroshot`; exact flags and examples are in `docs/box-handoff.md` section 4 and the module docstring. Typical loop for a new variant:

1. Smoke test tiny (`--max-steps 6`, `--limit` on eval) to catch bugs for under $1.
2. Check billing, then launch the real run with `--max-minutes` as a hard timeout. Runs that resume after Modal preemption restart Adam state, which is fine.
3. Evaluate on the main benchmark and Ref-L4 (`--bench sb_refl4.parquet`), with `--refine 1` for the crop-refine pass.
4. Score with `boxes/sb_bench.py` (Acc@0.5, Acc@0.75, mean IoU, confidence AUROC, ECE) and copy the score JSON into `boxes/sb_results/`.
5. Add the run to `boxes/sb_runlog.json`, regenerate the progress page with `boxes/sb_report.py --fetch`, republish the same artifact path, and commit.

## Pitfalls that already cost time

- Left padding: `boxes/train_lora.py` `T.encode()` silently resets `padding_side` to right, which corrupts batched generation. Assert left padding wherever you generate or read the last token.
- Clef-flash: load it as a plain Qwen3.5 vision-language model and ignore its own decision head. Zero-shot it often returns no box or broken JSON; for text generation set `eos_token_id=[<|im_end|>]`.
- Base Qwen3.5 needs an empty think block prefilled before generation.
- Benchmark caches (1 GB) live on the Modal volume; local copies disappear between sessions.
- Grounding DINO on Roboflow needs lowercase queries. The hosted OWLv2 endpoint accepts only visual exemplars.

## Judging results

Single runs at one seed differ by about 0.01 Acc@0.5, so do not rank trunks or recipes on gaps that small. Compare like with like: same benchmark, same resolution, same refine setting, zero-shot against zero-shot. Call out when a Qwen-based model may have seen RefCOCO/COCO in pretraining. A head's strength here is confidence quality (AUROC about .95 against .75-.79 for zero-shot generation), so report AUROC and ECE next to accuracy.

## Open items worth offering

Qwen3.5-9B in-domain run, calibrated combination of the two refine passes, bin heads initialised from number-token embeddings, the 16-layer cut on the final recipe, a larger Roboflow comparison, multiple seeds. Full list in `docs/box-handoff.md` section 7.
