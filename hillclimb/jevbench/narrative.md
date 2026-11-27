# JevBench hillclimb: running summary

**Headline so far:** 201/231 (A readout, 4 loop passes), vs 196 zero-shot with full-length states and ~214 for the Strands v2 26B-A4B target.

Training adds only +2 to +5 over zero-shot, within the ±4 seed noise. The remaining errors are hard-tier reasoning: temporal_numeric (8–12 of 15 wrong), judge_hard (5–6 of 17), and long_policy score questions (both always wrong). Correction (2026-11-24 20:xx): 'second choice in 23 of 30' counted two-option items, where rank 2 is automatic. Over 3+-option errors pooled across runs, the correct option is rank 2 in 56%, rank 3 in 27% and rank 4+ in 18%.

## In flight (2026-11-24)
- Six Phase 2 variants re-run with full-length states (r-*), about 2 h.
- C and E trained with code-labelled synthetic data (f-c3-s0, f-e-s0), about 10 h.
- DeepSeek-V4.1-Flash distillation data (distill-agent), capped at $150.
- Hard-dev scoring of the baselines.

## 2026-11-24 — full-state re-runs of the Phase 2 variants (30k rows, seed 0)

| run | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|
| A r-a0 | 0.761 | 0.576 | 198 / 199 |
| B r-b-qb | 0.795 | 0.538 | 170 / 173 |
| C r-c-post3 | 0.779 | 0.581 | 198 / 195 |
| C r-c-post0 | 0.758 | 0.579 | 199 / 204 |
| D r-d-p2 | 0.771 | 0.525 | 188 / 188 |
| E r-e-pure | 0.787 | 0.592 | 198 / 197 |

Dev alone misranks B (best dev, worst Jev). Hard-dev puts B and D last, matching the test set, so the selector is dev + hard-dev
(paired McNemar, hillclimb/compare.py). Incumbent for the hillclimb: E pointer head (best hard-dev). The A/C/E JevBench
spread (198-199) is inside seed noise; the 204 tta2 is the max of 12 numbers and is not a headline.
User priorities (budget ~$250-300 left): F pause tokens, code-labelled synth, recipe tuning + soup, DeepSeek distillation; reserve ~$60 for the final.

## 2026-11-24 10:5x — C-post3 + 30k code-labelled synth (f-c3-s0) vs its no-synth control
dev 0.788 vs 0.798 (paired: -10, p=0.37), Jev 199/198 vs 198/197. Synth gives no gain at ~7x the cost ($78 vs $11). Hard-dev is not used
here (same generator as the synth training data). Verdict: revert; no more synth spend unless f-e-s0 says otherwise.

## 2026-11-24 11:3x — E pointer + 30k synth (f-e-s0) vs incumbent r-e-pure (no synth)
dev 0.786 vs 0.787, Jev 188/189 vs 198/197. Second synth round with no selection gain (and a test drop). Synthetic data closed as a lever.

## 2026-11-24 12:0x — round h1: F pause tokens (K=16, before tail) on E pointer
dev 0.794 vs 0.787 (paired +7, p=0.49), hard-dev 0.580 vs 0.592 (-18 items), Jev 196/194 vs 198/197. Mixed and inside noise: reverted.
## round h2 launched: E pointer + DeepSeek distill (8,382 rows) replacing 18k open rows (train9k9,open:12000,distill), soft-weight 0.5.
Teacher check: 97.4% on 310 hard-dev rows (temporal_numeric 60/60, long_policy 55/60); votes near-unanimous, so soft targets ~ smoothed one-hots.
## round h3 launched in parallel: E pointer, LoRA rank 128 (recipe tuning), 30k rows

## 2026-11-24 14:2x — round h3: E pointer, LoRA rank 128
dev 0.790 vs 0.787, hard-dev 0.579 vs 0.592, Jev 194/195 vs 198/197. No gain: reverted. h1 and h3 both land at hard-dev ~870,
so the incumbent's 888 may be a lucky seed. Launched h4: incumbent recipe with seeds 1 and 2 (noise estimate, and the soup ingredients if E-pure stays best).
- 15:3x: h2 was preempted by Modal at ~step 930 (~3.5 h, ~$22 lost) and restarted from step 0 (no checkpoint/resume in train.py); new ETA ~7 h.

## 2026-11-24 16:2x — seed noise of the incumbent recipe (E pointer, 30k rows)
| seed | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|
| 0 | 787 | 888 | 198 / 197 |
| 1 | 794 | 864 | 193 / 196 |
| 2 | 784 | 890 | 197 / 196 |
Seed spread: dev ±5, hard-dev ±13, Jev ±3. F pause (794/870/196) and rank 128 (790/869/194) sit inside it: plateau on single-seed changes.
Next: 3-seed weight soup of E-pure (export.py --verify now also scores dev + hard-dev). Distill round h2 still running (preempted once).

## 2026-11-24 16:4x — 3-seed soup of E pointer (soup-e-pure-3): new incumbent
Decision-only export (no lm_head, verified). dev 804 (seeds 787/794/784), hard-dev 894 (888/864/890), Jev 198 plain / 199 tta2.
Paired vs r-e-pure: dev +17, p=0.057 -> keep. Gains on selection; JevBench flat (198 -> 198/199), inside ±3 seed noise.

## 2026-11-24 17:0x — user stopped the hillclimb
User: JevBench is not improving; h2 distill round killed at step ~400/1893 (after one preemption). No result. Best: soup-e-pure-3 (Jev 198/199).

## 2026-11-24 18:0x — option 1: inference-only loop-pass sweep on the soup (no retraining)
| passes | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|
| 3 | 804 | 894 | 198 / 199 |
| 4 | 749 | 738 | 178 / 183 |
| 5 | 720 | 608 | 167 / 172 |
| 6 | 777 | 771 | 184 / 183 |
Extra passes at inference hurt: the adapter is tied to the pass count it was trained at. Option 2 launched: E pointer trained at 4 passes, seeds 0-2 (h5-e-p4-s*), then soup.
Option 4 (computed date/amount hints) being built by hints-agent (local, no Modal).

## 2026-11-24 19:5x — option 2/4 results; user stopped all training
- E pointer trained at 4 passes, seeds 0-2: dev 791/786/786, hard-dev 915/884/867, Jev 194/199/197 (tta2 197/197/198). Seed means tie the 3-pass recipe (dev 788 vs 788, Jev ~197 vs ~196).
- E + computed hints, seed 0: dev 786, hard-dev 909 (temporal_numeric 140/300 vs ~127), Jev 192/194. Only ~3% of training rows carried a hints block.
- soup-e-p4-3 export was stopped mid-run by the user's kill (no result). Spend $612 of $800.

## 2026-11-24 20:xx — diagnosis: why training on Inkling did not move JevBench
Analysis from results.jsonl probabilities only (no item text). Scripts: scratchpad why/{items,noise,flip,shape}.py.
1. **Training changes calibration, not answers.** Hard tier: zero-shot 81/111, mean over 15 trained runs 80.1. Original tier 67 -> 68.8, easy 48 -> 48.
   Per-item margin correlation zero-shot vs trained r = 0.84 (0.84 on hard). Zero-shot-wrong items fixed by >=80% of runs: 3; broken: 2.
   Items zero-shot got wrong by margin < -0.1 are right in only 7-22% of trained runs.
2. **Errors are shared across every Inkling run.** Probability-average of 15 runs = 197; of the 3 E seeds = 199. 16 items wrong in all 15 runs,
   168 right in all; 47 flip. Same-recipe seeds disagree on 23-29 items; that is training-seed noise, not inference: the soup scored twice
   (export --verify vs loop_sweep p3) is bit-identical on Jev, dev and hard-dev.
3. **The selectors measure something else.** Training moved dev 722 -> ~788 and hard-dev 794 -> ~880 while the Jev hard tier stayed flat.
   (Across trained runs Jev spans 192-199, inside seed noise, so no run-level correlation can be read.) Errors do not depend on prompt length or option count.
4. **Torso comparison (JevBench v1.4.2 leaderboard, public 231, other harnesses):** frozen Gemma-4-12B-it (Cygnet) 203, frozen Qwen3.8-Flash-Next 207,
   frozen Qwen3.8-27B 199-201, Qwen3.6-35B-A3B 188-207. Inkling zero-shot 196 is in the pack, below the best frozen torsos by 7-11.
5. **Strands v2 recipe (repo configs, read 2026-11-24):** gemma-4-26B-A4B-it (instruct), LoRA r64 + r8 per expert, 1 epoch, lr 1e-4, CE only,
   3-seed weight average + one temperature, single pass, no TTA. That is our recipe. The difference is data: 17.48M rows / 8.87B tokens,
   72% LLM-written from task specs (writer not named), vs our 30k rows (~580x). Self-reported 26B-A4B 92.6 (~214), E2B 87.4 (~202).
Conclusion: at our data scale the score is the torso's zero-shot score + ~2. Inkling is a mid-pack zero-shot torso and an expensive one to train
(looped layers; 30k rows = 2.3 h / ~$14 on B200), which makes the data-scale route that lifted Strands costly. Distillation (h2) was never measured.

## 2026-11-25 — option 1: zero-shot torso screen (inkling/torso_screen.py, our prompt in each model's chat template, thinking off)
| torso (frozen) | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|
| Inkling-2-Mini (baseline) | 722 | 794 | 196 / 196 |
| gemma-4-12B-it | 720 | 535 | 170 / 178 |
| gemma-4-26B-A4B-it (Strands v2 torso) | 738 | 635 | 180 / 188 |
| gemma-4-31B-it | 760 | 677 | **202 / 205** |
Qwen3.8-Flash-Next skipped (180B params). Gemma is weak on our code-generated hard-dev (choice rows near chance) but
31B beats every trained Inkling run on Jev untrained. Leaderboard frozen numbers (Cygnet 12B 203) used other prompts.

## 2026-11-25 — option 2: cross-torso ensemble (hillclimb/ensemble.py, weight on dev+hard-dev only)
| ensemble | w_inkling (selected) | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|---|
| soup + gemma-4-12B | 1.0 | 804 | 894 | 198 / 199 (no gain) |
| soup + gemma-4-26B-A4B | 1.0 | 804 | 894 | 198 / 199 (no gain) |
| soup + gemma-4-31B | 0.6 | 796 | 909 | **208 / 207** |
Sensitivity (reported, not used for selection): Jev plain across w = 0..1: 202 205 211 211 211 209 208 203 202 201 198,
so any w in 0.1-0.7 gives 203-211. The two torsos make different errors; the ensemble beats both members.
Decision-only: both members read only option-code logits; a shipped Gemma member needs the same export as Inkling
(keep lm_head rows for the 255 codes only). Not yet built. Spend $616 of $800.

## 2026-11-27 — base-model investigation: four more torsos (zero-shot screen + ensemble with the soup)
Candidates from the JevBench v1.4.2 board and HF listings; same harness as above. Skipped: Qwen3.8-Flash-Next (180B),
GigaChat4-37B-A4B (remote code, non-open license), Raon-1-mini (remote code, 2 days old), diffusiongemma (diffusion LM).
| torso (frozen) | dev | hard-dev | Jev plain / tta2 | soup + torso: w_inkling, dev, hard-dev, Jev plain / tta2 |
|---|---|---|---|---|
| Qwen3.8-27B | 743 | 763 | **198 / 200** | 0.9, 807, 900, 200 / 199 |
| Qwen3.6-35B-A3B | 735 | 633 | 189 / 186 | 1.0 (no gain) |
| granite-4.2-30b | 717 | 657 | 183 / 184 | 1.0 (no gain) |
| Nanbeige4.3-33B | 691 | 713 | 186 / 186 | 1.0 (no gain) |
Qwen3.8-27B is the best new zero-shot torso on Jev and hard-dev (choice 477/992 vs gemma-4-31B 361/992), but its errors overlap
Inkling's, so the dev-selected weight barely uses it (+2 Jev). gemma-4-31B stays the best single torso (202/205) and best
partner (208/207). Full table in docs/base-model-screen.md.
