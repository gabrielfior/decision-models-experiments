# JevBench hillclimb: running summary

**Headline so far:** 201/231 (A readout, 4 loop passes), vs 196 zero-shot with full-length states and ~214 for the Strands v2 26B-A4B target.

Training adds only +2 to +5 over zero-shot, within the ±4 seed noise. The remaining errors are hard-tier reasoning: temporal_numeric (8–12 of 15 wrong), judge_hard (5–6 of 17), and long_policy score questions (both always wrong). These are near misses: the correct answer is the model's second choice in 23 of 30 errors.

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
