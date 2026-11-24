# Variant D: fewer loop passes

Inkling-2-Mini runs core layers 6..17 three times (6 pre + 12 x 3 + 6 post = 48 layer applications).
Variant D keeps variant A's token readout (255 option-code rows of lm_head, no full-vocab head) and
lowers `loop_num_passes` to 2 (36 applications) or 1 (24) via the shared `--loop-passes N`.

Code: `inkling/variants/d_loops.py` (`--variant d_loops`).
- `prepare_model` prints the pass count as loaded, then re-asserts N on the text model's config (the
  forward reads `self.config.loop_num_passes` at call time; grep of transformers 5.24 shows nothing
  built at construction depends on it).
- `build` counts decoder-layer calls in one real forward with hooks and aborts unless it equals
  24 + 12 (N - 1).

## Summary report

D = variant A's token readout plus the shared `--loop-passes N` (core layers 6-17 run N times). The flag works on its own; hooks counted 48/36/24 layer applications for N=3/2/1.

| run | N | dev acc (n) | dev Brier | Jev plain | Jev tta2 | Jev Brier | s/item | wall h | $ |
|---|---|---|---|---|---|---|---|---|---|
| p2-d-zs-p3 | 3 | .720 (200) | .365 | 183 | 180 | .255 | .054 | .02 | .15 |
| p2-d-zs-p2 | 2 | .370 (200) | .663 | 76 | 108 | .709 | .039 | .02 | .10 |
| p2-d-zs-p1 | 1 | .280 (200) | .683 | 76 | 91 | .696 | .025 | .02 | .10 |
| p2-d-pilot-p2 | 2 | .710 (200) | .365 | 182 | 184 | .297 | .060 | .05 | .34 |
| p2-d-pilot-p1 | 1 | .390 (200) | .662 | 86 | 74 | .693 | .037 | .04 | .24 |
| p2-d-zs-p3-dev1k | 3 | .721 (1000) | .366 | 183 | 180 | .249 | .055 | .04 | .23 |
| **p2-d-p2-s0** | 2 | **.775** (1000) | .302 | 175 | 179 | .283 | .058 | 1.20 | 7.50 |
| p2-d-p1-s0 | 1 | .720 (1000) | .366 | 165 | 165 | .371 | .037 | .73 | 4.54 |
| p2-a-A0 (A's reference, not mine) | 3 | .775 (1000) | .300 | 186 | 184 | .258 | .082 | 1.68 | - |

zs = zero-shot; pilots = 400 rows (pilot-a, 3 passes: dev .740).

- **Zero-shot, fewer passes collapse.** At 1 or 2 passes the model picks "A" on 97-99% of choice questions.
- **Fine-tuning at 2 passes recovers dev fully**: 775 vs A0's 775, Brier .302 vs .300, at 0.71x time per item. JevBench does not recover: 175/179 vs 186/184. The −11 plain gap exceeds the stated ±4 noise, single seed each.
- **1 pass recovers only to the 3-pass zero-shot level** (dev .720), at 0.45x time per item. JevBench 165.

Chosen config (by dev): `--variant d_loops --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0 --loop-passes 2`.

Caveat: the config keeps `loop_config.num_passes=3`, so export or reload via `to_dict` silently reverts to 3 passes (verified); `d_loops` syncs it. Spend: about $14 of $60.

## Pre-registered decision rule (written before any results)

- Selection between my configs uses dev accuracy (`dev_plain.acc`, 1,000 dev rows in comparison runs) only.
- 1-pass comparison run: launch it (alongside the 2-pass one) if the 1-pass 400-row pilot trains
  sanely (loss falls) and its dev_plain.acc on 200 rows is >= 0.60 (pilot-a, 3 passes, same flags: 0.74),
  i.e. the gap is small enough that 75x more training could plausibly close it. If it is below 0.60,
  run 1 pass only after the 2-pass comparison run shows recovery (2-pass dev within 2 points of the
  3-pass reference on the same recipe). JevBench is never used for this decision.

**Deviation note, added after the 2-pass run.** When p2-d-p2-s0 finished, the 3-pass same-recipe
reference (variant A, runs/p2-a-A0) had no metrics yet. I launched the 1-pass comparison run anyway,
on dev only, for three reasons:
- The 2-pass run trained cleanly to dev 0.775 (n=1000).
- On the 106 dev rows it shares with the 200-row subset, it scores 79, against 76 for 3-pass zero-shot and 77 for pilot-a. That shows "no worse than" at that n, not proven recovery.
- The 1-pass run costs about $6 of the remaining ~$50, and a negative result also answers Q2.

To keep Q2 answerable on dev regardless, I also ran a cheap 3-pass zero-shot on the same 1,000 dev rows.

## Results

### Q1: zero-shot accuracy versus pass count, plus 400-row pilots (B200, dev = the same 200 rows, seed 123)

Did the setting take effect? The shared `--loop-passes` alone works: the loaded text config already
showed the requested value. The stale `loop_config` dict still says 3 but the forward never reads it,
and `d_loops` syncs it anyway. The hooks counted 48 / 36 / 24 decoder-layer applications for
3 / 2 / 1 passes.

| run | passes | dev acc | dev Brier | Jev plain | Jev tta2 | Jev Brier plain | s/item | wall h | ~cost $ |
|---|---|---|---|---|---|---|---|---|---|
| p2-d-zs-p3 (zero-shot control) | 3 | 0.720 (144/200) | 0.365 | 183 | 180 | 0.255 | 0.0541 | 0.02 | 0.15 |
| p2-d-zs-p2 (zero-shot) | 2 | 0.370 (74/200) | 0.663 | 76 | 108 | 0.709 | 0.0392 | 0.02 | 0.10 |
| p2-d-zs-p1 (zero-shot) | 1 | 0.280 (56/200) | 0.683 | 76 | 91 | 0.696 | 0.0251 | 0.02 | 0.10 |
| pilot-a (reference, 400 rows) | 3 | 0.740 (148/200) | 0.365 | 186 | 187 | 0.258 | 0.0810 | 0.07 | 0.42 |
| p2-d-pilot-p2 (400 rows) | 2 | 0.710 (142/200) | 0.365 | 182 | 184 | 0.297 | 0.0596 | 0.05 | 0.34 |
| p2-d-pilot-p1 (400 rows) | 1 | 0.390 (78/200) | 0.662 | 86 | 74 | 0.693 | 0.0370 | 0.04 | 0.24 |

The pilots use `--rows train9k9 --max-rows 400 --dev-n 200`, matching pilot-a's flags.
s/item = `jev_s_per_item`, JevBench eval at batch 8 over two orders. Zero-shot runs have no
LoRA; fine-tuned runs carry unmerged LoRA (attention plus experts), which costs about 50% extra at
3 passes (0.054 vs 0.081). Compare zero-shot rows with each other and fine-tuned rows with each other.

Training step time over 25 steps (400-row pilots): 3 passes 5.6 s, 2 passes 3.8 s, 1 pass 2.3 s.

Reading:
- Removing one pass zero-shot is catastrophic: JevBench drops from 183 to 76 and dev from 0.72 to 0.37. The
  core is trained to iterate; its pass-1 and pass-2 states are not usable final states.
- 25 LoRA steps at 2 passes recover almost all of it: dev 0.71 vs 0.74, a tie on 200 rows, and JevBench 182 vs 186.
- 25 steps at 1 pass recover almost nothing: dev 0.39. Loss falls from 2.9 to about 1.1, against about 0.7 at 3 passes.
- Per the rule above, the 1-pass pilot (0.39) is below 0.60, so the 1-pass comparison run waits for the 2-pass result.

### Q2: comparison recipe (`--rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0`, B200, dev = same 1,000 rows)

| run | passes | dev acc (n=1000) | dev Brier | Jev plain | Jev tta2 | Jev Brier plain/tta2 | s/item | wall h | ~cost $ |
|---|---|---|---|---|---|---|---|---|---|
| p2-a-A0 (variant A, other agent; reference) | 3 | 0.775 | 0.300 | 186 | 184 | 0.258/0.266 | 0.0815 | 1.68 | 10.5 |
| **p2-d-p2-s0** | 2 | **0.775** | 0.302 | 175 | 179 | 0.283/0.286 | 0.0577 | 1.20 | 7.5 |
| p2-d-p1-s0 | 1 | 0.720 | 0.366 | 165 | 165 | 0.371/0.366 | 0.0367 | 0.73 | 4.5 |
| p2-d-zs-p3-dev1k (zero-shot, no training) | 3 | 0.721 | 0.366 | 183 | 180 | 0.249/0.250 | 0.0552 | 0.04 | 0.2 |

Dev by type (choice/noul/score out of 343/332/325): A0 293/305/177, 2-pass 300/303/172, 1-pass 266/298/156.

Time per item relative to 3 passes, from s/item (lower is faster):
- 2 passes: 0.71x fine-tuned, 0.71x zero-shot.
- 1 pass: 0.45x fine-tuned, 0.45x zero-shot.

That is slightly better than the 0.75 / 0.50 ratio of layer applications. Training wall time scales the same way: 1.68 h, 1.20 h and 0.73 h for 1,875 steps.

Answers:
1. **Zero-shot**, removing passes breaks the model. At 2 passes dev drops 0.72 to 0.37 and JevBench 183 to 76 (tta2 108). At 1 pass dev drops to 0.28 and JevBench to 76 (tta2 91). It is a position-biased floor: at 1 or 2 passes the argmax is slot A on 135-137 of 139 JevBench choice questions in both orders, against an even spread at 3 passes.
2. **Fine-tuning at 2 passes recovers dev fully.** It scores 775/1000, identical to variant A's 3-pass run, with Brier 0.302 vs 0.300, at 29% less time per item (25% fewer layer applications) and 29% less training time.
   - JevBench does not recover: 175 plain is 11 below A0's 186, outside the ±4 seed noise. tta2 is 179 vs 184 and Brier 0.283 vs 0.258.
   - So on the out-of-distribution benchmark, the 2-pass model loses accuracy that the in-distribution dev set does not show.
3. **Fine-tuning at 1 pass recovers only part of the gap.** Dev reaches 0.720, the 3-pass zero-shot level and 5.5 points below 3-pass fine-tuning. JevBench is 165/165. That is 55% less time per item for about 5 dev points and about 20 JevBench decisions.

The pre-registered rule, checked post hoc: the 2-pass dev result is within 2 points of the 3-pass same-recipe reference (it is equal), so the 1-pass run satisfied the rule after the fact.

**Chosen config (by dev only, between my runs):** 2 passes.
`--variant d_loops --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0 --loop-passes 2`
(run p2-d-p2-s0).

### Caveats
- **Export risk.** The checkpoint config keeps `loop_config.num_passes=3` next to `loop_num_passes`. `__post_init__` applies `loop_config` last, so any re-instantiation from a dict, such as save_pretrained, export or reload, silently runs 3 passes. I verified this with transformers 5.24: set `loop_num_passes=2`, then `to_dict()` followed by `from_dict()` gives 3. `d_loops.prepare_model` syncs `loop_config` to N, and that round-trip gives 2 (verified); a plain `--loop-passes` run without d_loops does not.
- **Selection was on dev only.** The JevBench drop at 2 passes is single-seed. The plain gap (−11) exceeds the stated ±4 seed noise (single seed each), and the tta2 gap (−5) is borderline.
- s/item comes from the shared `jev_s_per_item` (batch 8, two orders, B200, unmerged LoRA on attention and experts). Merging the LoRA would remove the roughly 50% adapter overhead from every fine-tuned row; the pass ratios should hold, since the zero-shot ratios match.
- Costs are wall_h × $6.25 and exclude container start-up. My total spend is about $14 (2.13 h of B200 wall time across 8 jobs, $13.3, plus container start-up).
- Pilot rows use n=200 dev rows; the comparison rows use n=1000. A0 was run by another agent and I read its metrics only.

### Follow-up: 4 passes (run p2-d-p4-s0, 2026-11-24, untruncated states)
- Same 30k comparison recipe with `--loop-passes 4`: dev 0.777 (A0 3-pass 0.775), JevBench 201/201 plain/tta2 (Brier 0.191/0.189).
- The JevBench number is not comparable with A0's 186, which was scored with states truncated at 1024 tokens; the 3-pass zero-shot itself went 183 -> 196 after that fix.
- Dev is flat, so an extra pass buys nothing measurable at +33% layer applications. Not pursued.
