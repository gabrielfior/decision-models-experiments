# Variant A — Strands Decider v2 token readout (reference), phase 2

Code: `inkling/variants/a_readout.py`, unchanged. The readout is the trainable (255, H) slice of lm_head for
the option-code tokens, softcapped and masked to the question's options. No full-vocab LM head at inference.

Common recipe: `--variant a_readout --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0`
(30,000 train rows, 1,875 steps, dev_n 1000, JevBench public 231).

## Results

| run | GPU | dev acc | dev Brier | Jev plain | Jev tta2 | Jev Brier (plain / tta2) | s/item | wall h | peak GB | cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `p2-a-A0` (expert LoRA) | B200 | **0.775** | 0.300 | 186 | 184 | 0.258 / 0.266 | 0.082 | 1.69 | 130.6 | ~$10.5 |
| `p2-a-A1` (`--no-expert-lora`) | H100 | **0.782** | 0.298 | 182 | 182 | 0.257 / 0.255 | 0.089 | 2.21 | 80.4 | ~$8.7 |
| `p2-a-A1pilot` (400 rows) | H100 | 0.705 | 0.380 | 187 | 190 | 0.264 / 0.257 | 0.080 | 0.07 | 76.1 | ~$0.3 |

- **Dev and JevBench columns:** dev acc and dev Brier are `dev_plain`, after per-type temperatures fitted on
  dev. Jev plain and Jev tta2 are `n_correct` out of 231 from the official harness.
- **Cost:** container wall time × $6.25/h (B200) or $3.95/h (H100). The total is about $19.5 of the $60 cap.
- **Trainable parameters:** A0 has 1.66B (5.98%), with LoRA on attention, the gate linears and the 128 routed
  experts. A1 has 72.8M (0.28%), with no expert LoRA.

## Verdict

- **Chosen config by the dev rule: A1.**
  `--variant a_readout --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0 --no-expert-lora --micro 8 --max-tokens 8000`
  on H100.
- **A0 and A1 are a statistical tie.** On dev the two runs disagree on 105 rows: 56 favour A1 and 49 favour
  A0 (McNemar z 0.68). On JevBench they disagree on 14 items: 9 favour A0 and 5 favour A1 (z −1.07). The
  4-decision gap is within the ±4 seed noise.
- **Expert LoRA is not worth its memory at this recipe.** It gives no measurable gain for 23× the trainable
  parameters and about +23 to +31 GB of memory at a matched micro-batch. The memprobes measured 85.4 vs
  54.8 GB at 512 tokens and 106.6 vs 83.3 GB at 8,904 tokens (`mp-b200-exp64` vs `mp-h100-attn64`).
  The 131 vs 80 GB run peaks in the table were at different token budgets (16,000 vs 8,000), so they
  overstate the gap. Expert LoRA already needs 85.4 GB at the smallest batch, which is at an H100's
  capacity, so it requires a B200.
- **Neither run beats the zero-shot readout (183) or the 400-row pilot (186/187) on JevBench** beyond noise.
  The pilot-sized A1 run reached 187/190 on JevBench but only 0.705 on dev.

## Caveats

- **A1 micro-batch fallback applied pre-emptively.** `runs/mp-h100-attn64/memprobe.json` (H100, rank 64,
  no expert LoRA) already OOMs at 16 long rows and peaks at 83.3 GB at 8 x 1113 = 8,904 tokens. A1 peaked
  at 80.4 GB with `--micro 8 --max-tokens 8000`, so that budget is close to the limit. Micro-batching is
  gradient-neutral: the trainer sums per-row losses over the micro-batches of one 16-row step and divides
  by 16. The optimisation recipe is therefore the same as A0's.
- **A1 pilot.** The end-of-run eval in train.py uses batch 8 with no token budget. The 400-row H100 pilot
  with `--dev-n 1000` ran the same dev and JevBench eval batches that A1 runs, and they fitted.
- **Hardware.** s/item and wall hours are not comparable between A0 (B200) and A1 (H100).
- **Data provenance.** `data/open/train.jsonl` at launch had 60,120 lines, md5
  `c9a00370ebc944494e54648df39889ab`. The open-data commit message says 60,142 rows.
- **One seed per config.**
