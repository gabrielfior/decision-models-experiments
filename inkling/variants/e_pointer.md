# Variant E — option pointer head (Inkling-2-Mini)

Code: `inkling/variants/e_pointer.py`. The design follows the Strands Decider v1 and our own v1 pointer head. The prompt and ids are the same as in `common.encode`.

## Design
- **Option positions (`opt_pos`).** Each option's position is the token covering the `\n` that ends its `<CODE>. key: desc` line. For the last option, that is the `\n` before `</options>`.
  - The body is tokenised once with `return_offsets_mapping`, with line-end character offsets taken from the assembled lines. Descriptions may contain newlines, so no `split("\n")` is used.
  - The ids are asserted equal to `common.encode`'s ids. Only the prefix is ever truncated, so `opt_pos = prefix_len + body_index` holds.
  - The absolute column is `pad_left + opt_pos`.
- **Hidden states.** All positions come from the text model's `last_hidden_state` (normalised). Only the last column and the option columns are gathered, then cast to float32.
- **Head.** `z_j = <W_q LN(h_last), W_k LN(h_opt_j)> / sqrt(256)`, with one shared LayerNorm and `-inf` beyond n options.
  - **Pure** (default): no LM-head rows are used anywhere.
  - **Hybrid** (`--e-hybrid`): `z = pointer + TokenReadout(h_last)`, using the 255 code rows copied once at build time. W_q is zero-initialised, so step 0 equals the zero-shot readout.
- **Flags.** `--e-width` (default 256) and `--e-hybrid`.

## Local checks (CPU, before any Modal spend)
The script is `/private/tmp/claude-501/-Users-gabrielfior-code-decision-models-experiments/3a17d66b-e2b0-4dd1-b204-dfc1b316a56e/scratchpad/e/test_encode.py`. It lives in a session scratchpad and may be deleted. It ran with the real Inkling tokenizer and transformers 5.24.0. It covered every row of dev (2,000), JevBench (231) and open (60,120) in identity, reversed and shuffle order, and train9k9 (9,896) in identity and shuffle.
- The ids and permutation are identical to `common.encode`.
- `len(opt_pos) == n`, and the positions are strictly increasing and come before the tail.
- The text between consecutive positions starts with the next slot's code.
- The decoded token at every one of the 1.1M positions is exactly `'\n'`.
- A stub model whose hidden state encodes the column index confirms that the gather reads `pad_left + opt_pos` on a ragged batch.

## Runs

### Pilots
Pilot settings: `--max-rows 400 --dev-n 200`, plus `--rows train9k9,open --epochs 1 --rank 64 --seed 0`. That is 25 steps on a B200.

| run | mode | dev acc (200) | dev Brier | Jev official plain / tta2 | Jev Brier (plain) | s/item | wall | cost |
|---|---|---|---|---|---|---|---|---|
| p2-e-pilot-pure | pure pointer | 0.605 | 0.499 | 164 / 172 | 0.384 | 0.082 | 201 s | $0.35 |
| p2-e-pilot-hybrid | pointer + readout | 0.685 | 0.403 | 174 / 176 | 0.321 | 0.080 | 183 s | $0.32 |

For reference, the A pilot (`runs/pilot-a`, train9k9 only, same dev-200 subset) got dev 148/200 and Jev 186/187.
- The pure pointer starts from a random head, yet after 25 steps it already reaches 164 on JevBench.
- The hybrid's dev temperatures (2.2–3.2) show that the fresh pointer term makes it over-confident early.
- Peak memory was 125 GB for the pilots and 130.7 GB for the full runs. A's full run, p2-a-A0, peaked at 130.6 GB, so the gather adds nothing measurable.

### Comparison recipe
The recipe is `--rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0` on a B200. That is 1,875 steps at about 3.2 s each, with dev-n 1000 (the default) and train rows 30,000.

| run | mode | dev acc | dev Brier | Jev official plain / tta2 | Jev Brier plain / tta2 | s/item | wall | cost |
|---|---|---|---|---|---|---|---|---|
| p2-e-pure-s0 | pure pointer | **0.781** | **0.285** | 188 / 188 | 0.250 / 0.248 | 0.080 | 1.71 h (6154 s) | $10.7 |
| p2-e-hybrid-s0 | pointer + readout (`--e-hybrid`) | 0.777 | 0.295 | 188 / 187 | 0.252 / 0.248 | 0.082 | 1.70 h (6137 s) | $10.7 |
| *(context)* p2-a-A0 | A, token readout | 0.775 | 0.300 | 186 / 184 | 0.258 | — | 1.68 h | — |

The fitted dev temperatures are close to 1 in both runs: pure noul/choice/score 1.07/0.99/0.91, hybrid 1.01/1.21/1.07.

## Choice
**The chosen config is the pure pointer, `p2-e-pure-s0`**, selected by dev accuracy (0.781 vs 0.777) and dev Brier (0.285 vs 0.295). The flags are:

    --variant e_pointer --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0

The defaults `--e-width 256`, `--lr 1e-4` and `--head-lr 1e-3` were used. The pure pointer uses no LM-head rows at all, so it cannot generate text, not even option-code tokens. The head is about 1.18M parameters: LayerNorm(2304), plus W_q and W_k at 2304×256.

## Findings and caveats
- **The differences are ties.** Pure vs hybrid differs by 4 dev rows out of 1,000 (about 0.3 SE) and by 0–1 JevBench decisions. Against A (p2-a-A0), E-pure is +0.006 dev acc, −0.015 dev Brier, +2 plain and +4 tta2 on JevBench. All of these are inside the ±4 seed noise, so E ties A and is not shown to beat it.
- **Adding the readout did not help.** On identical batches (same seed), the hybrid's windowed training loss was above the pure pointer's from step 250 on (0.47 vs 0.42 at steps 1,250–1,490). It was below it only in the first window (0.62 vs 0.68).
- **TTA2 adds nothing at full scale.** Pure scores 188 → 188 and hybrid 188 → 187; dev tta2 is 0.779 against 0.781 plain.
  - The model is not order-invariant. The argmax changes between identity and reversed order on 21 of 343 dev choice rows (6.1%) and 16 of 139 JevBench choice rows (11.5%).
  - The hybrid flips more: 7.0% on dev and 14.4% on JevBench.
- **Speed.** Steps took about 3.2 s on the B200, not the estimated 5.6 s, so each comparison run cost about $11 instead of $20–25.
- **Cost.** Total spend was $22.0: pilots $0.67, plus two full runs at $10.7 each. Costs are the `wall=` seconds × $6.25/h; container start-up adds a little.
- **No adapter saved.** No run passed `--save-adapter`, so each run directory on the `inkling-data` volume holds only `head.pt`, `preds.json`, `metrics.json` and `train_log.jsonl`, with no LoRA. Reusing the chosen model means re-running with `--save-adapter`.
- **Data.** `data/open/train.jsonl` had 60,120 rows at launch time, against 60,142 in the builder commit message. All runs used `train rows 30000`, sampled from train9k9 plus that file.
- **No shared-file changes were needed and no bugs were found.** The `encode` assertion never fired on 1.1M checked positions or during training.

## Final report (as sent)
| run | dev acc | dev Brier | Jev plain / tta2 | Jev Brier | s/item | wall | cost |
|---|---|---|---|---|---|---|---|
| p2-e-pilot-pure (400 rows, dev 200) | 0.605 | 0.499 | 164 / 172 | 0.384 | 0.082 | 0.06 h | $0.35 |
| p2-e-pilot-hybrid (400 rows, dev 200) | 0.685 | 0.403 | 174 / 176 | 0.321 | 0.080 | 0.05 h | $0.32 |
| **p2-e-pure-s0** | **0.781** | **0.285** | 188 / 188 | 0.250 | 0.080 | 1.71 h | $10.7 |
| p2-e-hybrid-s0 | 0.777 | 0.295 | 188 / 187 | 0.252 | 0.082 | 1.70 h | $10.7 |

The chosen config is the pure pointer: `--variant e_pointer --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0`. The total was $22.0 of the $60 cap. E-pure ties A (p2-a-A0: dev 0.775, Jev 186/184) and ties the hybrid; every gap is inside the ±4 seed noise.
