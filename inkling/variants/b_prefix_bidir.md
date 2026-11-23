# Variant B: token readout + prefix-bidirectional attention

Code: `inkling/variants/b_prefix_bidir.py`. Readout as in variant A (trainable option-code rows of
`lm_head`, softcap 30, masked softmax at the last token). No full-vocabulary head is used at
inference.

## What changes

The prompt prefix is columns `[pad_left, prefix_end)` of a collated batch: the chat header plus
`<state>…</state>\n`. It is encoded bidirectionally: every prefix token attends to every other
prefix token and never to the question. Question tokens attend causally to the prefix and to the
question before them. With `--b-question-bidir` they attend bidirectionally within the question
too. The readout stays the last token.

Each batch gets its own mask dict, passed as `attention_mask` to `Inkling2LoopTextModel.forward`:

| key | stock eager value | variant B |
|---|---|---|
| `full_attention` (layers 5, 11, 17, 23) | `(B,1,L,L)` additive, embedding dtype (bf16): 0 = attend, `finfo.min` = blocked; `k<=q & attn[k]` | `((k<=q) \| block) & attn[k]` |
| `sliding_attention` (other 20 layers, W=1024) | same, `k<=q & q-k<W & attn[k]` | `((k<=q & q-k<W) \| block) & attn[k]`: window dropped inside the block, as in Strands (`--b-keep-window` keeps a symmetric one) |
| `linear_attention` | 2D `attn` (None if unpadded); zeroes pad states before the convs | unchanged |

How transformers builds the stock masks: `create_causal_mask` / `create_sliding_window_causal_mask`
call `eager_mask`, which builds a boolean mask through `sdpa_mask` (never skipped for eager) and
then applies `where(mask, 0, finfo(dtype).min)`. `create_recurrent_attention_mask` returns the 2D
padding mask. Padded query rows are fully blocked. They don't produce NaNs because every head has
a learned sink logit.

## Self-test (`--b-selftest`, runs inside `build()`)

The test batch is 4 dev rows: left-padded, one of them longer than the 1024-token window.

1. With the block disabled (`prefix_end := pad_left`), the same builder must reproduce the stock
   eager masks exactly (`torch.equal`) for all three keys.
2. Readout logits from that path must match the default path within 1e-3. A default-vs-default
   run gives the noise floor.
3. With the block on, perturbing a question token must leave every prefix position's hidden state
   unchanged (no leak). Perturbing a mid-state token must change earlier prefix positions (the
   block is live). Both are compared with the causal model as a floor.

Locally, on a tiny random Inkling on CPU (fp32 and bf16, window 48), the masks are bit-equal and
the prefix-0 logit diff is 0.0. A question perturbation changes prefix hidden states by 0.0, and a
state perturbation changes earlier prefix states by 3.1 (0.0 causal). GPU results are below.

## Caveats (Inkling specifics)

- **Relative position bias.** `Inkling2LoopRelativePositionBias` zeroes the bias for negative
  distances (future keys) and for distances of 1024 or more. Inkling has no RoPE, so inside the
  block a future key at any distance gets the same 0 bias as a key beyond `rel_extent`. Forward
  attention has no distance signal; order reaches it only through content and the causal convs.
  The pretrained bias profiles were never trained against future keys, so LoRA has to learn to use
  them.
- **Causal convolutions.** The k/v short convolutions (kernel 4, dynamic in the full layers) and
  the post-attention and post-MLP convolutions are causal and stay causal, as in Strands, which
  keeps recurrent and conv parts causal. A forward-attended key carries its own backward-local
  context. Nothing flows from the question into the state through them; the self-test leak check
  confirms this.
- **Log-scaled queries.** These are scaled by `1 + 0.1·log(max((pos+1)/8192, 1))`. Rows are at most
  2560 tokens, so the factor is exactly 1 and seeing more keys does not interact with it.
- **Sliding window.** Dropping it inside the block only matters when the prefix is longer than
  1024 tokens (the state is capped at 1024 tokens plus the header).
- **The header is in the block.** `prefix_len` includes the system/user header tokens, so they are
  bidirectional too.
- **Left padding.** Position ids are absolute columns (shared harness, same for all variants). Only
  relative distances matter here, so padding does not change anything except through `attn`.

## Runs

GPU self-test (B200, real weights; the same in every run that had `--b-selftest`):
- Masks: bit-equal to stock for all three keys, bf16, shape `(4,1,1152,1152)`.
- Batch: row lengths 104/194/1134/1152, so the window is exercised.
- Prefix-0 logit diff: 0.0; the default-vs-default noise floor is also 0.0.
- With the block on: prefix states change by 0.0 when a question token changes, and earlier prefix
  states change by 53.8 when a state token changes (0.0 in the causal model). Bidirectional vs
  default logits differ by up to 7.7.

### Pilots

| run | config | dev acc (n=200) | dev Brier | Jev plain | Jev tta2 | Jev Brier plain / tta2 | s/item | wall h | cost |
|---|---|---|---|---|---|---|---|---|---|
| p2-b-zs | zero-shot, prefix bidir | 0.705 (141) | 0.380 | 167 | 168 | 0.326 / 0.332 | 0.051 | 0.020 (app 0.028) | ~$0.17 |
| p2-b-pilot400 | 400 rows, prefix bidir | 0.680 (136) | 0.378 | 170 | 171 | 0.321 / 0.315 | 0.080 | 0.051 (app 0.094) | ~$0.59 |
| p2-b-zs-qb | zero-shot, prefix + question bidir | 0.725 (145) | 0.391 | 166 | 167 | 0.350 / 0.342 | 0.054 | 0.024 (app 0.030) | ~$0.19 |

Cost is app wall time × $6.25/h (B200). s/item is 0.05 for the base model and 0.08 with the
unmerged LoRA attached.

The p2-b-zs-qb self-test was ok, with a bidirectional-vs-default logit diff of 19.5 (7.7 without
question bidir); it only checked that the flag is live.

The causal zero-shot reference is 183/231, so untrained prefix bidirectionality costs about 16
JevBench decisions. Training ran at about 3.2–3.5 s/step with a 125–128 GB peak on B200. The
variant-A pilot numbers in the brief (186/187) came from a run with a different step time and
loss scale, so they may not be like-for-like with this harness state.

### Second config: hypothesis, written before launch

`--b-question-bidir`: question tokens also attend bidirectionally within the question, so every
option line sees every other option and the closing instruction.

- **Hypothesis.** The causal question encoding is position-biased: early options are encoded
  without seeing later ones. That bias is what the two-order TTA corrects. Bidirectional question
  encoding should make the option representations more permutation-robust.
- **Prediction.** `dev_plain.acc` at or above run 1 (`p2-b-r1`), and a smaller plain-vs-tta2 gap.
- **Decision rule.** Pick by `dev_plain.acc` only. Within noise (about ±1.5 points on dev n=1000,
  about ±4 JevBench decisions), keep plain B (run 1) as the simpler config.

### Comparison runs (fixed recipe: `--rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0`, B200)

| run | variant flags | dev acc (n=1000) | dev Brier | Jev plain | Jev tta2 | Jev Brier plain / tta2 | s/item | wall h | cost |
|---|---|---|---|---|---|---|---|---|---|
| p2-b-r1 | (none) | 0.789 | 0.279 | 174 | 175 | 0.268 / 0.269 | 0.080 | 1.69 (app 1.70) | ~$10.6 |
| p2-b-r2-qb | `--b-question-bidir` | 0.793 | 0.278 | 179 | 177 | 0.259 / 0.259 | 0.081 | 1.68 (app 1.69) | ~$10.6 |

Both runs: 1,875 steps at about 3.1 s/step, peak 130.6 GB, self-test ok.

| run | dev choice /343 | dev noul /332 | dev score /325 | dev tta2 acc |
|---|---|---|---|---|
| p2-b-r1 | 310 | 305 | 174 | 0.788 |
| p2-b-r2-qb | 306 | 298 | 189 | 0.794 |

Total variant-B spend, pilots included: about $22 of the $60 cap.

### Selection and reading

- **Selection.** The parent's rule is the higher `dev_plain.acc`, which gives **p2-b-r2-qb**
  (0.793 vs 0.789). The gap is +4 rows of 1,000, inside dev noise, and dev Brier is equal
  (0.278 vs 0.279). My own pre-launch tie rule would have kept p2-b-r1. Treat the two configs as a
  tie on dev. JevBench (179 vs 174) was not used to choose.
- **Hypothesis not supported.** The predicted mechanism did not show up: choice accuracy did not
  improve (306 vs 310), and the plain-vs-tta2 gap was already about 0 in run 1. The whole dev gain
  comes from score questions (189 vs 174), whose options are never permuted, offset by losses on
  noul and choice.
- **Against the references.** Neither trained B run beats the causal zero-shot JevBench
  reference (183/231). By the ±4 rule, 174 is clearly below it and 179 is at the edge of noise.
  Untrained prefix bidirectionality costs about 16 decisions (183 → 167), and one epoch on 30k rows
  with LoRA r64 recovers only part of that. A cacheable state encoding is the usual reason for
  prefix bidirectionality, but nothing here measured caching. Compare dev acc against variant A's
  comparison run on the same recipe before drawing conclusions.

## Chosen config

Chosen by `dev_plain.acc`; it is a statistical tie with p2-b-r1:

```
uvx modal run inkling/modal_app.py::job --script inkling/train.py --name p2-b-r2-qb --gpu B200 \
  --args "--variant b_prefix_bidir --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0 --b-question-bidir --b-selftest"
```

Artifacts are under `inkling-data:runs/<run>/`. Every run has metrics.json, preds.json,
jevbench/ and b_selftest.json; training runs also have head.pt and train_log.jsonl (checked for
p2-b-r2-qb and p2-b-zs). No LoRA adapter was saved (no `--save-adapter`), so a trained model
cannot be reloaded without retraining. Runs: p2-b-zs, p2-b-pilot400, p2-b-zs-qb, p2-b-r1,
p2-b-r2-qb.

The equal alternative (dev tie) is p2-b-r1: the same flags without `--b-question-bidir`.

## Bugs and caveats found

- No mask bugs: the self-test passed in every run. The self-test batch's long rows (>1024 tokens)
  are long-option rows with short prefixes, so dropping the window inside a prefix longer than
  1024 tokens is covered by construction, not by the test.
- Seed 0 only, so seed noise is not measured for B.
- Inference never needs the full-vocabulary head. Only the 255 trainable code rows (initialised
  from `lm_head`) are used.
