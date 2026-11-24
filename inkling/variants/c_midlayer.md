# Variant C: intermediate-layer readout, layers above the read point cut off

Code: `inkling/variants/c_midlayer.py`. Run with `--variant c_midlayer`.

## Summary

Cutting post-loop layers 21-23 costs no dev accuracy against A and makes each item 7% faster. The chosen config is `--post-keep 3`. Cutting all six post-loop layers is 13% faster and still ties A on dev. Every cut deeper than that failed to train.

| Run | Applications | Dev acc | Dev Brier | Jev official plain / tta2 | Jev Brier plain / tta2 | s/item | Wall h | Cost |
|---|---|---|---|---|---|---|---|---|
| p2-a-A0 (A, reference) | 48 | 0.775 | 0.300 | 186 / 184 | 0.258 / 0.266 | 0.0815 | 1.68 | n/a |
| p2-c-post0 (`--post-keep 0`) | 42 | 0.760 | 0.304 | 191 / 191 | 0.238 / 0.234 | 0.0711 | 1.50 | about $9.6 |
| **p2-c-post3 (`--post-keep 3`)** | 45 | **0.789** | **0.291** | 190 / 189 | 0.244 / 0.242 | 0.0757 | 1.60 | about $10.2 |

**Chosen config, by dev:** `--variant c_midlayer --rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0 --post-keep 3 --train-mix 1`. It reads after post-loop layer 20, with layers 21-23 and the vocabulary head removed.

**Paired on the same 1,000 dev rows:**

- post3 beats post0 by +29 (exact McNemar p=0.005).
- post3 against A0 is +14 (p=0.20), a tie.
- post0 against A0 is -15 (p=0.18), a tie.

**Zero-shot** (dev out of 200, Jev plain): the uncut control scores 144 / 183, reproducing A's 183. post3 scores 111 / 138, post0 100 / 112, the in-pass-3 cut 62 / 75, and the cut after pass 2 63 / 71.

**Failed cuts:** after pass 2 (cut (ii), 30 applications) and after layer 11 of pass 3 (36 applications), both stayed near chance on 3,000-row probes. They reached dev 76 and 82 out of 200, against 137 for post0 and 150 for post3. Variant D's 2-pass model keeps its post-loop layers and trains fine at 36 applications. So the limit is reading bare `final_input` + `norm` before the last pass ends, not the number of layer applications. No saving beyond 12.5% was demonstrated.

**Caveats:**

- Every run is seed 0.
- No adapter was saved, so the chosen model has to be retrained before it can be used. `--save-adapter` is untested with the head stub.
- The opt-in `--last-pass-layers` flag was added between the two launches. The default path is unchanged, and the CPU test checks it exactly.
- One diagnostic pilot used the shared `--head-lr` flag.
- Total spend is about $28: 15 jobs, 4.0 B200 GPU-hours.

## Design

Inkling-2-Mini runs 48 layer applications per forward: layers 0-5, the loop core 6-17 three times, then layers 18-23. After those comes `final_input`, a learned block-attention residual over the block states, and then `norm`.

Between layers, `hidden_states` holds only the partial sum of the current 6-layer block. The full representation at any depth is `final_input(block_states, hidden_states)`. A fresh norm on `hidden_states` would therefore throw away the earlier blocks, so the read point keeps `final_input` and `norm` and drops only depth.

- **`--post-keep k`:** keeps the first k post-loop layers and deletes the rest from `layers` before LoRA is attached. The stock forward then runs a shorter post-loop and applies `final_input` and `norm` to the state it reached. That read is exact, with no forward patch.
  - k=0 is cut (i): it reads after the third loop pass, 42 of 48 applications.
  - k=3 reads after layer 20, 45 of 48 applications.
  - k=6 is the uncut control, identical to A's zero-shot path.
- **Cut (ii), `--post-keep 0 --loop-passes 2`:** reads after the second loop pass, using the shared loop flag. That is 30 of 48 applications, and it uses variant D's loop-count lever.
- **`--last-pass-layers n` (opt-in, needs `--post-keep 0`):** stops the last loop pass after its first n loop layers. The loop layers are shared across passes, so nothing can be deleted here; the text model's forward is replaced on the instance by `_forward_last_pass_cut`, a no-cache copy of the stock forward that ends the last pass early. n=6 reads after layer 11 of pass 3, which is 36 of 48 applications. With the flag at 0 the stock forward is untouched.
- **Readout:** a TokenReadout (255 x 2304) initialised from the lm_head rows of the option codes. Once it is built, `lm_head` is replaced by a stub that raises, and an assertion checks that no `lm_head` parameter is left. `embed_tokens` stays, because it is the untied input embedding.
- **Mix query, `--train-mix 1` (default, used in every comparison run):** `final_input.query` (2,304 floats) mixes a different set of block entries than it was trained on. At post-keep 0 it sees 4 entries; at post-keep 3 it sees 5, the last a half-finished block. With this flag the query is unfrozen and trains in the LoRA parameter group (lr `--lr`). It is saved in `head.pt`. A trainable norm gain would add nothing, because a diagonal scale before a trainable W folds into W.
- **Memory and config:** the deleted layers free GPU memory (about 6.3B parameters at k=0, 3.1B at k=3) and get no LoRA adapters. `config.num_hidden_layers` is left at 24; the no-cache forward does not use it.

## Verification (CPU, tiny random-config Inkling, transformers 5.24.0)

The test script is `/private/tmp/claude-501/-Users-gabrielfior-code-decision-models-experiments/3a17d66b-e2b0-4dd1-b204-dfc1b316a56e/scratchpad/c/test_cut.py`. It sits in the session scratchpad, so it is temporary. It checks four things:

- **Exact cut:** at post-keep 0, post-keep 3, post-keep 0 with 2 passes, `--last-pass-layers 6` and 12, and the uncut model, the cut forward equals `norm(final_input(block_states, hidden))` captured by hooks from the full model at that depth, with max abs diff 0.
- **LoRA:** no adapters are attached on the cut layers.
- **Optimiser groups:** the mix query is in the LoRA group only, and it gets gradients, including through the patched forward with gradient checkpointing.
- **No vocab head:** the vocabulary head stub raises when called.

## All runs

All runs are on B200, `--variant c_midlayer`, run names `p2-c-<run>`. s/item is JevBench forward time per item at batch 8, with the LoRA adapter unmerged in trained runs, as in A's. Cost is (wall_h + 2 min of container startup) x $6.25/h. In the cut columns, `--last-pass-layers` is shortened to `--lpl`.

### Zero-shot depth curve (`--zero-shot --dev-n 200`)

| Run | Cut | Applications | Dev (of 200) | Dev Brier | Jev plain / tta2 | Jev Brier | s/item | Wall h | Cost |
|---|---|---|---|---|---|---|---|---|---|
| zs-full | uncut control (`--post-keep 6`) | 48 | 144 | 0.365 | **183** / 180 | 0.255 | 0.0516 | 0.019 | $0.33 |
| zs-post3 | `--post-keep 3` | 45 | 111 | 0.553 | 138 / 151 | 0.451 | 0.0518 | 0.024 | $0.36 |
| zs-post0 | `--post-keep 0`, cut (i) | 42 | 100 | 0.582 | 112 / 122 | 0.590 | 0.0491 | 0.022 | $0.34 |
| zs-p3l11 | `--post-keep 0 --lpl 6` | 36 | 62 | 0.685 | 75 / 78 | 0.687 | 0.0416 | 0.021 | $0.34 |
| zs-pass2 | `--post-keep 0 --loop-passes 2`, cut (ii) | 30 | 63 | 0.687 | 71 / 77 | 0.693 | 0.0343 | 0.019 | $0.33 |

The logit-lens read falls monotonically with depth and is at chance at 30 or 36 applications.

### Pilots (400 rows, 25 steps) and 3,000-row probes (188 steps), dev-n 200

| Run | Cut | Rows | Dev (of 200) | Dev Brier | Jev plain / tta2 | Jev Brier | Temps (noul/choice/score) | s/item | Wall h | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| pilot-a (A, reference) | uncut | 400 | 148 | 0.365 | 186 / 187 | 0.258 | 1.05 / 0.91 / 0.72 | 0.0810 | 0.067 | n/a |
| pilot-post0 | post0 | 400 | 137 | 0.412 | 188 / 190 | 0.285 | 3.0 / 3.3 / 10.3 | 0.0710 | 0.045 | $0.49 |
| pilot-post0-hlr3e4 (diagnostic, shared `--head-lr 3e-4`) | post0 | 400 | 135 | 0.435 | 186 / 185 | 0.337 | 1.4 / 2.5 / 10.3 | 0.0734 | 0.051 | $0.53 |
| pilot-post0-nomix (diagnostic, `--train-mix 0`) | post0 | 400 | 124 | 0.457 | 187 / 190 | 0.287 | 3.3 / 3.9 / 13.1 | 0.0728 | 0.050 | $0.52 |
| pilot-pass2 | pass2 | 400 | 60 | 0.684 | 68 / 61 | 0.684 | 20 / 11.6 / 20 | 0.0502 | 0.039 | $0.45 |
| mid-post3 | `--post-keep 3` | 3000 | 150 | 0.365 | 188 / 187 | 0.247 | 1.26 / 1.42 / 0.97 | 0.0755 | 0.176 | $1.31 |
| mid-post0 | post0 | 3000 | 137 | 0.418 | 190 / 187 | 0.264 | 1.3 / 2.0 / 0.95 | 0.0727 | 0.172 | $1.29 |
| mid-p3l11 | `--lpl 6` | 3000 | 82 | 0.630 | 79 / 89 | 0.729 | 0.24 / 20 / 3.0 | 0.0613 | 0.146 | $1.12 |
| mid-pass2 | pass2 | 3000 | 76 | 0.665 | 94 / 110 | 0.678 | 0.56 / 12.9 / 7.5 | 0.0499 | 0.120 | $0.96 |

The 3,000-row probes use a cosine schedule that decays to zero within 188 steps, so each is a compressed run, not the first 10% of a full one.

### Comparison runs (recipe `--rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0`, dev-n 1000)

These are the runs in the summary table at the top. post0's exact flags were `--post-keep 0`, with `--train-mix 1` by default. post3's were `--post-keep 3 --last-pass-layers 0 --train-mix 1`, as recorded in `metrics.json` args.

## Findings

- **The 3,000-row probe is the right gate; the 25-step pilot is not.** The probes predicted the full-run ranking: post3 150 against post0 137 on the probe, and 789 against 760 on the full runs. A 25-step pilot mostly re-measures the zero-shot starting point.
  - At post0 the 25-step pilot is overconfident, with dev NLL at T=1 of 2.25 against A's 0.63.
  - Lowering the head lr does not fix that.
  - Unfreezing the mix query helps modestly, 137 against 124 dev.
- **A bare read before the last loop pass ends does not train.** Reading `final_input` + `norm` + linear after pass 2 (30 applications) or after layer 11 of pass 3 (36) stays near chance after 188 steps, at dev 76 and 82.
  - **Application count is not the variable.** Variant D's 2-pass model keeps the post-loop layers on top of pass 2, also 36 applications, and recovers to 142/200 dev in 25 steps (`p2-d-pilot-p2`). The pass-2 state does carry the decision, but it needs layers above it, not a bare read.
  - **"Message-only output" is not the explanation either.** The pass-3 layer-11 state is a block state the full model does consume, and it fails too.
  - **Only cuts at or after the end of the last pass worked.** Full-length training at the deeper cuts was not tried, nor was keeping a few layers above a mid-loop read point. So depth-cut savings beyond 12.5% are not demonstrated, rather than ruled out.
- **The useful savings are 7% at post3 and 13% at post0.** Measured s/item tracks the application count: 0.0757 against 0.0815 for A at post3, and 0.0711 at post0. That is much less than the mid-stack cut that was exact on Qwen.

## Caveats

- **Seeds:** every run is seed 0. JevBench differences of about 4 are ties.
- **No saved adapter:** no comparison run used `--save-adapter`, so the chosen model has to be retrained before it can be used. `--save-adapter` has not been tested with the `lm_head` stub.
- **File changed between launches:** the opt-in `--last-pass-layers` flag was added after `p2-c-post0` launched. With the flag at 0 the code path is unchanged, and the CPU test checks both paths exactly. The docstring was corrected after the runs; the code was not changed.
- **Shared flag:** `pilot-post0-hlr3e4` used `--head-lr`. It is a diagnostic only, not a comparison config.
- **Overlap with D:** cut (ii) uses D's loop-count lever.
- **Spend:** about $28 in total, covering 15 jobs and 4.0 B200 GPU-hours, under the $60 cap.

### Control without synthetic data (run f-c3-nosynth-s0, 2026-11-24, untruncated states)
- `--variant c_midlayer --post-keep 3 --rows train9k9,open:20000` (~30k rows): dev 0.798, JevBench 198/197 plain/tta2 (Brier 0.192/0.194).
- This is the reference for the synthetic-data runs f-c3-s0 / f-e-s0 (train9k9,open:20000,synth).
