# Base models for a Decider-v2-style decision model (instead of Gemma 4)

Date: 2026-11-25/27. Question: which open torso should replace gemma-4-26B-A4B-it (the Strands Decider v2 torso) or
Inkling-2-Mini in our recipe?

## Method
- `inkling/torso_screen.py`: our prompt (state + lettered options) in each model's own chat template, thinking off.
  The decision is the next-token logits restricted to the 255 option-code tokens (no generation). Per-type
  temperatures fitted on dev. One H100/B200 run per model, about 9-14 min.
- Splits: dev (1,000 rows), hard-dev (1,500 code-generated rows), JevBench public (231, stock harness, test only).
- `hillclimb/ensemble.py`: w * p(Inkling 3-seed soup) + (1-w) * p(torso); w chosen on dev + hard-dev, never on Jev.

## Zero-shot results (untrained)
| torso | params (active) | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|---|
| Inkling-2-Mini | looped MoE | 722 | 794 | 196 / 196 |
| gemma-4-12B-it | 12B | 720 | 535 | 170 / 178 |
| gemma-4-26B-A4B-it (Strands v2) | 26B (4B) | 738 | 635 | 180 / 188 |
| **gemma-4-31B-it** | 31B | **760** | 677 | **202 / 205** |
| Qwen3.8-27B | 27B | 743 | 763 | 198 / 200 |
| Qwen3.6-35B-A3B | 35B (3B) | 735 | 633 | 189 / 186 |
| granite-4.2-30b | 30B | 717 | 657 | 183 / 184 |
| Nanbeige4.3-33B | 33B | 691 | 713 | 186 / 186 |

Reference: trained Inkling 3-seed soup = dev 804, hard-dev 894, Jev 198 / 199.

## Ensemble with the Inkling soup
| partner | w_inkling | dev | hard-dev | Jev plain / tta2 |
|---|---|---|---|---|
| gemma-4-31B-it | 0.6 | 796 | 909 | **208 / 207** |
| Qwen3.8-27B | 0.9 | 807 | 900 | 200 / 199 |
| others (12B, 26B-A4B, Qwen3.6, granite, Nanbeige) | 1.0 | 804 | 894 | 198 / 199 (no gain) |

## Not screened
Qwen3.8-Flash-Next (180B; board shows frozen 207), GigaChat4-37B-A4B (remote code, custom license),
KRAFTON Raon-1-mini (remote code, released days before), diffusiongemma (not autoregressive).

## Takeaways
1. gemma-4-31B-it is the strongest torso we found: best untrained Jev (202/205, above every trained Inkling run) and
   the only partner whose errors differ enough from Inkling's to lift the ensemble to 208.
2. Qwen3.8-27B is the runner-up and the best on hard-dev among non-Inkling torsos; a dense 27B is cheaper to fine-tune
   than Inkling's looped layers. Its errors overlap Inkling's, so it adds little in an ensemble.
3. The Strands v2 torso (26B-A4B) is weak zero-shot in our harness (180/188); v2's reported ~214 comes from its 17.5M-row
   corpus, not the torso.
4. Gemma models are weak on hard-dev choice rows (12B 276/992, 31B 361/992), so hard-dev under-rates them; select Gemma runs with care.

## Next options (not run)
- Fine-tune gemma-4-31B-it (and/or Qwen3.8-27B) with our LoRA recipe on the 30k rows.
- Build a decision-only export of gemma-4-31B (lm_head cut to the 255 code rows), so the 208 ensemble ships with no free-text output.
