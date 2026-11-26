# Strands Decider v2: what it changed beyond the Gemma 4 torso

Read 2026-11-25/26 from `strands-labs/strands-decider` (README, docs/architecture.md, docs/training.md, docs/data-card.md,
docs/models.md, research/history.md, evaluation/jevbench.md, configs/v2/*.yaml) and the Hugging Face cards
`StrandsAgents/strands-decider-{26B-A4B,E2B}-gemma4-v2-2611`. Self-reported JevBench public: E2B 87.4, E4B 88.3, 12B 92.2,
26B-A4B 92.6 (~214/231), 31B 93.1. v2 is not on the JevBench v1.4.2 public board.

| Area | v2 | New? | Our Inkling result |
|---|---|---|---|
| Torso | Gemma 4 instruct (E2B to 31B) | new | Gemma-4-31B-it zero-shot 202/205 in our harness |
| Readout | 255 x hidden token readout at the last prompt token, initialised from the code rows of the LM head (v1: ~1M-param pointer head) | new (simplified) | A (token readout) 198, E (pointer) 198: tie |
| Attention | prefix_bidir (v1: causal) | new | B prefix-bidir collapsed to 170 on Inkling |
| Prompt | strands-chat: lettered options, ends "Answer with the code of one option." | new | already ours |
| Training | LoRA r64 (+ r8 per expert on 26B, router frozen), 1 epoch, lr 1e-4, CE only, no KL or teacher (v1 had both) | simplified | same recipe |
| Soup | merge each seed's adapter, average full weights of 3 seeds | changed mechanism | we average LoRA deltas |
| Calibration | one global temperature (1.50 / 1.55); v1 per type | simplified | per type |
| Serving | state encoded once, shared-prefix cache, over-long prompts refused instead of truncated; 86 ms (1 q) / 220 ms (30 q) on H100 for 26B-A4B | partly new | not built |
| **Data** | **17,480,970 rows, 8.87B tokens: 72.1% LLM-written from task specs, 22.2% public datasets, 5.7% generator programs; 2.9% abstention rows; 90.3% choice, 9.7% noul, no score rows** | **new, the main change** | 30k rows |

Not documented: how the task specs are written, which model writes or verifies rows, dedup and contamination checks
against JevBench, a Gemma zero-shot baseline, any v2 ablation (data-scale curve, readout, attention), per-seed numbers.

Ablations published are v1-era on Qwen torsos: pointer readout +0.017, KL anchor + head seeding +0.013, Qwen3.5 torso
+0.013, multi-step data +0.017, Qwen3-1.7B -> 4B +0.043 at matched corpus; more data of the same kind gave no gain (v4).

Caveats: v2 numbers are self-reported; a third-party Gemma-4-E2B + LoRA system scores 0.732 public on the board against
v2 E2B's 87.4, which we could not reconcile. Context window for the v2 numbers is not stated.

Takeaway: v2's architecture changes are ones we tried on Inkling with no gain; the gap is torso plus a large
task-matched corpus whose construction is undocumented. Our cross-torso average (Inkling soup + Gemma-4-31B zero-shot,
208/231) gets its gain from the two torsos making different errors.
