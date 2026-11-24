# JevBench hillclimb: running summary

**Headline so far:** 201/231 (A readout, 4 loop passes), vs 196 zero-shot with full-length states and ~214 for the Strands v2 26B-A4B target.

Training adds only +2 to +5 over zero-shot, within the ±4 seed noise. The remaining errors are hard-tier reasoning: temporal_numeric (8–12 of 15 wrong), judge_hard (5–6 of 17), and long_policy score questions (both always wrong). These are near misses: the correct answer is the model's second choice in 23 of 30 errors.

## In flight (2026-11-24)
- Six Phase 2 variants re-run with full-length states (r-*), about 2 h.
- C and E trained with code-labelled synthetic data (f-c3-s0, f-e-s0), about 10 h.
- DeepSeek-V4.1-Flash distillation data (distill-agent), capped at $150.
- Hard-dev scoring of the baselines.
