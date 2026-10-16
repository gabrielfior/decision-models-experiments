# Single-box (Jev "Box"-style) model — architecture options and benchmarks

Target: image + query ("the red mug", a category, or a referring expression) → **exactly one** box (`top/bottom/left/right` as fractions 0–1) + a **calibrated confidence**, in one forward pass, no free-form text. Status: design proposal, nothing implemented. Context and measured results for the multi-box text-generation line are in `multibox-intermediate-results.md`.

## A. Architecture options

Shared ingredients (all options): restore the vision tower + merger (Qwen3.5-2B: 24-layer ViT, patch 16, 2×2 merge → ~32px tokens, 14×14 = 196 image tokens at 448px, 24×24 = 576 at 768px); LoRA on the LM + merger (r32/α64, our proven recipe); keep our 16-layer cut so the box head sits where the decider's pointer head already does. Prompt order matters (see H3).

**H1 — Query-token regression (simplest).** Append a `[BOX]` token after the image + query; MLP on its hidden state → 4 sigmoid values (ltrb or cxcywh), loss L1 + GIoU; second head predicts IoU (BCE) as the confidence. One pass, ~1M new params. Risk: one vector must encode precise position; typically trails dense/bin heads at high IoU thresholds, fine at IoU 0.5. Prior art: GroundingJev-style repo (`xyzzzh/GroundingJev`, Qwen3.5-0.8B + cxcywh regression, no published numbers).

**H2 — Coordinate-bin classification, paper-style head (recommended first experiment).** Four heads (top/bottom/left/right), each a softmax over ~1000 bins (or coarse 32 × fine 32), logits `z = W0·h + A·std(h) + b` with `W0` initialised from the LM-head rows of number tokens (the recipe in arXiv 2610.17205 for option letters; `A,b` start at zero). Train with soft labels (Gaussian/DFL around the GT edge) + L1/GIoU on the expected value. Decode = argmax or expected value; **confidence comes free** from the marginals (mass within ±δ of the mode; temperature calibration per the paper). Non-autoregressive, constrained output (never malformed, unlike the corrupted JSON we saw from Clef). Support: Rex-Omni shows 1,000 quantised coordinate tokens work (but autoregressively); our own experiment shows expected-value over digit tokens *breaks* — bins avoid that because there is one token per coordinate, not per digit.

**H3 — Language-conditioned dense head over image tokens (highest ceiling, least precedent).** Put the **query before the image** in the prompt so causal attention lets every image token see the query; read hidden states at image-token positions (layer 16); per-token head → (a) logit over positions plus a "none" logit (softmax picks one location → natively *one box* and gives not-found), (b) FCOS-style ltrb distances. Box = ltrb at argmax (or softmax-weighted); confidence = peak mass × predicted IoU. Mitigation for causal limits (early patches don't see later patches): repeat the query after the image and also read the last token, or use bidirectional attention over image tokens. Searches found related work (attention-head localisation, logit-lens heatmaps, dual-head text+regression) but **no paper that uses exactly this head**, so treat as unverified.

**H4 — Constrained autoregressive baseline.** Keep Qwen3-VL (or our tuned models), prompt for one box, constrain decoding to `[x1,y1,x2,y2]`, confidence from token probabilities. Strongest zero-effort baseline (Qwen3-VL-4B is ~88–90 on RefCOCO per secondary sources), but ~15–25 sequential tokens per box, and confidence is weakly calibrated (our measurement: token-prob scores did not beat rank-order AP).

**H5 — Hybrid.** AR proposal + regression refinement (SATGround-style dual head). More moving parts; only if H2/H3 plateau on high-IoU accuracy.

**Which trunk.** (i) Our Qwen3.5-2B torso (continuity with the decider; weak grounding prior — zero-shot ODinW 10 mAP), (ii) Qwen3-VL-2B/4B (strong grounding prior: zero-shot 39→52 mAP depending on size/resolution; best init for any head), (iii) Clef-flash 9B (Jev-like by design, already tuned for boxes; ~4–5× cost). Recommendation: run the heads on Qwen3-VL-2B first (fast, strong prior), then port the winner to the Qwen3.5-2B torso to answer "our model".

**Lessons from our multi-box runs that carry over:** assert left padding; add proper stop/EOS if any text is generated; resolution helps Qwen3-VL (+6–8 mAP at 768 vs 448) but not Qwen3.5-2B; lower LR hurt in our text-token runs, so do not copy the paper's 2e-5 blindly — sweep 1e-4 / 2e-4 for LoRA and ~1e-3 for the fresh head.

**Training data (single box per example):** RefCOCO/+/g train (≈120k expressions; note Qwen3-VL has likely seen these), gRefCOCO single-target expressions, COCO/Objects365 instances turned into "the {category}" queries restricted to images with one instance (or crop-to-unique), RF100-VL **train** splits for the Roboflow-domain few-shot variant. Add no-target examples (gRefCOCO has ~750 no-target expressions per split) if a "none" output is wanted.

**Metrics:** Acc@0.5 (standard REC), Acc@0.75 / Acc@0.9, mean IoU, confidence quality (AUROC of confidence vs IoU≥0.5, ECE), latency per image, and malformed-output rate (should be 0 for H1–H3).

## B. Benchmarks for single-box object identification

| Benchmark | What | Size / notes | Role |
|---|---|---|---|
| **RefCOCO / RefCOCO+ / RefCOCOg** (HF e.g. `jxu124/refcoco`) | referring expressions, one target box | val/testA/testB; saturated (>90 Acc@0.5 for strong VLMs); Ref-L4 authors report label-error rates ≈14% / 24% / 5% | comparability with literature |
| **Ref-L4** (GitHub; also cleaned RefCOCO/+/g) | long, cleaner expressions | 9,735 images, 18,653 instances, 45,341 expressions (avg 24 words) | headline REC |
| **RefCOCO-M** (`moondream/refcoco-m`, MIT) | RefCOCO cleaned with masks, one target per expression | 1,190 images, 2,080 instances | quick clean check |
| **RefBench-PRO** (arXiv 2512.06276) | harder perception + reasoning REC | not inspected in detail | stress test |
| **RF100-VL** (Roboflow + CMU; `probicheaux/rf100-vl`, Apache-2.0; code `roboflow/rf100-vl`; FSOD variant `probicheaux/rf100-vl-fsod`) | 100 Roboflow Universe datasets, 564 classes, 164k images, 1.3M boxes; zero-/few-shot/full-supervised splits; per-dataset instructions | ~14k test images (11 parquet shards); **filter to images with exactly one instance of the queried class** | best "diverse domains" single-box test; zero-shot <2% mAP on some medical sets |
| **ODinW-13 single-instance slice** (`kcz358/ODinW-13`) | category-name query, images with exactly 1 GT box | 2,357 of 4,938 test images (counted earlier) | continuity with our multi-box numbers |
| **gRefCOCO single-target subset** | referring expressions with exactly 1 target | testA: 1,975 of 6,265 expressions | optional |

Roboflow resources: **Roboflow Universe** (500k+ community datasets; download via the `roboflow` Python package with `ROBOFLOW_API_KEY`, COCO format; licences vary per dataset → check before training), **RF100-VL** (above), **RF-DETR** (Apache-2.0 detector; useful as a supervised upper reference on RF100-VL single-instance images). Not found: an official RF100-VL "single-object" subset — we would build it by filtering.

Proposed benchmark set: **headline = RF100-VL single-instance (zero-shot discipline) + Ref-L4 or RefCOCO-M**, with ODinW single-instance as the bridge to the multi-box results.

## C. Proposed experiment order and cost (needs budget; ~$28 of the $200 remain)
1. E0 zero-shot Qwen3-VL 2B/4B with constrained single-box prompt on the benchmark set (H4 baseline) — ~$3–5.
2. E1 H2 (bins, LM-head-initialised) on Qwen3-VL-2B, ~20k single-box examples, 1 epoch — ~$5–8.
3. E2 H3 (dense head, query-first) on the same trunk — ~$5–8.
4. E3 H1 (regression) as an ablation — ~$4–6; port winner to Qwen3.5-2B torso — ~$6–8.
Expect metered cost ≈ 1.5–2× these estimates (observed). Total ≈ $25–40 → request ~$40–60 more.

## Sources
- RF100-VL: https://arxiv.org/html/2505.20612v3 · https://github.com/roboflow/rf100-vl · https://huggingface.co/datasets/probicheaux/rf100-vl
- Ref-L4 / cleaned REC: https://arxiv.org/pdf/2406.16866
- Rex-Omni (1,000 quantised coordinate tokens): https://arxiv.org/abs/2510.12798
- Qwen3-VL report: https://arxiv.org/pdf/2511.21631 (RefCOCO figures above come from secondary aggregators; metric not stated)
- Dual-head / token-vs-regression grounding: https://arxiv.org/pdf/2512.08881
- Design space of grounding in MLLMs: https://arxiv.org/html/2508.08066v1
- Decision-model recipe: https://arxiv.org/abs/2610.17205

## D. Reference architecture: Strands Decider (added 2026-10-16)
Sources: `strands-labs/strands-decider` `docs/architecture.md` and `docs/vision.md` (no separate AWS blog post located; secondary coverage agrees). Details:
- Torso: Qwen3.5-2B-Base, LM head removed, 24 layers (18 Gated DeltaNet + 6 full attention), bf16, causal attention untouched; rank-16 LoRA on both layer types.
- Pointer head (~1M params, fp32): query = hidden state at the `<answer>` position; keys = hidden state at the last token of each option line; `logit_k = <q, k>/sqrt(256)`; masked softmax. No per-option parameters; label sets change without retraining (limit 255 options).
- Prompt: `<state>`, typed `<question>`, numbered `<options>`, `<answer>`. Option order reshuffled each example/epoch (order sensitivity ≈ 0.016 because options attend causally to earlier ones).
- Confidence: choice `(N·p_max − 1)/(N − 1)`; score `1 − σ/σ_max`; temperature fitted on a calibration split; routing bands 0.9 act / 0.5 confirm.
- Loss: CE (+10% adjacent-level smoothing for scores), KL to the frozen torso with adapter off (w 0.3), KL to a frozen Qwen3.5-4B teacher on multi-step rows (w 1.0).
- Vision (already shipped): Qwen3.5 ViT (~331M params, 0.66 GB bf16) kept with `--vision`; images placed in `<state>` as `<|vision_start|><|image_pad|>…<|vision_end|>` before the text, explicit M-RoPE positions, longer side ≤ 448px (196 tokens square), ≤ 4 images, prefix cache encodes image once. v19's adapter was trained on text only and remapped; `Mapika/decider-2b-vision` is the image-trained comparison (NaturalBench .784 v19 vs .794; ECE .014 vs .080; POPE .877 vs .860). Without the image all systems drop to chance but keep high confidence. No bounding-box/localisation support.

Implications: (a) option 6 — **pointer head over candidate boxes** (proposer → K candidates as options + "none" → pointer picks one) reuses the whole trained decider stack; (b) option 3 can reuse the pointer readout with keys taken from image-token states; (c) copy the calibration recipe; (d) add a "missing image" confidence check.

## E. Roboflow inference for comparison (added 2026-10-16)
`ROBOFLOW_API_KEY` in repo `.env` authenticates (workspace `gabriel-fior`). Hosted base URL `https://infer.roboflow.com` exposes (from its OpenAPI): `/yolo_world/infer`, `/grounding_dino/infer`, `/owlv2/infer`, `/sam3/concept_segment`, `/infer/lmm`, plus CLIP/SAM/depth. One-image smoke test (PascalVOC person, query "person", script `scratchpad/bm/rf_smoke.py`): YOLO-World-L → 1 box, conf 0.96; Grounding DINO SwinT-OGC → 1 box, conf ~0.52; OWLv2 → empty (parameters not worked out). Not tried: SAM 3, LMM models. Credits per call unchecked. Plan step E0b: run these on the one-box benchmarks (top-confidence box per query) as zero-shot comparison and as candidate proposers for option 6. Serverless limits for heavy models (Florence-2, SAM 2) are reported on a secondary mirror — verify on docs.roboflow.com.
