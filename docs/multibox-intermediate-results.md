# Multi-box experiments — intermediate results (2026-10-15/16)

Goal: a Jev-like model that outputs multiple boxes from an image; deliverable is accuracy on ODinW-13.
All numbers are single runs. Code lives in `boxes/`; every finished step is committed (hashes below).

## 1. Starting point
- Our decider torso (Qwen3.5-2B-Base + LoRA + pointer head at layer 16) is **text-only**: `prepare.py:load_torso` keeps only the text stack, drops the vision tower and LM head, and the 1.12B export is cut to 16 layers. It cannot take images or emit boxes.
- The underlying `Qwen/Qwen3.5-2B-Base` checkpoint is multimodal (24-layer vision tower, patch 16). We restored it (`AutoModelForImageTextToText`, vision tower frozen).
- Typesafe Box primitive (reference): one box per question, `top/bottom/left/right` fractions + `confidence`, no "not found".

## 2. Architectures tried
All are autoregressive JSON generation: `[{"bbox_2d":[x1,y1,x2,y2],"label":"…"}]` on a 0–1000 grid. No fixed-slot or decision head for boxes was built.

| Model | Notes |
|---|---|
| Qwen3.5-2B-Base | restored vision tower; LoRA r32/α64 on LM + vision merger; lr 2e-4, bs 8, grad-ckpt, answer-only loss |
| Clef-flash (`Cloudflare/clef-flash`, 9.4B) | Qwen3.5-9B + vision encoder, LoRA already merged, `joint_head` ignored; same LoRA recipe, A100-80GB |
| Qwen3-VL-2B / 4B-Instruct | native grounding format (fenced JSON, 0–1000 grid); LoRA fine-tune of 2B and 4B |

Clef-flash's native schema scoring (4 × 10-way coordinate-choice questions via `joint_head`) localised 1/12 boxes (mean IoU 0.11) → unusable for boxes, and cannot express a variable number of instances.

## 3. Known bugs / gotchas
- `boxes/train_lora.py: T.encode()` resets `tok.padding_side="right"` on every call, corrupting batched generation (78/241 empty outputs). All later evals assert **left padding** at generate time. Old numbers (recall .514 / precision .721 / mAP .185) were invalid.
- Tuned Clef did not stop at `<|im_end|>` (211/241 outputs ran on): fixed with `eos_token_id=[<|im_end|>]` + cut at first `}]`.
- Base Qwen3.5 needs an empty `<think></think>` prefill; otherwise it rambles and truncates.
- ~7–14% of zero-shot Qwen3-VL outputs loop to the 1,024-token cap; a generated-token-only repetition penalty (1.05) on a retry pass fixes about half.

## 4. Results

### 4a. Early checks (not standard protocol)
- Base Qwen3.5-2B zero-shot, 12 ODinW images: recall .23 / precision .25 @IoU .5.
- Zero-shot baselines, 194 ODinW 2–4-box images (Mac): 2B recall .349 / precision .446 / mAP .070; 0.8B recall .275 / precision .411 / mAP .054.
- Clef-flash zero-shot, same 12 images: recall .51 / precision .82 (only 9/12 outputs parsed).
- Held-out fold (241 examples, split by source photo; train included ~2.6k ODinW-derived rows + COCO), left-padded: 2B best (2× oversampling of multi-box rows + prefill) recall .749 / precision .770 / count .697 / AP50 .617 / mAP .289; Clef tuned recall .809 / precision .855 / AP50 .746 / mAP .461.

### 4b. ODinW-13 standard protocol (headline)
All 4,938 test images, per-dataset category list in the prompt, COCO mAP per dataset (pycocotools-style, 101-point), mean over 13 datasets. Zero-shot discipline: no ODinW images in training.

| Model | Setting | mAP | AP50 |
|---|---|---|---|
| Qwen3-VL-4B | zero-shot 768px + repetition-penalty retry | **52.3** | **71.4** |
| Qwen3-VL-4B | zero-shot 768px | 51.0 | 69.4 |
| Qwen3-VL-4B | zero-shot 448px | 47.4 | 65.1 |
| Qwen3-VL-4B | COCO LoRA A (lr 1e-4, merger+LM, 1.5 ep, 768px) | 47.3 | 65.0 |
| Qwen3-VL-4B | COCO LoRA B (lr 5e-5, LM-only) | 45.4 | 63.1 |
| Qwen3-VL-2B | zero-shot 768px + retry | 44.3 | 63.1 |
| Qwen3-VL-2B | zero-shot 448px | 39.0 | 55.6 |
| Qwen3-VL-2B | COCO LoRA (0.7 ep, 448px) | 37.5 | 53.6 |
| Clef-flash 9B | COCO LoRA, 640px | 42.0 | 62.4 |
| Clef-flash 9B | COCO LoRA, 448px | 40.6 | 61.2 |
| Clef-flash 9B | zero-shot (lenient parser, 448px) | 31.5 | 47.4 |
| Clef-flash 9B | zero-shot (strict parser) | 29.9 | 44.5 |
| Qwen3.5-2B (ours) | COCO LoRA + class-prob rescoring | 33.2 | 51.9 |
| Qwen3.5-2B (ours) | COCO LoRA, plain | 32.7–32.8 | 50.9–51.2 |
| Qwen3.5-2B (ours) | base zero-shot | 10.0 | 24.6 |
| Clef-flash 9B | tuned with ODinW-derived data (**not zero-shot**) | 51.4 | 69.9 |
| *published* | Qwen3-VL flagship / Grounding DINO-T | *48.6 / 51.4* | |

### 4c. What did not help (2B, paper-inspired recipe, exp. `p2b_*`)
Retrains scored on the standard protocol: lr 5e-5 → 28.7; lr 1e-4 → 29.1; 672px + all 40 COCO shards → 28.0; 672px baseline recipe → 26.4; COCO + Objects365 (672px) → 27.5. Expected-coordinate decoding → 22.7. Only rescoring (box score × class probability + runner-up classes) helped, +0.4 mAP / +1.0 AP50. Resolution 672 > 448 does **not** help the 2B Qwen3.5 (it does help Qwen3-VL).
Fine-tuning Qwen3-VL on COCO-only hurt through forgetting (EgoHands, VehiclesOpenImages, NorthAmericaMushrooms); helped PascalVOC (+7).
No 8B Qwen3-VL number (8/10 shards crashed on a Modal volume reload race).

## 5. Protocol caveats
- Raw HF/Roboflow category names, not official GLIP/ODinW prompts; HF images look Roboflow-augmented and may differ from the official test sets.
- Published numbers use their own protocols/resolutions; ours ranges 448–768px depending on the row.
- Macro-mean over 13 datasets: Packages (4 imgs), Mushrooms (5), Cottontail (19) are very noisy.
- Box scores come from token probabilities, not detector confidences; all single runs, no CIs.
- COCO overlaps PascalVOC and part of Vehicles/ThermalDogsAndPeople classes — not truly zero-shot there.

## 6. Cost
Modal workspace `fior-labs`: metered cost 329.69 → 501.76, ≈ **$172 of the $200 budget**. Agent self-estimates ran ~1.5–2× below metered cost; several agents exceeded their caps. ≈ $28 left.

## 7. Commits (all `boxes/`)
`ae2163f` LoRA tuning code · `c6d0f5d` count/oversampling fix · `d66ac3c` Clef fine-tune · `d9d970e` standard eval + COCO-only 2B · `811dab9 b60691d 17ff681 d2b178c 010e40d 1bce8a1` Clef standard eval · `c6c2d59 d346fc1` 2B recipe experiments · `d5bedf9 d5439bc 5536631 034fb9b ecd36c7` Qwen3-VL.

Adapters on Modal volume `boxes-data` (workspace fior-labs): `boxes/runs/{plain1,count1,std_coco,clef1,clefstd_coco,qvl2b,qvl4b_lr1e4,qvl4b_lr5e5_lm,p2b_*}/adapter`. Predictions/scores in the session scratchpad `bm/` and `boxes/*_score.json`, `boxes/qvl_results.json`.
