# Box capability: development log (2026-10-15 to 2026-10-19)

Goal: a Jev-like model that returns boxes from an image. Phase 1 asked for several boxes (scored on ODinW-13); phase 2 narrowed to exactly one box plus a calibrated confidence (scored on RF100-VL single-instance and Ref-L4). Numbers live in `multibox-intermediate-results.md` and `single-box-results.md`; design options in `single-box-options.md`. This file records what was built, why, what broke, and how to rerun it.

## 1. Timeline of developments

| Step | What was built or decided | Commits |
|---|---|---|
| Feasibility | Static check: our decider torso (Qwen3.5-2B-Base + LoRA + pointer head at layer 16) is text-only, so it cannot take images or emit boxes. The base checkpoint is multimodal (24-layer ViT). Base zero-shot grounding is weak (recall .23 on 12 images). | none (probe script) |
| Multi-box LoRA | Restored the vision tower, LoRA on LM + merger, Qwen-VL JSON boxes on a 0-1000 grid (`boxes/data.py`, `train_lora.py`, `modal_train.py`, `gen_eval.py`). | `ae2163f` |
| Eval bug found | `T.encode()` resets `padding_side` to right, corrupting batched generation (78/241 empty outputs). Fixed in new scorers with left padding asserted. 2x oversampling of multi-box rows + answer prefix lifted held-out F1 .734 -> .759. | `c6d0f5d` |
| Clef-flash tuning | Same LoRA recipe on `Cloudflare/clef-flash` (9.4B, ignore its `joint_head`); fixed stop token (`<|im_end|>`), lenient parser. | `d66ac3c` |
| ODinW-13 standard protocol | All 4,938 images, per-dataset category list, COCO mAP per dataset averaged over 13 (`std_*`). COCO-only 2B: 10.0 -> 32.7 mAP. | `d9d970e` |
| Clef / Qwen3-VL on standard protocol | Clef COCO-only 40.6 (448px) / 42.0 (640px); Qwen3-VL-4B zero-shot 51.0 (768px), 52.3 with repetition retry; fine-tuning Qwen3-VL on COCO hurt (forgetting). | `811dab9` ... `1bce8a1`, `d5bedf9` ... `ecd36c7` |
| Paper-inspired recipe | Read arXiv 2610.17205 (decision-model recipe). Lower LR, 672px, more data, Objects365 mix did not help; only class-probability rescoring (+0.4 mAP). | `c6c2d59`, `d346fc1` |
| Strands reference | Read the Strands Decider architecture and vision docs: pointer head, calibration, image path (448px, 196 tokens). Led to the "box as a choice" option. | `2d30bcc` (docs) |
| Single-box benchmark | `sb_bench.py`: RF100-VL single-instance (1,326), RefCOCO-M (2,080), ODinW-13 single (403) plus Ref-L4 (2,000, `sb_refl4.py`). Metrics: Acc@0.5/0.75, mean IoU, AUROC, ECE. | `04315d8`, `67f9717` |
| Roboflow baselines | Hosted inference with the key in `.env`: YOLO-World, Grounding DINO, SAM 3, Florence-2, hosted Qwen models. 40-query sample only; OWLv2 hosted takes only visual exemplars. | `a981f5f` |
| Single-box heads | Option 1 regression, option 2 bins, option 3 dense on Qwen3-VL-2B; crop-refine; RF100-VL train builder (`sb_model.py`, `sb_train.py`, `sb_modal.py`). Data scale 20k -> 62k rows was the biggest gain. | `c4b64c8`, `7709340`, `4ace7cb`, `6345fd6`, `0809945`, `da1a980` |
| Trunk comparison | Bins head on Clef-flash, Qwen3.5-9B, Qwen3-VL-8B with identical recipe: within noise; Clef's weak zero-shot grounding recovered by the head. | `fb1c581`, `067ede0`, `0c655dd` |
| Final Clef variants | 2 epochs, crop-refine with confidence combinations, in-domain RF100-VL data. Best: in-domain + refine, main .812/.708, Ref-L4 .858/.734. | `98e3beb`, `e92fb8d`, `aefd94b`, `78cef3a` (docs) |
| Reporting | `sb_report.py` + `sb_report_tpl.html` generate the progress page; fixed 12 queries in `sb_fixed12.json`; run log in `sb_runlog.json`. | `4845e5c` |

## 2. Final architecture (single box)

- Input: image (max 448px side, vision tower frozen) then the query then the token `<|box_start|>`; one forward pass, no generation.
- Head: last-token hidden state -> LayerNorm -> MLP -> 4 edges x 1000 bins; box = expected value per edge (always valid, always returns a box).
- Loss: Gaussian soft-target cross-entropy (sigma .005) + 5·L1 + 2·GIoU + IoU-prediction BCE. A second head predicts IoU from the detached hidden state plus the bin mass near each edge; that is the confidence.
- Trunk adaptation: LoRA r32/alpha64 on the language model and the vision merger, lr 1e-4 (head 1e-3), 62k rows (RefCOCO/+/g train expressions + COCO single-instance queries), val/test image ids excluded.
- Optional crop-refine: crop the predicted box x1.5, predict again, confidence = geometric mean of the two passes (about 2x inference, slightly lower AUROC).
- Recommended final: `sb9_A_ind` (Clef-flash, in-domain RF100-VL train images, crop-refine). Zero-shot-discipline fallback: `sb9_A_e2`.

## 3. Bugs and gotchas (for whoever continues)

- `boxes/train_lora.py: T.encode()` forces right padding. Always assert left padding before `generate` or head readout (`sb_model.py` asserts it).
- Clef-flash: load as a plain Qwen3.5 vision-language model; ignore `joint_head`; it needs `eos_token_id=[<|im_end|>]` at generation; its zero-shot output often has garbled JSON or dict-style boxes (use the lenient parser); 12-14% of queries return no box zero-shot.
- Base Qwen3.5 needs an empty `<think></think>` prefill.
- Modal can preempt long runs (hit at step ~1240): `clefstd_train.py` and `sb_train.py` resume from the latest adapter; Adam state is not restored.
- Eight of ten shards of the Qwen3-VL-8B ODinW eval crashed on a Modal volume reload race; not rerun.
- Billing: agent cost estimates ran 1.5 to 2 times below the metered bill. Check `uvx modal billing summary --json` before each launch (workspace `fior-labs`; baseline 329.69, current about 567.8).
- Roboflow: lowercase queries for Grounding DINO (capitalised queries gave HTTP 500); OWLv2 hosted accepts visual exemplars only; credit usage per call is not exposed. Never print or store the API key.
- Rows in `sb_bench.parquet` live on the Modal volume `boxes-data` at `boxes/sb/sb_bench.parquet` (1 GB); local copies are not kept between sessions.

## 4. How to rerun

```
# benchmark cache and scoring
uv run --with pyarrow --with huggingface_hub --with pillow --with numpy python boxes/sb_bench.py build|score PREDS.jsonl
# training / eval on Modal (workspace fior-labs; `modal profile activate fior-labs`)
uv run modal run boxes/sb_modal.py ...        # see the module docstring for the entrypoints and flags
# progress page
uv run --with pyarrow --with pillow python boxes/sb_report.py --out PATH.html --fetch
```
Adapters and heads are on the volume `boxes-data` under `boxes/sb/runs/` (`sb9_A_ind`, `sb9_A_e2`, `sb9_B`, `sb9_C`, earlier 2B runs); predictions under `boxes/sb/preds/`; scores copied to `boxes/sb_results/`.

## 5. Open items

- Qwen3.5-9B in-domain run (to confirm Clef gives up nothing under the in-domain recipe) was skipped.
- Refinement without confidence loss: pass 2 is less calibrated than pass 1; a calibrated combination is untested beyond min / geometric mean.
- Bin heads are not initialised from number-token embeddings (the paper's head recipe); untested.
- Roboflow numbers are a 40-query sample; a larger run would need more calls and unknown credits.
- Not tested: the 16-layer cut on the final recipe (earlier 2B test lost about 3 points Acc@0.5 and 7 points Acc@0.75), which matters if the model must share the decider's export path.
- Everything is a single run, one seed, 448px; Qwen-based trunks may have seen RefCOCO/COCO in pre-training.

## 6. Spend

Modal `fior-labs` metered: 329.69 at start, about 567.8 now, so about $238 of the $300 allowance (about $59 left). Roboflow: about 1,230 hosted calls, credit cost unknown (check the dashboard).

## 7. Related artifacts (private)

- Progress page: https://claude.ai/artifact/8qojCcF1Sd4fB5bUdGgtNC
- Examples page (2B head vs zero-shot Qwen3-VL-4B): https://claude.ai/artifact/UaGtfZJ8JWV1ULSTyPMveW
- Design discussion page: https://claude.ai/artifact/SE5nZCk4W6LevnZ6vKss6K
