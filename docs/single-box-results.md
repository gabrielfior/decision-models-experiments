# Single-box results (2026-10-16)

Task: image + query -> exactly one box + calibrated confidence. Benchmarks: `boxes/sb_bench.py` (3,809 queries: RF100-VL single-instance 1,326, RefCOCO-M 2,080, ODinW-13 single 403) and Ref-L4 (2,000 expressions, `boxes/sb_refl4.py`). Metrics: Acc@0.5 / Acc@0.75 / mean IoU / confidence AUROC / ECE. Single runs, one seed, 448px unless noted. Progress page (private): https://claude.ai/artifact/8qojCcF1Sd4fB5bUdGgtNC

## Architecture built
"Plain bins": hidden state of the last token (`<|box_start|>`) after image + query -> LayerNorm -> MLP -> 4 edges x 1000 bins (softmax each); box = expected value per edge; Gaussian soft-target cross-entropy (sigma 0.005) + 5·L1 + 2·GIoU; a second head predicts IoU (BCE, detached inputs, also sees probability mass near each edge) = confidence. LoRA r32/α64 on LM + merger, vision tower frozen, no text generation, always returns a box. Optional crop-refine: crop the predicted box x1.5, predict again, confidence = geometric mean of both passes.

## Head-to-head on Qwen3-VL-2B (62k rows, zero-shot discipline)
Regression .703/.594/.637/.927 · bins .694/.597/.637/.948 · dense (query-first) .690/.575/.616/.899 on the main benchmark. Zero-shot Qwen3-VL-2B/4B: .712/.601 and .734/.639. Scaling data 20k -> 62k rows was the biggest gain (.668/.457 -> .703/.594).

## Trunk comparison (bins head, identical recipe, 1 epoch)
| Trunk | Zero-shot (main) | Bins head (main) | Bins head (Ref-L4) |
|---|---|---|---|
| Clef-flash 9B | .571 / .436 | .715 / .605 | .794 / .603 |
| Qwen3.5-9B | .732 / .631 | .723 / .619 | .799 / .608 |
| Qwen3-VL-8B | .752 / .645 | .720 / .614 | .798 / .612 |
Trunk effect with the head is within noise; Clef's weak zero-shot grounding (12-14% no box) is recovered by the head.

## Clef-flash final variants
| Run | Main | RF100-VL | Ref-L4 | AUROC (main) |
|---|---|---|---|---|
| Bins, 2 epochs, zero-shot discipline | .719 / .622 | .295 / .170 | .797 / .620 | .950 |
| + crop-refine (no crop training), geo-mean conf | .719 / .618 | .37 / .23 | .826 / .681 | .922 |
| In-domain (RF100-VL train added; NOT zero-shot), pass 1 | .780 / .658 | .462 / .275 | .808 / .625 | .961 |
| **In-domain + crop-refine, geo-mean conf (NOT zero-shot)** | **.812 / .708** | **.559 / .370** | **.858 / .734** | .941 |
| Reference: zero-shot Qwen3-VL-8B | .752 / .645 | .41 / .25 | .839 / .686 | .750 |
| Reference: zero-shot Qwen3.5-9B | .732 / .631 | .37 / .22 | .842 / .678 | .786 |

Roboflow hosted models (40-query sample, comparison only): Qwen3.5-4B .725, Qwen3.5-2B .725, Qwen3-VL-2B .725, SAM 3 .650, Florence-2-large .550, YOLO-World-L .475, Grounding DINO .275 Acc@0.5. OWLv2 hosted endpoint takes only visual exemplars. Credit usage unknown (about 1,230 calls).

## Findings
- Single-pass heads trail zero-shot Qwen on Acc@0.5 unless they see in-domain data, but have far better confidence (AUROC .95 vs .75-.79; ECE ~.07 vs .25-.32).
- In-domain RF100-VL data was the big lever (RF100-VL Acc@0.5 .295 -> .462; .559 with refine).
- Crop-refine helps small objects and long expressions, costs ~2x inference and ~.02-.04 AUROC.
- Recommended final model: in-domain Clef bins + crop-refine (`sb9_A_ind`); zero-shot-discipline fallback `sb9_A_e2`; single-pass option = in-domain pass 1.

## Cost and paths
Modal fior-labs metered 329.69 (start) -> ~567.8: about $238 of the $300 allowance. Adapters on volume `boxes-data`: `boxes/sb/runs/{sb2b_l28,sb_v2_*,sb_v3_*,sb9_A,sb9_B,sb9_C,sb9_A_e2,sb9_A_ind}`; predictions `boxes/sb/preds/`; scores `boxes/sb_results/`. Commits: `c4b64c8 7709340 4ace7cb 6345fd6 0809945 da1a980 4845e5c 0c655dd e92fb8d aefd94b`.
Caveats: Qwen-based trunks may have seen RefCOCO/COCO in pre-training; in-domain model used train images from the same 100 RF100-VL datasets as the benchmark; Qwen3.5-9B in-domain not run.
