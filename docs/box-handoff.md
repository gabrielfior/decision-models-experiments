# Box capability: handoff for a later LLM session

Read this first when continuing the box work. It is the "where are we, what do I run, what must I not break" page. Details live in the files named below; this page does not repeat the numbers beyond the headline.

## 1. The task and where it stands (as of 2026-10-20)

Goal: a Jev-like model that reads an image and a query and returns exactly one box plus a calibrated confidence in one forward pass, scored on RF100-VL single-instance and Ref-L4 (secondary: RefCOCO-M, ODinW-13 single-instance). Earlier phase: multiple boxes, scored on ODinW-13.

Final model (recommended): `sb9_A_ind` = Clef-flash 9B trunk + plain-bins head, trained 2 epochs on 62k rows plus RF100-VL train images with crop augmentation, then a crop-refine second pass with geometric-mean confidence. Headline: main benchmark Acc@0.5 .812 / Acc@0.75 .708, Ref-L4 .858 / .734, confidence AUROC .941. It is **not zero-shot** (it saw RF100-VL train images). Zero-shot-discipline fallback: `sb9_A_e2` (.719 / .622 main, .797 / .620 Ref-L4). Best zero-shot baseline to beat: Qwen3-VL-8B (.752 / .645 main, .839 / .686 Ref-L4).

Main takeaways: the head gives much better confidence than zero-shot box generation (AUROC .95 vs .75-.79); in-domain data and crop-refine are the big accuracy levers; the trunk choice (Clef-flash, Qwen3.5-9B, Qwen3-VL-8B) is within noise once the head is trained; everything is a single run with one seed at 448px.

## 2. Read these files, in this order

1. `docs/single-box-results.md` for the final tables and findings.
2. `docs/box-development-log.md` for the timeline, bugs and commit hashes.
3. `docs/single-box-options.md` for the architecture options, benchmark list, Strands reference and Roboflow notes.
4. `docs/multibox-intermediate-results.md` for the earlier multi-box phase (ODinW-13 standard protocol).
5. `boxes/sb_runlog.json` for the machine-readable run log (what ran, date, cost).

## 3. Code map (all in `boxes/`)

| File | Role |
|---|---|
| `sb_model.py` | model: heads `reg`, `bins` (4 edges x 1000 bins), `dense`; IoU confidence head; loss; crop refinement. `--layers N` cuts the LM to N layers |
| `sb_train.py` | training loop, data builders (`build`, `build_rf`), crop augmentation, resume |
| `sb_modal.py` | Modal app `boxes-sb`: entrypoints `build`, `build_rf`, `train`, `evaluate`, `zeroshot`; `--big` selects the A100-80GB path for 8-9B trunks |
| `sb_bench.py` | benchmark cache (RF100-VL single, RefCOCO-M, ODinW single) and metrics (Acc@0.5/0.75, mIoU, AUROC, ECE) |
| `sb_refl4.py` | Ref-L4 loader (2,000 expressions) |
| `sb_roboflow.py` | Roboflow hosted-inference baselines (40-query sample) |
| `sb_report.py`, `sb_report_tpl.html`, `sb_runlog.json`, `sb_fixed12.json` | progress page generator, fixed 12 queries, run log |
| `sb_results/` | score JSONs per run tag |
| `std_*`, `qvl_*`, `clef*`, `count_*`, `p2b_*` | earlier phases: ODinW-13 standard protocol, Qwen3-VL, Clef-flash multi-box, count fix, paper-inspired experiments |

Modal volume `boxes-data` (workspace `fior-labs`): adapters and heads under `boxes/sb/runs/<name>/{adapter,heads.pt}`, predictions under `boxes/sb/preds/<tag>.jsonl`, training data under `boxes/sb/data_train2` (`train.jsonl`, `rf_train.jsonl`), benchmark caches `boxes/sb/sb_bench.parquet` and `boxes/sb/sb_refl4.parquet`.

## 4. Commands that work (verified against the code, not re-run in this handoff)

```
modal profile activate fior-labs && modal profile current        # must say fior-labs
uvx modal billing summary --json | grep metered_cost             # check before EVERY GPU launch

uv run modal run boxes/sb_modal.py::train --name NAME --model Cloudflare/clef-flash --head bins \
    --data data_train2 --jsonl train.jsonl --epochs 2 --lr 1e-4 --bs 16 --maxside 448 --big --grad-ckpt --max-minutes 240
uv run modal run boxes/sb_modal.py::evaluate --tag TAG --run NAME --model Cloudflare/clef-flash --big [--refine 1] [--bench sb_refl4.parquet]
uv run modal run boxes/sb_modal.py::zeroshot --tag TAG --model Qwen/Qwen3-VL-8B-Instruct --big
uv run --with pyarrow --with pillow python boxes/sb_report.py --out PAGE.html --fetch   # then republish the page
uv run --with pyarrow --with huggingface_hub --with pillow --with numpy python boxes/sb_bench.py score PREDS.jsonl
```
Caveat: the exact flags of the final in-domain run are not recorded verbatim; `boxes/sb_runlog.json` describes it (data_train2 + RF100-VL train rows via `rf_train.jsonl`, crop-aug 0.5, 2 epochs, bs 16, lr 1e-4, 448px) and the multi-jsonl training support is in `sb_train.py`. Check `sb_train.py --help` and the commit `0809945` before relaunching.

## 5. Rules and preferences that came from the user

- Be extremely concise in chat; run autonomously without check-ins unless a real decision is needed; use subagents for long work; report progress through HTML artifacts with output boxes (Keep/Maybe/Drop style pages for discussions).
- **Commit after every finished step**, specific paths only, never `.agents/`, `.claude/` (except an intentionally added skill file), `blog/`, `skills-lock.json`; end commit messages with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Budget: Modal workspace `fior-labs`. Allowance was $100, then +$100, then +$100 more (total $300 from a metered baseline of 329.69). Last reading about 567.8, so about $59 remains; the hard stop used was metered 627, with no launch at 615 or above. **Agent cost estimates ran 1.5 to 2 times below the metered bill**, so keep margin and re-read billing before each launch.
- Roboflow hosted inference is for comparison only (key `ROBOFLOW_API_KEY` in the repo `.env`; never print it; credit cost per call is unknown, about 1,230 calls already used).
- Keep zero-shot discipline unless a variant is clearly labelled "not zero-shot / in-domain".
- No Typesafe usage (the user has no credits).

## 6. Pitfalls (each cost time once)

- `boxes/train_lora.py: T.encode()` resets `tok.padding_side` to right; assert left padding at generate time (the `sb_*` code does).
- Clef-flash: load as a plain Qwen3.5 vision-language model, ignore its `joint_head`; zero-shot it often returns no box (12-14%) or garbled JSON; for text generation set `eos_token_id=[<|im_end|>]`.
- Base Qwen3.5 needs an empty `<think></think>` prefill.
- Modal preemption: training resumes from the latest saved adapter (Adam state is not restored). Eight of ten Qwen3-VL-8B ODinW shards once crashed on a volume-reload race.
- Local scratch copies of the parquet caches are lost between sessions; pull them from the volume (1 GB) with `uvx modal volume get boxes-data boxes/sb/sb_bench.parquet .`.
- Grounding DINO on Roboflow needs lowercase queries; the hosted OWLv2 endpoint takes only visual exemplars.

## 7. Open items and sensible next steps

1. Run the Qwen3.5-9B in-domain variant to confirm Clef-flash gives up nothing (skipped for budget).
2. Calibrated combination of the two refine passes (min and geometric mean are the only ones tried; AUROC falls .961 to .941).
3. Initialise bin heads from number-token embeddings (paper recipe), untested.
4. Test the 16-layer cut on the final recipe if the model must share the decider's export path (earlier 2B test lost about 3 points Acc@0.5, 7 points Acc@0.75).
5. Larger Roboflow comparison (needs credits; sample was 40 queries).
6. Seeds and confidence intervals: all current numbers are single runs.
7. Optional: refresh `https://claude.ai/artifact/UaGtfZJ8JWV1ULSTyPMveW` (examples page, still shows the older 2B head) with the final model's boxes.

## 8. Artifacts (private to the user's account)

- Progress page: https://claude.ai/artifact/8qojCcF1Sd4fB5bUdGgtNC
- Examples page: https://claude.ai/artifact/UaGtfZJ8JWV1ULSTyPMveW
- Design discussion page: https://claude.ai/artifact/SE5nZCk4W6LevnZ6vKss6K

A project skill, `.claude/skills/box-model-workflow/SKILL.md`, packages the workflow below so a new session loads it automatically.
