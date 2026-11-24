# hints-agent notes

Computed hints: a deterministic, code-only `<computed>` block of date, time and amount facts added to every prompt, so the
decider does not have to do multi-step calendar or number arithmetic in one forward pass. CPU-only work, no Modal spend.
JevBench was not opened, read or grepped; development used data/harddev, data/synth, data/splits (dev) and data/open only.

## How to turn it on
- Train: `python inkling/train.py ... --hints`. It sets `common.HINTS = True`, so train, dev, hard-dev and JevBench all get the
  block. `hints: true` lands in `metrics.json` args.
- Export: `export.py` refuses to soup runs that disagree on `--hints` (runs without the key count as off). It writes
  `"hints": true` to `decider.json`, and `DecisionOnlyInkling` binds `encode(..., hints=meta["hints"])` without touching the
  global, so `--verify`, `loop_sweep.py` and `decide()` encode the same way the model was trained.
- In code: `common.encode(..., hints=True)` or `e_pointer.encode(..., hints=True)`. `hints=None` (the default) follows `common.HINTS`.
- Stats / audit: `HF_HUB_OFFLINE=1 uv run --group gpu python -m inkling.hints --splits harddev [--family synth_temporal_numeric] [--audit 15]`.

## Where it goes
Inside the question body, after `</options>` and before `Answer with the code of one option.`. `common.build_body` is now the one
place that builds the body string and the option-line char spans. `common.encode` and `e_pointer.encode` both call it, so E's
re-tokenise-and-assert step cannot drift. Hints off gives byte-identical ids, `prefix_len` and `opt_pos`. I checked this with a
sha256 over harddev, 600 synth rows and 600 dev rows in identity, reversed and shuffle order (`df1c650d…` before and after the
change). Hints on leaves `opt_pos - prefix_len` unchanged on 3,600 rows × 3 orders, and every row stays within
`MAX_ROW_TOKENS`. No row in that set needed its state cut, with hints on or off. The block is capped at `HINTS_MAX_TOKENS = 400`
real tokens: `common.hints_block` asks for a smaller budget and drops whole lines, so `</computed>` is never cut. Options are
never truncated by the block. A long row loses state tokens from its end, as before.

## What the block contains (inkling/hints.py)
Everything comes from the row's own state, instructions and option texts, never from the label. The block does not depend on
option order and never mentions option codes. Lines are filled in priority order under a budget of 250 estimated tokens; the
core lines (priority ≤ 2) may use up to 1.5x that.
- **Dates**: one chronological line with every distinct date as ISO date, weekday and `dN` (days after the earliest date in the
  row). It adds `bN` (Mon–Fri days after the earliest date, holidays not removed) when the text mentions business, working or
  bank days. Dates are tagged `(question)` or `(option)`. Parsed formats: `2014-07-26`, `26 July 2014`, `July 26, 2014`,
  `Mon 1 Jul 2024`, `26th of July 2014`, d/m/y or d.m.y only when unambiguous, plus a clock time and UTC offset written next to
  the date (`18:31 UTC`, `(UTC+08:00)`, `5:40 pm`) or before it (`17:00 X time on <date>`). Partial dates (`-12-01`,
  `31 December`) and invalid dates are skipped.
- **Spans**: a table row with two dates, or `from X to Y` / `X to Y` / `between X and Y`, gives end minus start in days, `+1`
  counting both ends, and years/months/days. It also gives the gap to the next row's start, but only when the table's periods
  run in date order. An open-ended row such as `(current)` gets its break from the previous row.
- **Shifts**: a date with two clock times (table cells or a `09:00-17:30` range) gives the duration with overnight wrap, the
  rest since the previous shift ended (including a `... ended <datetime>` line before the roster), and per-ISO-week totals by
  start week. It also gives the longest shift-free stretch inside the Mon 00:00 to Sun 24:00 window; an earlier shift that
  ends inside the week bounds that window.
- **Times**: each datetime with a known offset is converted to UTC and to the offsets the rules state on date-free lines
  (`office time at UTC+08:00`, `home time zone, UTC+13:00`). An offset is known when it is written next to the datetime, comes
  from a named zone the text defines (`- Valvale: UTC+04:30`, `Norholm time is UTC+03:00`), or is the only offset on that line.
- **Anniversaries**: start, birth or join dates from tables (dates without a clock time, so incident logs are skipped), plus
  N years, for the N-year and age figures the text uses. A 29 Feb start shows both conventions. When the question names a row
  (person, ID), only that row is used.
- **Conversions**: quantities converted with the text's own `1 X = F Y` statements (in→mm, lb→kg, SEK→CHF), unrounded, and
  `L x W x H` products (converted as a whole).
- **Totals**: the sum of a *dated* bullet list. Every item must start with a date and carry exactly one amount, all in one
  currency, with no quantity (`7 x USD 36.21`), as in "Payments received:" or "Earlier purchases:". I deliberately skip
  table-column sums and ID-led lists (orders, card transactions, items in a response): their whole-list total mixes in
  rejected or declined rows and other members, so it is the distractor quantity. The cost is that currency sums are barely
  covered (Totals in 9/300 harddev temporal rows).
- Ranking when over budget: question dates and rows or lines the question names come first, then core facts, then option dates
  and times. Remaining dates go last, ranked by their own position: a date on a line that names the question's IDs or names
  comes first, then dates closest to the question or option dates, then dates later in the document.

## Coverage (Inkling tokenizer, final code)
| split / family | rows with a block | mean tokens | p90 | max |
|---|---|---|---|---|
| harddev temporal_numeric | 300/300 | 221 | 314 | 399 |
| harddev long_policy | 375/375 | 241 | 262 | 399 |
| harddev multi_hop | 217/225 | 196 | 268 | 293 |
| harddev tradeoff / adversarial / ambiguous | 138/180, 85/105, 86/120 | 109–124 | | |
| harddev probability / judge | 53/120, 17/75 | 165, 79 | | |
| synth (30k) | 100% long_policy, 100% temporal, 98% multi_hop, 23–79% others | similar to harddev | | |
| dev (2,000) | compositional 56/220, boolq 11/143, dbpedia 8/111, sentiment/topic 0 | 71–98 | | |
| open (60k), a noise check | ~0.7% (boolq 6.9%, squad 2.2%, vitaminc 1.4%) | 63–99 | | |

harddev temporal_numeric, by section (rows): Dates 204, Times 88, Spans 53, Conversions 53, Shifts and week totals 36,
Anniversaries 35, Totals 9. Parser exceptions over harddev, synth, dev and open (~94k rows): 0. `compute_hints` also catches any
exception and returns "". Average prompt growth on a harddev+synth+dev mix (final code): +137 tokens per row, and 71% of rows get a block.

## Audit
I read about 30 rows in full against their hints: 25 harddev temporal_numeric (SLA clocks, rosters, timesheets, returns,
contract notice, complaints deadline, card limits, tiered bill, late fee, tolerance lot, freight, age eligibility, tenure,
permits), 4 long_policy/multi_hop and 4 dev/open. I hand-checked every computed value I spot-tested: durations, rest gaps,
weekly totals, UTC and offset conversions across midnight, ±N-year anniversaries (including 29 Feb), inclusive and exclusive
spans, unit conversions, list sums, weekdays and business-day indices. In the first pass I found no wrong value among those; the second pass found one misleading list total (below). Bugs the audit caught and I fixed:
- `ymd` could return negative days (31 Jan to 1 Mar). It now counts the most whole months, then the days left.
- A dimension triple `12 x 27 x 22 in` had only its last number converted. Triples are now converted as a whole.
- Gap lines appeared between rows of unrelated, unordered tables. They now need the table to run in date order.
- The budget dropped the decisive date: complaint receipt date, T6 of a card log, SEK conversions. Fixed by the priority and
  ranking rules above and by the 1.5x allowance for priority ≤ 2.
- `(current)` was used as a row label.
- Second pass, after review: (a) bullet-list totals summed unit prices in `Items: 7 x USD 36.21` lists (wrong quantity) and
  whole order or transaction logs (distractors), so totals are now limited to dated lists without quantities; (b) long_policy
  incident logs (`Start` column with clock times) plus record-retention boilerplate ("kept for 11 years") produced
  meaningless `+11 y` anniversaries in 8/375 rows, and these are now gone; (c) the week's free time ignored a previous shift
  ending after Monday 00:00 (0 rows affected in synth/harddev, fixed and tested); (d) anniversaries now rank ahead of option
  dates, so the three tenure rows that lost them to the budget have them again.
- Section counts outside temporal_numeric (harddev): long_policy Dates 334/375, Spans 78, Shifts 27 (timesheets in on-call
  policies), Conversions 27; multi_hop Dates 216/225, Spans 87 (absence/delegation periods), Times 19. Every multi_hop span I
  read was a correct period from a table.

On the free parser check (a written weekday must match the parsed date), every weekday-prefixed date in harddev agrees.
Example (harddev temporal_numeric/68, complaint reply deadline): the block shows receipt `2026-01-23 18:17 UTC+11:00 = 15:17 UTC+08:00`
(office time, before the 16:00 cut-off) and `b5` for 23 Jan. It also shows the holidays 29 Jan (b9) and 4 Feb (b13) and the
option dates with b17–b23, so the gold answer (15 business days plus 2 holidays → Tue 17 Feb, b22) becomes two additions.

## Tests
`tests/test_hints.py` has 26 tests: formats, ambiguous and partial dates, offsets, inclusive and exclusive spans, leap years,
29 Feb, ISO weeks across a year boundary, overnight shifts, rest gaps, week clipping, named zones, crossing midnight,
business days, conversions, list sums, label independence, option-order invariance, the budget, and the weekday check on
harddev. With the real tokenizer: hints off equals a frozen copy of the pre-hints body, the block sits between `</options>`
and the answer line with option positions unchanged, `common.HINTS` drives the default, and on a forced-truncation row with a
huge state and 60 options every option line survives and the block is closed and ≤ 400 tokens.
Run with `HF_HUB_OFFLINE=1 uv run --group gpu --group dev pytest tests/test_hints.py`. The full suite passes.

## Known limitations and risks
- **Placement versus pointer head E.** The model is causal and E's option keys are read at each option line's terminating
  `\n`. With the block after `</options>`, the keys never see the hints; only the final query token does. That follows the
  brief, but a hints-before-options variant (move `hb` above `<options>` in `common.build_body`; E's spans come from the same
  function) would let each option's key read, say, "2025-02-14 … d39". That is worth an A/B if `--hints` helps.
- The block applies no rules. `bN` ignores holidays (they appear in the Dates line with their weekday), the SLA clock is not
  converted to business hours, durations are gross (breaks not deducted), and nothing is filtered by status or member.
- Long policies often fill the 250-token target, so older or less related dates are dropped.
- `dN` counts from the earliest date in the row, not signed from the question date as the brief sketched. Only 29/300
  temporal rows have a date in the question, so one scale for every row was simpler; question dates are tagged instead.
- Day numbers get large when a row spans decades (dates of birth). They are correct but of little use; spans give y/m/d instead.
- Named zones need an explicit `Name: UTC±hh:mm` line, `X time is UTC±hh:mm`, or a table row. Phrases such as `recipient
  time` without an offset are not resolved.
- Train/serve skew: a `--hints` model must be served with hints. The export honours this; any other caller of `C.encode` must
  pass `hints=True` or set `C.HINTS`.
- Cost: about +140 prompt tokens per row on average, mostly on the long synth families, which are already 1–4k tokens.
- JevBench coverage is unknown because I did not look. The block is generic, so JevBench items with dates, times or amounts
  will get one.

- Main session change (after hand-back): block moved between the instructions and <options> (build_body), so E's per-option pointer positions can attend to it; tests updated (option positions now shift uniformly by the block length).
