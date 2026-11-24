"""Tests for inkling/hints.py (computed date/time/amount hints) and its wiring into common.encode / e_pointer.encode.

The pure tests need only the stdlib. The encode tests use the real Inkling tokenizer and are skipped when
transformers or the cached tokenizer is missing (run them with `HF_HUB_OFFLINE=1 uv run --group gpu pytest`).
"""
import datetime as dt
import glob
import importlib.util
import json
from pathlib import Path

import pytest

from inkling import hints as H

DATA = Path(__file__).resolve().parent.parent / "data"


def _row(state, instructions="Which option applies?", options=(("a", "first"), ("b", "second")), label=0):
    return {"id": "t", "qtype": "choice", "state": state, "instructions": instructions,
            "options": [list(o) for o in options], "label": label, "n_options": len(options)}


def _dates(text):
    return [(x.date, x.time, x.off) for x in H.find_dates(text)]


# ---- date parsing ------------------------------------------------------------------------------------------------
def test_month_name_iso_and_weekday_formats_parse_to_the_same_date():
    for s in ("26 July 2014", "July 26, 2014", "2014-07-26", "Sat 26 Jul 2014", "Saturday, 26 July 2014",
              "26th of July 2014", "Jul. 26, 2014", "26/07/2014", "26.07.2014"):
        assert [d for d, _, _ in _dates(f"x {s} y")] == [dt.date(2014, 7, 26)], s


def test_ambiguous_partial_and_invalid_dates_are_skipped():
    assert _dates("on 03/04/2024 we met") == []                    # d/m or m/d: ambiguous
    assert _dates("delivered between -12-01 and 31 December") == []  # no year
    assert _dates("you may 2 times; 30 February 2023; 2023-13-01") == []
    assert _dates("request PR-790801 for heading 5473.25") == []


def test_times_and_utc_offsets_attach_to_their_date():
    assert _dates("Fri 14 Jun 2024 21:27 (UTC+08:00)") == [(dt.date(2024, 6, 14), (21, 27), 480)]
    assert _dates("2024-02-03 18:13 UTC  created") == [(dt.date(2024, 2, 3), (18, 13), 0)]
    assert _dates("June 23, 2024 at 5:40 pm") == [(dt.date(2024, 6, 23), (17, 40), None)]
    assert _dates("[2025-11-30 11:09 UTC-03:30]") == [(dt.date(2025, 11, 30), (11, 9), -210)]
    assert _dates("no later than 17:00 Norholm time on Wed 23 Oct 2024.") == [(dt.date(2024, 10, 23), (17, 0), None)]


# ---- spans -------------------------------------------------------------------------------------------------------
def test_table_period_reports_exclusive_and_inclusive_day_counts_and_gap():
    st = ("| From | To | Type |\n|---|---|---|\n| 1 March 2024 | 31 March 2024 | leave |\n"
          "| 2 May 2024 | 3 May 2024 | leave |\n")
    h = H.compute_hints(_row(st))
    assert "leave: 2024-03-01 to 2024-03-31: 30 days later (31 counting both ends)\n" in h
    assert "2024-05-02 to 2024-05-03: 1 day later (2 counting both ends); starts 32 days after the previous row's end " \
           "(31 days strictly between)" in h


def test_open_ended_row_after_a_closed_one_reports_the_break():
    st = ("| Start | End | Role |\n|---|---|---|\n| 26 July 2014 | 20 March 2015 | Analyst |\n"
          "| 19 June 2015 | (current) | Coordinator |\n")
    h = H.compute_hints(_row(st))
    assert "Analyst: 2014-07-26 to 2015-03-20: 237 days later (238 counting both ends) = 7 m 22 d" in h
    assert "Coordinator: starts 2015-06-19, 91 days after the previous row's end (90 days strictly between)" in h


def test_gaps_are_not_reported_when_table_rows_are_not_in_date_order():
    st = ("| Who | From | To |\n|---|---|---|\n| Ann | 5 May 2025 | 9 May 2025 |\n| Bob | 1 May 2025 | 2 May 2025 |\n"
          "| Cy | 20 May 2025 | 21 May 2025 |\n")
    assert "previous row" not in H.compute_hints(_row(st))


def test_in_text_range_and_leap_year_spans():
    h = H.compute_hints(_row("Cover runs from 28 February 2024 to 1 March 2024. Also 2023-02-28 to 2023-03-01."))
    assert "2024-02-28 to 2024-03-01: 2 days later (3 counting both ends)" in h
    assert "2023-02-28 to 2023-03-01: 1 day later (2 counting both ends)" in h


def test_ymd_difference_and_feb_29_anniversary_conventions():
    assert H.ymd(dt.date(1966, 10, 17), dt.date(1991, 10, 16)) == (24, 11, 29)
    assert H.ymd(dt.date(2024, 1, 31), dt.date(2024, 3, 1)) == (0, 1, 1)
    assert H.add_years(dt.date(2016, 7, 26), 3) == "2019-07-26 Fri"
    s = H.add_years(dt.date(2020, 2, 29), 1)
    assert s.startswith("28 Feb or 1 Mar 2021") and "2021-02-28 Sun" in s and "2021-03-01 Mon" in s
    assert H.add_years(dt.date(2020, 2, 29), 4) == "2024-02-29 Thu"


def test_anniversaries_use_the_n_year_figures_and_focus_the_named_row():
    st = ("E1. An applicant must have reached the age of 25.\n| Applicant | Date of birth | Received |\n|---|---|---|\n"
          "| Ann Ray | 1966-10-17 | 1991-10-16 |\n| Bo Lin | 1970-01-01 | 1995-01-02 |\n")
    h = H.compute_hints(_row(st, "When can Ann Ray apply?"))
    assert "Ann Ray: 1966-10-17 + 25 y = 1991-10-17 Thu" in h
    assert "Bo Lin: 1970-01-01 + 25 y" not in h


# ---- shifts ------------------------------------------------------------------------------------------------------
ROSTER = ("Last shift of the previous week ended Sun 30 Jun 2024 22:00.\n| Date | Start | End |\n|---|---|---|\n"
          "| Mon 1 Jul 2024 | 06:00 | 14:00 |\n| Tue 2 Jul 2024 | 22:00 | 06:30 |\n| Wed 3 Jul 2024 | 15:00 | 23:00 |\n"
          "| Sun 7 Jul 2024 | 20:00 | 04:00 |\n| Mon 8 Jul 2024 | 12:00 | 18:00 |\n")


def test_overnight_shift_duration_and_rest_gaps():
    h = H.compute_hints(_row(ROSTER))
    assert "previous shift ended 2024-06-30 22:00" in h
    assert "2024-07-01 Mon 06:00-14:00 = 8 h 00 min; rest before 8 h 00 min" in h
    assert "2024-07-02 Tue 22:00-06:30 = 8 h 30 min (ends 2024-07-03); rest before 32 h 00 min" in h
    assert "2024-07-03 Wed 15:00-23:00 = 8 h 00 min; rest before 8 h 30 min" in h
    assert "2024-07-08 Mon 12:00-18:00 = 6 h 00 min; rest before 8 h 00 min" in h


def test_iso_week_totals_count_shifts_by_start_week_and_clip_free_time_to_the_week():
    h = H.compute_hints(_row(ROSTER))
    # week 1: shifts starting Mon, Tue, Wed, Sun = 8 + 8.5 + 8 + 8 h; longest free stretch Wed 23:00 -> Sun 20:00 = 93 h
    assert ("week Mon 2024-07-01 00:00 to Sun 24:00: 4 shifts start in it, total 32 h 30 min; "
            "longest shift-free stretch inside it 93 h 00 min (Wed 23:00 to Sun 20:00)") in h
    # week 2 starts with the Sunday shift running until 04:00 Monday
    assert "week Mon 2024-07-08 00:00 to Sun 24:00: 1 shift starts in it, total 6 h 00 min" in h
    assert "(Mon 18:00 to week end)" in h


def test_an_earlier_shift_ending_inside_the_week_bounds_its_free_time():
    st = ("Last shift of the previous week ended Mon 1 Jul 2024 06:00.\n| Date | Start | End |\n|---|---|---|\n"
          "| Mon 1 Jul 2024 | 20:00 | 23:00 |\n| Thu 4 Jul 2024 | 20:00 | 23:00 |\n| Sun 7 Jul 2024 | 20:00 | 23:00 |\n")
    h = H.compute_hints(_row(st))
    assert "2024-07-01 Mon 20:00-23:00 = 3 h 00 min; rest before 14 h 00 min" in h
    # free time starts at Mon 06:00, not Mon 00:00: Mon 06:00-20:00 = 14 h; Mon 23:00 -> Thu 20:00 = 69 h is the longest
    assert "longest shift-free stretch inside it 69 h 00 min (Mon 23:00 to Thu 20:00)" in h
    st2 = st.replace("Mon 1 Jul 2024 06:00.", "Mon 1 Jul 2024 06:00.").replace("| Thu 4 Jul 2024 | 20:00 | 23:00 |\n", "")
    h2 = H.compute_hints(_row(st2 + "| Sun 7 Jul 2024 | 23:30 | 23:45 |\n"))
    assert "longest shift-free stretch inside it 141 h 00 min (Mon 23:00 to Sun 20:00)" in h2


def test_iso_week_across_a_year_boundary():
    st = ("| Date | In | Out |\n|---|---|---|\n| 2024-12-30 | 09:00 | 17:00 |\n| 2024-12-31 | 09:00 | 17:00 |\n"
          "| 2025-01-01 | 09:00 | 17:00 |\n")
    h = H.compute_hints(_row(st))
    assert "week Mon 2024-12-30 00:00 to Sun 24:00: 3 shifts start in it, total 24 h 00 min" in h


# ---- times, units, sums, business days ---------------------------------------------------------------------------
def test_named_zone_and_reference_offset_conversions():
    st = ("Uploads must arrive by 17:00 Norholm time on Wed 23 Oct 2024. Norholm time is UTC+03:00.\n"
          "Office clocks:\n- Valvale: UTC+04:30\n- Valhaven: UTC-07:00\n"
          "Days run from 00:00 to 24:00 in head-office time, UTC+01:00.\n"
          "Log:\n- Valvale: received Wed 23 Oct 2024 17:31 local\n- Valhaven: received Wed 23 Oct 2024 04:13 local\n")
    h = H.compute_hints(_row(st))
    assert "2024-10-23 17:00 UTC+03:00 = 14:00 UTC = 15:00 UTC+01:00" in h
    assert "Valvale: 2024-10-23 17:31 UTC+04:30 = 13:01 UTC = 14:01 UTC+01:00" in h
    assert "Valhaven: 2024-10-23 04:13 UTC-07:00 = 11:13 UTC = 12:13 UTC+01:00" in h


def test_date_change_is_shown_when_conversion_crosses_midnight():
    h = H.compute_hints(_row("Office time is UTC-07:00 all year.\nLog:\n2024-02-07 03:36 UTC customer replied\n"
                             "2024-02-08 03:36 UTC agent replied"))
    assert "2024-02-07 03:36 UTC = 2024-02-06 20:36 UTC-07:00" in h


def test_business_day_index_only_when_the_text_talks_about_business_days():
    st = "Invoice dated Fri 1 Mar 2024; due Mon 11 Mar 2024."
    assert " b" not in H.compute_hints(_row(st)).split("Dates")[1].split("\n")[1]
    h = H.compute_hints(_row(st + " Payment is due within 5 business days."))
    assert "2024-03-01 Fri d0 b0" in h and "2024-03-11 Mon d10 b6" in h
    assert H.business_days(dt.date(2024, 3, 1), dt.date(2024, 3, 11)) == 6
    assert H.business_days(dt.date(2024, 3, 9), dt.date(2024, 3, 10)) == 0
    assert H.business_days(dt.date(2024, 3, 11), dt.date(2024, 3, 1)) == -6


def test_question_and_option_dates_are_tagged_and_numbered_from_the_earliest_date():
    h = H.compute_hints(_row("Delivered 2025-01-15. Returns within 30 days.", "Last day to return on or after 2025-01-20?",
                             (("a", "Friday, 2025-02-14"), ("b", "Saturday, 2025-02-15"))))
    line = h.split("\n")[3]
    assert line == ("2025-01-15 Wed d0, 2025-01-20 Mon d5 (question), 2025-02-14 Fri d30 (option), "
                    "2025-02-15 Sat d31 (option)")


def test_explicit_conversion_factors_and_dimension_products():
    st = ("Conversions: 1 in = 25.4 mm exactly; 1 SEK = 2.42 CHF.\n| Part | Length |\n|---|---|\n| P1 | 4.3760 in |\n"
          "| P2 | 111.21 mm |\nCarton: 12 x 27 x 22 in\n- T4: SEK 134.84\n")
    h = H.compute_hints(_row(st))
    assert "4.3760 in = 111.1504 mm" in h
    assert "134.84 SEK = 326.3128 CHF" in h
    assert "12 x 27 x 22 in: product 7128 in3; = 304.8 x 685.8 x 558.8 mm" in h
    assert "22 in = " not in h                                   # the triple is converted as a whole


def test_list_total_only_for_dated_items_with_one_amount_in_one_currency_and_no_quantity():
    st = "Payments received:\n- 11 April 2023: GBP 21,399.36\n- 4 June 2023: GBP 17,508.57\nOther:\n- a: GBP 1.00\n- b: EUR 2.00\n"
    h = H.compute_hints(_row(st))
    assert 'list "Payments received:" (2 items): total GBP 38,907.93' in h
    assert 'list "Other:"' not in h
    undated = "Orders:\n- Order A: delivered 2 May 2025, GBP 5.00\n- Order B: delivered 3 May 2025, GBP 6.00\n"
    qty = "Items:\n- 2 May 2025: 7 x USD 36.21\n- 3 May 2025: 8 x USD 11.51\n"
    assert "Totals:" not in H.compute_hints(_row(undated)) and "Totals:" not in H.compute_hints(_row(qty))


# ---- contract --------------------------------------------------------------------------------------------------
def test_empty_when_nothing_to_compute_and_never_raises_on_odd_rows():
    assert H.compute_hints(_row("A lovely restaurant with friendly staff.")) == ""
    assert H.compute_hints(_row("Opened on 1 May 2007.")) == ""             # one lone date is not worth a block
    assert H.compute_hints({}) == ""
    assert H.compute_hints({"state": None, "instructions": None, "options": [["a", None]]}) == ""
    assert H.compute_hints({"state": 123, "instructions": ["x"], "options": None}) == ""


def test_hints_never_read_the_label_and_ignore_option_order():
    r = _row(ROSTER, options=(("a", "2024-07-01"), ("b", "2024-07-02"), ("c", "none")), label=0)
    h = H.compute_hints(r)
    assert h == H.compute_hints({**r, "label": 2}) == H.compute_hints({k: v for k, v in r.items() if k != "label"})
    assert h == H.compute_hints({**r, "options": r["options"][::-1]})


def test_block_is_wrapped_and_respects_the_budget():
    st = "\n".join(f"- Event {i}: {dt.date(2020, 1, 1) + dt.timedelta(days=37 * i):%d %B %Y}" for i in range(80))
    h = H.compute_hints(_row(st))
    assert h.startswith(H.OPEN + "\n") and h.endswith("\n" + H.CLOSE)
    assert H.est_tokens(h) <= H.TARGET_TOKENS + 10
    small = H.compute_hints(_row(st), budget=80)
    assert H.est_tokens(small) <= 90 and small.endswith(H.CLOSE)


def test_printed_weekdays_agree_with_computed_ones_on_training_data():
    """Free parser check: wherever a row writes 'Mon 1 Jul 2024', the parsed date must fall on that weekday."""
    p = DATA / "harddev" / "train.jsonl"
    if not p.exists():
        pytest.skip("data/harddev not built")
    n = 0
    for line in open(p):
        r = json.loads(line)
        for x in H.find_dates(r["state"]):
            if x.wd:
                assert H._WD[x.date.weekday()] == x.wd[:3], (r["id"], x.wd, x.date)
                n += 1
    assert n > 100


# ---- wiring into the prompt (real tokenizer) -----------------------------------------------------------------------
_TOK = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/tokenizer.json"))
needs_tok = pytest.mark.skipif(not _TOK or importlib.util.find_spec("transformers") is None,
                               reason="Inkling tokenizer or transformers not available")


@pytest.fixture(scope="module")
def tok():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    from inkling import common as C
    return AutoTokenizer.from_pretrained(C.MODEL_ID)


def _old_body(C, tok, row, codes, perm):
    """The body string common.encode built before hints existed (frozen copy)."""
    instr = C._trunc(tok, row["instructions"], C.MAX_INSTR_TOKENS)
    lines = [C.option_line(row["qtype"], codes[s], row["options"][j][0],
                           C._trunc(tok, row["options"][j][1], C.MAX_OPT_TOKENS) if row["options"][j][1] else None)
             for s, j in enumerate(perm)]
    return (f'<question type="{row["qtype"]}">\n{C.TYPE_LINE[row["qtype"]]}\n{instr}\n<options>\n'
            + "\n".join(lines) + "\n</options>\nAnswer with the code of one option.\n</question>" + C.TAIL)


@needs_tok
def test_hints_off_body_is_byte_identical_to_the_pre_hints_prompt(tok):
    from inkling import common as C
    codes, _ = C.option_codes(tok)
    r = _row(ROSTER, options=(("a", "x"), ("b", None), ("c", "z")))
    e = C.encode(tok, r, codes, "reversed")
    assert e["ids"][e["prefix_len"]:] == tok.encode(_old_body(C, tok, r, codes, e["perm"]), add_special_tokens=False)
    assert C.HINTS is False and e["ids"] == C.encode(tok, r, codes, "reversed", hints=False)["ids"]


@needs_tok
def test_hints_on_places_the_block_before_the_options_and_shifts_option_positions_uniformly(tok):
    from inkling import common as C
    from inkling.variants import e_pointer as E
    codes, _ = C.option_codes(tok)
    r = _row(ROSTER, "Which rule does the roster break?", (("rest", "daily rest too short"), ("ok", "compliant"),
                                                            ("hours", "too many hours")))
    off, on = E.encode(tok, r, codes, "shift:1", hints=False), E.encode(tok, r, codes, "shift:1", hints=True)
    text = tok.decode(on["ids"])
    assert text.index("<computed>") < text.index("</computed>") < text.index("<options>") < text.index("Answer with the code")
    shift = [(b - on["prefix_len"]) - (a - off["prefix_len"]) for a, b in zip(off["opt_pos"], on["opt_pos"])]
    assert len(set(shift)) == 1 and shift[0] > 0       # every option moves by the block's length
    assert [on["ids"][p] for p in on["opt_pos"]] == [off["ids"][p] for p in off["opt_pos"]]
    assert on["ids"][:on["prefix_len"]] == off["ids"][:off["prefix_len"]]
    old = C.HINTS
    try:                                       # the module switch drives encode(hints=None), as train.py --hints does
        C.HINTS = True
        assert E.encode(tok, r, codes, "shift:1")["ids"] == on["ids"]
    finally:
        C.HINTS = old


@needs_tok
def test_hints_cap_and_row_truncation_keep_every_option_and_the_closed_block(tok):
    from inkling import common as C
    from inkling.variants import e_pointer as E
    codes, _ = C.option_codes(tok)
    days = [dt.date(2021, 1, 4) + dt.timedelta(days=3 * i) for i in range(60)]
    table = "| Date | Start | End |\n|---|---|---|\n" + "\n".join(f"| {d:%a %d %b %Y} | 09:00 | 17:30 |" for d in days)
    state = ("Rules apply. " * 3000) + "\n" + table                     # far beyond MAX_ROW_TOKENS
    opts = [(f"opt_{i}", f"option number {i} about the roster in week {i}") for i in range(60)]
    r = _row(state, "Which week breaks the weekly hours rule?", opts)
    hb = C.hints_block(tok, r)
    assert 0 < len(tok.encode(hb, add_special_tokens=False)) <= C.HINTS_MAX_TOKENS and hb.endswith(H.CLOSE)
    e = E.encode(tok, r, codes, "identity", hints=True)
    assert len(e["ids"]) <= C.MAX_ROW_TOKENS
    body = tok.decode(e["ids"][e["prefix_len"]:])
    assert all(f"{codes[i]}. opt_{i}: option number {i}" in body for i in range(60))
    assert "</computed>\n<options>" in body
    assert len(e["opt_pos"]) == 60 and max(e["opt_pos"]) < len(e["ids"])
