"""Computed hints: a deterministic, code-only block of date, time and amount facts for one row.

    compute_hints(row) -> "<computed>\\n...\\n</computed>"   or ""   (nothing worth computing)

Only the row's own text is read (state, instructions, option keys and descriptions); never the label. Nothing is
keyed to a template: dates in common English formats, markdown pipe tables, bullet lists, UTC offsets and explicit
"1 X = F Y" conversion statements. What the block can contain, in this order:

  Dates      every distinct date, ISO + weekday + dN (days after the earliest date in the row), bN (Mon-Fri days
             after it, holidays NOT removed) when the text talks about business/working days; tagged (question)
             when the instructions mention it and (option) when an option does.
  Spans      two dates in one table row, or "from X to Y" / "X to Y" / "between X and Y": end minus start in days,
             +1 counting both ends, years/months/days; gap to the next table row's start.
  Shifts     a date with a start and an end time (table row or line): clock duration with overnight wrap, rest
             since the previous shift ended, per-ISO-week totals and the longest shift-free stretch inside the week.
  Times      a timestamp whose UTC offset is known (written next to it, a named zone defined in the text, or the
             only offset on its line), converted to UTC and to the offsets the rules state on date-free lines.
  Years      anchor date + N years for the N-year figures in the text (29 Feb shows both conventions).
  Units      quantities converted with the text's own "1 X = F Y" statements; L x W x H products.
  Sums       totals of a bullet list in which every item carries one amount in the same currency.

Lines carry priorities; the block is filled under a token budget (estimated here, enforced with the real tokenizer
in common.encode, which asks for a smaller budget when the estimate was too low). compute_hints never raises.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache

OPEN, CLOSE = "<computed>", "</computed>"
TARGET_TOKENS = 250                    # default budget (estimated tokens); priority <= 2 lines may reach 1.5x

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTHS["sept"] = 9
_MON_RX = ("January|February|March|April|May|June|July|August|September|October|November|December|"
           "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec")
_WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_WD_RX = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Mon|Tues|Tue|Wed|Thurs|Thur|Thu|Fri|Sat|Sun)"
_OFF_RX = r"(?:UTC|GMT)\s?(?P<{p}s>[+\-−])\s?(?P<{p}h>\d{{1,2}})(?::?(?P<{p}m>\d{{2}}))?(?![\d:])"

_DATE_RX = (
    rf"(?:(?P<wd>{_WD_RX})\.?,?\s+)?"
    r"(?:"
    r"(?<![\w\-/.])(?P<iy>(?:1[6-9]|2[0-2])\d\d)-(?P<im>\d\d)-(?P<id>\d\d)(?![\w\-])"
    rf"|(?<![\w.])(?P<dd>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<dm>{_MON_RX})\.?,?\s+(?P<dy>\d{{4}})(?![\d])"
    rf"|(?<![\w])(?P<mm>{_MON_RX})\.?\s+(?P<md>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<my>\d{{4}})(?![\d])"
    r"|(?<![\w/.\-])(?P<sa>\d{1,2})(?P<sep>[/.])(?P<sb>\d{1,2})(?P=sep)(?P<sy>\d{4})(?![\w/.\-])"
    r")"
    r"(?:(?:,?\s+(?:at\s+)?|T)(?P<th>\d{1,2}):(?P<tm>\d\d)(?::\d\d)?(?:\s?(?P<ap>[aApP])\.?[mM]\.?)?(?![\d:])"
    r"(?:\s?\(?\s?(?:" + _OFF_RX.format(p="z") + r"|(?P<zu>UTC|GMT|Z)\b)\s?\)?)?)?"
)
DATE_RE = re.compile(_DATE_RX)
OFF_RE = re.compile(_OFF_RX.format(p="o"))
TIME_BEFORE_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d\d)(?:\s?([aApP])\.?[mM]\.?)?((?:\s+[A-Za-z][\w'\-]*){0,3})\s+on\s+(?:the\s+)?$")
TIME_CELL_RE = re.compile(r"^\s*(\d{1,2}):(\d\d)(?:\s?([aApP])\.?[mM]\.?)?\s*$")
TIME_RANGE_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d\d)\s*(?:-|–|—|to|until)\s*(\d{1,2}):(\d\d)(?![\d:])")
ISO_CUR = ("USD EUR GBP JPY CHF CAD AUD NZD SEK NOK DKK PLN CZK HUF INR CNY HKD SGD ZAR BRL MXN TRY KRW ILS AED "
           "SAR RON BGN ISK THB MYR IDR PHP").split()
_AMT = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
MONEY_RE = re.compile(rf"(?<![A-Za-z])(?P<c1>{'|'.join(ISO_CUR)})\s?(?P<v1>{_AMT})(?![\d])"
                      rf"|(?P<sym>[€$£¥])\s?(?P<v2>{_AMT})(?![\d])"
                      rf"|(?<![\d.,])(?P<v3>{_AMT})\s?(?P<c3>{'|'.join(ISO_CUR)})(?![A-Za-z])")
_SYM = {"€": "EUR", "$": "USD", "£": "GBP", "¥": "JPY"}
NAMED_LINE_RE = re.compile(r"^\s*(?:[-*•]\s*)?(?P<n>[A-Z][\w'’.\-]*(?:\s[A-Z][\w'’.\-]*){0,2})\s*[:\-–]\s*"
                           + _OFF_RX.format(p="o") + r"\s*\)?\.?\s*$")
BIZ_RE = re.compile(r"\b(?:business|working|bank)[ -]days?\b|\bbusiness hours\b", re.I)


@dataclass
class DT:
    date: dt.date
    start: int                  # char span in the text it was found in
    end: int
    time: tuple | None = None   # (hour, minute)
    off: int | None = None      # minutes east of UTC when written next to the time
    wd: str | None = None       # weekday as written in the text (for checks)


# ----------------------------------------------------------------------------- parsing
def _mk_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d) if 1600 <= y <= 2299 else None
    except ValueError:
        return None


def _hm(h: str, m: str, ap: str | None) -> tuple | None:
    h, m = int(h), int(m)
    if ap:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ap.lower() == "p" else 0)
    if h == 24 and m == 0:
        return (24, 0)
    return (h, m) if h < 24 and m < 60 else None


def _off(s: str, h: str, m: str | None) -> int | None:
    v = int(h) * 60 + int(m or 0)
    if v > 14 * 60:
        return None
    return -v if s in "-−" else v


def find_dates(text: str) -> list[DT]:
    """Every date in text (ISO, '26 July 2014', 'July 26, 2014', 'Mon 1 Jul 2024', unambiguous d/m/y), with an
    attached clock time and UTC offset when written right after it (or 'HH:MM ... on <date>' before it)."""
    out = []
    for mt in DATE_RE.finditer(text):
        g = mt.groupdict()
        if g["iy"]:
            d = _mk_date(int(g["iy"]), int(g["im"]), int(g["id"]))
        elif g["dd"]:
            d = _mk_date(int(g["dy"]), _MONTHS[g["dm"].lower()], int(g["dd"]))
        elif g["mm"]:
            d = _mk_date(int(g["my"]), _MONTHS[g["mm"].lower()], int(g["md"]))
        else:
            a, b = int(g["sa"]), int(g["sb"])
            if a > 12 >= b:
                d = _mk_date(int(g["sy"]), b, a)
            elif b > 12 >= a:
                d = _mk_date(int(g["sy"]), a, b)
            elif a == b:
                d = _mk_date(int(g["sy"]), a, a)
            else:
                d = None                                  # 03/04/2024: ambiguous, skip
        if d is None:
            continue
        x = DT(d, mt.start(), mt.end(), wd=g["wd"])
        if g["th"]:
            x.time = _hm(g["th"], g["tm"], g["ap"])
            if x.time and g["zs"]:
                x.off = _off(g["zs"], g["zh"], g["zm"])
            elif x.time and g["zu"]:
                x.off = 0
        if x.time is None:                                # "17:00 Norholm time on Wed 23 Oct 2024"
            pm = TIME_BEFORE_RE.search(text[max(0, mt.start() - 60): mt.start()])
            if pm and "\n" not in pm.group(0):
                t = _hm(pm.group(1), pm.group(2), pm.group(3))
                if t:
                    x.time = t
                    words = pm.group(4).split()
                    if words and words[0] in ("UTC", "GMT"):
                        x.off = 0
        out.append(x)
    return out


def parse_money(s: str) -> list[tuple[str, Decimal]]:
    out = []
    for m in MONEY_RE.finditer(s):
        cur = m.group("c1") or _SYM.get(m.group("sym") or "") or m.group("c3")
        v = m.group("v1") or m.group("v2") or m.group("v3")
        try:
            out.append((cur, Decimal(v.replace(",", ""))))
        except InvalidOperation:
            pass
    return out


def _cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def tables(text: str) -> list[dict]:
    """Markdown pipe tables: {'header': [...], 'rows': [[cells], ...], 'lines': (first, last)}."""
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines) - 1:
        if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            hdr, rows, j = _cells(lines[i]), [], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_cells(lines[j]))
                j += 1
            out.append({"header": hdr, "rows": rows, "lines": (i, j - 1)})
            i = j
        else:
            i += 1
    return out


# ----------------------------------------------------------------------------- formatting
def iso_wd(d: dt.date) -> str:
    return f"{d.isoformat()} {_WD[d.weekday()]}"


def hmin(minutes: int) -> str:
    sign = "-" if minutes < 0 else ""
    minutes = abs(minutes)
    return f"{sign}{minutes // 60} h {minutes % 60:02d} min"


def fmt_off(off: int) -> str:
    if off == 0:
        return "UTC"
    s = "+" if off > 0 else "-"
    return f"UTC{s}{abs(off) // 60:02d}:{abs(off) % 60:02d}"


def add_months(d: dt.date, n: int) -> dt.date:
    """d + n calendar months, the day clamped to the month's length (31 Jan + 1 month = 28/29 Feb)."""
    y, m = divmod(d.month - 1 + n, 12)
    y, m = d.year + y, m + 1
    return dt.date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def ymd(a: dt.date, b: dt.date) -> tuple[int, int, int]:
    """Calendar difference a -> b (b >= a): the most whole months m with add_months(a, m) <= b, then the days left."""
    months = (b.year - a.year) * 12 + (b.month - a.month)
    while months > 0 and add_months(a, months) > b:
        months -= 1
    return months // 12, months % 12, (b - add_months(a, months)).days


def add_years(d: dt.date, n: int) -> str:
    y = d.year + n
    if d.month == 2 and d.day == 29 and not calendar.isleap(y):
        return f"28 Feb or 1 Mar {y} (no 29 Feb in {y}: {iso_wd(dt.date(y, 2, 28))} / {iso_wd(dt.date(y, 3, 1))})"
    return iso_wd(d.replace(year=y))


def business_days(a: dt.date, b: dt.date) -> int:
    """Mon-Fri days d with a < d <= b (negative when b < a)."""
    if b < a:
        return -business_days(b, a)
    n, w = (b - a).days, a.weekday()
    full, rem = divmod(n, 7)
    cnt = full * 5
    for k in range(1, rem + 1):
        if (w + k) % 7 < 5:
            cnt += 1
    return cnt


def fmt_dec(x: Decimal) -> str:
    s = format(x.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def fmt_money(cur: str, x: Decimal) -> str:
    q = x.quantize(Decimal("0.01")) if x == x.quantize(Decimal("0.01")) else x
    s = f"{q:,}"
    return f"{cur} {s}"


def est_tokens(s: str) -> int:
    """Rough BPE estimate for digit-heavy text (Inkling splits digits into <=3-digit chunks)."""
    return (len(re.findall(r"\d{1,3}|[A-Za-z]+|[^\w\s]", s)) + s.count("\n")) * 11 // 10


# ----------------------------------------------------------------------------- extractors
def _line_of(text: str, pos: int) -> tuple[int, int]:
    a = text.rfind("\n", 0, pos) + 1
    b = text.find("\n", pos)
    return a, (len(text) if b < 0 else b)


def _label(cells: list[str], skip: set[int]) -> str:
    for k, c in enumerate(cells):
        if k in skip or not c or c in ("-", "--") or c.startswith("(") or find_dates(c) or TIME_CELL_RE.match(c):
            continue
        return c if len(c) <= 28 else c[:27] + "…"
    return ""


def _mentioned(cells, instructions: str) -> bool:
    """A non-date cell (>= 4 chars, or an ID with a digit) that the instructions name as a whole word."""
    for c in cells:
        c = (c or "").strip()
        if (len(c) >= 4 or (len(c) >= 2 and re.search(r"\d", c))) and not find_dates(c) and not TIME_CELL_RE.match(c) \
                and re.search(rf"(?<!\w){re.escape(c)}(?!\w)", instructions):
            return True
    return False


_STOP = {"Which", "What", "When", "Where", "Who", "Whom", "Whose", "How", "Does", "Did", "Do", "Is", "Are", "Was", "Can",
         "Could", "Should", "Must", "May", "Under", "Using", "Given", "Apply", "Decide", "Determine", "Work", "Count",
         "Measured", "Until", "From", "Price", "The", "This", "That", "According", "Select", "Answer", "Yes", "No"}


def _salient(instructions: str) -> list[str]:
    """IDs (tokens with a digit) and capitalised words (>= 4 letters, not question words) the instructions name."""
    out = [w for w in re.findall(r"#?[A-Za-z]*-?\d[\w#\-]*[A-Za-z0-9]", instructions) if not re.fullmatch(r"\d{1,4}", w)]
    out += [w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", instructions) if w not in _STOP and w.lower() not in _MONTHS
            and w[:3] not in _WD]
    return [w for w in dict.fromkeys(out) if len(w) >= 3 and not find_dates(w)]


def _days(n: int) -> str:
    return f"{n} day" if abs(n) == 1 else f"{n} days"


def _span_text(a: dt.date, b: dt.date) -> str:
    n = (b - a).days
    s = f"{a.isoformat()} to {b.isoformat()}: {_days(n)} later ({n + 1} counting both ends)"
    if n >= 28:
        y, m, d = ymd(a, b)
        if y or m:
            s += f" = {y} y {m} m {d} d" if y else f" = {m} m {d} d"
    return s


def named_offsets(text: str, tabs: list[dict]) -> dict:
    """Zone names the text defines: '- Valvale: UTC+04:30', 'Norholm time is UTC+03:00', table rows name | UTC+hh:mm."""
    out = {}
    for ln in text.split("\n"):
        m = NAMED_LINE_RE.match(ln)
        if m:
            o = _off(m.group("os"), m.group("oh"), m.group("om"))
            if o is not None:
                out[m.group("n")] = o
    for m in re.finditer(r"(?P<n>[A-Z][\w'’\-]*(?:\s[A-Z][\w'’\-]*)?)\s+time\s+is\s+(?:at\s+)?" + _OFF_RX.format(p="o"), text):
        o = _off(m.group("os"), m.group("oh"), m.group("om"))
        if o is not None:
            out[m.group("n")] = o
    for t in tabs:
        for r in t["rows"]:
            offs = [OFF_RE.fullmatch(c) for c in r[1:]]
            offs = [m for m in offs if m]
            if len(offs) == 1 and r and r[0] and not find_dates(r[0]):
                o = _off(offs[0].group("os"), offs[0].group("oh"), offs[0].group("om"))
                if o is not None:
                    out[r[0]] = o
    out.pop("UTC", None)
    out.pop("GMT", None)
    return out


class _Builder:
    """Candidate lines: (prio, rank, uid, section, text). Lower prio, then lower rank, is kept first under the budget."""

    def __init__(self):
        self.items = []
        self.date_header = ""

    def add(self, prio: int, section: str, text: str, rank: int | None = None):
        uid = len(self.items)
        self.items.append((prio, uid if rank is None else rank, uid, section, text))


SECTIONS = [("dates", None), ("spans", "Spans:"), ("weeks", None),
            ("shifts", "Shifts (clock time; end before start = overnight; rest = since the previous shift ended):"),
            ("times", "Times with a known UTC offset (same date unless a date is shown):"),
            ("years", "Anniversaries:"), ("units", "Conversions (the text's own factors, unrounded):"), ("sums", "Totals:")]


def _extract(state: str, instructions: str, options: list) -> _Builder:
    B = _Builder()
    opt_text = "\n".join(f"{k} {d or ''}" for k, d in options)
    s_dates, i_dates, o_dates = find_dates(state), find_dates(instructions), find_dates(opt_text)
    tabs = tables(state)
    biz = bool(BIZ_RE.search(state) or BIZ_RE.search(instructions))
    table_lines = {ln for t in tabs for ln in range(t["lines"][0], t["lines"][1] + 1)}
    state_lines = state.split("\n")

    # ---- dates timeline
    alld = sorted({x.date for x in s_dates + i_dates + o_dates})
    if alld:
        origin = alld[0]
        q = {x.date for x in i_dates}
        o = {x.date for x in o_dates}
        last_pos, named = {}, set()
        keys = _salient(instructions)
        for x in s_dates:
            last_pos[x.date] = x.start
            la, lb = _line_of(state, x.start)
            if keys and any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", state[la:lb]) for k in keys):
                named.add(x.date)                       # on a line naming the question's IDs / names
        for d in alld:
            tags = []
            if d in q:
                tags.append("question")
            if d in o:
                tags.append("option")
            s = f"{iso_wd(d)} d{(d - origin).days}"
            if biz:
                s += f" b{business_days(origin, d)}"
            if tags:
                s += f" ({', '.join(tags)})"
            # question/option dates first; the rest by closeness to them (or, with none, later in the document first)
            prio = 0 if d in q else 2 if d in o else 3 if d in named else 4
            rank = min(abs((d - x).days) for x in q | o) if q | o else -last_pos.get(d, 0)
            B.add(prio, "dates", s, rank=rank)
        B.date_header = "Dates (dN = days after the earliest date" + (
            "; bN = Mon-Fri days after it, holidays not removed):" if biz else "):")

    # ---- spans: table rows with two dates; gap to the next row only when the table's periods run in date order
    n_spans = 0
    for t in tabs:
        per = []                                        # (start, end or None, label) per dated row
        named = [_mentioned(r, instructions) for r in t["rows"]]
        pr = [0 if x else (3 if any(named) else 1) for x in named]     # rows the question names come first
        for r in t["rows"]:
            ds = [(k, x) for k, c in enumerate(r) for x in find_dates(c)]
            if not ds or any(x.time is not None for _, x in ds[:2]):
                per.append(None)
            elif len(ds) >= 2 and ds[1][1].date >= ds[0][1].date:
                per.append((ds[0][1].date, ds[1][1].date, _label(r, {ds[0][0], ds[1][0]})))
            else:
                per.append((ds[0][1].date, None, _label(r, {ds[0][0]})))
        closed = [p for p in per if p and p[1] is not None]
        dated = [p for p in per if p]
        ordered = all(p and q and q[0] > p[1] for p, q in zip(dated, dated[1:]) if p[1] is not None)
        for i, p in enumerate(per):
            if not p or n_spans >= 12:
                continue
            gap = ""
            q = per[i - 1] if i else None
            if ordered and closed and q and q[1] is not None:
                g = (p[0] - q[1]).days
                gap = f"{_days(g)} after the previous row's end ({_days(g - 1)} strictly between)"
            if p[1] is not None:
                B.add(pr[i], "spans", (f"{p[2]}: " if p[2] else "") + _span_text(p[0], p[1]) + (f"; starts {gap}" if gap else ""))
                n_spans += 1
            elif gap:
                B.add(pr[i], "spans", (f"{p[2]}: " if p[2] else "") + f"starts {p[0].isoformat()}, {gap}")
                n_spans += 1
    # in-text ranges outside tables: "from X to Y", "X to Y", "between X and Y"
    for k, ln in enumerate(state_lines):
        if k in table_lines:
            continue
        ds = find_dates(ln)
        for x, y in zip(ds, ds[1:]):
            mid = ln[x.end:y.start]
            if (re.fullmatch(r"\s*(?:to|until|till|through|thru|and|-|–|—)\s*", mid)
                    and (mid.strip() != "and" or re.search(r"between\s+(?:" + _WD_RX + r"\.?,?\s+)?$", ln[:x.start]))
                    and y.date >= x.date and x.time is None and y.time is None and n_spans < 12):
                B.add(1, "spans", _span_text(x.date, y.date))
                n_spans += 1

    # ---- shifts: a date with a start and end time
    intervals = []                                      # (start, end) datetimes, end > start
    for t in tabs:
        for r in t["rows"]:
            ds = [x for c in r for x in find_dates(c)]
            if len(ds) != 1 or ds[0].time is not None:
                continue
            times = [m for m in (TIME_CELL_RE.match(c) for c in r) if m]
            rng = [m for m in (TIME_RANGE_RE.search(c) for c in r) if m]
            if len(times) >= 2:
                t1, t2 = _hm(*times[0].groups()), _hm(*times[1].groups())
            elif rng:
                g = rng[0].groups()
                t1, t2 = _hm(g[0], g[1], None), _hm(g[2], g[3], None)
            else:
                continue
            if t1 and t2:
                intervals.append(_interval(ds[0].date, t1, t2))
    for k, ln in enumerate(state_lines):
        if k in table_lines:
            continue
        m = TIME_RANGE_RE.search(ln)
        ds = find_dates(ln)
        if m and len(ds) == 1 and ds[0].time is None:
            g = m.groups()
            t1, t2 = _hm(g[0], g[1], None), _hm(g[2], g[3], None)
            if t1 and t2:
                intervals.append(_interval(ds[0].date, t1, t2))
    intervals = sorted(set(intervals))
    if intervals:
        prev_end = None                                 # a datetime the text says a shift ended at, before the first
        for x in s_dates:
            a, b = _line_of(state, x.start)
            if x.time and re.search(r"\b(?:ended|ends|finished|clocked out|signed off)\b", state[a:b], re.I):
                e = _at(x.date, x.time)
                if e <= intervals[0][0] and (intervals[0][0] - e) <= dt.timedelta(days=7):
                    prev_end = e if prev_end is None else max(prev_end, e)
        earlier_end = prev_end                          # also bounds the week's free time below
        if prev_end is not None:
            B.add(1, "shifts", f"previous shift ended {prev_end:%Y-%m-%d %H:%M}")
        for s, e in intervals:
            dur = int((e - s).total_seconds() // 60)
            line = f"{iso_wd(s.date())} {s:%H:%M}-{e:%H:%M} = {hmin(dur)}"
            if e.date() != s.date():
                line += f" (ends {e:%Y-%m-%d})"
            if prev_end is not None:
                line += f"; rest before {hmin(int((s - prev_end).total_seconds() // 60))}"
            prev_end = e if prev_end is None else max(prev_end, e)
            B.add(1, "shifts", line)
        weeks = {}
        for s, e in intervals:
            weeks.setdefault(s.isocalendar()[:2], []).append((s, e))
        if len(intervals) >= 3:
            for (y, w), iv in sorted(weeks.items()):
                mon = dt.date.fromisocalendar(y, w, 1)
                ws, we = _at(mon, (0, 0)), _at(mon + dt.timedelta(days=7), (0, 0))
                tot = sum(int((e - s).total_seconds() // 60) for s, e in iv)
                cur = ws if earlier_end is None or not ws < earlier_end < we else earlier_end
                best = (0, cur, cur)
                for s, e in intervals:                  # all shifts (and an earlier end inside it), clipped to the week
                    s2, e2 = max(s, ws), min(e, we)
                    if e2 <= ws or s2 >= we:
                        continue
                    if s2 > cur and int((s2 - cur).total_seconds() // 60) > best[0]:     # ties: the earliest stretch
                        best = (int((s2 - cur).total_seconds() // 60), cur, s2)
                    cur = max(cur, e2)
                if we > cur and int((we - cur).total_seconds() // 60) > best[0]:
                    best = (int((we - cur).total_seconds() // 60), cur, we)
                fr = f"{best[1]:%a %H:%M} to {best[2]:%a %H:%M}" if best[2] < we else f"{best[1]:%a %H:%M} to week end"
                n_iv = f"{len(iv)} shifts start" if len(iv) > 1 else "1 shift starts"
                B.add(1, "weeks", f"week Mon {mon.isoformat()} 00:00 to Sun 24:00: {n_iv} in it, total {hmin(tot)}; "
                      f"longest shift-free stretch inside it {hmin(best[0])} ({fr})", rank=-1)

    # ---- times with known UTC offsets
    names = named_offsets(state, tabs)
    ref_offs = []                                       # offsets the rules state on date-free, non-definition lines
    for ln in state_lines:
        if find_dates(ln) or NAMED_LINE_RE.match(ln) or ln.lstrip().startswith("|"):
            continue
        for m in OFF_RE.finditer(ln):
            o = _off(m.group("os"), m.group("oh"), m.group("om"))
            if o is not None and o not in ref_offs:
                ref_offs.append(o)
    ref_offs = ref_offs[:2]
    n_times = 0
    for x in s_dates:
        if x.time is None or n_times >= 12:
            continue
        a, b = _line_of(state, x.start)
        line = state[a:b]
        off = x.off
        if off is None:
            hits = [n for n in names if re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", line)]
            line_offs = [m for m in OFF_RE.finditer(line)]
            if len(hits) == 1:
                off = names[hits[0]]
            elif len(line_offs) == 1:
                off = _off(line_offs[0].group("os"), line_offs[0].group("oh"), line_offs[0].group("om"))
        if off is None:
            continue
        if off == 0 and not [r for r in ref_offs if r != 0]:
            continue
        loc = _at(x.date, x.time)
        utc = loc - dt.timedelta(minutes=off)
        lab = (re.match(r"^\s*(?:[-*•]\s*)?([\w#'’.\- ]{1,24}?):\s", line)
               or re.match(r"^\s*(?:[-*•]\s*)?([A-Z][A-Z0-9]*[-#]?\d[\w\-]*)\b", line))
        lab = lab.group(1) if lab and not find_dates(lab.group(1)) else ""
        parts = [f"{loc:%Y-%m-%d %H:%M} {fmt_off(off)}"]
        if off != 0:
            parts.append(_tz_fmt(utc, loc.date(), 0))
        for r in ref_offs:
            if r != off and r != 0:
                parts.append(_tz_fmt(utc + dt.timedelta(minutes=r), loc.date(), r))
        B.add(0 if lab and _mentioned([lab], instructions) else 2, "times", (f"{lab}: " if lab else "") + " = ".join(parts))
        n_times += 1

    # ---- anniversaries: anchor + N years
    ns = []
    for m in re.finditer(r"\b(\d{1,3})[- ](?:full\s+|calendar\s+|complete\s+)?years?\b|\bage(?:d|\s+of)\s+(\d{1,3})\b"
                         r"|\b(\d{1,3})(?:st|nd|rd|th)\s+birthday\b", state + "\n" + instructions):
        n = int(next(g for g in m.groups() if g))
        if 0 < n <= 100 and n not in ns:
            ns.append(n)
    ns = ns[:3]
    if ns:
        anchors = []
        for t in tabs:
            for r in t["rows"]:
                for k, c in enumerate(r):
                    xs = find_dates(c)
                    if not xs:
                        continue
                    h = t["header"][k] if k < len(t["header"]) else ""
                    if xs[0].time is None and re.search(r"start|begin|birth|born|join|hire|commenc|employ", h, re.I):
                        mentioned = _mentioned([cc for j, cc in enumerate(r) if j != k], instructions)
                        anchors.append((not mentioned, xs[0].date, _label(r, {k})))
                    break
        if any(not a[0] for a in anchors):
            anchors = [a for a in anchors if not a[0]]
        for unnamed, d, lab in anchors[:3]:
            for n in ns:
                B.add(2 if unnamed else 0, "years", (f"{lab}: " if lab else "") + f"{d.isoformat()} + {n} y = {add_years(d, n)}",
                      rank=-1)                         # ahead of option dates within priority 2

    # ---- unit conversions from the text's own "1 X = F Y" statements; L x W x H products
    factors = {}
    for m in re.finditer(r"(?<![\d.])1\s?(?P<u1>[A-Za-z]{1,5})\s?=\s?(?P<f>\d+(?:\.\d+)?)\s?(?P<u2>[A-Za-z]{1,5})\b", state):
        if m.group("u1") != m.group("u2"):
            factors.setdefault(m.group("u1"), (Decimal(m.group("f")), m.group("u2"), m.start()))
    n_conv, triples = 0, []
    for m in re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?)\s?[x×]\s?(\d+(?:\.\d+)?)\s?[x×]\s?(\d+(?:\.\d+)?)\s?([A-Za-z]{1,3})\b", state):
        triples.append((m.start(), m.end()))
        if n_conv >= 14:
            continue
        v = [Decimal(m.group(i)) for i in (1, 2, 3)]
        u = m.group(4)
        line = f"{m.group(1)} x {m.group(2)} x {m.group(3)} {u}: product {fmt_dec(v[0] * v[1] * v[2])} {u}3"
        if u in factors:
            f, u2, _ = factors[u]
            w = [x * f for x in v]
            line += f"; = {' x '.join(fmt_dec(x) for x in w)} {u2}, product {fmt_dec(w[0] * w[1] * w[2])} {u2}3"
        B.add(3, "units", line)
        n_conv += 1
    for u1, (f, u2, at) in factors.items():
        seen = set()
        if u1 in ISO_CUR:
            qrx = rf"(?<![A-Za-z]){u1}\s?(?P<v>{_AMT})(?![\d])|(?<![\d.,])(?P<w>{_AMT})\s?{u1}(?![A-Za-z])"
        else:
            qrx = rf"(?<![\w.,])(?P<v>\d[\d,]*(?:\.\d+)?)\s?{re.escape(u1)}\b(?!\s?=)"
        for q in re.finditer(qrx, state):
            v = q.group("v") or (q.groupdict().get("w"))
            if q.start() == at or v in seen or n_conv >= 14 or any(a <= q.start() < b for a, b in triples):
                continue
            seen.add(v)
            try:
                val = Decimal(v.replace(",", ""))
            except InvalidOperation:
                continue
            B.add(2, "units", f"{v} {u1} = {fmt_dec(val * f)} {u2}")
            n_conv += 1

    # ---- totals of dated bullet lists ("- 11 April 2023: GBP 21,399.36"): every item starts with a date and carries
    # exactly one amount, all in one currency, with no quantity ("7 x USD 36.21"). Order/transaction logs whose items
    # start with an ID are left out: their whole-list total mixes in declined or unrelated items (same as table columns).
    k = 0
    while k < len(state_lines):
        if re.match(r"^\s*[-*•]\s", state_lines[k]):
            j = k
            while j < len(state_lines) and re.match(r"^\s*[-*•]\s", state_lines[j]):
                j += 1
            items = [parse_money(state_lines[i]) for i in range(k, j)]
            texts = [re.sub(r"^\s*[-*•]\s*", "", state_lines[i]) for i in range(k, j)]
            dated = all((ds := find_dates(t)) and ds[0].start == 0 for t in texts)
            qty = any(re.search(r"\d\s*[x×]\s|@|\bper\b", t) for t in texts)
            if j - k >= 2 and dated and not qty and all(len(it) == 1 for it in items) and len({it[0][0] for it in items}) == 1:
                head = state_lines[k - 1].strip() if k and state_lines[k - 1].strip().endswith(":") else ""
                cur = items[0][0][0]
                tot = sum(it[0][1] for it in items)
                B.add(2, "sums", (f'list "{head[:40]}" ' if head else "list ") + f"({j - k} items): total {fmt_money(cur, tot)}")
            k = j
        else:
            k += 1
    return B


def _at(d: dt.date, t: tuple) -> dt.datetime:
    return dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=t[0], minutes=t[1])


def _interval(d: dt.date, t1: tuple, t2: tuple) -> tuple:
    s, e = _at(d, t1), _at(d, t2)
    if e <= s:
        e += dt.timedelta(days=1)
    return (s, e)


def _tz_fmt(x: dt.datetime, src_date: dt.date, off: int) -> str:
    return (f"{x:%H:%M}" if x.date() == src_date else f"{x:%Y-%m-%d %H:%M}") + f" {fmt_off(off)}"


def _render(B: _Builder, budget: int) -> str:
    items = B.items
    if not [it for it in items if it[3] != "dates"] and sum(it[3] == "dates" for it in items) < 2:
        return ""
    head = "Mechanical computations from the text above (the text's rules decide what applies)."
    used = est_tokens(head) + est_tokens(B.date_header) + 6
    keep = set()
    for it in sorted(items, key=lambda t: (t[0], t[1])):
        c = est_tokens(it[4]) + 2
        if used + c <= (budget * 3 // 2 if it[0] <= 2 else budget):    # core facts may use up to 1.5x the target
            keep.add(it[2])
            used += c
    out = [OPEN, head]
    for sec, title in SECTIONS:
        lines = [it for it in items if it[3] == sec and it[2] in keep]
        if not lines:
            continue
        if sec == "dates":                                   # one chronological line
            out += [B.date_header, ", ".join(sorted(it[4] for it in lines))]
            continue
        if title:
            out.append(title)
        out += ["- " + it[4] for it in sorted(lines, key=lambda t: t[2])]
    if len(out) == 2:
        return ""
    out.append(CLOSE)
    return "\n".join(out)


@lru_cache(maxsize=512)
def _extract_cached(state: str, instructions: str, options: tuple) -> _Builder | None:
    try:
        return _extract(state, instructions, list(options))
    except Exception:                                          # never break training / serving on a parse bug
        return None


def _cached(state: str, instructions: str, options: tuple, budget: int) -> str:
    B = _extract_cached(state, instructions, options)          # one parse per row, re-rendered per budget
    try:
        return _render(B, budget) if B is not None else ""
    except Exception:
        return ""


def compute_hints(row: dict, budget: int = TARGET_TOKENS) -> str:
    """The <computed> block for one row (or ""). Reads state, instructions and options; never the label."""
    try:
        state = row.get("state") or ""
        instr = row.get("instructions") or ""
        state = state if isinstance(state, str) else str(state)
        instr = instr if isinstance(instr, str) else str(instr)
        opts = tuple((str(k), "" if d is None else str(d)) for k, d in (row.get("options") or []))
    except Exception:
        return ""
    return _cached(state, instr, opts, int(budget))


# ----------------------------------------------------------------------------- CLI: coverage stats and audits
def main(argv=None):
    """python -m inkling.hints --splits harddev,synth [--family synth_temporal_numeric] [--audit 15]
    Coverage per family (rows with a non-empty block, tokens with the Inkling tokenizer when it loads, else
    estimated), parser exceptions (compute_hints swallows them; this surfaces them), and an optional audit print."""
    import argparse
    import collections
    import random
    import statistics
    from inkling import common as C
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="harddev")
    ap.add_argument("--family", default="")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--audit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
        count, unit = (lambda s: len(tok.encode(s, add_special_tokens=False))), "tokens"
    except Exception:
        tok, count, unit = None, est_tokens, "est. tokens"
    for split in a.splits.split(","):
        rows = [r for r in C.load_rows(split) if not a.family or r.get("family") == a.family]
        if a.max_rows and len(rows) > a.max_rows:
            rows = random.Random(a.seed).sample(rows, a.max_rows)
        by, errors = collections.defaultdict(list), 0
        for r in rows:
            try:
                _render(_extract(r["state"], r["instructions"], r["options"]), TARGET_TOKENS)
            except Exception as ex:                   # noqa: BLE001
                errors += 1
                print("PARSER ERROR", r["id"], repr(ex))
            h = C.hints_block(tok, r) if tok is not None else compute_hints(r)
            by[r.get("family") or "?"].append(count(h) if h else 0)
        print(f"== {split}: {len(rows)} rows, parser errors {errors} ({unit})")
        for f, v in sorted(by.items(), key=lambda x: -len(x[1])):
            ne = [x for x in v if x]
            print(f"  {f:28s} non-empty {len(ne):5d}/{len(v):<5d} ({len(ne) / len(v):5.1%})  "
                  f"mean {statistics.mean(ne) if ne else 0:5.0f}  p90 {sorted(ne)[int(0.9 * len(ne))] if ne else 0:4d}  "
                  f"max {max(ne) if ne else 0:4d}")
        if a.audit:
            for r in random.Random(a.seed).sample(rows, min(a.audit, len(rows))):
                print("=" * 100, f"\n{r['id']}  ({r.get('family')}, {r['qtype']})\n--- STATE\n{r['state']}\n--- INSTRUCTIONS\n"
                      f"{r['instructions']}\n--- OPTIONS\n" + "\n".join(f"{k}: {d}" for k, d in r["options"])
                      + f"\n--- HINTS\n{compute_hints(r)}")


if __name__ == "__main__":
    main()
