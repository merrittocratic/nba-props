"""Entry point: python -m nbaprops.injhist {pull,parse,match,features,fit,score} [options]

The NBA's official injury report, archived as PDFs, fed into the earlier-games roster's
chance of appearing.

    uv run python -m nbaprops.injhist pull                     # the archive (resumable)
    uv run --group pdf python -m nbaprops.injhist parse        # PDFs -> injhist_reports.parquet
    uv run --group model python -m nbaprops.injhist match      # names -> ESPN ids, games
    uv run --group model python -m nbaprops.injhist features   # roster rows + report state
    uv run --group model python -m nbaprops.injhist fit --fold dev     # then --fold main
    uv run --group model python -m nbaprops.injhist score --fold dev   # then --fold main

Nothing dated after 2025-06-30 is downloaded, read, fitted or scored (guard()).

Source. https://ak-static.cms.nba.com/referee/injury/Injury-Report_<YYYY-MM-DD>_<HH><AM|PM>.pdf.
2020-21 has 1, 5 and 8 PM stamps; from 2021-22 hourly stamps. A report's printed time is its
stamp plus 30 minutes (the 05PM file is the 5:30 PM report). Missing files answer 403.
Fetched: the day-ahead report for every regular-season game day (5 PM stamp on the day
before, else the latest earlier stamp) and, per distinct tip time of a game day, the latest
stamp printed at least 30 minutes before that tip (a noon game reads the 11 AM stamp).

Versions of the report state attached to each earlier-games roster row:
  lead (day-ahead): the last report printed at or before 5:30 PM ET on the day before the
    game's Eastern date, and on that day.
  eve (evening before, secondary, added after the first look): the last report on the day
    before, printed by 11:59 PM ET. Still a day-ahead input; it exists because at 5:30 PM half
    of the rows' teams have not submitted yet.
  near (NOT ahead): the last report printed at least 30 minutes before the game's own tip.
States: Out, Doubtful, Questionable, Probable, Available (listed); not listed (his team has
rows in the report or is absent from a report carrying that day's games); not yet submitted;
no report (no report that day, or the report does not carry the game's date).

Yardstick. boxbayes' counted chance (chainsubs' last-five pattern x predicted-minutes band,
the band from the latest prediction of an earlier date: boxbayes.band_minutes), counted on
the fold's fit seasons ("current"); chainsubs' pattern-only table ("current_bits") is what
gamenet's roster file carries. On a fit season the chance is counted on the other fit seasons.

Models, fitted on the fold's fit seasons (dev: 2020-21 to 2022-23, scored on 2023-24; main:
2020-21 to 2023-24, scored on 2024-25): (a) counted, the appearance rate by report state x
tenth of the counted chance, each cell shrunk with 20 pseudo-counts toward its mean counted
chance; (b) boosted trees (HistGradientBoostingClassifier, fixed settings, seed 42) on the
history features, the counted chance and the report state; (b) history only, without any
report feature. No setting was tuned.

Expectation (written 2026-12-10 before any run):
Match rate of report players to our ids above 97% per season. On the 2024-25 roster rows, log
loss falls from 0.404 to between 0.30 and 0.34 with the day-ahead report; history-only trees
get about a third of that gain. Listed Out the day before: appears under 3%. Doubtful: under
15%. Questionable: 50% to 65%. Probable: 85% to 92%. Not listed on a submitted team with a
0.9+ counted chance: appears about 96% (against 92% now). West-coast teams not yet submitted at
5 PM ET will be a visible share of rows (perhaps 10% to 25%), which limits the gain. The
near-tip report does clearly better than the day-ahead one.

Observed (2026-12-11; main fold, 2024-25, 45,040 roster rows, scored once after the dev look):
- Archive: 3,164 reports (179 MB), 2020-12-21 to 2025-04-13; 27 stamps missing (403), among
  them every stamp of 2023-10-23 (the day before 2023-24 opened: 61 dev rows have no report).
  Parsed rows agree with each file's text on all 3,164 files; 9 reason pieces unplaced.
- Names matched: 99.7% to 100% per season (rows 99.9% to 100%); unmatched: two-way players
  who never played.
- Yardstick: the 0.4043 is chainsubs' pattern-only chance (gamenet's file); boxbayes' own
  chance (pattern x minutes band) is 0.3935 on the same rows.
- Log loss: counted (a) 0.3579, trees (b) 0.3224, history-only trees 0.3647 (about half the
  gain from 0.404, two fifths from 0.3935). Evening before: 0.3333 and 0.2962. Near tip (NOT
  ahead): 0.2453 and 0.2041. Only the trees reach the expected 0.30 to 0.34.
- Day-ahead states: Out appeared 1.2%, Doubtful 4.1%, Questionable 46.0% (below the expected
  50% to 65%), Probable 85.0%. Not listed, counted chance 0.9+: 97.4% (92.3% for everyone at
  0.9+).
- Not yet submitted at 5:30 PM the day before: 53.8% of rows (expected 10% to 25%); 100% for a
  team's second night of a back-to-back (18% of rows), 30% for tips before 5 PM ET, 80% to
  90% for 9 PM ET and later tips. By 11:59 PM the day before: 23.5%. That is where the
  day-ahead gain stops.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{stamp}.pdf"
LAST_DAY = date(2025, 6, 30)  # the test seasons are closed: nothing after this day
SEASONS = (2021, 2022, 2023, 2024, 2025)  # 2020-21 (archive probed: it exists) to 2024-25
USER_AGENT = "Mozilla/5.0 (compatible; research-script)"
KNOWN_GOOD = "2024-12-01_05PM"  # a report that exists: used to tell "missing" from "blocked"
PAUSE = 1.1  # seconds between requests, at least
LEAD_HOURS = (17, 16, 15, 14, 13, 12, 11)  # 5 PM ET, else the latest earlier hourly stamp
ET = "America/New_York"
RAW_DIR = Path("data/injury_reports_nba")
SEED = 42


class AfterTestCutoff(ValueError):
    """A date after 2025-06-30 was asked for: the test seasons are closed."""


def guard(d) -> date:
    """Stop on any date after LAST_DAY (downloads, reads, fits and scores alike)."""
    d = pd.Timestamp(d).date()
    if d > LAST_DAY:
        raise AfterTestCutoff(f"{d} is after {LAST_DAY}: the test seasons are closed")
    return d


def guard_frame(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if len(df):
        guard(pd.to_datetime(df[col]).max())
    return df


# --------------------------------------------------------------------------- pull


def stamp(day: date, hour: int) -> str:
    """The archive's file stamp for a report at `hour` (0-23, ET) on `day`: 2024-12-01_05PM."""
    h12 = hour % 12 or 12
    return f"{day:%Y-%m-%d}_{h12:02d}{'AM' if hour < 12 else 'PM'}"


def parse_stamp(s: str) -> pd.Timestamp:
    """The report time in ET (tz-aware) from a stamp such as 2024-12-01_05PM."""
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})_(\d{2})(?:_(\d{2}))?(AM|PM)", s)
    if not m:
        raise ValueError(f"not a report stamp: {s}")
    h = int(m.group(2)) % 12 + (12 if m.group(4) == "PM" else 0)
    minute = int(m.group(3) or 0)
    return pd.Timestamp(f"{m.group(1)} {h:02d}:{minute:02d}").tz_localize(ET)


def game_dates(tidy: Path) -> pd.DataFrame:
    """Regular-season games by season: Eastern day and tip (ET), SEASONS only, to LAST_DAY."""
    g = pd.read_parquet(tidy / "games.parquet", columns=["tip_utc", "season", "season_type"])
    g = g[(g.season_type == 2) & g.season.isin(SEASONS)]
    tip = g.tip_utc.dt.tz_convert(ET)
    out = pd.DataFrame({"season": g.season.to_numpy(), "day": tip.dt.date.to_numpy(),
                        "tip_et": tip.to_numpy()}).drop_duplicates()  # fmt: skip
    out = out[out.day <= LAST_DAY]
    return out.sort_values(["day", "tip_et"]).reset_index(drop=True)


NEAR_GAP = pd.Timedelta(minutes=30)  # the near-tip report: printed at least 30 min before tip
PRINT_LAG = pd.Timedelta(minutes=30)  # a report's printed time is its file stamp + 30 min
HOURS_2021 = (20, 17, 13)  # 2020-21 has 1, 5 and 8 PM stamps only


def near_hours(season: int, tip_et: pd.Timestamp) -> list[int]:
    """Stamp hours on the game's day whose report (printed at stamp + 30 min) is at least 30
    minutes before the tip, latest first: a noon tip reads the 11 AM stamp (11:30), never a
    5 PM one. 2021-22 on: hourly from 11 AM; 2020-21: 1, 5 and 8 PM."""
    last = tip_et - NEAR_GAP - PRINT_LAG  # the latest stamp time allowed
    if last.date() != tip_et.date():
        return []
    h = last.hour
    hours = HOURS_2021 if season <= 2021 else range(23, 10, -1)
    return [x for x in hours if x <= h]


def plan(days: pd.DataFrame) -> list[tuple[str, date, list[str]]]:
    """(kind, report day, candidate stamps in order of preference). lead: the report at or
    before 5:30 PM ET on the day before each game day (5 PM stamp, else the latest earlier
    one). near: for each distinct tip time of a game day, the latest stamp printed at least 30
    minutes before that tip (near_hours), else the next earlier one."""
    if "tip_et" not in days:
        days = days.assign(tip_et=pd.NaT)
    out, seen = [], set()
    for season, day, tip in zip(days.season, days.day, days.tip_et, strict=True):
        guard(day)
        prev = day - timedelta(days=1)
        if ("lead", prev) not in seen:
            seen.add(("lead", prev))
            out.append(("lead", prev, [stamp(prev, h) for h in LEAD_HOURS]))
        if pd.isna(tip):
            continue
        hours = near_hours(season, pd.Timestamp(tip))
        if hours and ("near", day, hours[0]) not in seen:
            seen.add(("near", day, hours[0]))
            out.append(("near", day, [stamp(day, h) for h in hours]))
    return out


SIX_GAP = pd.Timedelta(hours=6)  # the six-hour report: printed at least 6 hours before tip
SIX_TRIES = 3  # the latest allowed stamp, else the two before it; then the day-before report


def six_hours(tip_et: pd.Timestamp) -> list[int]:
    """Stamp hours on the game's day whose report (printed at stamp + 30 min) is at least 6
    hours before the tip, latest first, SIX_TRIES of them at most: a 7:30 PM tip reads the
    1 PM stamp (1:30). Empty when the cut falls on the day before (tips before 6:30 AM)."""
    last = tip_et - SIX_GAP - PRINT_LAG
    if last.date() != tip_et.date():
        return []
    return list(range(last.hour, max(last.hour - SIX_TRIES, -1), -1))


def plan_six(days: pd.DataFrame, season: int) -> list[tuple[str, date, list[str]]]:
    """(kind, report day, candidate stamps): for each distinct tip time of a game day of
    `season`, the latest stamp printed at least 6 hours before that tip (six_hours). Added
    2026-12-13 for nbaprops.sameday; pull() does not ask for these unless told to."""
    out, seen = [], set()
    for s, day, tip in zip(days.season, days.day, days.tip_et, strict=True):
        guard(day)
        if s != season or pd.isna(tip):
            continue
        hours = six_hours(pd.Timestamp(tip))
        if hours and (day, hours[0]) not in seen:
            seen.add((day, hours[0]))
            out.append(("six", day, [stamp(day, h) for h in hours]))
    return out


EVE_HOURS = (23, 22, 21, 20, 19, 18)  # the latest stamp of the day before, 11 PM first


def plan_eve(days: pd.DataFrame, season: int) -> list[tuple[str, date, list[str]]]:
    """(kind, report day, candidate stamps): for each game day of `season`, the latest stamp
    of the day before (11 PM, printed 11:30 PM ET, else the next earlier one down to 6 PM;
    2020-21: the 8 PM stamp). Added 2026-12-13 so the evening-before cut reads the last report
    of that day; pull() does not ask for these unless told to."""
    out, seen = [], set()
    for s, day in zip(days.season, days.day, strict=True):
        guard(day)
        prev = day - timedelta(days=1)
        if s != season or prev in seen:
            continue
        seen.add(prev)
        hours = HOURS_2021[:1] if season <= 2021 else EVE_HOURS
        out.append(("eve", prev, [stamp(prev, h) for h in hours]))
    return out


class Fetcher:
    """One request at a time, PAUSE seconds apart, a generic User-Agent; missing files come
    back from this CDN as 403 (or 404) and are recorded so they are not asked again. Repeated
    403s are checked against KNOWN_GOOD; a 429, repeated server errors or a failing known-good
    check stop the pull."""

    def __init__(self, raw: Path, also: list[Path] | None = None):
        self.raw = raw
        self.also = also or []  # other folders whose files count as already fetched
        raw.mkdir(parents=True, exist_ok=True)
        self.index_path = raw / "index.csv"
        self.index = (
            pd.read_csv(self.index_path, dtype=str)
            if self.index_path.exists()
            else pd.DataFrame(columns=["stamp", "status", "bytes", "fetched_utc"])
        )
        self.missing = set(self.index.stamp[self.index.status != "200"])
        self.requests = 0
        self.last = 0.0
        self.run_403 = 0

    def path(self, s: str) -> Path:
        return self.raw / f"Injury-Report_{s}.pdf"

    def _get(self, url: str, method: str = "GET") -> tuple[int, bytes]:
        wait = PAUSE - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
        self.requests += 1
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read() if method == "GET" else b""
                return r.status, body
        except urllib.error.HTTPError as e:
            return e.code, b""
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            return -1, b""
        finally:
            self.last = time.time()

    def record(self, s: str, status: int, n: int) -> None:
        row = {"stamp": s, "status": str(status), "bytes": str(n),
               "fetched_utc": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
        self.index = pd.concat([self.index, pd.DataFrame([row])], ignore_index=True)
        self.index.to_csv(self.index_path, index=False)
        if status != 200:
            self.missing.add(s)

    def fetch(self, s: str) -> str:
        """'have', 'missing' or 'got'; raises RuntimeError to stop the pull."""
        guard(parse_stamp(s).date())
        if self.path(s).exists():
            return "have"
        if any((d / self.path(s).name).exists() for d in self.also):
            return "have"
        if s in self.missing:
            return "missing"
        for attempt in range(4):
            status, body = self._get(BASE_URL.format(stamp=s))
            if status == 200 and body[:4] == b"%PDF":
                self.path(s).write_bytes(body)
                self.record(s, 200, len(body))
                self.run_403 = 0
                return "got"
            if status in (403, 404):
                self.record(s, status, 0)
                self.run_403 += 1
                if self.run_403 % 25 == 0:
                    ok, _ = self._get(BASE_URL.format(stamp=KNOWN_GOOD), method="HEAD")
                    if ok != 200:
                        raise RuntimeError(f"{self.run_403} 403s in a row and the known-good "
                                           f"report answers {ok}: stopping (blocked?)")  # fmt: skip
                return "missing"
            if status == 429:
                raise RuntimeError("429 Too Many Requests: stopping")
            time.sleep(5 * 3**attempt)  # server error or no answer: back off and retry
        raise RuntimeError(f"{s}: no answer after 4 tries: stopping")


def pull(
    tidy: Path,
    raw: Path,
    limit: int | None = None,
    six_season: int | None = None,
    also: list[Path] | None = None,
    eve_season: int | None = None,
) -> dict:
    """six_season: fetch only the six-hour reports of that season (plan_six), into `raw`;
    eve_season: only the latest report of the day before each game day (plan_eve). Files
    already in the `also` folders are not fetched again."""
    days = game_dates(tidy)
    if six_season is not None:
        jobs = plan_six(days, six_season)
    elif eve_season is not None:
        jobs = plan_eve(days, eve_season)
    else:
        jobs = plan(days)
    f = Fetcher(raw, also)
    t0, counts = time.time(), {"have": 0, "got": 0, "missing": 0, "none for the slot": 0}
    for i, (_kind, _day, cands) in enumerate(jobs):
        found = False
        for s in cands:
            r = f.fetch(s)
            if r in ("have", "got"):
                counts[r] += 1
                found = True
                break
            counts["missing"] += 1
        if not found:
            counts["none for the slot"] += 1
        if (i + 1) % 100 == 0:
            print(f"[{time.time() - t0:6.0f} s] {i + 1}/{len(jobs)} slots, {f.requests} "
                  f"requests, {counts}", flush=True)  # fmt: skip
        if limit is not None and f.requests >= limit:
            break
    out = {"slots": len(jobs), "requests this run": f.requests, **counts,
           "seconds": round(time.time() - t0, 1)}  # fmt: skip
    print(json.dumps(out))
    return out


# --------------------------------------------------------------------------- parse

HEADER = ["Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"]
COLS = ["game_date", "game_time", "matchup", "team", "player_name", "status", "reason"]
NYS = "NOT YET SUBMITTED"
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
TITLE_RE = re.compile(r"Injury Report:\s*(\d{2}/\d{2}/\d{2,4})\s+(\d{1,2}:\d{2})\s*(AM|PM)")


def is_nys(reason: str) -> bool:
    return reason.upper().replace(" ", "") == NYS.replace(" ", "")


def _cell(x) -> str:
    return "" if x is None else re.sub(r"\s+", " ", str(x)).strip()


def rows_from_tables(pages: list[list[list]]) -> tuple[pd.DataFrame, dict]:
    """Report rows from the table rows of every page, in order (a page: a list of rows of 7
    cells; header rows anywhere are skipped). Game date, time, matchup and team are printed on
    the first row of their block only and are carried down, across pages too. A reason that
    wraps inside a cell arrives joined. A row with no player and no status that is not a
    team's NOT YET SUBMITTED line is a piece of a reason cut by a page break: at the top of a
    page it is added to the row before, at the foot of a page to the row after; anywhere else
    it is counted as unparsed. Returns (rows, counts)."""
    out: list[dict] = []
    carry = dict.fromkeys(COLS[:4], "")
    pending = ""  # a reason piece from the foot of the previous page
    n = {"rows": 0, "continued (top of page)": 0, "continued (foot of page)": 0,
         "unparsed": 0, "bad status": 0}  # fmt: skip
    for page in pages:
        body = [[_cell(c) for c in r] for r in page if r is not None]
        body = [r for r in body if len(r) == 7 and r != HEADER and any(r)]
        for i, r in enumerate(body):
            d = dict(zip(COLS, r, strict=True))
            for c in COLS[:4]:
                if d[c]:
                    carry[c] = d[c]
            if not d["player_name"] and not d["status"] and not is_nys(d["reason"]):
                new_block = any(r[:4])
                if i == 0 and out and not pending and not new_block:
                    out[-1]["reason"] = (out[-1]["reason"] + " " + d["reason"]).strip()
                    n["continued (top of page)"] += 1
                elif i == len(body) - 1:
                    pending = (pending + " " + d["reason"]).strip()
                    n["continued (foot of page)"] += 1
                else:
                    n["unparsed"] += 1
                continue
            reason = d["reason"]
            if pending:
                reason = (pending + " " + reason).strip()
                pending = ""
            nys = is_nys(reason) and not d["player_name"]
            if not nys and d["status"] not in STATUSES:
                n["bad status"] += 1
            out.append({**carry, "player_name": d["player_name"],
                        "status": "Not Yet Submitted" if nys else d["status"],
                        "reason": "" if nys else reason})  # fmt: skip
    if pending:
        n["unparsed"] += 1
    n["rows"] = len(out)
    return pd.DataFrame(out, columns=COLS), n


HEADER_WORDS = ["GameDate", "GameTime", "Matchup", "Team", "PlayerName", "CurrentStatus",
                "Reason"]  # fmt: skip
ROW_GAP = 15.0  # a reason piece further than this (points) from any row is a page-break piece


def rows_from_words(words: list[dict], head: dict | None = None
                    ) -> tuple[list[list[str]], dict | None]:  # fmt: skip
    """One page of the 2023-24 and later layout (no table rules, words without spaces): the
    seven cells of each row, from word positions. Columns start at the header words' left
    edges. A row is a line with a status, or a team's NOT YET SUBMITTED line; every other
    line (a reason wrapped above and below its row, which is printed in the middle) joins
    the nearest row; a piece further than ROW_GAP from every row is returned alone (as a
    page-break piece, for rows_from_tables). Only the first page prints the header: its
    column edges (head) are passed on to the next pages. Returns (rows, head)."""
    here = {w["text"]: w["x0"] for w in words if w["text"] in HEADER_WORDS}
    if len(here) == 7:
        head = here
    if head is None:
        return [], None
    skip = [w["top"] for w in words if w["text"] in HEADER_WORDS or w["text"] == "Report:"]
    head_top = max(skip) if skip else -1.0
    edges = np.array([head[h] - 4.0 for h in HEADER_WORDS[1:]])
    lines: dict[float, list] = {}
    for w in words:
        if w["top"] <= head_top + 1 or w["text"].startswith("Page"):
            continue
        lines.setdefault(round(w["top"], 0), []).append(w)
    parsed = []
    for top, ws in sorted(lines.items()):
        cells = [[] for _ in range(7)]
        for w in sorted(ws, key=lambda w: w["x0"]):
            cells[int(np.searchsorted(edges, w["x0"], side="right"))].append(w["text"])
        parsed.append((top, [" ".join(c) for c in cells]))
    anchors = [i for i, (_, c) in enumerate(parsed) if c[5] or is_nys(c[6])]
    rows = {i: list(parsed[i][1]) for i in anchors}
    alone = []
    for i, (top, c) in enumerate(parsed):
        if i in rows:
            continue
        near = min(anchors, key=lambda j: abs(parsed[j][0] - top), default=None)
        if near is None or abs(parsed[near][0] - top) > ROW_GAP:
            alone.append((top, c))
            continue
        r = rows[near]
        for k in range(7):
            if c[k]:
                r[k] = f"{c[k]} {r[k]}".strip() if top < parsed[near][0] else (
                    f"{r[k]} {c[k]}".strip())  # fmt: skip
    out = [(parsed[i][0], rows[i]) for i in anchors] + alone
    return [c for _, c in sorted(out, key=lambda x: x[0])], head


def report_time(text: str, fallback: pd.Timestamp) -> pd.Timestamp:
    """The time printed at the top of the report (ET), else the file stamp's."""
    m = TITLE_RE.search(text or "")
    if not m:
        return fallback
    d = m.group(1)
    fmt = "%m/%d/%y" if len(d.split("/")[-1]) == 2 else "%m/%d/%Y"
    t = datetime.strptime(f"{d} {m.group(2)} {m.group(3)}", f"{fmt} %I:%M %p")
    return pd.Timestamp(t).tz_localize(ET)


def parse_pdf(path: Path, check: bool = True) -> tuple[pd.DataFrame, dict]:
    """check=False skips the after-2025-06-30 guard; only nbaprops.gamedayreports passes it
    (its own guard covers 2025-26 and 2026-27 inputs, which are never scored)."""
    import pdfplumber

    s = path.stem.removeprefix("Injury-Report_")
    stamp_ts = parse_stamp(s)
    if check:
        guard(stamp_ts.date())
    pages, title, layout, head = [], "", "table", None
    with pdfplumber.open(path) as pdf:
        for p in pdf.pages:
            if not title:
                title = (p.extract_text() or "")[:300]
                layout = "table" if "Game Date" in title else "words"
            if layout == "table":
                rows = []
                for t in p.extract_tables():
                    rows += [r for r in t if len(r) == 7]
            else:
                rows, head = rows_from_words(p.extract_words(), head)
            pages.append(rows)
    df, n = rows_from_tables(pages)
    n["layout"] = layout
    ts = report_time(title, stamp_ts)
    df.insert(0, "report_stamp", s)
    df.insert(1, "report_ts_et", ts)
    df.insert(2, "report_ts_utc", ts.tz_convert("UTC"))
    n.update({"stamp": s, "pages": len(pages), "title time": ts.isoformat()})
    return df, n


def _parse_one(path: str):
    try:
        return parse_pdf(Path(path))
    except Exception as e:  # noqa: BLE001 - one bad file is counted, not fatal
        return None, {"stamp": Path(path).stem, "error": repr(e)}


def tidy_report_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["game_date"] = pd.to_datetime(df.game_date, format="%m/%d/%Y", errors="coerce")
    df["game_time"] = df.game_time.str.replace("(ET)", "", regex=False).str.strip()
    df["team"] = [TEAM_BY_KEY.get(t.replace(" ", "").lower(), t) for t in df.team]
    df["reason_cat"] = [reason_category(r, s) for r, s in zip(df.reason, df.status, strict=True)]
    return df


def reason_category(reason: str, status: str = "") -> str:
    r = (reason or "").lower().replace(" ", "")
    if status == "Not Yet Submitted":
        return ""
    if "gleague" in r or "two-way" in r or "twoway" in r:
        return "g league or two-way"
    if "suspen" in r:
        return "suspension"
    if r.startswith("rest"):
        return "rest"
    if "personal" in r:
        return "personal"
    if "injury" in r or "illness" in r or "healthandsafety" in r or "protocol" in r:
        return "injury or illness"
    return "other"


TEAMS = ("Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets", "Chicago Bulls",
         "Cleveland Cavaliers", "Dallas Mavericks", "Denver Nuggets", "Detroit Pistons",
         "Golden State Warriors", "Houston Rockets", "Indiana Pacers", "Los Angeles Clippers",
         "Los Angeles Lakers", "Memphis Grizzlies", "Miami Heat", "Milwaukee Bucks",
         "Minnesota Timberwolves", "New Orleans Pelicans", "New York Knicks",
         "Oklahoma City Thunder", "Orlando Magic", "Philadelphia 76ers", "Phoenix Suns",
         "Portland Trail Blazers", "Sacramento Kings", "San Antonio Spurs", "Toronto Raptors",
         "Utah Jazz", "Washington Wizards")  # fmt: skip
TEAM_BY_KEY = {t.replace(" ", "").lower(): t for t in TEAMS} | {
    "laclippers": "Los Angeles Clippers",
    "lalakers": "Los Angeles Lakers",
}


def parse(tidy: Path, raw: Path, workers: int = 6) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    files = sorted(raw.glob("Injury-Report_*.pdf"))
    for f in files:
        guard(parse_stamp(f.stem.removeprefix("Injury-Report_")).date())
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_parse_one, [str(f) for f in files], chunksize=8))
    frames = [d for d, _ in res if d is not None and len(d)]
    notes = pd.DataFrame([n for _, n in res])
    df = tidy_report_rows(pd.concat(frames, ignore_index=True))
    guard_frame(df.dropna(subset=["game_date"]), "game_date")
    df.to_parquet(tidy / "injhist_reports.parquet", index=False)
    notes.to_csv(tidy / "injhist_parse_notes.csv", index=False)
    ok = notes[notes.get("title time").notna()] if "title time" in notes else notes.iloc[:0]
    index = pd.DataFrame({"stamp": ok.stamp.to_numpy(),
                          "report_ts_et": pd.to_datetime(ok["title time"].to_numpy(),
                                                         utc=True).tz_convert(ET),
                          "rows": ok.rows.to_numpy(), "pages": ok.pages.to_numpy()})  # fmt: skip
    index["report_ts_utc"] = index.report_ts_et.dt.tz_convert("UTC")
    index.to_parquet(tidy / "injhist_report_index.parquet", index=False)
    num = notes.select_dtypes("number").sum().to_dict()
    out = {
        "files": len(files),
        "files with an error": int(notes.get("error").notna().sum()) if "error" in notes else 0,
        "files with no rows": int((notes.get("rows", 0) == 0).sum()),
        "rows": len(df),
        "rows with no game date": int(df.game_date.isna().sum()),
        **{k: int(v) for k, v in num.items()},
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------- match

NAME_ALIAS = {  # report key -> box-score key, from the unmatched list (first full run)
    "marcoslouzadasilva": "didilouzada",
    "cuiyongxi": "yongxicui",  # printed family name first
    "jeenathanwilliams": "natewilliams",
}
FUZZY_CUT = 0.85


GLUED_SUFFIX = re.compile(r"(?<=[a-z])(Jr\.?|Sr\.?|III|II|IV)$")


def first_last(name: str) -> str:
    """'Porter Jr., Kevin' -> 'Kevin Porter Jr.'; the 2023-24 layout prints no spaces, so a
    suffix glued to the family name is split off ('WilliamsJr.,Vince' -> 'Vince Williams
    Jr.'). A name with no comma is left as it is."""
    if "," not in name:
        return name.strip()
    last, first = name.split(",", 1)
    last = GLUED_SUFFIX.sub(r" \1", last.strip())
    return f"{first.strip()} {last}".strip()


def name_key(name: str) -> str:
    """normalize_name without spaces: the 2023-24 layout prints names without them."""
    return normalize_name(name).replace(" ", "")


def report_key(name: str) -> str:
    k = name_key(first_last(name))
    return NAME_ALIAS.get(k, k)


def last_name_key(name: str) -> str:
    """The family name, suffix dropped, no spaces: 'Martin Jr., Kenyon' -> 'martin'."""
    if "," not in name:
        return ""
    last = GLUED_SUFFIX.sub(r" \1", name.split(",", 1)[0].strip())
    return name_key(last)


def season_of(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return d.dt.year + (d.dt.month >= 8).astype(int)


def name_pool(tidy: Path) -> pd.DataFrame:
    """Every (season, team, key, pid) in the box scores (players who played and those listed
    as not playing), seasons to 2024-25."""
    b = pd.read_parquet(
        tidy / "box_scores.parquet",
        columns=["espn_game_id", "espn_player_id", "player_name", "team"],
    )
    g = pd.read_parquet(tidy / "games.parquet", columns=["espn_game_id", "tip_utc", "season"])
    g = g[g.season <= SEASONS[-1]]
    b = b.astype({"espn_game_id": str, "espn_player_id": str})
    b = b.merge(g.astype({"espn_game_id": str}), on="espn_game_id")
    guard_frame(b.assign(d=b.tip_utc.dt.tz_convert(ET).dt.date), "d")
    b["key"] = [name_key(n) for n in b.player_name]
    return (b.groupby(["season", "team", "key", "espn_player_id"]).size()
            .rename("n").reset_index().rename(columns={"espn_player_id": "pid"}))  # fmt: skip


def match_names(rep: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """pid and how it was found for each report row with a player: the key on the team in that
    season; the key in that season (one pid); the key in any season (one pid); the only
    player on the team that season with that family name; else the closest key on the team in
    that season (difflib ratio FUZZY_CUT or more)."""
    import difflib

    r = rep[["season", "team", "player_name"]].drop_duplicates().copy()
    r["key"] = [report_key(n) for n in r.player_name]
    by_team = pool.sort_values("n", ascending=False).drop_duplicates(["season", "team", "key"])
    t = by_team.set_index(["season", "team", "key"]).pid
    s1 = pool.groupby(["season", "key"]).pid.agg(lambda x: x.iloc[0] if x.nunique() == 1 else "")
    s2 = pool.groupby("key").pid.agg(lambda x: x.iloc[0] if x.nunique() == 1 else "")
    keys_by_team = pool.groupby(["season", "team"]).key.agg(lambda x: sorted(set(x)))
    pid, how = [], []
    for season, team, key, name in zip(r.season, r.team, r.key, r.player_name, strict=True):
        p = t.get((season, team, key))
        if p is not None:
            pid.append(p), how.append("team")
            continue
        p = s1.get((season, key), "")
        if p:
            pid.append(p), how.append("season")
            continue
        p = s2.get(key, "")
        if p:
            pid.append(p), how.append("any season")
            continue
        cands = keys_by_team.get((season, team), [])
        last = last_name_key(name)
        same = [c for c in cands if last and c.endswith(last)]
        if len(same) == 1:
            pid.append(t[(season, team, same[0])]), how.append("last name on team")
            continue
        close = difflib.get_close_matches(key, cands, n=1, cutoff=FUZZY_CUT)
        if close:
            pid.append(t[(season, team, close[0])]), how.append("fuzzy")
            continue
        pid.append(None), how.append("unmatched")
    r["pid"], r["match_how"] = pid, how
    return rep.merge(r, on=["season", "team", "player_name"], how="left")


def game_ids(tidy: Path) -> pd.DataFrame:
    """(game_date, team, espn_game_id) for every game to LAST_DAY, Eastern date."""
    g = pd.read_parquet(
        tidy / "games.parquet",
        columns=["espn_game_id", "tip_utc", "season", "home_team", "away_team"],
    )
    g = g[g.season <= SEASONS[-1]].astype({"espn_game_id": str})
    g["game_date"] = g.tip_utc.dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    g = g[g.game_date.dt.date <= LAST_DAY]
    long = pd.concat([g.assign(team=g.home_team), g.assign(team=g.away_team)])
    return long[["game_date", "team", "espn_game_id"]].drop_duplicates(["game_date", "team"])


def match(tidy: Path) -> dict:
    rep = pd.read_parquet(tidy / "injhist_reports.parquet")
    rep = rep[rep.game_date.notna()].copy()
    guard_frame(rep, "game_date")
    rep["season"] = season_of(rep.game_date)
    pool = name_pool(tidy)
    players = rep[rep.player_name != ""]
    m = match_names(players, pool)
    nys = rep[rep.player_name == ""].assign(key="", pid=None, match_how="")
    out = pd.concat([m, nys], ignore_index=True)
    out = out.merge(game_ids(tidy), on=["game_date", "team"], how="left")
    out.to_parquet(tidy / "injhist_matched.parquet", index=False)
    # match rates: by season, on distinct (season, team, name) and on rows
    pl = out[out.player_name != ""]
    pl_d = pl.drop_duplicates(["season", "team", "player_name"])
    rates = []
    for s, x in pl.groupby("season"):
        xd = pl_d[pl_d.season == s]
        rates.append({"season": int(s), "rows": len(x),
                      "rows matched": round(float((x.match_how != "unmatched").mean()), 4),
                      "names": len(xd),
                      "names matched": round(float((xd.match_how != "unmatched").mean()), 4),
                      "rows matched, not G League": round(float(
                          (x.match_how != "unmatched")[x.reason_cat != "g league or two-way"]
                          .mean()), 4),
                      **{f"how: {k}": int(v) for k, v in xd.match_how.value_counts().items()},
                      "rows with no game id": int(x.espn_game_id.isna().sum())})  # fmt: skip
    rates = pd.DataFrame(rates)
    rates.to_csv(tidy / "injhist_match_rates.csv", index=False)
    un = (pl[pl.match_how == "unmatched"].groupby(["player_name", "reason_cat"]).size()
          .sort_values(ascending=False).rename("rows").reset_index())  # fmt: skip
    un.to_csv(tidy / "injhist_unmatched.csv", index=False)
    teams = sorted(set(out.team[out.espn_game_id.isna()]))
    print(rates.to_string(index=False))
    print("top unmatched:\n" + un.head(30).to_string(index=False))
    print("teams with rows that found no game:", teams[:20])
    return {"rates": rates, "unmatched": un}


# --------------------------------------------------------------------------- features

LEAD_CUT = pd.Timedelta(hours=17, minutes=30)  # 5:30 PM ET on the day before the game's date
EVE_EXTRA = pd.Timedelta(hours=6, minutes=29)  # secondary: 11:59 PM ET the day before
LISTED = ("Out", "Doubtful", "Questionable", "Probable")
STATES = (*STATUSES, "not listed", "not yet submitted", "no report")
REASONS = ("injury or illness", "rest", "g league or two-way", "personal", "suspension", "other",
           "")  # fmt: skip
RUN_CAP = 30
MISSED_CAP = 82


def lead_cut(game_date) -> pd.Timestamp:
    """The day-ahead cut for a game on `game_date` (Eastern day): 5:30 PM ET the day before."""
    d = pd.Timestamp(game_date).normalize()
    if d.tzinfo is None:
        d = d.tz_localize(ET)
    return d - pd.Timedelta(days=1) + LEAD_CUT


def choose_reports(index: pd.DataFrame, cuts: pd.Series, same_day: pd.Series | None = None
                   ) -> np.ndarray:  # fmt: skip
    """For each cut (tz-aware), the stamp of the latest report whose time is at or before the
    cut ('' if none). same_day: if given, the report must also be on that Eastern day. A
    report after its cut is never chosen."""
    ix = index.sort_values("report_ts_utc", kind="stable").reset_index(drop=True)
    t = ix.report_ts_utc.to_numpy(dtype="datetime64[ns]")
    c = pd.DatetimeIndex(cuts).tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    j = np.searchsorted(t, c, side="right") - 1
    out = np.where(j >= 0, ix.stamp.to_numpy()[np.maximum(j, 0)], "")
    if same_day is not None:
        rday = ix.report_ts_et.dt.tz_convert(ET).dt.date.to_numpy()[np.maximum(j, 0)]
        ok = (j >= 0) & (rday == pd.to_datetime(same_day).dt.date.to_numpy())
        out = np.where(ok, out, "")
    return out


def report_state(rows: pd.DataFrame, rep: pd.DataFrame, stamps: np.ndarray, prefix: str
                 ) -> pd.DataFrame:  # fmt: skip
    """rows: game_date, team, pid (one per roster row, in order); stamps: the chosen report per
    row. Returns {prefix}state (STATES), {prefix}reason, {prefix}other_team (listed for a
    game of another team on that day), {prefix}stamp."""
    r = rows[["game_date", "team", "pid"]].reset_index(drop=True).copy()
    r["stamp"] = stamps
    rp = rep[rep.report_stamp.isin(set(stamps))]
    nys = rp[rp.status == "Not Yet Submitted"][["report_stamp", "game_date", "team"]]
    nys = set(zip(nys.report_stamp, nys.game_date, nys.team, strict=True))
    teams = set(zip(rp.report_stamp, rp.game_date, rp.team, strict=True))
    days = set(zip(rp.report_stamp, rp.game_date, strict=True))
    pl = rp[rp.pid.notna()].drop_duplicates(["report_stamp", "game_date", "pid"])
    own = pl.set_index(["report_stamp", "game_date", "team", "pid"])[["status", "reason_cat"]]
    any_team = set(zip(pl.report_stamp, pl.game_date, pl.pid, strict=True))
    k_own = pd.MultiIndex.from_arrays([r.stamp, r.game_date, r.team, r.pid])
    hit = own.reindex(k_own)
    st = hit.status.to_numpy(object)
    state, reason = [], []
    for i, (s, d, t) in enumerate(zip(r.stamp, r.game_date, r.team, strict=True)):
        if not s or (s, d) not in days:
            state.append("no report"), reason.append("")
        elif (s, d, t) in nys:
            state.append("not yet submitted"), reason.append("")
        elif isinstance(st[i], str):
            state.append(st[i]), reason.append(hit.reason_cat.iloc[i])
        else:
            # the team submitted (it has rows) or listed nobody (absent from a report that
            # carries this day's games): either way he is not listed
            state.append("not listed"), reason.append("")
    other = [bool(s) and (s, d, p) in any_team and not isinstance(x, str)
             for s, d, p, x in zip(r.stamp, r.game_date, r.pid, st, strict=True)]  # fmt: skip
    team_has_rows = [(s, d, t) in teams for s, d, t in zip(r.stamp, r.game_date, r.team,
                                                           strict=True)]  # fmt: skip
    return pd.DataFrame({f"{prefix}state": state, f"{prefix}reason": reason,
                         f"{prefix}other_team": other, f"{prefix}team_rows": team_has_rows,
                         f"{prefix}stamp": stamps})  # fmt: skip


def daily_listing(index: pd.DataFrame, rep: pd.DataFrame) -> tuple[list, pd.DataFrame]:
    """One report per Eastern day (the latest at or before 5:30 PM that day) and, per player
    and such day, his status for his furthest-ahead game in it."""
    ix = index.copy()
    ix["day"] = ix.report_ts_et.dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    ix = ix[ix.report_ts_et.dt.tz_convert(ET).dt.tz_localize(None) - ix.day <= LEAD_CUT]
    ix = ix.sort_values("report_ts_utc").drop_duplicates("day", keep="last")
    d = rep[rep.report_stamp.isin(set(ix.stamp)) & rep.pid.notna()]
    d = d.merge(ix[["stamp", "day"]].rename(columns={"stamp": "report_stamp"}), on="report_stamp")
    d = d.sort_values("game_date").drop_duplicates(["day", "pid"], keep="last")
    return sorted(ix.day), d[["day", "pid", "status"]]


def listing_history(rows: pd.DataFrame, days: list, listing: pd.DataFrame) -> pd.DataFrame:
    """days_listed: report days in a row, ending with the last report day on or before the
    day before the game, on which he was listed (Out to Probable); days without a report are
    skipped. prev_status: his status on the report day before that one (or 'not listed', or
    'no report')."""
    day_ix = pd.Index(days)
    pids = pd.Index(sorted(set(listing.pid)))
    mat = np.zeros((len(pids), len(days)), bool)
    stat = np.full((len(pids), len(days)), "", object)
    li = listing[listing.status.isin(LISTED)]
    mat[pids.get_indexer(li.pid), day_ix.get_indexer(li.day)] = True
    stat[pids.get_indexer(listing.pid), day_ix.get_indexer(listing.day)] = listing.status
    run = np.zeros(mat.shape, int)
    for j in range(len(days)):
        run[:, j] = np.where(mat[:, j], (run[:, j - 1] if j else 0) + 1, 0)
    prev_day = pd.to_datetime(rows.game_date).dt.normalize() - pd.Timedelta(days=1)
    j = np.searchsorted(np.array(days, dtype="datetime64[ns]"),
                        prev_day.to_numpy(dtype="datetime64[ns]"), side="right") - 1  # fmt: skip
    p = pids.get_indexer(rows.pid)
    ok = (p >= 0) & (j >= 0)
    dl = np.where(ok, run[np.maximum(p, 0), np.maximum(j, 0)], 0)
    jp = j - 1
    okp = (jp >= 0) & (j >= 0)
    ps = np.where(okp & (p >= 0), stat[np.maximum(p, 0), np.maximum(jp, 0)], "")
    ps = np.where(~okp, "no report", np.where(ps == "", "not listed", ps))
    return pd.DataFrame({"days_listed": np.minimum(dl, RUN_CAP), "prev_status": ps})


def hours_between(ts: np.ndarray, tip: pd.DatetimeIndex) -> np.ndarray:
    """Hours from each report time (nan where none) to the tip."""
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(ts), utc=True))
    return ((tip - t).total_seconds() / 3600).to_numpy(float)


def game_stamps(rows: pd.DataFrame, index: pd.DataFrame, lead: np.ndarray, near: np.ndarray
                ) -> pd.DataFrame:  # fmt: skip
    """Per game: its tip and every fetched report printed from midnight ET the day before up to
    the tip (stamps, latest last, with their printed ET times), and the lead and near-tip
    reports chosen. For designing a schedule: which report times matter on which days."""
    g = pd.DataFrame(
        {
            "espn_game_id": rows.espn_game_id.to_numpy(),
            "game_date": rows.game_date.to_numpy(),
            "tip_utc": rows.tip_utc.to_numpy(),
            "lead_stamp": lead,
            "near_stamp": near,
        }
    ).drop_duplicates("espn_game_id")
    ix = index.sort_values("report_ts_utc")
    t = ix.report_ts_utc.to_numpy(dtype="datetime64[ns]")
    tip = pd.DatetimeIndex(pd.to_datetime(g.tip_utc)).tz_convert("UTC")
    start = pd.DatetimeIndex(pd.to_datetime(g.game_date)).tz_localize(ET) - pd.Timedelta(days=1)
    lo = np.searchsorted(t, start.tz_convert("UTC").tz_localize(None).to_numpy(), "left")
    hi = np.searchsorted(t, tip.tz_localize(None).to_numpy(), "left")
    st = ix.stamp.to_numpy()
    et = ix.report_ts_et.dt.tz_convert(ET).dt.strftime("%Y-%m-%d %H:%M").to_numpy()
    g["stamps_before_tip"] = [list(st[a:b]) for a, b in zip(lo, hi, strict=True)]
    g["printed_et_before_tip"] = [list(et[a:b]) for a, b in zip(lo, hi, strict=True)]
    g["tip_et"] = tip.tz_convert(ET).strftime("%Y-%m-%d %H:%M")
    return g.reset_index(drop=True)


def roster_rows(tidy: Path) -> pd.DataFrame:
    """chainsubs' earlier-games roster for every regular-season game of 2020-21 to 2024-25, on
    the inputs boxbayes uses (chainteams' games, boxbayes.load_rows), with band_pm (boxbayes'
    band_minutes: the latest prediction from an earlier date) and the game's date, team,
    season and tip."""
    from nbaprops import boxbayes as bb
    from nbaprops import chainsubs as cs
    from nbaprops import chainteams as ct

    _, games = ct.load(tidy)
    games = games[games.season <= SEASONS[-1]].reset_index(drop=True)
    guard_frame(games, "date")
    wf = bb.load_rows(tidy, SEASONS[-1]).assign(side=0)
    guard_frame(wf, "date")
    sel = games[games.season.isin(SEASONS)]
    er = cs.earlier_roster(sel, games, wf)
    er["band_pm"] = bb.band_minutes(er, games, wf)
    g = games.set_index("espn_game_id")
    er["game_date"] = g.date.reindex(er.espn_game_id).to_numpy()
    er["season"] = g.season.reindex(er.espn_game_id).to_numpy()
    er["team"] = np.where(er.side == 0, g.home_team.reindex(er.espn_game_id).to_numpy(),
                          g.away_team.reindex(er.espn_game_id).to_numpy())  # fmt: skip
    tip = wf.groupby("espn_game_id").tip_utc.first()
    er["tip_utc"] = tip.reindex(er.espn_game_id).to_numpy()
    return er.reset_index(drop=True), games, wf


def history_features(er: pd.DataFrame, games: pd.DataFrame, wf: pd.DataFrame, tidy: Path
                     ) -> pd.DataFrame:  # fmt: skip
    """Known the day before: which of the last five team games he played (bits), games in a
    row the team has played without him (beyond five too), days since his last game for
    anyone, the team on a back-to-back, days since the team's last game, team games so far
    this season and his share of them, his line in the team's last box score (played, did
    not play by the coach's decision, other did-not-play reason, not in it)."""
    tgm = pd.concat([games.assign(team=games.home_team), games.assign(team=games.away_team)])
    tgm = tgm.sort_values(["team", "date", "espn_game_id"], kind="stable").reset_index(drop=True)
    tgm["k"] = tgm.groupby("team").cumcount()
    tgm["k_season"] = tgm.groupby(["team", "season"]).cumcount()
    tgm["prev_date"] = tgm.groupby("team").date.shift(1)
    tgm["prev_game"] = tgm.groupby("team").espn_game_id.shift(1)
    key = tgm.set_index(["espn_game_id", "team"])
    k_now = pd.MultiIndex.from_arrays([er.espn_game_id, er.team])
    now = key.reindex(k_now)
    out = pd.DataFrame(index=er.index)
    out["bits"] = er.bits.to_numpy()
    for b in range(5):
        out[f"bit{b + 1}"] = (er.bits.to_numpy() >> b) & 1
    out["n_last5"] = sum(out[f"bit{b + 1}"] for b in range(5))
    # his appearances for this team, as team-game positions
    app = wf[["espn_game_id", "team", "pid", "date"]].merge(
        tgm[["espn_game_id", "team", "k"]], on=["espn_game_id", "team"]
    )
    app = app.sort_values("k")
    q = pd.DataFrame({"team": er.team.to_numpy(), "pid": er.pid.to_numpy(),
                      "k": now.k.to_numpy(), "i": np.arange(len(er))}).sort_values("k")  # fmt: skip
    q = pd.merge_asof(q, app[["team", "pid", "k"]].rename(columns={"k": "k_last"}),
                      left_on="k", right_on="k_last", by=["team", "pid"],
                      allow_exact_matches=False).sort_values("i")  # fmt: skip
    missed = q.k.to_numpy() - q.k_last.to_numpy() - 1
    out["missed_run"] = np.where(np.isfinite(missed), np.minimum(missed, MISSED_CAP), MISSED_CAP)
    # days since his last game for anyone
    last_any = wf[["pid", "date"]].sort_values("date").rename(columns={"date": "last_date"})
    x = pd.DataFrame({"pid": er.pid.to_numpy(), "date": er.game_date.to_numpy(),
                      "i": np.arange(len(er))}).sort_values("date")  # fmt: skip
    x = pd.merge_asof(x, last_any.assign(date=last_any.last_date), on="date", by="pid",
                      allow_exact_matches=False).sort_values("i")  # fmt: skip
    ds = (x.date - x.last_date).dt.days.to_numpy(float)
    out["days_since_app"] = np.where(np.isfinite(ds), np.minimum(ds, 400), 400)
    gap = (now.date - now.prev_date).dt.days.to_numpy(float)
    out["team_rest_days"] = np.where(np.isfinite(gap), np.minimum(gap, 10), 10)
    out["b2b"] = (out.team_rest_days == 1).astype(int)
    out["team_games_season"] = now.k_season.to_numpy()
    app_s = app.merge(tgm[["espn_game_id", "team", "season"]], on=["espn_game_id", "team"])
    app_s = app_s.sort_values("k")
    app_s["n_app"] = app_s.groupby(["team", "season", "pid"]).cumcount() + 1
    y = pd.DataFrame({"team": er.team.to_numpy(), "pid": er.pid.to_numpy(),
                      "season": er.season.to_numpy(), "k": now.k.to_numpy(),
                      "i": np.arange(len(er))}).sort_values("k")  # fmt: skip
    y = pd.merge_asof(
        y,
        app_s[["team", "season", "pid", "k", "n_app"]],
        on="k",
        by=["team", "season", "pid"],
        allow_exact_matches=False,
    ).sort_values("i")
    n_app = y.n_app.fillna(0).to_numpy()
    out["season_apps"] = n_app
    out["season_share"] = n_app / np.maximum(out.team_games_season.to_numpy(), 1)
    # his line in the team's last box score
    b = pd.read_parquet(tidy / "box_scores.parquet",
                        columns=["espn_game_id", "espn_player_id", "team", "did_not_play",
                                 "dnp_reason", "minutes"])  # fmt: skip
    b = b.astype({"espn_game_id": str, "espn_player_id": str})
    b = b[b.espn_game_id.isin(set(now.prev_game.dropna()))]
    dnp = b.did_not_play.fillna(False).astype(bool)
    coach = b.dnp_reason.fillna("").str.upper().str.contains("COACH")
    b["box"] = np.where(~dnp, "played", np.where(coach, "dnp coach", "dnp other"))
    bx = b.drop_duplicates(["espn_game_id", "espn_player_id"]).set_index(
        ["espn_game_id", "espn_player_id"]).box  # fmt: skip
    lb = bx.reindex(pd.MultiIndex.from_arrays([now.prev_game.to_numpy(), er.pid.to_numpy()]))
    out["last_box"] = lb.fillna("not in box").to_numpy()
    out["home"] = (er.side.to_numpy() == 0).astype(int)
    out["band_pm"] = er.band_pm.to_numpy(float)
    return out


def counted_chance(tr: pd.DataFrame, rows: pd.DataFrame, bits_only: bool = False) -> np.ndarray:
    """boxbayes' counted chance (bits x predicted-minutes band, shrunk to chainsubs' bits
    row), counted on `tr` and read for `rows`; bits_only: chainsubs' bits table (gamenet's)."""
    from nbaprops import boxbayes as bb
    from nbaprops import chainsubs as cs

    if bits_only:
        return cs.appear_table(tr)[rows.bits.to_numpy()]
    t = bb.appear_table(tr.assign(pred_minutes=tr.band_pm.to_numpy(float)))
    return t[rows.bits.to_numpy(), bb.pm_band(rows.band_pm.to_numpy(float))]


def features(tidy: Path) -> dict:
    """injhist_rows.parquet: every earlier-games roster row of 2020-21 to 2024-25 with the
    history features, the day-ahead report's state (lead_*) and the near-tip report's
    (near_*; not ahead)."""
    t0 = time.time()
    er, games, wf = roster_rows(tidy)
    hist = history_features(er, games, wf, tidy)
    rep = pd.read_parquet(tidy / "injhist_matched.parquet")
    guard_frame(rep, "game_date")
    index = pd.read_parquet(tidy / "injhist_report_index.parquet")
    guard_frame(index.assign(d=index.report_ts_et.dt.date), "d")
    rows = er.assign(game_date=pd.to_datetime(er.game_date))
    cuts = pd.Series([lead_cut(d) for d in rows.game_date])
    lead = choose_reports(index, cuts, same_day=rows.game_date - pd.Timedelta(days=1))
    tip = pd.DatetimeIndex(pd.to_datetime(rows.tip_utc)).tz_convert("UTC")
    near = choose_reports(index, pd.Series(tip - NEAR_GAP))
    eve_cuts = pd.Series([lead_cut(d) + EVE_EXTRA for d in rows.game_date])
    eve = choose_reports(index, eve_cuts, same_day=rows.game_date - pd.Timedelta(days=1))
    ls = report_state(rows, rep, lead, "lead_")
    es = report_state(rows, rep, eve, "eve_")
    ns = report_state(rows, rep, near, "near_")
    days, listing = daily_listing(index, rep)
    lh = listing_history(rows, days, listing)
    # the report times used must be before the cut / 30 min before the tip: checked here
    ts = index.set_index("stamp").report_ts_utc
    lt = ts.reindex(lead).to_numpy()
    nt = ts.reindex(near).to_numpy()
    has_l, has_n = lead != "", near != ""
    assert (lt[has_l] <= pd.DatetimeIndex(cuts[has_l]).tz_convert("UTC")).all()
    assert (nt[has_n] <= tip[has_n] - NEAR_GAP).all()
    out = pd.concat([rows[["espn_game_id", "side", "pid", "team", "season", "game_date",
                           "tip_utc", "appeared"]].reset_index(drop=True),
                     hist.reset_index(drop=True), ls, es, ns, lh], axis=1)  # fmt: skip
    out["lead_hours_before_tip"] = hours_between(lt, tip)
    out["near_hours_before_tip"] = hours_between(nt, tip)
    et_ = ts.reindex(eve).to_numpy()
    assert (et_[eve != ""] <= pd.DatetimeIndex(eve_cuts[eve != ""]).tz_convert("UTC")).all()
    out["eve_hours_before_tip"] = hours_between(et_, tip)
    tip_et = tip.tz_convert(ET)
    out["tip_hour_et"] = tip_et.hour + tip_et.minute / 60
    out["early_tip"] = (out.tip_hour_et < 17).astype(int)
    game_stamps(rows, index, lead, near).to_parquet(tidy / "injhist_game_stamps.parquet",
                                                    index=False)  # fmt: skip
    out.to_parquet(tidy / "injhist_rows.parquet", index=False)
    notes = {"rows": len(out), "rows by season": out.season.value_counts().sort_index().to_dict(),
             "lead state share by season": pd.crosstab(out.season, out.lead_state,
                                                       normalize="index").round(4).to_dict(),
             "evening-before state share by season": pd.crosstab(
                 out.season, out.eve_state, normalize="index").round(4).to_dict(),
             "near state share by season": pd.crosstab(out.season, out.near_state,
                                                       normalize="index").round(4).to_dict(),
             "lead hours before tip (median, min, max)": [
                 float(out.lead_hours_before_tip.median()),
                 float(out.lead_hours_before_tip.min()), float(out.lead_hours_before_tip.max())],
             "near hours before tip (median, min, max)": [
                 float(out.near_hours_before_tip.median()),
                 float(out.near_hours_before_tip.min()), float(out.near_hours_before_tip.max())],
             "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (tidy / "injhist_features_notes.json").write_text(json.dumps(notes, indent=1, default=str))
    print(json.dumps(notes, indent=1, default=str))
    return notes


# --------------------------------------------------------------------------- fit

FOLDS = {"dev": ((2021, 2022, 2023), 2024), "main": ((2021, 2022, 2023, 2024), 2025)}
PRIOR_CELL = 20.0  # pseudo-counts pulling a thin (state, band) cell to its mean counted chance
N_BANDS = 10  # the counted chance in tenths
TREE_PARAMS = {
    "max_iter": 400,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
    "early_stopping": False,
}
HIST_NUM = ["cur", "band_pm", "bit1", "bit2", "bit3", "bit4", "bit5", "n_last5", "missed_run",
            "days_since_app", "team_rest_days", "b2b", "team_games_season", "season_apps",
            "season_share", "home"]  # fmt: skip
HIST_CAT = {"last_box": ("played", "dnp coach", "dnp other", "not in box")}
REPORT_NUM = ["days_listed"]
PREV = (*STATUSES, "not listed", "no report")
MODELS = {  # column: (label, uses the day-ahead report, ahead of the game)
    "current": ("counted chance now (boxbayes: last-five pattern x minutes band)", False, True),
    "current_bits": ("counted chance, last-five pattern only (chainsubs, gamenet)", False, True),
    "counted": ("(a) counted: day-ahead report state x chance band", True, True),
    "trees": ("(b) boosted trees, history and day-ahead report", True, True),
    "trees_history": ("(b) boosted trees, history only (no report)", False, True),
    "counted_eve": ("(a) counted on the evening-before report (11:59 PM ET)", True, True),
    "trees_eve": ("(b) boosted trees, history and evening-before report", True, True),
    "counted_near": ("(a) counted on the near-tip report (NOT ahead)", True, False),
    "trees_near": ("(b) boosted trees, history and near-tip report (NOT ahead)", True, False),
}


def counted_fit(state: np.ndarray, cur: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """(state, band) -> rows, appeared, mean counted chance, and the shrunk rate."""
    band = chance_band(cur)
    t = pd.DataFrame({"state": state, "band": band, "y": y.astype(float), "cur": cur})
    c = t.groupby(["state", "band"]).agg(n=("y", "size"), a=("y", "sum"), mean_cur=("cur", "mean"))
    c["rate"] = (c.a + PRIOR_CELL * c.mean_cur) / (c.n + PRIOR_CELL)
    return c.reset_index()


def counted_apply(table: pd.DataFrame, state: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """The cell's shrunk rate; a cell with no training rows keeps the counted chance."""
    k = pd.MultiIndex.from_arrays([state, chance_band(cur)])
    r = table.set_index(["state", "band"]).rate.reindex(k).to_numpy(float)
    return np.where(np.isfinite(r), r, cur)


def chance_band(cur: np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(cur, float) * N_BANDS).astype(int), 0, N_BANDS - 1)


def design(df: pd.DataFrame, report: str | None) -> tuple[np.ndarray, np.ndarray, list]:
    """Numeric matrix and categorical mask for the trees; report: None (history only),
    'lead' or 'near' (the report's state and reason, plus the day-ahead listing history)."""
    cols, cats = list(HIST_NUM), {**HIST_CAT}
    if report:
        cols += [*REPORT_NUM, f"{report}_other_team", f"{report}_team_rows"]
        cats.update({f"{report}_state": STATES, f"{report}_reason": REASONS, "prev_status": PREV})
    x = [df[c].to_numpy(float) for c in cols]
    for c, levels in cats.items():
        code = pd.Categorical(df[c], categories=list(levels)).codes.astype(float)
        x.append(np.where(code < 0, np.nan, code))
    mask = np.r_[np.zeros(len(cols), bool), np.ones(len(cats), bool)]
    return np.column_stack(x), mask, cols + list(cats)


def trees_fit_predict(tr: pd.DataFrame, te: pd.DataFrame, report: str | None) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier

    xtr, mask, _ = design(tr, report)
    xte, _, _ = design(te, report)
    m = HistGradientBoostingClassifier(**TREE_PARAMS, categorical_features=mask,
                                       random_state=SEED)  # fmt: skip
    m.fit(xtr, tr.appeared.to_numpy(int))
    return m.predict_proba(xte)[:, 1]


def with_current(rows: pd.DataFrame, fit_seasons, held: int) -> pd.DataFrame:
    """cur on the held season: counted on all fit seasons; on a fit season: counted on the
    other fit seasons (so the models learn on a chance made as it is made for the held
    season). cur_bits likewise with chainsubs' bits table."""
    out = []
    for s in [*fit_seasons, held]:
        x = rows[rows.season == s].copy()
        src = rows[rows.season.isin([f for f in fit_seasons if f != s])]
        x["cur"] = counted_chance(src, x)
        x["cur_bits"] = counted_chance(src, x, bits_only=True)
        out.append(x)
    return pd.concat(out).sort_index()


def fit(tidy: Path, fold: str) -> dict:
    t0 = time.time()
    fit_seasons, held = FOLDS[fold]
    rows = pd.read_parquet(tidy / "injhist_rows.parquet")
    guard_frame(rows, "game_date")
    rows = rows[rows.season.isin([*fit_seasons, held])].reset_index(drop=True)
    rows = with_current(rows, fit_seasons, held)
    tr, te = rows[rows.season.isin(fit_seasons)], rows[rows.season == held].copy()
    y = tr.appeared.to_numpy(bool)
    tables = {}
    for name, st in (
        ("counted", "lead_state"),
        ("counted_eve", "eve_state"),
        ("counted_near", "near_state"),
    ):
        tables[name] = counted_fit(tr[st].to_numpy(), tr.cur.to_numpy(), y)
        te[name] = counted_apply(tables[name], te[st].to_numpy(), te.cur.to_numpy())
        tables[name].assign(model=name).to_csv(tidy / f"injhist_{name}_table_{fold}.csv",
                                               index=False)  # fmt: skip
    te["current"], te["current_bits"] = te.cur, te.cur_bits
    te["trees"] = trees_fit_predict(tr, te, "lead")
    te["trees_history"] = trees_fit_predict(tr, te, None)
    te["trees_eve"] = trees_fit_predict(tr, te, "eve")
    te["trees_near"] = trees_fit_predict(tr, te, "near")
    keep = ["espn_game_id", "side", "pid", "team", "game_date", "season", "band_pm",
            "lead_state", "lead_reason", "eve_state", "near_state", "lead_hours_before_tip",
            "eve_hours_before_tip",
            "near_hours_before_tip", "tip_hour_et", "early_tip", "b2b", "appeared",
            *MODELS]  # fmt: skip
    te[keep].to_parquet(tidy / f"injhist_avail_{fold}.parquet", index=False)
    out = {
        "fold": fold,
        "fit seasons": list(fit_seasons),
        "held": held,
        "training rows": len(tr),
        "held rows": len(te),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(out))
    return out


# --------------------------------------------------------------------------- score

HOUR_BINS = (0, 20, 24, 26, 28, 1e9)


def splits(a: pd.DataFrame) -> dict[str, pd.Series]:
    """The splits every score is also given by: tip before 5 PM ET or later; the team's
    second night of a back-to-back (it played the day before) or not; hours from the
    day-ahead report used to the tip."""
    h = a.lead_hours_before_tip
    lab = pd.cut(h, HOUR_BINS, right=False,
                 labels=["under 20 h", "20-24 h", "24-26 h", "26-28 h", "28 h and up"])  # fmt: skip
    return {
        "tip time (ET)": pd.Series(
            np.where(a.early_tip == 1, "tip before 5 PM", "tip 5 PM or later"), index=a.index
        ),
        "back-to-back": pd.Series(
            np.where(a.b2b == 1, "2nd night (played the day before)", "not 2nd night"),
            index=a.index,
        ),
        "hours from day-ahead report to tip": lab.astype(object).where(
            h.notna(), "no day-ahead report"
        ),
    }


TIERS = (("under 10", 0, 10), ("10 to 20", 10, 20), ("20 to 28", 20, 28), ("28 and up", 28, 1e9))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def score_block(section: str, group: str, d: pd.DataFrame, models) -> list[dict]:
    y = d.appeared.to_numpy(float)
    out = []
    for m in models:
        p = d[m].to_numpy(float)
        out.append({"section": section, "group": group, "model": m, "rows": len(d),
                    "log loss": round(log_loss(y, p), 5) if len(d) else np.nan,
                    "brier": round(float(((p - y) ** 2).mean()), 5) if len(d) else np.nan,
                    "mean chance": round(float(p.mean()), 4) if len(d) else np.nan,
                    "appeared": round(float(y.mean()), 4) if len(d) else np.nan})  # fmt: skip
    return out


def score(tidy: Path, fold: str) -> dict:
    a = pd.read_parquet(tidy / f"injhist_avail_{fold}.parquet")
    guard_frame(a, "game_date")
    models = list(MODELS)
    res = score_block("overall", "all rows", a, models)
    base = float(a.appeared.mean())
    res.append({"section": "overall", "group": "all rows", "model": "base rate (held season)",
                "rows": len(a), "log loss": round(log_loss(a.appeared, np.full(len(a), base)), 5),
                "brier": round(base * (1 - base), 5), "mean chance": round(base, 4),
                "appeared": round(base, 4)})  # fmt: skip
    for m in models:  # calibration by tenths of the model's own chance
        b = chance_band(a[m].to_numpy())
        for k in range(N_BANDS):
            res += score_block(f"calibration ({m})", f"{k / 10:.1f}-{(k + 1) / 10:.1f}",
                               a[b == k], [m])  # fmt: skip
    for name, lo, hi in TIERS:
        d = a[(a.band_pm >= lo) & (a.band_pm < hi)]
        res += score_block("predicted-minutes tier (latest earlier prediction)", name, d, models)
    for st in STATES:
        res += score_block("day-ahead report state", st, a[a.lead_state == st], models)
    sp = splits(a)
    split_rows = []
    for name, lab in sp.items():
        for g in sorted(lab.unique()):
            d = a[lab == g]
            res += score_block(name, g, d, models)
            for st in STATES:  # state by split, so every split has its status table too
                res += score_block(
                    f"{name} x day-ahead state",
                    f"{g} | {st}",
                    d[d.lead_state == st],
                    ["current", "counted", "trees"],
                )
            split_rows.append({"split": name, "group": g, "rows": len(d),
                               "share of rows": round(len(d) / len(a), 4),
                               "appeared": round(float(d.appeared.mean()), 4),
                               "share not yet submitted (day-ahead)":
                                   round(float((d.lead_state == "not yet submitted").mean()), 4),
                               "share no day-ahead report":
                                   round(float((d.lead_state == "no report").mean()), 4),
                               "share not yet submitted (evening before)":
                                   round(float((d.eve_state == "not yet submitted").mean()), 4),
                               "share not yet submitted (near tip)":
                                   round(float((d.near_state == "not yet submitted").mean()), 4),
                               "share listed Out to Probable (day-ahead)":
                                   round(float(d.lead_state.isin(LISTED).mean()), 4),
                               "median hours, day-ahead report to tip":
                                   round(float(d.lead_hours_before_tip.median()), 2),
                               "median hours, near-tip report to tip":
                                   round(float(d.near_hours_before_tip.median()), 2),
                               **{f"log loss {m}": round(log_loss(d.appeared, d[m]), 5)
                                  for m in models}})  # fmt: skip
    split_tab = pd.DataFrame(split_rows)
    split_tab.to_csv(tidy / f"injhist_splits_{fold}.csv", index=False)
    sc = pd.DataFrame(res)
    sc.to_csv(tidy / f"injhist_scores_{fold}.csv", index=False)
    # status table: how often each state actually appeared
    rows = []
    for rep, col in (
        ("day-ahead (lead)", "lead_state"),
        ("evening before", "eve_state"),
        ("near tip (not ahead)", "near_state"),
    ):
        for st in STATES:
            d = a[a[col] == st]
            rows.append({"report": rep, "state": st, "rows": len(d),
                         "share of rows": round(len(d) / len(a), 4),
                         "appeared": round(float(d.appeared.mean()), 4) if len(d) else np.nan,
                         **{f"mean {m}": round(float(d[m].mean()), 4) if len(d) else np.nan
                            for m in models}})  # fmt: skip
    for rep, col in (("day-ahead (lead)", "lead_state"), ("near tip (not ahead)", "near_state")):
        d = a[(a[col] == "not listed") & (a.current >= 0.9)]
        rows.append({"report": rep, "state": "not listed, counted chance 0.9+", "rows": len(d),
                     "share of rows": round(len(d) / len(a), 4),
                     "appeared": round(float(d.appeared.mean()), 4),
                     **{f"mean {m}": round(float(d[m].mean()), 4) for m in models}})  # fmt: skip
        d = a[a.current >= 0.9]
        rows.append({"report": rep, "state": "everyone with counted chance 0.9+", "rows": len(d),
                     "share of rows": round(len(d) / len(a), 4),
                     "appeared": round(float(d.appeared.mean()), 4),
                     **{f"mean {m}": round(float(d[m].mean()), 4) for m in models}})  # fmt: skip
    for r in ("injury or illness", "rest", "g league or two-way", "personal", "suspension",
              "other"):  # fmt: skip
        d = a[(a.lead_state == "Out") & (a.lead_reason == r)]
        rows.append({"report": "day-ahead (lead)", "state": f"Out: {r}", "rows": len(d),
                     "share of rows": round(len(d) / len(a), 4),
                     "appeared": round(float(d.appeared.mean()), 4) if len(d) else np.nan,
                     **{f"mean {m}": round(float(d[m].mean()), 4) if len(d) else np.nan
                        for m in models}})  # fmt: skip
    status = pd.DataFrame(rows)
    status.to_csv(tidy / f"injhist_status_{fold}.csv", index=False)
    nys = (a.assign(nys=a.lead_state == "not yet submitted").groupby("team").nys.mean()
           .sort_values(ascending=False).round(3))  # fmt: skip
    nys.rename("share not yet submitted at the cut").to_csv(tidy / f"injhist_nys_{fold}.csv")
    notes = {"fold": fold, "rows": len(a), "notes": "see the csv files"}
    if fold == "main":
        notes.update(check_yardstick(tidy, a))
    (tidy / f"injhist_score_notes_{fold}.json").write_text(json.dumps(notes, indent=1))
    ov = sc[sc.section == "overall"][["model", "rows", "log loss", "brier", "mean chance",
                                      "appeared"]]  # fmt: skip
    print(ov.to_string(index=False))
    print(status[["report", "state", "rows", "share of rows", "appeared", "mean current",
                  "mean counted", "mean trees"]].to_string(index=False))  # fmt: skip
    print(split_tab.to_string(index=False))
    print(json.dumps(notes, indent=1))
    return {"scores": sc, "status": status, "notes": notes}


def check_yardstick(tidy: Path, a: pd.DataFrame) -> dict:
    """The held rows against gamenet's main-fold earlier-games roster (45,040 rows): same
    rows, and its avail (chainsubs' bits table) equal to cur_bits; log losses on those rows."""
    f = tidy / "gamenet" / "main" / "roster_earlier.parquet"
    if not f.exists():
        return {"gamenet roster file": "missing"}
    g = pd.read_parquet(f, columns=["espn_game_id", "side", "pid", "avail"])
    g = g.astype({"espn_game_id": str, "pid": str})
    m = g.merge(a, on=["espn_game_id", "side", "pid"], how="left", indicator=True)
    both = m[m._merge == "both"]
    return {
        "gamenet roster rows": len(g),
        "our held rows": len(a),
        "gamenet rows found here": len(both),
        "our rows not in gamenet's": len(a) - len(both),
        "max |gamenet avail - cur_bits|": float((both.avail - both.current_bits).abs().max()),
        "log loss, gamenet avail on its rows": round(log_loss(both.appeared, both.avail), 5),
        "log loss, boxbayes current on those rows": round(log_loss(both.appeared, both.current), 5),
        "appeared share on those rows": round(float(both.appeared.mean()), 4),
    }


# --------------------------------------------------------------------------- CLI


def normalize_name(name: str) -> str:
    """Lowercase ASCII without punctuation or suffix: "Jaren Jackson Jr." -> "jaren jackson".
    A copy of nbaprops.tidy.normalize_name (tidy imports the capture path)."""
    ascii_ = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z ]", "", ascii_.lower().replace("-", " ")).split()
    while words and words[-1] in {"jr", "sr", "ii", "iii", "iv"}:
        words.pop()
    return " ".join(words)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.injhist", description=__doc__)
    p.add_argument("command", choices=["pull", "parse", "match", "features", "fit", "score"])
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--limit", type=int, default=None, help="pull: stop after this many requests")
    p.add_argument("--fold", choices=["dev", "main"], default="dev")
    p.add_argument(
        "--six-season",
        type=int,
        default=None,
        help="pull: only the reports 6+ hours before each tip of this season",
    )
    p.add_argument(
        "--eve-season",
        type=int,
        default=None,
        help="pull: only the latest report of the day before, for this season",
    )
    p.add_argument(
        "--also-dir",
        type=Path,
        nargs="*",
        default=None,
        help="pull: folders whose reports count as already fetched",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    try:
        if a.command == "pull":
            pull(a.tidy_dir, a.raw_dir, a.limit, a.six_season, a.also_dir, a.eve_season)
        elif a.command == "parse":
            parse(a.tidy_dir, a.raw_dir)
        elif a.command == "match":
            match(a.tidy_dir)
        elif a.command == "features":
            features(a.tidy_dir)
        elif a.command == "fit":
            fit(a.tidy_dir, a.fold)
        elif a.command == "score":
            score(a.tidy_dir, a.fold)
    except AfterTestCutoff as e:
        print(f"STOP: {e}")
        return 2
    except RuntimeError as e:
        print(f"STOPPED: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
