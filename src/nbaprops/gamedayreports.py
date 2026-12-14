"""Entry point: python -m nbaprops.gamedayreports {pull,parse,match,check,latest,refresh}

The NBA's injury report PDFs for 2025-26 (season 2026) and 2026-27 (season 2027), pulled as
INPUTS for a production forecast. They are never scored. injhist stops at 2025-06-30 by design
(its guard protects the test seasons from fitting and scoring); this module is the one named
place where the later seasons are fetched and parsed, and injhist's guard is unchanged for
its own commands (parse_pdf gained an optional check=False that only this module passes).

    uv run python -m nbaprops.gamedayreports pull --dry-run
    uv run python -m nbaprops.gamedayreports pull [--season 2027] [--limit N]
    uv run --group pdf python -m nbaprops.gamedayreports parse   # raw_view + injhist_reports etc.
    uv run --group model python -m nbaprops.gamedayreports match
    uv run python -m nbaprops.gamedayreports check
    uv run --group pdf python -m nbaprops.gamedayreports latest  # the latest report today
    uv run --group pdf --group model python -m nbaprops.gamedayreports refresh  # nightly

refresh is the nightly step (gamedaylive prepare --refresh-reports runs it before the fit): the
pull for the slots not yet filled, a parse of only the files the view has not read, and the
match in full (every night: a player's first box score gives his earlier report rows a name).
A slot is asked for only once its latest report can have been printed (DUE_AFTER past its cut),
so a report not printed yet is never recorded as missing. The view files are written to a
temporary name and renamed.

File names (probed 2026-12-14 with 39 HEAD requests, generic User-Agent; the host answers 200
for a file that exists and 403 for one that does not):
  - Through 2025-12-20 (checked 2025-12-01 and 2025-12-20): the archive's hourly pattern
    Injury-Report_<YYYY-MM-DD>_<HH><AM|PM>.pdf, for example 2025-12-01_05PM (printed time is
    the stamp plus 30 minutes). The quarter-hour name did not exist on those days.
  - From 2026-01-02 (checked 2026-01-02, 2026-01-20, 2026-11-10, 2026-12-13, 2026-12-14): a
    quarter-hour pattern Injury-Report_<YYYY-MM-DD>_<HH>_<MM><AM|PM>.pdf with MM in 00, 15, 30
    and 45, for example 2026-12-13_05_30PM. The hourly name answered 403 on 2026-01-20,
    2026-03-10, 2026-04-05, 2026-11-10 and 2026-12-01 to 2026-12-14. On 2026-12-13 the 5:00,
    5:15, 5:30 and 5:45 PM stamps all exist; on 2026-12-14 the 7:00 and 7:30 AM stamps exist
    (probed at 7:45 AM ET).
  - The switch happened between 2025-12-21 and 2026-01-01 (not probed: the pull tries both
    names on those 12 days).
  injhist.parse_stamp already reads both names. For the quarter-hour pattern the printed time
  is assumed to be the stamp itself (NEW_LAG); the smoke parse compares it with the title time
  printed in the PDF (see the report of the build). The slot rules below are injhist's, with the
  two names: lead (printed at or before 5:30 PM ET the day before the game day), near (printed
  at least 30 minutes before a tip), six (at least 6 hours before a tip), eve (the latest of
  the day before, 11:59 PM ET cut). The folders: last (lead and near), six, eve.

Guards: seasons 2026 and 2027 only (a date before 2025-07-01 is refused), never a date after
today (Eastern), and no request to any host but ak-static.cms.nba.com.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from nbaprops import injhist as ih

HOST = "ak-static.cms.nba.com"
URL_PATH = "/referee/injury/Injury-Report_{stamp}.pdf"
SEASONS_NEW = (2026, 2027)
FIRST_DAY = date(2025, 7, 1)  # nothing before the first day of the 2025-26 offseason
OLD_UNTIL = date(2025, 12, 20)  # last day seen with the hourly name only
NEW_FROM = date(2026, 1, 2)  # first day seen with the quarter-hour name only
NEW_LAG = pd.Timedelta(0)  # quarter-hour stamp = printed time (assumption, checked by the smoke)
QUARTER_TRIES = 6  # quarter-hour stamps tried per slot, latest first
HOURLY_TRIES = 5  # then this many hourly (:00) stamps further back
LIVE_TRIES = 6  # latest_report: quarter-hour stamps tried going back from now
DUE_AFTER = pd.Timedelta(minutes=30)  # a slot is asked for this long after its cut, not before
KINDS = ("lead", "near", "six", "eve")
FOLDER = {"lead": "last", "near": "last", "six": "six", "eve": "eve"}
NEW_DIR = Path("injury_reports_nba_new")
OLD_DIRS = ("injury_reports_nba", "injury_reports_nba_six", "injury_reports_nba_eve")
VIEW_DIR = Path("gameday/reports_view")
VIEW_SEASONS = (2021, 2022, 2023, 2024, 2025, 2026, 2027)
STAMP_RE = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2}_\d{2}(?:_\d{2})?(?:AM|PM))\.pdf$")


class NotAllowed(ValueError):
    """A season, date or host outside what this module may fetch."""


def now_et() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ih.ET)


def today_et() -> date:
    return now_et().date()


def guard_season(season: int) -> int:
    if int(season) not in SEASONS_NEW:
        raise NotAllowed(f"season {season}: only {SEASONS_NEW} may be fetched here")
    return int(season)


def guard_day(d, today: date | None = None, first: date = FIRST_DAY) -> date:
    d = pd.Timestamp(d).date()
    today = today or today_et()
    if d > today:
        raise NotAllowed(f"{d} is after today ({today})")
    if d < first:
        raise NotAllowed(f"{d} is before {first}: seasons 2026 and 2027 only")
    return d


def guard_url(url: str) -> str:
    u = urlparse(url)
    if (
        u.scheme != "https"
        or u.hostname != HOST
        or not u.path.startswith("/referee/injury/Injury-Report_")
    ):
        raise NotAllowed(f"{url}: only https://{HOST}/referee/injury/ is allowed")
    return url


# --------------------------------------------------------------------------- stamps


def stamp_quarter(ts: pd.Timestamp) -> str:
    """The quarter-hour name for a time (ET): 2026-12-13_05_30PM."""
    h12 = ts.hour % 12 or 12
    return f"{ts:%Y-%m-%d}_{h12:02d}_{ts.minute:02d}{'AM' if ts.hour < 12 else 'PM'}"


def stamp_style(s: str) -> str:
    return "quarter" if re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}_\d{2}(AM|PM)", s) else "hourly"


def styles_for(day: date) -> tuple[str, ...]:
    if day <= OLD_UNTIL:
        return ("hourly",)
    if day >= NEW_FROM:
        return ("quarter",)
    return ("quarter", "hourly")  # the switch fell in these days: try both names


def quarter_candidates(latest: pd.Timestamp, hourly_floor: int = 0) -> list[str]:
    """Quarter-hour stamps on latest's own day, latest first: QUARTER_TRIES of them from
    `latest` floored to 15 minutes, then up to HOURLY_TRIES whole hours further back (not
    before hourly_floor o'clock)."""
    t = latest.floor("15min")
    out, d = [], t.date()
    for _ in range(QUARTER_TRIES):
        if t.date() != d:
            return out
        out.append(stamp_quarter(t))
        t -= pd.Timedelta(minutes=15)
    t = t.floor("1h")
    for _ in range(HOURLY_TRIES):
        if t.date() != d or t.hour < hourly_floor:
            break
        s = stamp_quarter(t)
        if s not in out:
            out.append(s)
        t -= pd.Timedelta(hours=1)
    return out


def candidates(kind: str, day: date, latest_new: pd.Timestamp | None, old: list[str]) -> list[str]:
    """Candidate stamps for a slot on `day`, in order of preference, in whichever names the
    day can have: the quarter-hour list from `latest_new` (a tz-aware ET time, the latest
    stamp allowed) and the hourly list `old` (injhist's rules)."""
    out: list[str] = []
    for style in styles_for(day):
        if style == "quarter" and latest_new is not None:
            floor = {"lead": 11, "near": 11, "six": 0, "eve": 18}[kind]
            out += quarter_candidates(latest_new, floor)
        elif style == "hourly":
            out += old
    return out


# --------------------------------------------------------------------------- the plan


def schedule(tidy: Path, today: date | None = None) -> pd.DataFrame:
    """Regular-season games of seasons 2026 and 2027: season, Eastern day, tip (ET), days up
    to today only. Reads games.parquet's tip, season and season type, nothing else."""
    today = today or today_et()
    g = pd.read_parquet(tidy / "games.parquet", columns=["tip_utc", "season", "season_type"])
    g = g[(g.season_type == 2) & g.season.isin(SEASONS_NEW)]
    tip = g.tip_utc.dt.tz_convert(ih.ET)
    out = pd.DataFrame({"season": g.season.to_numpy(), "day": tip.dt.date.to_numpy(),
                        "tip_et": tip.to_numpy()}).drop_duplicates()  # fmt: skip
    out = out[out.day <= today]
    return out.sort_values(["day", "tip_et"]).reset_index(drop=True)


def _et(day: date, hour: int, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hour:02d}:{minute:02d}").tz_localize(ih.ET)


def plan_all(days: pd.DataFrame, seasons=SEASONS_NEW, today: date | None = None) -> list[dict]:
    """Slots: {season, kind, day (report day), cut (the latest printed time the slot accepts,
    ET), cands}, injhist's rules with both names.
    lead: report day = day before a game day, latest printed at or before 5:30 PM ET.
    near: per distinct tip, the latest printed at least 30 minutes before it (same day).
    six: per distinct tip, the latest printed at least 6 hours before it (same day).
    eve: report day = day before a game day, the latest printed by 11:59 PM ET."""
    today = today or today_et()
    if "tip_et" not in days:
        days = days.assign(tip_et=pd.NaT)
    seen, out = set(), []

    def add(season, kind, day, key, cut, cands):
        if key in seen or not cands:
            return
        seen.add(key)
        out.append({"season": int(season), "kind": kind, "day": day, "cut": cut, "cands": cands})

    for season, day, tip in zip(days.season, days.day, days.tip_et, strict=True):
        guard_season(season)
        if season not in seasons:
            continue
        guard_day(day, today)
        prev = day - timedelta(days=1)
        guard_day(prev, today)
        add(season, "lead", prev, ("lead", prev), _et(prev, 17, 30),
            candidates("lead", prev, _et(prev, 17, 30) - NEW_LAG,
                       [ih.stamp(prev, h) for h in ih.LEAD_HOURS]))  # fmt: skip
        add(season, "eve", prev, ("eve", prev), _et(prev, 23, 59),
            candidates("eve", prev, _et(prev, 23, 59) - NEW_LAG,
                       [ih.stamp(prev, h) for h in ih.EVE_HOURS]))  # fmt: skip
        if pd.isna(tip):
            continue
        tip = pd.Timestamp(tip)
        nh = ih.near_hours(season, tip)
        if nh:
            lat = tip - ih.NEAR_GAP - NEW_LAG
            if lat.date() == day:
                add(season, "near", day, ("near", day, nh[0], lat.floor("15min")), lat,
                    candidates("near", day, lat, [ih.stamp(day, h) for h in nh]))  # fmt: skip
        sh = ih.six_hours(tip)
        if sh:
            lat = tip - ih.SIX_GAP - NEW_LAG
            if lat.date() == day:
                add(season, "six", day, ("six", day, sh[0], lat.floor("15min")), lat,
                    candidates("six", day, lat, [ih.stamp(day, h) for h in sh]))  # fmt: skip
    out.sort(key=lambda s: (s["day"], KINDS.index(s["kind"])))
    return out


# --------------------------------------------------------------------------- the pull


class GamedayFetcher(ih.Fetcher):
    """injhist.Fetcher with this module's guards: seasons 2026 and 2027 (days from 2025-07-01),
    never after today, one host. persist_missing=False (live use) does not remember a 403:
    a report not published yet may exist a minute later."""

    def __init__(self, raw: Path, also: list[Path] | None = None, persist_missing: bool = True):
        super().__init__(raw, also)
        self.persist_missing = persist_missing

    def _get(self, url: str, method: str = "GET") -> tuple[int, bytes]:
        return super()._get(guard_url(url), method)

    def record(self, s: str, status: int, n: int) -> None:
        if status == 200 or self.persist_missing:
            super().record(s, status, n)  # also remembers a 403 in self.missing

    def fetch(self, s: str) -> str:
        """'have', 'missing' or 'got'; raises RuntimeError to stop the pull."""
        guard_day(ih.parse_stamp(s).date())
        if self.path(s).exists() or any((d / self.path(s).name).exists() for d in self.also):
            return "have"
        if s in self.missing:
            return "missing"
        url = f"https://{HOST}{URL_PATH.format(stamp=s)}"
        for attempt in range(4):
            status, body = self._get(url)
            if status == 200 and body[:4] == b"%PDF":
                self.path(s).write_bytes(body)
                self.record(s, 200, len(body))
                self.run_403 = 0
                return "got"
            if status in (403, 404):
                self.record(s, status, 0)
                self.run_403 += 1
                if self.run_403 % 25 == 0:
                    ok, _ = self._get(f"https://{HOST}{URL_PATH.format(stamp=ih.KNOWN_GOOD)}",
                                      method="HEAD")  # fmt: skip
                    if ok != 200:
                        raise RuntimeError(f"{self.run_403} 403s in a row and the known-good "
                                           f"report answers {ok}: stopping (blocked?)")  # fmt: skip
                return "missing"
            if status == 429:
                raise RuntimeError("429 Too Many Requests: stopping")
            time.sleep(5 * 3**attempt)
        raise RuntimeError(f"{s}: no answer after 4 tries: stopping")


def folders(data: Path) -> dict[str, Path]:
    return {k: data / NEW_DIR / k for k in ("last", "six", "eve")}


def other_dirs(data: Path, own: str) -> list[Path]:
    return [d for k, d in folders(data).items() if k != own] + [data / NEW_DIR / "live"] + [
        data / d for d in OLD_DIRS]  # fmt: skip


def _missing_set(d: Path) -> set[str]:
    p = d / "index.csv"
    if not p.exists():
        return set()
    ix = pd.read_csv(p, dtype=str)
    return set(ix.stamp[ix.status != "200"])


def slot_state(slot: dict, data: Path) -> tuple[str, str | None]:
    """('have', stamp) if a candidate file is on disk in any folder, ('none', None) if every
    candidate is recorded missing, else ('todo', None)."""
    own = folders(data)[FOLDER[slot["kind"]]]
    dirs = [own, *other_dirs(data, FOLDER[slot["kind"]])]
    miss = _missing_set(own)
    for s in slot["cands"]:
        if any((d / f"Injury-Report_{s}.pdf").exists() for d in dirs):
            return "have", s
    if all(s in miss for s in slot["cands"]):
        return "none", None
    return "todo", None


def dry_run(slots: list[dict], data: Path) -> pd.DataFrame:
    rows = []
    for (season, kind), grp in pd.DataFrame(slots).groupby(["season", "kind"]):
        st = [slot_state(s, data) for s in grp.to_dict("records")]
        todo = [s for s, (k, _) in zip(grp.to_dict("records"), st, strict=True) if k == "todo"]
        miss_known = _missing_set(folders(data)[FOLDER[kind]])
        reqs_min = len(todo)
        reqs_max = sum(len([c for c in s["cands"] if c not in miss_known]) for s in todo)
        rows.append({"season": season, "kind": kind, "slots": len(grp),
                     "on disk": sum(k == "have" for k, _ in st),
                     "recorded missing": sum(k == "none" for k, _ in st),
                     "to fetch": len(todo), "requests, all first tries hit": reqs_min,
                     "requests, worst case": reqs_max})  # fmt: skip
    return pd.DataFrame(rows)


def minutes(requests: int) -> float:
    return requests * ih.PAUSE / 60


def due(slots: list[dict], now: pd.Timestamp) -> list[dict]:
    """The slots whose cut is at least DUE_AFTER behind `now`. A slot asked for earlier would
    get a 403 for a report not printed yet, and the pull remembers a 403 for good."""
    return [s for s in slots if s["cut"] + DUE_AFTER <= now]


def pull(tidy: Path, data: Path, seasons=SEASONS_NEW, limit: int | None = None,
         dry: bool = False, today: date | None = None, now: pd.Timestamp | None = None,
         quiet: bool = False) -> dict:  # fmt: skip
    today = today or today_et()
    now = now_et() if now is None else now
    for s in seasons:
        guard_season(s)
    planned = plan_all(schedule(tidy, today), seasons, today)
    slots = due(planned, now)
    if dry:
        d = dry_run(slots, data)
        print(d.to_string(index=False))
        by = d.groupby("season")[["requests, all first tries hit", "requests, worst case"]].sum()
        by["minutes (first tries)"] = (by.iloc[:, 0] * ih.PAUSE / 60).round(1)
        by["minutes (worst case)"] = (by.iloc[:, 1] * ih.PAUSE / 60).round(1)
        print(by.to_string())
        tot = by.iloc[:, :2].sum()
        print(
            f"total: {int(tot.iloc[0])} to {int(tot.iloc[1])} requests, "
            f"{minutes(int(tot.iloc[0])):.0f} to {minutes(int(tot.iloc[1])):.0f} minutes"
        )
        return {"table": d}
    fet = {k: GamedayFetcher(d, other_dirs(data, k)) for k, d in folders(data).items()}
    t0 = time.time()
    counts = {"have": 0, "got": 0, "missing": 0, "none for the slot": 0}
    done = 0
    for slot in slots:
        f = fet[FOLDER[slot["kind"]]]
        found = False
        for s in slot["cands"]:
            r = f.fetch(s)
            if r in ("have", "got"):
                counts[r] += 1
                found = True
                break
            counts["missing"] += 1
        if not found:
            counts["none for the slot"] += 1
        done += 1
        if done % 100 == 0 and not quiet:
            n = sum(x.requests for x in fet.values())
            print(f"[{time.time() - t0:6.0f} s] {done}/{len(slots)} slots, {n} requests, "
                  f"{counts}", flush=True)  # fmt: skip
        if limit is not None and sum(x.requests for x in fet.values()) >= limit:
            break
    out = {"slots": len(slots), "slots not due yet": len(planned) - len(slots),
           "slots visited": done,
           "requests this run": sum(x.requests for x in fet.values()), **counts,
           "seconds": round(time.time() - t0, 1)}  # fmt: skip
    if not quiet:
        print(json.dumps(out))
    return out


# --------------------------------------------------------------------------- parse and match

VIEW_FILES = (
    "injhist_reports.parquet",
    "injhist_matched.parquet",
    "injhist_parse_notes.csv",
    "injhist_report_index.parquet",
    "injhist_match_rates.csv",
    "injhist_unmatched.csv",
)


def default_sources(data: Path) -> list[Path]:
    return [data / d for d in OLD_DIRS] + [d for d in folders(data).values()]


def stamp_of(path: Path) -> str:
    m = STAMP_RE.search(path.name)
    if not m:
        raise ValueError(f"not a report file name: {path.name}")
    return m.group(1)


def guard_view_stamp(s: str, today: date | None = None) -> date:
    d = ih.parse_stamp(s).date()
    if d > (today or today_et()):
        raise NotAllowed(f"{s} is after today")
    if d < date(2020, 12, 1):
        raise NotAllowed(f"{s} is before the 2020-21 archive")
    return d


def build_raw_view(view: Path, sources: list[Path]) -> int:
    """Symlinks to every PDF of the source folders (the first folder holding a name wins). A
    link whose target is gone (a view copied from another machine) is made again."""
    raw = view / "raw_view"
    raw.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in sources:
        for f in sorted(src.glob("Injury-Report_*.pdf")):
            link = raw / f.name
            if link.exists():
                continue
            if link.is_symlink():
                link.unlink()
            link.symlink_to(f.resolve())
            n += 1
    return n


def _parse_one(path: str):
    try:
        return ih.parse_pdf(Path(path), check=False)
    except Exception as e:  # noqa: BLE001 - one bad file is counted, not fatal
        return None, {"stamp": Path(path).stem.removeprefix("Injury-Report_"), "error": repr(e)}


def _atomic(path: Path, write) -> None:
    """write(tmp) then rename: a reader never sees a half-written view file."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _parse_files(files: list[Path], workers: int) -> list:
    from concurrent.futures import ProcessPoolExecutor

    if len(files) <= 2 or workers <= 1:
        return [_parse_one(str(f)) for f in files]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_parse_one, [str(f) for f in files], chunksize=8))


def _read_before(view: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The view's report rows and parse notes as stored, or None if either is not there."""
    rp, npth = view / "injhist_reports.parquet", view / "injhist_parse_notes.csv"
    if not (rp.exists() and npth.exists()):
        return None
    notes = pd.read_csv(npth, dtype={"stamp": str, "layout": str, "title time": str})
    return pd.read_parquet(rp), notes


def parse(view: Path, sources: list[Path], workers: int = 6, today: date | None = None,
          only_new: bool = False) -> dict:  # fmt: skip
    """raw_view of links, then every file parsed into the view's injhist_reports.parquet,
    injhist_parse_notes.csv and injhist_report_index.parquet (names and columns as injhist).
    only_new: the files already in the view's notes without an error are not read again; their
    rows are kept as stored and the new files' rows are put in file-name order with them, so the
    result is the same as a parse of everything. With nothing new no file is written."""
    view.mkdir(parents=True, exist_ok=True)
    linked = build_raw_view(view, sources)
    files = sorted((view / "raw_view").glob("Injury-Report_*.pdf"))
    for f in files:
        guard_view_stamp(stamp_of(f), today)
    t0 = time.time()
    before = _read_before(view) if only_new else None
    if before is None:
        todo = files
    else:
        old_df, old_notes = before
        bad = old_notes.stamp[old_notes.error.notna()] if "error" in old_notes else []
        done = set(old_notes.stamp) - set(bad)
        todo = [f for f in files if stamp_of(f) not in done]
        if not todo:
            out = {"links added": linked, "files": len(files), "files read this run": 0,
                   "rows": len(old_df), "seconds": round(time.time() - t0, 1)}  # fmt: skip
            print(json.dumps(out, indent=1))
            return out
    res = _parse_files(todo, workers)
    frames = [d for d, _ in res if d is not None and len(d)]
    notes = pd.DataFrame([n for _, n in res])
    df = ih.tidy_report_rows(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()
    if before is not None:
        order = {stamp_of(f): i for i, f in enumerate(files)}
        redo = {stamp_of(f) for f in todo}
        notes = pd.concat([old_notes[~old_notes.stamp.isin(redo)], notes], ignore_index=True)
        notes = notes[notes.stamp.isin(order)]
        notes = notes.iloc[notes.stamp.map(order).argsort(kind="stable")].reset_index(drop=True)
        df = pd.concat([old_df[~old_df.report_stamp.isin(redo)], df], ignore_index=True)
        df = df[df.report_stamp.isin(order)]
        df = df.iloc[df.report_stamp.map(order).argsort(kind="stable")].reset_index(drop=True)
    _atomic(view / "injhist_reports.parquet", lambda p: df.to_parquet(p, index=False))
    _atomic(view / "injhist_parse_notes.csv", lambda p: notes.to_csv(p, index=False))
    ok = notes[notes["title time"].notna()] if "title time" in notes else notes.iloc[:0]
    index = pd.DataFrame({"stamp": ok.stamp.to_numpy(),
                          "report_ts_et": pd.to_datetime(ok["title time"].to_numpy(),
                                                         utc=True).tz_convert(ih.ET),
                          "rows": ok.rows.to_numpy(), "pages": ok.pages.to_numpy()})  # fmt: skip
    index["report_ts_utc"] = index.report_ts_et.dt.tz_convert("UTC")
    _atomic(view / "injhist_report_index.parquet", lambda p: index.to_parquet(p, index=False))
    new_bad = [n["stamp"] for _, n in res if "error" in n]
    out = {"links added": linked, "files": len(files), "files read this run": len(todo),
           "files read this run with an error": len(new_bad),
           "files with an error": int(notes["error"].notna().sum()) if "error" in notes else 0,
           "files with no rows": int((notes.get("rows", pd.Series(dtype=float)) == 0).sum()),
           "rows": len(df), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    if len(df):
        out["rows with no game date"] = int(df.game_date.isna().sum())
    print(json.dumps(out, indent=1))
    return out


def name_pool_all(tidy: Path, before: pd.Timestamp | None = None) -> pd.DataFrame:
    """injhist.name_pool without its season cap: every (season, team, key, pid) in the box
    scores of games.parquet (names only; no outcome is used). before: only games tipping before
    this moment (the live forecast passes the start of its as-of day, so the box score of a game
    on or after that day cannot reach the pool)."""
    b = pd.read_parquet(
        tidy / "box_scores.parquet",
        columns=["espn_game_id", "espn_player_id", "player_name", "team"],
    )
    g = pd.read_parquet(tidy / "games.parquet", columns=["espn_game_id", "season", "tip_utc"])
    if before is not None:
        g = g[g.tip_utc < before]
    g = g[["espn_game_id", "season"]]
    b = b.astype({"espn_game_id": str, "espn_player_id": str})
    b = b.merge(g.astype({"espn_game_id": str}), on="espn_game_id")
    b["key"] = [ih.name_key(n) for n in b.player_name]
    return (b.groupby(["season", "team", "key", "espn_player_id"]).size()
            .rename("n").reset_index().rename(columns={"espn_player_id": "pid"}))  # fmt: skip


def game_ids_all(tidy: Path) -> pd.DataFrame:
    """injhist.game_ids without the 2025-06-30 cut: (game_date, team, espn_game_id)."""
    g = pd.read_parquet(
        tidy / "games.parquet",
        columns=["espn_game_id", "tip_utc", "season", "home_team", "away_team"],
    )
    g = g.astype({"espn_game_id": str})
    g["game_date"] = g.tip_utc.dt.tz_convert(ih.ET).dt.tz_localize(None).dt.normalize()
    long = pd.concat([g.assign(team=g.home_team), g.assign(team=g.away_team)])
    return long[["game_date", "team", "espn_game_id"]].drop_duplicates(["game_date", "team"])


def match(tidy: Path, view: Path, quiet: bool = False) -> dict:
    rep = pd.read_parquet(view / "injhist_reports.parquet")
    rep = rep[rep.game_date.notna()].copy()
    rep["season"] = ih.season_of(rep.game_date)
    pool = name_pool_all(tidy)
    players = rep[rep.player_name != ""]
    m = ih.match_names(players, pool)
    nys = rep[rep.player_name == ""].assign(key="", pid=None, match_how="")
    out = pd.concat([m, nys], ignore_index=True)
    out = out.merge(game_ids_all(tidy), on=["game_date", "team"], how="left")
    _atomic(view / "injhist_matched.parquet", lambda p: out.to_parquet(p, index=False))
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
    _atomic(view / "injhist_match_rates.csv", lambda p: rates.to_csv(p, index=False))
    un = (pl[pl.match_how == "unmatched"].groupby(["player_name", "reason_cat"]).size()
          .sort_values(ascending=False).rename("rows").reset_index())  # fmt: skip
    _atomic(view / "injhist_unmatched.csv", lambda p: un.to_csv(p, index=False))
    if not quiet:
        print(rates.to_string(index=False))
        print("top unmatched:\n" + un.head(30).to_string(index=False))
    return {"rates": rates, "unmatched": un}


# --------------------------------------------------------------------------- nightly refresh


def refresh(tidy: Path, data: Path, view: Path, workers: int = 6, today: date | None = None,
            now: pd.Timestamp | None = None, sources: list[Path] | None = None
            ) -> dict:  # fmt: skip
    """The nightly step: pull the due slots not yet filled, parse only the files the view has
    not read, match in full. A pull that stops (no answer, 429, blocked) is recorded and the
    parse and match still run on what is on disk. Returns a summary; "ok" is False if the pull
    stopped or a file read this run did not parse."""
    t0 = time.time()
    out: dict = {"ok": True, "problems": []}
    try:
        out["pull"] = pull(tidy, data, today=today, now=now, quiet=True)
    except RuntimeError as e:
        out["pull"] = {"stopped": str(e)}
        out["problems"].append(f"pull stopped: {e}")
    p = parse(view, sources or default_sources(data), workers, today, only_new=True)
    out["parse"] = p
    if p.get("files read this run with an error"):
        out["problems"].append(f"{p['files read this run with an error']} new files did not parse")
    # always: a new box score can give a name to rows that had none (a player's first game)
    rates = match(tidy, view, quiet=True)["rates"]
    new = rates[rates.season.isin(SEASONS_NEW)]
    out["match"] = {int(r.season): float(r["rows matched"]) for _, r in new.iterrows()}
    ix = pd.read_parquet(view / "injhist_report_index.parquet", columns=["report_ts_et"])
    out["newest report in the view"] = str(ix.report_ts_et.max())
    out["ok"] = not out["problems"]
    out["seconds"] = round(time.time() - t0, 1)
    return out


# --------------------------------------------------------------------------- check


def check(tidy: Path, data: Path, view: Path, today: date | None = None) -> pd.DataFrame:
    """Per season and kind: slots planned, slots with a file on disk, slots with no report
    (every candidate recorded missing), slots not yet tried, and parse errors (files that fill
    a slot and failed to parse; from the view's injhist_parse_notes.csv, if built)."""
    slots = plan_all(schedule(tidy, today), SEASONS_NEW, today)
    notes = view / "injhist_parse_notes.csv"
    bad = set()
    have_notes = notes.exists()
    if have_notes:
        n = pd.read_csv(notes, dtype=str)
        if "error" in n:
            bad = set(n.stamp[n.error.notna()])
    rows = {}
    for sl in slots:
        k, s = slot_state(sl, data)
        r = rows.setdefault((sl["season"], sl["kind"]), {"slots": 0, "files on disk": 0,
                                                         "slots with no report": 0,
                                                         "not yet tried": 0,
                                                         "parse errors": 0})  # fmt: skip
        r["slots"] += 1
        r["files on disk"] += k == "have"
        r["slots with no report"] += k == "none"
        r["not yet tried"] += k == "todo"
        r["parse errors"] += int(k == "have" and s in bad)
    out = pd.DataFrame(rows).T.rename_axis(["season", "kind"]).reset_index()
    if not have_notes:
        out["parse errors"] = "view not built"
    return out


# --------------------------------------------------------------------------- live


def live_candidates(now: pd.Timestamp, tries: int = LIVE_TRIES) -> list[str]:
    """Quarter-hour stamps at or before `now`, latest first (crossing midnight if need be)."""
    t = now.floor("15min")
    return [stamp_quarter(t - pd.Timedelta(minutes=15 * i)) for i in range(tries)]


def find_file(s: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        p = d / f"Injury-Report_{s}.pdf"
        if p.exists():
            return p
    return None


def latest_report(now: pd.Timestamp | None = None, data: Path = Path("data"),
                  fetcher: GamedayFetcher | None = None, tries: int = LIVE_TRIES
                  ) -> tuple[pd.DataFrame | None, str | None]:  # fmt: skip
    """The most recent report at or before `now` (default: now, ET): quarter-hour stamps tried
    latest first, at most `tries` requests (a file on disk costs none). Downloaded into
    <data>/injury_reports_nba_new/live/. Returns (rows as in injhist_reports, stamp), or
    (None, None) if none of the stamps exists. Not-yet-published stamps are not remembered."""
    now = now_et() if now is None else now
    guard_day(now.date())
    live = data / NEW_DIR / "live"
    f = fetcher or GamedayFetcher(live, other_dirs(data, "live"), persist_missing=False)
    for s in live_candidates(now, tries):
        if f.fetch(s) in ("have", "got"):
            path = find_file(s, [live, *other_dirs(data, "live")])
            df, _ = ih.parse_pdf(path, check=False)
            return ih.tidy_report_rows(df), s
    return None, None


def describe_latest(df: pd.DataFrame | None, s: str | None) -> str:
    if df is None:
        return "no report found among the latest stamps"
    ts = df.report_ts_et.iloc[0] if len(df) else None
    by = df.status.value_counts().to_dict()
    return (f"stamp {s}; printed {ts}; {len(df)} rows; {df.team.nunique()} teams; "
            f"by status {by}")  # fmt: skip


# --------------------------------------------------------------------------- command line


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["pull", "parse", "match", "check", "latest", "refresh"])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument(
        "--view-dir", type=Path, default=None, help="default: data/gameday/reports_view"
    )
    ap.add_argument("--season", type=int, action="append", help="2026 or 2027 (default both)")
    ap.add_argument("--limit", type=int, help="stop after this many requests")
    ap.add_argument("--dry-run", action="store_true", help="count requests, make none")
    ap.add_argument(
        "--source",
        type=Path,
        action="append",
        help="parse: a PDF folder (repeatable; default: old three and new three)",
    )
    ap.add_argument("--workers", type=int, default=6)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    view = a.view_dir or a.data_dir / VIEW_DIR
    if a.cmd == "pull":
        pull(a.tidy_dir, a.data_dir, tuple(a.season or SEASONS_NEW), a.limit, a.dry_run)
    elif a.cmd == "parse":
        parse(view, a.source or default_sources(a.data_dir), a.workers)
    elif a.cmd == "match":
        match(a.tidy_dir, view)
    elif a.cmd == "check":
        print(check(a.tidy_dir, a.data_dir, view).to_string(index=False))
    elif a.cmd == "refresh":
        r = refresh(a.tidy_dir, a.data_dir, view, a.workers, sources=a.source)
        print(json.dumps(r, indent=1))
        for line in r["problems"]:
            print(f"FAIL: {line}")
        return 0 if r["ok"] else 1
    else:
        df, s = latest_report(data=a.data_dir)
        print(describe_latest(df, s))
        return 0 if df is not None else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
