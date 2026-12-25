"""Daily health check of the Mini's jobs (plan_autopilot.md, item 1).

Reads the status files, the manifest's tail, the logs and `launchctl print`; makes no network
request and changes nothing except its own output folder (`<data-dir>/health`). Base
dependencies only: the standard library, and pandas (imported only when needed) to read the
tip times in `gameday_live/schedule.parquet`.

Output: `status.json` (run time, overall status, one record per check) and `status.txt` (one
line, or the FAIL and WARN lines). `relay` in status.json is true when there is a FAIL or WARN,
or on a Monday morning's run (one line saying all checks passed), so the agent that relays it
(Earnest) sends status.txt only when `relay` is true. Exit 0 when healthy (WARN is not a
failure), 1 with FAIL lines.

Run from the repo root on the Mini (the plist does):

    uv run python -m nbaprops.health                       # reads data/, writes data/health/
    uv run python -m nbaprops.health --data-dir data/mini --no-launchctl --no-write \\
        --now 2026-12-23T12:35:00Z                          # dry run on the laptop's copy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------------------
# The table: every check, what it reads, its rule and its threshold. The code below reads
# its thresholds from here; change a number here and nowhere else.
# ---------------------------------------------------------------------------------------
HOURS_REFRESH = 26.0
SITE_WINDOW = ("13:25", "22:25")  # local; inside it the site must be built within HOURS_SITE
HOURS_SITE = 3.0
# "since 06:00 today" is asked for from 06:15 local (the 06:00 build publishes within a minute)
SITE_MORNING_GRACE_HOURS = 0.25
SITE_MORNING = "06:00"
MINUTES_WATCH = 20.0
MINUTES_CAPTURE = 20.0
MINUTES_LIVE_CLOSE = 15.0  # a [live] snapshot this recent means a game is in progress now
SHADOW_WINDOW_START = "12:00"  # yesterday noon, local
SHADOW_COVERAGE = 0.5  # WARN when the passes handled less than this share of live snapshots
CREDITS_FLOOR = 2000  # the capture's own floor (budget.MONTHLY_FLOOR): FAIL below
CREDITS_WARN = 3000
DISK_FAIL_GB = 20.0
DISK_WARN_GB = 40.0

# (name, reads, rule, threshold)
CHECKS: list[tuple[str, str, str, str]] = [
    (
        "refresh",
        "tidy_long/refresh_info.json",
        "run_at_utc within the limit; status OK; no fail_reasons",
        f"{HOURS_REFRESH:g} hours",
    ),
    (
        "daily_forecast",
        "site_build/forecast_info.json",
        "as_of is today (US Eastern); stale false; warnings listed (WARN)",
        "as_of == today ET",
    ),
    (
        "site_build",
        "site_build/site_info.json",
        "built_utc recent: within the limit between the site window's bounds, else since 06:00 "
        "(asked from 06:15 local, before that since yesterday 06:00); warnings listed (WARN), "
        "except the unused game-day forecast on a day `prepare` found no game",
        f"{HOURS_SITE:g} hours in {SITE_WINDOW[0]}-{SITE_WINDOW[1]} local",
    ),
    (
        "gameday_prepare",
        "gameday_live/prepared.json, reports_refresh.json",
        "prepared.as_of is today ET; reports_refresh ok true with no problems",
        "as_of == today ET",
    ),
    (
        "gameday_watch",
        "gameday_live/gameday_last_run.json, logs/gamedaywatch.log, schedule.parquet",
        "newest of last run and log within the limit, or every game of today has tipped (watch "
        "writes nothing after the last tip) and it wrote within the limit of that tip; last run "
        "status OK",
        f"{MINUTES_WATCH:g} minutes",
    ),
    (
        "capture_row",
        "manifest.csv (tail)",
        "newest odds_api row within the limit",
        f"{MINUTES_CAPTURE:g} minutes",
    ),
    (
        "source_odds_api_live",
        "manifest.csv (tail)",
        "newest odds_api_live row within the limit while a game is in progress (a [live] "
        "espn_live snapshot in the last 15 minutes); otherwise not asked",
        f"{MINUTES_CAPTURE:g} minutes",
    ),
    (
        "source_espn_injuries",
        "manifest.csv (tail), logs/injuries.log",
        "newest espn_injuries row (stored or 'unchanged') and the log within the limit",
        "35 minutes",
    ),
    (
        "source_espn_live",
        "manifest.csv (tail), logs/livegame.log",
        "log within the limit (a body is stored only during games); newest row age reported",
        "15 minutes",
    ),
    (
        "source_espn_startfive",
        "manifest.csv (tail), logs/startfive.log",
        "log within the limit (a body is stored only on a change); newest row age reported",
        "15 minutes",
    ),
    (
        "ingame_shadow",
        "manifest.csv (tail), ingame_shadow/passes.jsonl, state.json",
        "FAIL when [live] snapshots were stored since yesterday noon and no pass was made; "
        "WARN when the passes handled under half the snapshots (a pass handles one snapshot "
        "for each game in progress)",
        f"coverage {SHADOW_COVERAGE:g}",
    ),
    (
        "odds_credits",
        "logs/capture.log",
        "the last 'remaining on plan N' line: FAIL below the floor, WARN below the warn level",
        f"floor {CREDITS_FLOOR}, warn {CREDITS_WARN}",
    ),
    (
        "disk_free",
        "shutil.disk_usage(data dir)",
        "free space: FAIL below the first number, WARN below the second",
        f"{DISK_FAIL_GB:g} GB, {DISK_WARN_GB:g} GB",
    ),
    (
        "logs_recent",
        "logs/*.log (one per active job)",
        "each log's last write within its limit (WARN; gamedaywatch is not asked once every "
        "game has tipped); 'failures: N' above 0 in the last run of a log (WARN)",
        "per log, see LOG_LIMITS",
    ),
    (
        "launchd",
        "launchctl print gui/<uid>/<label>",
        "each expected label is loaded (FAIL) and its last exit code is 0 (FAIL; WARN for the "
        "jobs in EXIT_CODE_WARN, which exit 1 on one failed request and run again in minutes); "
        "skipped with --no-launchctl, without launchctl, or when none of the labels is loaded "
        "(not the Mini)",
        "labels in EXPECTED_LOADED",
    ),
]

# log file -> (limit in minutes). Jobs that run every 5 or 15 minutes; one nightly each.
LOG_LIMITS: dict[str, float] = {
    "capture": 20,
    "live": 15,
    "injuries": 35,
    "livegame": 15,
    "startfive": 15,
    "gamedaywatch": 20,
    "refresh": HOURS_REFRESH * 60,
    "daily": HOURS_REFRESH * 60,
    "gameday": HOURS_REFRESH * 60,
}

PREFIX = "com.merritt.nba-props."
# Loaded on the Mini. Not expected: weeksheet (not installed by design), pull (laptop only).
EXPECTED_LOADED = [
    "capture",
    "live",
    "injuries",
    "livegame",
    "refresh",
    "daily",
    "gameday",
    "gamedaywatch",
    "site",
    "ingameshadow",
    "startfive",
    "health",
]
# Jobs whose own last exit code is not read (health exits 1 on a FAIL by design).
EXIT_CODE_NOT_READ = {"health"}
# Jobs that run every 5 to 30 minutes and exit 1 when one request of a run failed (capture did
# in 27 of 2,288 runs from 2026-11-28 to 2026-12-23). A non-zero last exit code is a WARN for
# these; whether they are alive is what the row and log checks are for.
EXIT_CODE_WARN = {"capture", "live", "injuries", "livegame", "startfive"}

OK, WARN, FAIL = "OK", "WARN", "FAIL"


@dataclass
class Check:
    name: str
    level: str
    value: str
    rule: str
    message: str

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "level": self.level,
            "value": self.value,
            "rule": self.rule,
            "message": self.message,
        }


RULES = {name: rule for name, _reads, rule, _thr in CHECKS}
THRESHOLDS = {name: thr for name, _reads, _rule, thr in CHECKS}


def _mk(name: str, level: str, value: str, message: str) -> Check:
    return Check(name, level, value, RULES[name], message)


# ---------------------------------------------------------------------------------------
# Small readers
# ---------------------------------------------------------------------------------------
def parse_time(text) -> datetime | None:
    """A timestamp as aware UTC. Accepts ISO strings, '2026-12-23 12:07 UTC', trailing Z."""
    if not text:
        return None
    s = str(text).strip()
    if s.endswith("UTC"):
        s = s[:-3].strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def read_json(path: Path):
    """(object, None) or (None, plain reason)."""
    if not path.exists():
        return None, f"file missing: {path}"
    try:
        return json.loads(path.read_text()), None
    except (OSError, ValueError) as exc:
        return None, f"cannot read {path}: {exc}"


def tail_text(path: Path, nbytes: int) -> str | None:
    if not path.exists():
        return None
    size = path.stat().st_size
    with open(path, "rb") as fh:
        fh.seek(max(0, size - nbytes))
        data = fh.read()
    text = data.decode("utf-8", errors="replace")
    if size > nbytes:
        text = text.split("\n", 1)[-1]  # the first line may be cut
    return text


def mtime_utc(path: Path) -> datetime | None:
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def age_text(delta: timedelta) -> str:
    m = delta.total_seconds() / 60
    if m < 90:
        return f"{m:.0f} min"
    return f"{m / 60:.1f} h"


def local_at(now: datetime, hhmm: str) -> datetime:
    h, m = (int(x) for x in hhmm.split(":"))
    return now.astimezone(ET).replace(hour=h, minute=m, second=0, microsecond=0)


def manifest_rows_since(path: Path, since: datetime) -> tuple[list[dict] | None, str | None]:
    """Manifest rows at or after `since`, reading only the tail (doubling until it reaches
    back far enough or covers the whole file)."""
    if not path.exists():
        return None, f"file missing: {path}"
    size = path.stat().st_size
    nbytes = 1 << 20
    while True:
        text = tail_text(path, nbytes)
        lines = text.splitlines() if text else []
        rows = []
        for rec in csv.reader(lines):
            if len(rec) < 6:
                continue
            rows.append(
                {
                    "source": rec[0],
                    "fetched_at": rec[1],
                    "status": rec[2],
                    "request": rec[5],
                    "t": parse_time(rec[1]),
                }
            )
        rows = [r for r in rows if r["t"] is not None]
        reaches_back = bool(rows) and min(r["t"] for r in rows) <= since
        if reaches_back or nbytes >= size:
            return [r for r in rows if r["t"] >= since], None
        nbytes *= 4


# ---------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------
def check_refresh(data: Path, now: datetime) -> Check:
    d, why = read_json(data / "tidy_long" / "refresh_info.json")
    if d is None:
        return _mk("refresh", FAIL, "missing", why)
    t = parse_time(d.get("run_at_utc"))
    if t is None:
        return _mk("refresh", FAIL, "no run_at_utc", "refresh_info.json has no readable run_at_utc")
    age = now - t
    status = d.get("status")
    reasons = d.get("fail_reasons") or []
    value = f"{status}, {age_text(age)} ago, newest day {d.get('newest_finished_day')}"
    if age > timedelta(hours=HOURS_REFRESH):
        return _mk("refresh", FAIL, value, f"the refresh last ran {age_text(age)} ago")
    if status != "OK" or reasons:
        return _mk(
            "refresh", FAIL, value, f"status {status}; fail_reasons: {'; '.join(map(str, reasons))}"
        )
    return _mk("refresh", OK, value, "ran and passed its own checks")


def check_daily_forecast(data: Path, now: datetime) -> Check:
    d, why = read_json(data / "site_build" / "forecast_info.json")
    if d is None:
        return _mk("daily_forecast", FAIL, "missing", why)
    today = str(now.astimezone(ET).date())
    as_of = d.get("as_of")
    stale = d.get("stale")
    warnings = d.get("warnings") or []
    value = f"as_of {as_of}, stale {stale}, {len(warnings)} warnings"
    if as_of != today:
        return _mk("daily_forecast", FAIL, value, f"forecast as_of {as_of}, today (ET) is {today}")
    if stale:
        reasons = (d.get("freshness") or {}).get("reasons") or []
        return _mk(
            "daily_forecast", FAIL, value, f"forecast marked stale: {'; '.join(map(str, reasons))}"
        )
    if warnings:
        return _mk("daily_forecast", WARN, value, "warnings: " + "; ".join(map(str, warnings)))
    return _mk("daily_forecast", OK, value, "forecast is today's and not stale")


SITE_NO_GAMEDAY = "game-day forecast not used"  # the start of sitepage's warning


def no_game_today(data: Path, now: datetime) -> bool:
    """True when `prepare` ran for today (ET) and found no scheduled game."""
    p, _ = read_json(data / "gameday_live" / "prepared.json")
    return bool(p) and p.get("as_of") == str(now.astimezone(ET).date()) and p.get("games") == 0


def check_site(data: Path, now: datetime) -> Check:
    d, why = read_json(data / "site_build" / "site_info.json")
    if d is None:
        return _mk("site_build", FAIL, "missing", why)
    built = parse_time(d.get("built_utc") or d.get("now_utc"))
    if built is None:
        return _mk("site_build", FAIL, "no built_utc", "site_info.json has no readable built_utc")
    warnings = d.get("warnings") or []
    if no_game_today(data, now):
        # on a day with no game `prepare` makes no game-day forecast, so the page not using
        # one is expected and not a fault
        warnings = [w for w in warnings if not str(w).startswith(SITE_NO_GAMEDAY)]
    loc = now.astimezone(ET)
    lo, hi = local_at(now, SITE_WINDOW[0]), local_at(now, SITE_WINDOW[1])
    age = now - built
    value = f"built {age_text(age)} ago, {len(warnings)} warnings"
    if lo <= loc <= hi:
        if age > timedelta(hours=HOURS_SITE):
            return _mk(
                "site_build",
                FAIL,
                value,
                f"in the {SITE_WINDOW[0]}-{SITE_WINDOW[1]} window the site must be built "
                f"within {HOURS_SITE:g} h",
            )
    else:
        ref = local_at(now, SITE_MORNING)
        if loc < ref + timedelta(hours=SITE_MORNING_GRACE_HOURS):
            ref -= timedelta(days=1)
        if built < ref:
            return _mk("site_build", FAIL, value, f"not built since {ref:%Y-%m-%d %H:%M} local")
    if warnings:
        return _mk("site_build", WARN, value, "warnings: " + "; ".join(map(str, warnings)))
    return _mk("site_build", OK, value, "built in time")


def check_gameday_prepare(data: Path, now: datetime) -> Check:
    p, why = read_json(data / "gameday_live" / "prepared.json")
    if p is None:
        return _mk("gameday_prepare", FAIL, "missing", why)
    r, why2 = read_json(data / "gameday_live" / "reports_refresh.json")
    today = str(now.astimezone(ET).date())
    value = f"prepared as_of {p.get('as_of')}"
    if p.get("as_of") != today:
        return _mk(
            "gameday_prepare", FAIL, value, f"prepared for {p.get('as_of')}, today (ET) is {today}"
        )
    if r is None:
        return _mk("gameday_prepare", FAIL, value, why2)
    problems = r.get("problems") or []
    value += f", reports ok {r.get('ok')}"
    if r.get("ok") is not True or problems:
        return _mk(
            "gameday_prepare",
            FAIL,
            value,
            "reports refresh problems: " + "; ".join(map(str, problems))
            if problems
            else "reports refresh not ok",
        )
    return _mk("gameday_prepare", OK, value, "prepared today; reports refresh ok")


def last_tip_utc(data: Path) -> datetime | None:
    """The latest tip in the game-day schedule that `prepare` wrote, or None if unreadable."""
    path = data / "gameday_live" / "schedule.parquet"
    if not path.exists():
        return None
    try:
        import pandas as pd

        tips = pd.read_parquet(path, columns=["tip_utc"])["tip_utc"]
        if tips.empty:
            return None
        return parse_time(tips.max().isoformat())
    except Exception:
        return None


def watch_quiet_after_last_tip(data: Path, now: datetime, newest: datetime | None) -> bool:
    """True when watch has nothing left to do today: `prepare` ran for today, every game has
    tipped, and watch wrote within the limit of the last tip. From then until midnight (ET)
    it exits without writing a line, so its silence is not a fault."""
    p, _ = read_json(data / "gameday_live" / "prepared.json")
    if not p or p.get("as_of") != str(now.astimezone(ET).date()):
        return False
    tip = last_tip_utc(data)
    if tip is None or tip > now or newest is None:
        return False
    return newest >= tip - timedelta(minutes=MINUTES_WATCH)


def check_gameday_watch(data: Path, now: datetime) -> Check:
    d, why = read_json(data / "gameday_live" / "gameday_last_run.json")
    if d is None:
        return _mk("gameday_watch", FAIL, "missing", why)
    last = parse_time(d.get("run_at_utc"))
    log_t = mtime_utc(data / "logs" / "gamedaywatch.log")
    # watch rewrites its files only when something changed, so its log is the heartbeat
    newest = max([t for t in (last, log_t) if t is not None], default=None)
    if newest is None:
        return _mk(
            "gameday_watch", FAIL, "no time", "no run time in gameday_last_run.json and no log"
        )
    age = now - newest
    value = f"{d.get('status')}, newest run or log {age_text(age)} ago"
    quiet = False
    if age > timedelta(minutes=MINUTES_WATCH):
        quiet = watch_quiet_after_last_tip(data, now, newest)
        if not quiet:
            return _mk("gameday_watch", FAIL, value, f"watch has not run for {age_text(age)}")
    if d.get("status") != "OK":
        return _mk("gameday_watch", FAIL, value, f"last forecast status {d.get('status')}")
    if quiet:
        return _mk(
            "gameday_watch", OK, value, "every game has tipped; watch ran up to the last tip"
        )
    return _mk("gameday_watch", OK, value, "watch is running")


def newest_by_source(rows: list[dict]) -> dict[str, datetime]:
    out: dict[str, datetime] = {}
    for r in rows:
        if r["source"] not in out or r["t"] > out[r["source"]]:
            out[r["source"]] = r["t"]
    return out


def live_snapshot_times(rows: list[dict]) -> list[datetime]:
    return [
        r["t"]
        for r in rows
        if r["source"] == "espn_live"
        and r["request"].rstrip().endswith("[live]")
        and r["status"].startswith("200")
    ]


def _manifest(data: Path, now: datetime, days: float = 2.0):
    return manifest_rows_since(data / "manifest.csv", now - timedelta(days=days))


def check_capture_row(data: Path, now: datetime) -> Check:
    rows, why = _manifest(data, now)
    if rows is None:
        return _mk("capture_row", FAIL, "missing", why)
    t = newest_by_source(rows).get("odds_api")
    if t is None:
        return _mk(
            "capture_row",
            FAIL,
            "no odds_api row in 2 days",
            "no capture row in the manifest's last 2 days",
        )
    age = now - t
    value = f"newest odds_api row {age_text(age)} ago"
    if age > timedelta(minutes=MINUTES_CAPTURE):
        return _mk("capture_row", FAIL, value, f"the capture wrote nothing for {age_text(age)}")
    return _mk("capture_row", OK, value, "capture is writing")


def check_odds_live(data: Path, now: datetime) -> Check:
    rows, why = _manifest(data, now)
    if rows is None:
        return _mk("source_odds_api_live", FAIL, "missing", why)
    live = [
        t for t in live_snapshot_times(rows) if now - t <= timedelta(minutes=MINUTES_LIVE_CLOSE)
    ]
    t = newest_by_source(rows).get("odds_api_live")
    value = "newest odds_api_live row " + (f"{age_text(now - t)} ago" if t else "none in 2 days")
    if not live:
        return _mk("source_odds_api_live", OK, value, "no game in progress, nothing asked")
    if t is None or now - t > timedelta(minutes=MINUTES_CAPTURE):
        return _mk(
            "source_odds_api_live",
            FAIL,
            value,
            "a game is in progress and no in-play row was stored recently",
        )
    return _mk("source_odds_api_live", OK, value, "in-play rows are arriving")


def _log_check(
    name: str, source: str, logname: str, limit_min: float, data: Path, now: datetime, rows
) -> Check:
    t = newest_by_source(rows).get(source) if rows is not None else None
    row_txt = f"newest row {age_text(now - t)} ago" if t else "no row in 2 days"
    log_t = mtime_utc(data / "logs" / f"{logname}.log")
    if log_t is None:
        return _mk(name, FAIL, row_txt, f"log missing: data/logs/{logname}.log")
    age = now - log_t
    value = f"log {age_text(age)} ago, {row_txt}"
    if age > timedelta(minutes=limit_min):
        return _mk(name, FAIL, value, f"the job's log has not been written for {age_text(age)}")
    return _mk(name, OK, value, "job is running")


def check_injuries(data: Path, now: datetime) -> Check:
    rows, why = _manifest(data, now)
    if rows is None:
        return _mk("source_espn_injuries", FAIL, "missing", why)
    c = _log_check("source_espn_injuries", "espn_injuries", "injuries", 35, data, now, rows)
    t = newest_by_source(rows).get("espn_injuries")
    if c.level == OK and (t is None or now - t > timedelta(minutes=35)):
        return _mk(
            "source_espn_injuries", FAIL, c.value, "no espn_injuries manifest row within 35 minutes"
        )
    return c


def check_espn_live(data: Path, now: datetime) -> Check:
    rows, why = _manifest(data, now)
    if rows is None:
        return _mk("source_espn_live", FAIL, "missing", why)
    return _log_check("source_espn_live", "espn_live", "livegame", 15, data, now, rows)


def check_startfive(data: Path, now: datetime) -> Check:
    rows, why = _manifest(data, now)
    if rows is None:
        return _mk("source_espn_startfive", FAIL, "missing", why)
    return _log_check("source_espn_startfive", "espn_startfive", "startfive", 15, data, now, rows)


def check_shadow(data: Path, now: datetime) -> Check:
    start = local_at(now, SHADOW_WINDOW_START) - timedelta(days=1)
    start = start.astimezone(UTC)
    rows, why = manifest_rows_since(data / "manifest.csv", start)
    if rows is None:
        return _mk("ingame_shadow", FAIL, "missing", why)
    live = live_snapshot_times(rows)
    if not live:
        return _mk(
            "ingame_shadow", OK, "0 live snapshots", "no game was in progress since yesterday noon"
        )
    passes_path = data / "ingame_shadow" / "passes.jsonl"
    n_pass = 0
    handled = 0  # snapshots the passes dealt with: forecast, too early in the game, or game over
    last_pass = None
    text = tail_text(passes_path, 4 << 20)
    if text is not None:
        for line in text.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            t = parse_time(rec.get("at"))
            if t is None or t < start or rec.get("source") != "live" or rec.get("tag"):
                continue
            n_pass += 1
            handled += sum(int(rec.get(k) or 0) for k in ("reads", "early", "ended"))
            last_pass = t if last_pass is None or t > last_pass else last_pass
    value = f"{len(live)} live snapshots, {n_pass} passes handling {handled}"
    if last_pass is not None:
        value += f", last pass {age_text(now - last_pass)} ago"
    if n_pass == 0:
        why = "passes.jsonl missing" if text is None else "no pass"
        return _mk(
            "ingame_shadow",
            FAIL,
            value,
            f"live snapshots were stored and the shadow run made no pass ({why})",
        )
    if handled < SHADOW_COVERAGE * len(live):
        return _mk(
            "ingame_shadow",
            WARN,
            value,
            f"the shadow run handled under {SHADOW_COVERAGE:.0%} of the live snapshots",
        )
    return _mk("ingame_shadow", OK, value, "passes cover the live snapshots")


def check_credits(data: Path, now: datetime) -> Check:
    text = tail_text(data / "logs" / "capture.log", 256 << 10)
    if text is None:
        return _mk(
            "odds_credits", FAIL, "missing", f"file missing: {data / 'logs' / 'capture.log'}"
        )
    found = re.findall(r"spent today (\d+)/(\d+), remaining on plan (\d+)", text)
    if not found:
        return _mk(
            "odds_credits", WARN, "no line", "no 'remaining on plan' line in the capture log's tail"
        )
    spent, cap, remaining = (int(x) for x in found[-1])
    value = f"{remaining} remaining, spent today {spent}/{cap}"
    if remaining < CREDITS_FLOOR:
        return _mk("odds_credits", FAIL, value, f"credits below the floor of {CREDITS_FLOOR}")
    if remaining < CREDITS_WARN:
        return _mk("odds_credits", WARN, value, f"credits below {CREDITS_WARN}")
    return _mk("odds_credits", OK, value, "credits above the warn level")


def check_disk(data: Path, now: datetime) -> Check:
    try:
        free = shutil.disk_usage(data).free / 1e9
    except OSError as exc:
        return _mk("disk_free", FAIL, "unreadable", f"cannot read disk usage of {data}: {exc}")
    value = f"{free:.0f} GB free"
    if free < DISK_FAIL_GB:
        return _mk("disk_free", FAIL, value, f"under {DISK_FAIL_GB:g} GB free")
    if free < DISK_WARN_GB:
        return _mk("disk_free", WARN, value, f"under {DISK_WARN_GB:g} GB free")
    return _mk("disk_free", OK, value, "disk is fine")


def last_failures(text: str) -> int | None:
    found = re.findall(r"^failures: (\d+)\s*$", text, flags=re.M)
    return int(found[-1]) if found else None


def check_logs(data: Path, now: datetime) -> Check:
    problems: list[str] = []
    missing: list[str] = []
    n = 0
    for name, limit in LOG_LIMITS.items():
        path = data / "logs" / f"{name}.log"
        t = mtime_utc(path)
        if t is None:
            missing.append(name)
            continue
        n += 1
        age = now - t
        if age > timedelta(minutes=limit) and not (
            name == "gamedaywatch" and watch_quiet_after_last_tip(data, now, t)
        ):
            problems.append(
                f"{name}.log written {age_text(age)} ago "
                f"(limit {age_text(timedelta(minutes=limit))})"
            )
        text = tail_text(path, 64 << 10) or ""
        f = last_failures(text)
        if f:
            problems.append(f"{name}.log: failures: {f} in its last run")
    for name in missing:
        problems.append(f"{name}.log missing")
    value = f"{n} of {len(LOG_LIMITS)} logs read, {len(problems)} problems"
    if problems:
        return _mk("logs_recent", WARN, value, "; ".join(problems))
    return _mk("logs_recent", OK, value, "every log is recent and its last run had no failures")


def launchctl_state(label: str, uid: int) -> tuple[bool, int | None, str]:
    """(loaded, last exit code or None, detail)"""
    try:
        proc = subprocess.run(
            ["launchctl", "print", f"gui/{uid}/{label}"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, None, f"launchctl failed: {exc}"
    if proc.returncode != 0:
        return False, None, "not loaded"
    m = re.search(r"last exit code = (-?\d+)", proc.stdout)
    return True, (int(m.group(1)) if m else None), ""


def check_launchd(data: Path, now: datetime, *, use_launchctl: bool = True, state_fn=None) -> Check:
    name = "launchd"
    if not use_launchctl:
        return _mk(name, OK, "skipped", "skipped: --no-launchctl")
    if state_fn is None:
        if shutil.which("launchctl") is None:
            return _mk(name, OK, "skipped", "skipped: launchctl not found")
        state_fn = launchctl_state
    uid = os.getuid()
    states = {lab: state_fn(PREFIX + lab, uid) for lab in EXPECTED_LOADED}
    if not any(s[0] for s in states.values()):
        return _mk(
            name,
            OK,
            "skipped",
            "skipped: none of the expected labels is loaded, so this is not the Mini",
        )
    bad = []
    soft = []
    for lab, (loaded, code, detail) in states.items():
        if not loaded:
            bad.append(f"{lab} {detail}")
        elif code not in (None, 0) and lab not in EXIT_CODE_NOT_READ:
            (soft if lab in EXIT_CODE_WARN else bad).append(f"{lab} last exit code {code}")
    value = f"{sum(s[0] for s in states.values())} of {len(states)} loaded"
    if bad:
        return _mk(name, FAIL, value, "; ".join(bad + soft))
    if soft:
        return _mk(name, WARN, value, "; ".join(soft))
    return _mk(name, OK, value, "every expected job is loaded and its last exit code is 0")


# ---------------------------------------------------------------------------------------
# Run and write
# ---------------------------------------------------------------------------------------
def run_checks(
    data: Path, now: datetime, *, use_launchctl: bool = True, state_fn=None
) -> list[Check]:
    fns = [
        ("refresh", check_refresh),
        ("daily_forecast", check_daily_forecast),
        ("site_build", check_site),
        ("gameday_prepare", check_gameday_prepare),
        ("gameday_watch", check_gameday_watch),
        ("capture_row", check_capture_row),
        ("source_odds_api_live", check_odds_live),
        ("source_espn_injuries", check_injuries),
        ("source_espn_live", check_espn_live),
        ("source_espn_startfive", check_startfive),
        ("ingame_shadow", check_shadow),
        ("odds_credits", check_credits),
        ("disk_free", check_disk),
        ("logs_recent", check_logs),
    ]
    out = []
    for name, fn in fns:
        try:
            out.append(fn(data, now))
        except Exception as exc:  # a check that breaks is a FAIL, not a crash of the job
            out.append(
                _mk(name, FAIL, "error", f"the check itself failed: {type(exc).__name__}: {exc}")
            )
    out.append(check_launchd(data, now, use_launchctl=use_launchctl, state_fn=state_fn))
    return out


def summarize(checks: list[Check], now: datetime) -> dict:
    n_fail = sum(c.level == FAIL for c in checks)
    n_warn = sum(c.level == WARN for c in checks)
    overall = FAIL if n_fail else WARN if n_warn else OK
    loc = now.astimezone(ET)
    stamp = f"{loc:%Y-%m-%d %H:%M} ET"
    monday_morning = loc.weekday() == 0 and loc.hour < 12
    relay = bool(n_fail or n_warn or monday_morning)
    if n_fail or n_warn:
        lines = [f"nba-props health {stamp}: {n_fail} FAIL, {n_warn} WARN"]
        for c in checks:
            if c.level != OK:
                lines.append(f"{c.level} {c.name}: {c.message} [{c.value}]")
    elif monday_morning:
        lines = [f"nba-props health {stamp}: all {len(checks)} checks passed"]
    else:
        lines = [f"OK {stamp}"]
    return {
        "run_at_utc": now.isoformat(),
        "run_at_local": loc.isoformat(),
        "status": overall,
        "relay": relay,
        "counts": {
            "checks": len(checks),
            "ok": len(checks) - n_fail - n_warn,
            "warn": n_warn,
            "fail": n_fail,
        },
        "checks": [c.as_dict() for c in checks],
        "text": "\n".join(lines),
    }


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Daily health check of the jobs (reads only).")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir>/health")
    p.add_argument("--json", action="store_true", help="print status.json to stdout")
    p.add_argument(
        "--now", default=None, help="ISO time (UTC if no offset), for tests and dry runs"
    )
    p.add_argument("--no-launchctl", action="store_true", help="skip the launchd check")
    p.add_argument("--no-write", action="store_true", help="print only, write nothing")
    args = p.parse_args(argv)

    now = parse_time(args.now) if args.now else datetime.now(UTC)
    if now is None:
        p.error(f"cannot read --now {args.now!r}")
    out_dir = args.out_dir or (args.data_dir / "health")

    checks = run_checks(args.data_dir, now, use_launchctl=not args.no_launchctl)
    status = summarize(checks, now)

    if not args.no_write:
        write_atomic(out_dir / "status.json", json.dumps(status, indent=1) + "\n")
        write_atomic(out_dir / "status.txt", status["text"] + "\n")

    if args.json:
        print(json.dumps(status, indent=1))
    else:
        for c in checks:
            print(f"{c.level:4} {c.name}: {c.message} [{c.value}]")
        print(
            f"{status['status']}: {status['counts']['fail']} FAIL, "
            f"{status['counts']['warn']} WARN, relay {status['relay']}"
        )
    return 1 if status["counts"]["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
