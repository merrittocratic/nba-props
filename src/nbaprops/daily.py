"""Entry point: python -m nbaprops.daily [--tidy-dir DIR] [--out-dir DIR] [--as-of DATE]
    [--days 7] [--data-dir DIR ...] [--injuries PATH | --injuries-dir DIR] [--reasons]
    [--allow-stale] [--draws 2000] [--jobs 4]

The daily forecast for the public page: the ahead model's ranges and chances for every player in
the scheduled games of the next days, with the injury list applied, written to files a page
generator reads. Meant to run on the Mac Mini through launchd at 04:30 local
(deploy/launchd/com.merritt.nba-props.daily.plist; README "Scheduling", "Daily forecast"),
after the nightly data refresh (nbaprops.refresh, 03:15) has brought data/tidy_long up to last
night's games.

    uv run --group model python -m nbaprops.daily --tidy-dir data/tidy_long --injuries-dir data

What it runs, in one process, by calling the existing modules (nothing is copied):

1. Freshness of the tidy tables (refuses to run on stale data, see below).
2. nbaprops.weeksheet.build_sheet without the html: upcoming rows (nbaprops.upcoming: the
   schedule from games.parquet when it reaches far enough, else ESPN's public scoreboard, one
   free request per day of the window, 0.3 s apart), the ahead model fitted ONCE on every
   player-game before the as-of day (nbaprops.forecast.make_forecast: minutes and four per-36
   rate models on the frozen kept_features_ahead_*.txt lists with the frozen
   tuned_settings_ahead.json; nothing is re-tuned, re-pruned or re-selected), the two kinds of
   range (simulation B and the current method, parameters from the walk-forward file
   walkforward_ahead_tuned.parquet, seasons through 2024-25 only, calibration season 2024-25),
   the chances (nbaprops.likelihoods' rule), the flags and the role scenarios
   (nbaprops.scenarios). The reasons (nbaprops.reasons, five more fits) only with --reasons.
3. The injury list and the absence correction, as eda/reader_page_mockup.py applies them:
   the list as it stood at the run (nbaprops.injuries.status_asof); each row gets the
   player's own entry when ESPN edited it before that game's tip (absent.injury_note); the
   teammates of a listed-out player in the expected rotation get the "teammate out" scenario
   (absent.run_scenarios: a second model, the ahead lists plus the teammates-out group, fitted
   once); every row's five published numbers get absent.adjust_shift (a small fixed amount
   off everyone plus a share of the scenario's effect), moved as the page moves them
   (absent.moved: rounded, ordered, not below 0). Without a list nothing is shifted and the
   output says so. The chances are not redone (as on the page).
4. The files, written atomically (temp file, then rename) to --out-dir (default
   data/site_build/): forecast.parquet, forecast.json and forecast_info.json, and the first
   forecast of each as-of day kept as archive/forecast_<as-of>.parquet (with
   archive/forecast_info_<as-of>.json). Archive files are never replaced or deleted; the
   previous as-of day's files are archived before the new ones replace them, if not there yet.
   Every run also writes last_run.json (status OK or FAIL, reasons, times), also atomically.

Test seasons. The other week-ahead modules stop for an as-of date after 2025-06-30 unless
--allow-after-2025 is passed. This module passes it on purpose (Steve, 2026-12-11: live
forecasts now): the forecast is for games not yet played, fitted on every game before the
as-of day, including 2025-26 and 2026-27 to date; nothing here scores a forecast against
results. The guard stays in the other modules.

Stale data. Before anything is fitted the run reads the newest Eastern game day in
games.parquet (the data-through day) and in features_wide.parquet, and the ESPN scoreboards
the refresh stored (the manifests of every --data-dir, read only; default data). It is STALE
when (a) a stored scoreboard of a day after the data-through day and before the as-of day has
a finished game, (b) a finished game on a stored scoreboard of the last LOOKBACK_DAYS days is
missing from games.parquet, (c) features_wide's newest day is behind the newest day of games
that get feature rows, or (d) a day after the data-through day and before the as-of day has
no stored scoreboard, or one with a game not over, and refresh_info.json does not cover it
either (then nobody knows whether that day had games; refresh_info.json counts as covering a
day when its window reaches it and its newest finished day is not after the data-through day).
A stale run prints FAIL lines, writes only last_run.json and exits 1; --allow-stale runs anyway
and says so in forecast_info.json ("stale": true, with the reasons) and in a WARNING line. Exit
3 when another refresh or daily run holds the tidy dir's lock (.refresh.lock: the two jobs
keep apart). Other data problems (no kept list or settings file, duplicate player-game rows,
blank ranges or chances, a scheduled game with no row) also print FAIL and exit 1, writing
nothing but last_run.json. No scheduled game in the window is not a failure: the files are
written with no rows.

Injury list. --injuries-dir DIR builds the list from DIR/raw/espn_injuries in memory
(nbaprops.injuries.build_table, read only; on the Mini, data, where the 30-minute injuries job
stores it), else --injuries PATH, else <tidy-dir>/injuries.parquet (the refresh's copy, as of
03:15). The list is FRESH when it was last confirmed (last_seen_ts) within INJURY_FRESH_HOURS
(6) of the run. A stale list is still applied, and labelled: injury_list_stale on every row and
in forecast_info.json, and a WARNING line.

Columns of forecast.parquet and forecast.json (one row per player and scheduled game; rows
sorted by tip-off, team, player). A "series" is minutes, pts, reb, ast, fg3m, ptsreb (points +
rebounds) or ptsrebast (points + rebounds + assists); a "level" is q10, q25, q50 (the middle
estimate), q75, q90. All ranges are whole numbers (the smallest k whose chance of k or fewer
reaches the level).
  as_of            the as-of day (str, YYYY-MM-DD): features are frozen at its start (ET)
  season           ESPN's season year of the game (2027 = 2026-27)
  espn_game_id, espn_player_id   ESPN ids (str)
  player_name, team, opponent    full name; team names as in the box scores
  venue            "home" or "away" for his team
  game_date        the game's Eastern day (str)
  tip_utc          scheduled tip-off, UTC (str, ISO 8601 with +00:00)
  tip_et           scheduled tip-off, Eastern, "Fri 2026-12-11 19:00"
  days_ahead       days from the as-of day to the game day (0 = today)
  <series>_<level>         the PUBLISHED range: the current method's number plus
                           <series>_shift, moved as the page does (absent.moved)
  <series>_shift           what absent.adjust_shift added (float; full amount plus a share of
                           the absence effect; 0.0 for every row when no injury list was read)
  <series>_cur_<level>     the current method's range, before the shift (weeksheet)
  <series>_simB_<level>    simulation B's range, before the shift (weeksheet)
  <series>_mean            the model's expected value, before the shift
  chance_pts_20plus, chance_pts_30plus, chance_reb_10plus, chance_ast_10plus,
  chance_fg3m_3plus, chance_double_double, chance_triple_double
                           chances from simulation B (0 to 1), not shifted
  curve_<key>              the chance of k or more for every k (weeksheet.CURVE_TOP; text of
                           thousandths), same draws as the chances and not shifted; the page
                           reads our chance at a sportsbook's line from it (step 2)
  starter_out, starter_out_text, own_out, missed_last, missed_last_text, role_change,
  role_change_text, start_share_10, role_in_question, team_rest, opp_rest, team_back_to_back,
  rest_disadvantage, rest_text     the weekly sheet's flags (nbaprops.weeksheet docstring)
  if_starts_<s>_<lv>, if_sits_<s>_<lv>   role scenarios for s in minutes, pts, ptsrebast and lv
                           in q10, q50, q90; blank unless role_in_question
  injury_listed    True when he is on the list and the entry counts for this game (edited
                   before its tip)
  injury_status    "Out", "Day-To-Day", "Suspension" or "" (not listed)
  injury_type      ESPN's injury, lower case ("" when none)
  injury_return    ESPN's expected return day (str) or ""
  injury_comment   ESPN's short comment or ""
  injury_season_out  True when ESPN marks him out for the season (fantasy status OFS)
  injury_out       True when listed Out or Suspension with no return day or one after the
                   game day: the page shows no range for him, only the injury
  teammates_out    "; "-joined names of listed-out teammates in the expected rotation whose
                   absence was put into his range ("" when none)
  absence_effect_<stat>   for minutes, pts, reb, ast, fg3m: the scenario's mean with those
                   teammates out minus its mean with nobody out (0.0 when none)
  injury_list_utc  when the list applied was first seen (str, UTC; "" when no list)
  injury_list_stale  True when that list was last confirmed more than INJURY_FRESH_HOURS
                   before the run
  why_<stat>, groups_<stat>, explained_<stat>, baseline_<stat>   only with --reasons (the
                   weekly sheet's reasons columns)
forecast.json holds {"as_of", "built_utc", "columns", "rows"}: rows are the same rows as
objects (blank -> null). forecast_info.json holds the as-of day, the data-through day, the
freshness check, what the model was fitted on (rows, first and last game day, seasons, settings
file, walk-forward file, calibration season), counts by game day, players per game, the
injury list's time and age, timings and peak memory per stage, and warnings.

Expectation (written 2026-12-11 before any run):
For as-of 2026-12-11 with seven days: 40 to 60 scheduled games and 600 to 1,000 player rows. The
existing path refits the frozen ahead configuration at each run, which takes 3 to 10 minutes and
under 10 GB; reasons add several minutes and are left optional. 30 to 60 rows carry an injury
state from the list of 2026-12-05 or later (the laptop's copy of the list may be days old and
must be labelled stale). Output files are under 5 MB. Two runs repeat exactly.

Observed (2026-12-11, laptop, as-of 2026-12-11, 7 days, 2,000 draws, on a scratch copy of the
tidy tables through 2026-12-10, the laptop's injury list of 2026-12-05): 44 scheduled games
(1, 8, 6, 11, 2, 13 and 3 a day, 2026-12-11 to 2026-12-17), 1,154 player rows, 393 players, 23
to 30 rows a game (median 26). The schedule came from ESPN (7 requests a run). The ahead model
was refitted on 225,640 player-games, 2018-10-16 to 2026-12-10, seasons 2018-19 to 2026-27 (7,843
rows of 2026-27 and 28,617 of 2025-26); the ranges' out-of-sample rows are seasons 2020-21 to
2024-25 with calibration season 2024-25 (walkforward_ahead_tuned.parquet). Injury list: 100
players, 78 out, last confirmed 151 hours before the run, labelled stale. 98 rows carry the
player's own entry (52 Out, 46 Day-To-Day; 12 counted out for the game), 182 teammate rows were
redone (14 team-games with a listed-out player in the expected rotation of 94 listed
player-games out); 265 rows carry some injury state. The points shift is -0.35 for most rows
(range -0.57 to +1.23); 14 points middles move. Flags: starter out 473, own out 25, role change
209, rest disadvantage 248, role in question 255. forecast.parquet 0.34 MB, forecast.json 4.6
MB, 185 columns. Time and memory per stage, final version (run 3): upcoming 142 s, forecast fit
229 s, likelihoods 16 s, role scenarios 44 s, injury scenarios 344 s (history reload, the
scenario model fit); 776 s in all; peak resident memory 10.6 GB after upcoming, 10.8 GB at the
end. The first run (before the memory changes) peaked at 13.2 GB in upcoming and took 1,026 s.
The memory changes (upcoming lets go of the uncut tables and the plays columns no feature
reads; wide.build casts its features to float32 one at a time; absent.run_scenarios reuses the
forecast's predictions instead of refitting the same model) changed no number: runs 1, 2, 3 and
4 give identical forecast.parquet and forecast.json and the same info apart from timing; a full
features_wide rebuild with the new wide.build equals the old table on all 934 columns. The
injury-scenario stage alone peaks at 8.0 GB; inside the run it reaches 10.8 GB, about 2.8 GB
held over from the earlier steps. Against expectation: games inside 40 to 60, rows above 600 to
1,000 (the rotation rule gives a row to anyone who played 3 of the team's last 10 games), time
above 3 to 10 minutes (13 minutes: the teammate-out scenario adds a second model fit and a
second history load), peak memory a little above 10 GB, rows with an injury state above 30 to
60 (98 own entries plus 182 redone teammates), output files under 5 MB (the json at 4.6 MB is
close), two runs repeat exactly. With --reasons (one run): 492 s more (1,313 s in all), peak
13.8 GB, forecast.json 6.7 MB, 20 more columns, every other column identical; so reasons stay
off by default and out of the plist.

Review (2026-12-11, second session, independent of the builder): the weekly sheet (as-of
2025-01-06, with reasons), the injury scenarios (as-of 2026-12-11), upcoming's rows and a full
wide.build give identical tables on the committed code and on this change; the effects in this
module's output equal a stand-alone absent run that refits the plain model. One more memory
change after it (upcoming.build_rows lets go of each day's full table before the next day's
build): the upcoming stage peaks at 9.77 GB, not 10.56. Final run alone on the laptop: 798 s,
peak 10.74 GB, reached in the injury-scenario stage (8.3 GB when run alone), output identical
to the runs above. Still above the 10 GB target; running that stage as its own process after
the forecast has been written is the next step if the Mini needs it.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import resource
import shutil
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import absent, forecast, injuries, refresh, weeksheet
from nbaprops.recorder import utcnow
from nbaprops.snapshots import ET
from nbaprops.statmodel import STATS

log = logging.getLogger("nbaprops")

OUT_NAME = "forecast.parquet"
JSON_NAME = "forecast.json"
INFO_NAME = "forecast_info.json"
LAST_RUN = "last_run.json"
ARCHIVE = "archive"
INJURY_FRESH_HOURS = 6.0
LOOKBACK_DAYS = refresh.LOOKBACK_DAYS
SERIES = forecast.SERIES  # minutes, pts, reb, ast, fg3m, pts+reb, pts+reb+ast
LEVELS = forecast.LEVEL_NAMES  # q10 q25 q50 q75 q90


class Fail(Exception):
    """A data problem: the run stops, prints FAIL lines and exits 1."""


# --------------------------------------------------------------------------- memory, stages


def peak_gb() -> dict:
    """Peak resident memory so far: this process, and the largest child process (the reasons
    split runs in children). macOS reports bytes, Linux kilobytes."""
    unit = 1e9 if sys.platform == "darwin" else 1e6
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / unit
    return {"self": round(own, 2), "children": round(kids, 2)}


class Stages:
    """Seconds and peak memory after each stage (peak is of the process so far, as refresh)."""

    def __init__(self) -> None:
        self.t0 = self.last = time.time()
        self.rows: list[dict] = []

    def __call__(self, name: str) -> None:
        now = time.time()
        peak = peak_gb()
        self.rows.append(
            {"stage": name, "seconds": round(now - self.last, 1), "peak_gb": peak["self"],
             "children_peak_gb": peak["children"]}
        )  # fmt: skip
        refresh.say(
            f"stage {name}: {now - self.last:.1f} s, peak memory so far {peak['self']} GB"
            + (f" (children {peak['children']} GB)" if peak["children"] else "")
        )
        self.last = now


# --------------------------------------------------------------------------- freshness


def table_days(tidy: Path) -> dict:
    """Newest Eastern game day of games.parquet (all finished games) and of features_wide, and
    the newest day of games that get feature rows (refresh.feature_games), plus every game id."""
    games = pd.read_parquet(
        tidy / "games.parquet",
        columns=["espn_game_id", "tip_utc", "season_type", "home_team", "away_team"],
    )
    games["day"] = refresh.day_of(games.tip_utc)
    ids = set(games.espn_game_id.astype(str))
    eligible = refresh.feature_games(games, ids)
    feat = pd.read_parquet(tidy / "features_wide.parquet", columns=["tip_utc"])
    return {
        "games_latest_day": games.day.max(),
        "eligible_latest_day": games.loc[
            games.espn_game_id.astype(str).isin(eligible), "day"
        ].max(),
        "features_latest_day": refresh.day_of(feat.tip_utc).max(),
        "game_ids": ids,
    }


def refresh_covers(info: dict | None, day: date, through: date) -> bool:
    """refresh_info.json says `day` had no finished game the tables lack: its window reaches the
    day (with a scoreboard), and its newest finished day is not after the data-through day."""
    if not info or not info.get("window"):
        return False
    lo, hi = (date.fromisoformat(d) for d in info["window"])
    if not lo <= day <= hi or str(day) in (info.get("days_without_scoreboard") or []):
        return False
    newest = info.get("newest_finished_day")
    return newest is None or date.fromisoformat(newest) <= through


def freshness(tidy: Path, data_dirs: list[Path], as_of: date, stored=None) -> dict:
    """The stale-data check of the module docstring. Returns a dict with data_through,
    features_latest_day, last_finished_day_seen, stale (bool), reasons (list of str),
    unknown_days, refresh_info (a summary or None)."""
    days = table_days(tidy)
    through = days["games_latest_day"]
    stored = stored if stored is not None else refresh.read_stored(data_dirs)
    info_path = tidy / refresh.INFO_NAME
    rinfo = json.loads(info_path.read_text()) if info_path.exists() else None
    reasons, unknown = [], []
    last_seen = None
    yesterday = as_of - timedelta(days=1)
    start = through - timedelta(days=LOOKBACK_DAYS)
    for k in range((yesterday - start).days + 1):
        day = start + timedelta(days=k)
        board = stored.boards.get(day)
        events = refresh.board_events(board[1]) if board else None
        finals = [e["id"] for e in events or [] if e["status"] == refresh.FINAL]
        if finals:
            last_seen = day
        if day <= through:
            gone = [g for g in finals if g not in days["game_ids"]]
            if gone:
                reasons.append(f"{len(gone)} finished games of {day} are not in games.parquet")
            continue
        if finals:
            reasons.append(f"{day} had {len(finals)} finished games; the tables end on {through}")
        elif events is None or any(e["status"] not in refresh.OVER for e in events):
            if not refresh_covers(rinfo, day, through):
                why = "no stored scoreboard" if events is None else "a game not over"
                unknown.append(str(day))
                reasons.append(f"{day}: {why} and refresh_info.json does not cover it")
    if pd.isna(days["eligible_latest_day"]) or pd.isna(days["features_latest_day"]):
        reasons.append("no game with feature rows in games.parquet or features_wide.parquet")
    elif days["features_latest_day"] < days["eligible_latest_day"]:
        reasons.append(
            f"features_wide ends on {days['features_latest_day']}, the games on"
            f" {days['eligible_latest_day']}"
        )
    summary = None
    if rinfo is not None:
        summary = {k: rinfo.get(k) for k in ("run_at_utc", "status", "mode", "window",
                                             "newest_finished_day", "fail_reasons")}  # fmt: skip
    return {
        "data_through": str(through),
        "features_latest_day": str(days["features_latest_day"]),
        "last_finished_day_seen": None if last_seen is None else str(last_seen),
        "checked_days": [str(start), str(yesterday)],
        "stale": bool(reasons),
        "reasons": reasons,
        "unknown_days": unknown,
        "refresh_info": summary,
    }


# --------------------------------------------------------------------------- injury list


def read_injuries(args, tidy: Path) -> tuple[pd.DataFrame | None, str]:
    """(the injury table, where it came from) or (None, why not)."""
    if args.injuries_dir is not None:
        if not (Path(args.injuries_dir) / "raw" / injuries.SOURCE).exists():
            return None, f"no {injuries.SOURCE} files under {args.injuries_dir}/raw"
        return injuries.build_table(Path(args.injuries_dir)), f"built from {args.injuries_dir}"
    path = args.injuries or tidy / "injuries.parquet"
    if not path.exists():
        return None, f"{path} not found"
    return pd.read_parquet(path), str(path)


def list_state(table: pd.DataFrame | None, now: datetime) -> tuple[pd.DataFrame, dict]:
    """The list as it stood at `now` and its freshness: first seen, last confirmed, age in
    hours (from the last confirmation), stale."""
    if table is None or table.empty:
        return pd.DataFrame(), {"used": False}
    listed = injuries.status_asof(table, now)
    if listed.empty:
        return listed, {"used": False}
    seen = listed.last_seen_ts.max()
    age = (pd.Timestamp(now) - seen).total_seconds() / 3600
    return listed, {
        "used": True,
        "first_seen_utc": listed.snapshot_ts.iloc[0].isoformat(),
        "last_confirmed_utc": seen.isoformat(),
        "age_hours": round(age, 1),
        "stale": bool(age > INJURY_FRESH_HOURS),
        "players": int(len(listed)),
        "players_out": int(listed.status.isin(absent.OUT_STATUSES).sum()),
    }


def injury_columns(
    sheet: pd.DataFrame, listed: pd.DataFrame, effects: dict, state: dict
) -> pd.DataFrame:
    """The injury columns and the published (shifted) ranges for every row of `sheet`
    (which carries tip_utc as a UTC timestamp). Rules: absent.injury_note, absent.adjust_shift,
    absent.moved, as eda/reader_page_mockup.py."""
    by_pid = {str(r.espn_player_id): r for r in listed.itertuples()} if len(listed) else {}
    n = len(sheet)
    cols: dict[str, list] = {c: [] for c in (
        "injury_listed", "injury_status", "injury_type", "injury_return", "injury_comment",
        "injury_season_out", "injury_out", "teammates_out")}  # fmt: skip
    eff = {s: np.zeros(n) for s in ("minutes", *STATS)}
    shift = {s: np.zeros(n) for s in SERIES}
    pub = {f"{weeksheet.skey(s)}_{lv}": np.zeros(n, dtype=int) for s in SERIES for lv in LEVELS}
    for i, r in enumerate(sheet.itertuples(index=False)):
        gid, pid = str(r.espn_game_id), str(r.espn_player_id)
        e = by_pid.get(pid)
        note = absent.injury_note(e, r.game_date, r.tip_utc) if e is not None else None
        cols["injury_listed"].append(note is not None)
        cols["injury_status"].append(note["st"] if note else "")
        cols["injury_type"].append(note["what"] if note else "")
        cols["injury_return"].append(note["back"] if note else "")
        cols["injury_comment"].append((note["note"] or "") if note else "")
        cols["injury_season_out"].append(bool(note["season"]) if note else False)
        cols["injury_out"].append(bool(note["out"]) if note else False)
        redo = effects.get((gid, pid))
        effect = redo[1] if redo else None
        cols["teammates_out"].append(redo[0] if redo else "")
        for s in eff:
            eff[s][i] = float((effect or {}).get(s, 0.0))
        for s in SERIES:
            k = weeksheet.skey(s)
            amount = absent.adjust_shift(s, effect) if state.get("used") else 0.0
            shift[s][i] = amount
            usual = [int(getattr(r, f"{k}_cur_{lv}")) for lv in LEVELS]
            for lv, v in zip(LEVELS, absent.moved(usual, [amount] * len(LEVELS)), strict=True):
                pub[f"{k}_{lv}"][i] = v
    out = pd.DataFrame(pub)
    for s in SERIES:
        out[f"{weeksheet.skey(s)}_shift"] = shift[s]
    inj = pd.DataFrame(cols)
    for s, v in eff.items():
        inj[f"absence_effect_{s}"] = v
    inj["injury_list_utc"] = state.get("first_seen_utc", "")
    inj["injury_list_stale"] = bool(state.get("stale", False))
    return pd.concat([out, inj], axis=1)


# --------------------------------------------------------------------------- the table


def published_order(sheet: pd.DataFrame) -> list[str]:
    """Column order: keys, published ranges and shifts, chances, injury, then the rest."""
    keys = ["as_of", "season", "espn_game_id", "espn_player_id", "player_name", "team",
            "opponent", "venue", "game_date", "tip_utc", "tip_et", "days_ahead"]  # fmt: skip
    pub = [f"{weeksheet.skey(s)}_{lv}" for s in SERIES for lv in LEVELS]
    pub += [f"{weeksheet.skey(s)}_shift" for s in SERIES]
    chances = [c for c in sheet if c.startswith("chance_")]
    inj = [c for c in sheet if c.startswith(("injury_", "absence_effect_"))] + ["teammates_out"]
    first = [c for c in [*keys, *pub, *chances, *inj] if c in sheet]
    return first + [c for c in sheet if c not in set(first)]


def make_table(built: weeksheet.Built, listed, effects, state, as_of: date) -> pd.DataFrame:
    """The output table from the weekly sheet, the rows' tip-off and season, and the injury
    columns."""
    key = ["espn_game_id", "espn_player_id"]
    sheet = built.sheet.copy().merge(built.rows[[*key, "tip_utc", "season"]], on=key, how="left")
    sheet["tip_utc"] = pd.to_datetime(sheet.tip_utc, utc=True)
    extra = injury_columns(sheet, listed, effects, state)
    out = pd.concat([sheet.reset_index(drop=True), extra], axis=1).copy()  # defragmented
    out["tip_utc"] = out.tip_utc.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    out["as_of"] = str(as_of)
    out["season"] = out.season.astype(int)
    return out[published_order(out)]


def check_table(table: pd.DataFrame, schedule: pd.DataFrame) -> list[str]:
    """Data problems in the output table (each a FAIL)."""
    fails = []
    dup = int(table.duplicated(["espn_game_id", "espn_player_id"]).sum())
    if dup:
        fails.append(f"{dup} duplicate player-game rows")
    must = [f"{weeksheet.skey(s)}_{lv}" for s in SERIES for lv in LEVELS]
    must += [c for c in table if c.startswith("chance_")]
    blank = [c for c in must if table[c].isna().any()]
    if blank:
        fails.append(f"blank values in {len(blank)} range or chance columns: {blank[:5]}")
    covered = set(table.espn_game_id.astype(str))
    lacking = sorted(set(schedule.espn_game_id.astype(str)) - covered)
    if lacking:
        fails.append(f"{len(lacking)} scheduled games have no player row: {lacking[:5]}")
    return fails


def to_json(table: pd.DataFrame, info: dict) -> str:
    """forecast.json: {"as_of", "built_utc", "columns", "rows"}, ASCII, blanks as null."""
    rows = json.loads(table.to_json(orient="records", double_precision=6, force_ascii=True))
    body = {"as_of": info["as_of"], "built_utc": info["built_utc"],
            "columns": list(table.columns), "rows": rows}  # fmt: skip
    return json.dumps(body, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


# --------------------------------------------------------------------------- writing


def write_atomic(obj, path: Path) -> None:
    """One file: temp file beside it, fsync, rename (refresh.atomic_write and commit)."""
    refresh.commit([(refresh.atomic_write(obj, path), path)])


def archive_previous(out_dir: Path) -> str | None:
    """Copy the forecast now in out_dir into the archive under its own as-of day, unless the
    archive already has that day. Returns the archived as-of day, or None."""
    cur, cur_info = out_dir / OUT_NAME, out_dir / INFO_NAME
    if not cur.exists() or not cur_info.exists():
        return None
    day = json.loads(cur_info.read_text()).get("as_of")
    if not day:
        return None
    return copy_to_archive(out_dir, cur, cur_info, day)


def copy_to_archive(out_dir: Path, parquet: Path, info: Path, day: str) -> str | None:
    """parquet and info into archive/forecast_<day>.parquet and forecast_info_<day>.json, only
    when that parquet is not there yet; never replaces or deletes an archive file."""
    arch = out_dir / ARCHIVE
    arch.mkdir(parents=True, exist_ok=True)
    target = arch / f"forecast_{day}.parquet"
    if target.exists():
        return None
    for src, dst in ((info, arch / f"forecast_info_{day}.json"), (parquet, target)):
        if dst.exists():
            continue
        tmp = arch / f"{refresh.TMP_PREFIX}{dst.name}"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    return day


def write_outputs(out_dir: Path, table: pd.DataFrame, info: dict) -> dict:
    """Archive the previous day, then write the three files (each atomically; the info file
    last, so a reader that sees a new info file sees the new table), then archive today's
    first run. Returns the archive actions and file sizes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    refresh.clear_temps(out_dir)
    previous = archive_previous(out_dir)
    write_atomic(table, out_dir / OUT_NAME)
    write_atomic(to_json(table, info), out_dir / JSON_NAME)
    write_atomic(json.dumps(info, indent=1, default=str), out_dir / INFO_NAME)
    today = copy_to_archive(out_dir, out_dir / OUT_NAME, out_dir / INFO_NAME, info["as_of"])
    sizes = {p.name: p.stat().st_size for p in (out_dir / OUT_NAME, out_dir / JSON_NAME)}
    return {"archived_previous": previous, "archived_today": today, "bytes": sizes}


def write_last_run(out_dir: Path, status: str, reasons: list[str], extra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    body = {"status": status, "reasons": reasons, **extra}
    write_atomic(json.dumps(body, indent=1, default=str), out_dir / LAST_RUN)


# --------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.daily", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--out-dir", type=Path, default=Path("data/site_build"))
    p.add_argument("--as-of", type=date.fromisoformat, default=None, help="default: today (ET)")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--data-dir", action="append", type=Path,
                   help="where the refresh stores ESPN scoreboards (read only; repeat to combine;"
                   " default: data)")  # fmt: skip
    src = p.add_mutually_exclusive_group()
    src.add_argument("--injuries", type=Path, default=None,
                     help="injuries.parquet (default: TIDY/injuries.parquet)")  # fmt: skip
    src.add_argument("--injuries-dir", type=Path, default=None,
                     help="build the list from DIR/raw/espn_injuries (read only)")  # fmt: skip
    p.add_argument("--reasons", action="store_true", help="also the reasons (five more fits)")
    p.add_argument("--allow-stale", action="store_true", help="run on stale tables, labelled")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=4, help="processes for the reasons split")
    p.add_argument("--now", default=None, help=argparse.SUPPRESS)  # tests: the run's clock (UTC)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tidy, out_dir = args.tidy_dir, args.out_dir
    now = pd.Timestamp(args.now, tz="UTC").to_pydatetime() if args.now else utcnow()
    as_of = args.as_of or now.astimezone(ET).date()
    with refresh.locked(tidy) as ok:
        if not ok:
            refresh.say(f"FAIL: a refresh or another daily run holds {tidy / refresh.LOCK_NAME}")
            return 3
        try:
            return run(args, tidy, out_dir, as_of, now)
        except Exception as e:  # a data problem or a crash: FAIL lines, old files kept, exit 1
            if isinstance(e, Fail):
                lines = str(e).split("\n")
            else:
                log.exception("daily forecast crashed")
                lines = [f"crashed ({type(e).__name__}: {e}); the previous files are kept"]
            for line in lines:
                refresh.say(f"FAIL: {line}")
            if out_dir.exists():
                refresh.clear_temps(out_dir)
                if (out_dir / ARCHIVE).exists():
                    refresh.clear_temps(out_dir / ARCHIVE)
            write_last_run(out_dir, "FAIL", lines,
                           {"as_of": str(as_of), "run_at_utc": now.isoformat()})  # fmt: skip
            return 1


def run(args, tidy: Path, out_dir: Path, as_of: date, now: datetime) -> int:
    stages = Stages()
    warnings: list[str] = []
    for name in ("features_wide.parquet", "features_wide_dictionary.parquet", "games.parquet",
                 "kept_features_ahead_minutes.txt", forecast.TUNED_DEFAULT):  # fmt: skip
        if not (tidy / name).exists():
            raise Fail(f"{tidy / name} is missing (README, 'Daily forecast', one-time setup)")

    fresh = freshness(tidy, args.data_dir or [Path("data")], as_of)
    refresh.say(
        f"as-of {as_of}; data through {fresh['data_through']} (features"
        f" {fresh['features_latest_day']}); last finished day on a stored scoreboard"
        f" {fresh['last_finished_day_seen']}"
    )
    if fresh["stale"] and not args.allow_stale:
        raise Fail("STALE tables (rerun the refresh, or pass --allow-stale):\n"
                   + "\n".join(fresh["reasons"]))  # fmt: skip
    if fresh["stale"]:
        warnings += [f"STALE (run with --allow-stale): {r}" for r in fresh["reasons"]]
        for w in warnings:
            refresh.say(f"WARNING: {w}")
    stages("freshness")

    table_inj, inj_source = read_injuries(args, tidy)
    listed, state = list_state(table_inj, now)
    state["source"] = inj_source
    del table_inj
    if not state["used"]:
        warnings.append(f"no injury list applied ({inj_source}); ranges are not shifted")
    elif state["stale"]:
        warnings.append(
            f"injury list STALE: last confirmed {state['last_confirmed_utc']}"
            f" ({state['age_hours']} hours before the run, over {INJURY_FRESH_HOURS:g}); applied"
            " and labelled"
        )
    refresh.say(
        "injury list: "
        + (f"first seen {state['first_seen_utc']}, last confirmed {state['last_confirmed_utc']}"
           f" ({state['age_hours']} h ago, {'STALE' if state['stale'] else 'fresh'}),"
           f" {state['players']} players, {state['players_out']} out; {inj_source}"
           if state["used"] else f"none ({inj_source})")
    )  # fmt: skip
    stages("injury list")

    # The week-ahead path's test-season guard is passed on purpose (allow_after_2025=True):
    # Steve decided on 2026-12-11 to publish live forecasts for games not yet played. The
    # model is fitted on every game before the as-of day; nothing is scored against results.
    try:
        built = weeksheet.build_sheet(
            tidy, as_of, args.days, args.draws, args.jobs, None, True, args.reasons,
            lap=stages, curves=True,
        )  # fmt: skip
    except (FileNotFoundError, KeyError) as e:
        raise Fail(f"week-ahead path: {type(e).__name__}: {e}") from e
    gc.collect()
    if built is None:
        info = base_info(args, as_of, now, fresh, state, warnings, stages)
        info.update({"rows": 0, "games": 0, "note": "no scheduled game in the window"})
        files = write_outputs(out_dir, pd.DataFrame(), info)
        write_last_run(out_dir, "OK", [], {"as_of": str(as_of), "rows": 0, **files})
        refresh.say("no scheduled game in the window: empty files written")
        return 0

    effects, records, n_out = {}, [], 0
    if state["used"]:
        result, records, n_out = absent.run_scenarios(
            tidy, as_of, built.rows, built.schedule, listed, args.draws, 10**4, built.tuned,
            built.walk_name, lap=lambda s: refresh.say(s), preds=built.preds,
        )  # fmt: skip
        effects = absent.effects(result)
        del result
        gc.collect()
    stages("injury scenarios")

    table = make_table(built, listed, effects, state, as_of)
    fails = check_table(table, built.schedule)
    if fails:
        raise Fail("\n".join(fails))

    info = base_info(args, as_of, now, fresh, state, warnings, stages)
    info.update(describe(table, built, records, n_out, effects))
    stages("table")
    info["stages"] = stages.rows
    info["elapsed_seconds"] = round(time.time() - stages.t0, 1)
    info["peak_memory_gb"] = peak_gb()
    files = write_outputs(out_dir, table, info)
    stages("write")
    done = {"as_of": str(as_of), "run_at_utc": now.isoformat(), "rows": len(table)}
    write_last_run(out_dir, "OK", [], {**done, "stages": stages.rows, **files})
    print_summary(info, files, warnings)
    return 0


def base_info(args, as_of, now, fresh, state, warnings, stages) -> dict:
    return {
        "as_of": str(as_of),
        "days": args.days,
        "run_at_utc": now.isoformat(),
        "built_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "data_through": fresh["data_through"],
        "freshness": fresh,
        "stale": fresh["stale"],
        "injury_list": state,
        "reasons_run": bool(args.reasons),
        "draws": args.draws,
        "warnings": warnings,
        "stages": stages.rows,
    }


def describe(table, built, records, n_out, effects) -> dict:
    """Counts and the fit's description for forecast_info.json."""
    per_day = table.groupby("game_date").agg(
        games=("espn_game_id", "nunique"), rows=("espn_player_id", "size")
    )
    per_game = table.groupby("espn_game_id").size()
    fin = built.finfo
    return {
        "rows": int(len(table)),
        "games": int(table.espn_game_id.nunique()),
        "players": int(table.espn_player_id.nunique()),
        "by_game_day": {
            d: {"games": int(r.games), "rows": int(r.rows)} for d, r in per_day.iterrows()
        },  # fmt: skip
        "players_per_game": {
            "min": int(per_game.min()),
            "median": float(per_game.median()),
            "max": int(per_game.max()),
        },  # fmt: skip
        "model": {
            "name": "ahead model (no late groups, no betting line), refitted at this run",
            "train_rows": fin["train_rows"],
            "train_span": built.train_span,
            "settings_file": forecast.TUNED_DEFAULT if built.tuned else None,
            "kept_lists": "kept_features_ahead_<model>.txt",
            "walkforward_file": built.walk_name,
            "range_oos_rows": fin["oos_rows"],
            "range_oos_seasons": fin["oos_seasons"],
            "calibration_season": fin["calibration_season"],
            "range_shapes": fin["range_shapes"],
        },
        "injury_rows": {
            "listed": int(table.injury_listed.sum()),
            "out": int(table.injury_out.sum()),
            "teammates_shifted": int((table.teammates_out != "").sum()),
            "listed_player_games_out": int(n_out),
            "team_games": records,
        },
        "flags": {
            c: int(table[c].sum())
            for c in (
                "starter_out",
                "own_out",
                "role_change",
                "rest_disadvantage",
                "role_in_question",
            )
        },  # fmt: skip
    }


def print_summary(info: dict, files: dict, warnings: list[str]) -> None:
    print("\n=== daily forecast ===", flush=True)
    print(f"as-of {info['as_of']}, data through {info['data_through']}, {info['rows']:,} rows,"
          f" {info['games']} games, {info['players']} players")  # fmt: skip
    for d, r in info["by_game_day"].items():
        print(f"  {d}: {r['games']} games, {r['rows']} rows")
    m = info["model"]
    print(f"fitted on {m['train_rows']:,} player-games, {m['train_span']['first_game_day']} to"
          f" {m['train_span']['last_game_day']}, seasons {m['train_span']['seasons']}")  # fmt: skip
    print(f"injury rows: {info['injury_rows']['listed']} listed, {info['injury_rows']['out']} out,"
          f" {info['injury_rows']['teammates_shifted']} teammates shifted")  # fmt: skip
    for s in info["stages"]:
        print(f"stage {s['stage'][:40]:40s} {s['seconds']:7.1f} s  peak {s['peak_gb']} GB")
    print(f"files: {files}")
    for w in warnings:
        print(f"WARNING: {w}")
    print("OK", flush=True)


if __name__ == "__main__":
    sys.exit(main())
