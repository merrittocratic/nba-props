"""Entry point: python -m nbaprops.refresh [--data-dir DIR ...] [--tidy-dir DIR] [--through DATE]
    [--since DATE] [--dry-run] [--check] [--full] [--accept-new-dictionary] [--injuries-dir DIR]

The nightly data refresh for the stat model. After it runs, the tables in --tidy-dir
(default data/tidy_long) are current through the last finished game day, so the ahead model's
forecast (nbaprops.upcoming, forecast, likelihoods, scenarios, weeksheet, absent) can run in the
morning. It is meant to run on the Mac Mini through launchd
(deploy/launchd/com.merritt.nba-props.refresh.plist; README "Scheduling").

    uv run python -m nbaprops.refresh --data-dir data --data-dir DIR_WITH_OLD_SEASONS
    uv run python -m nbaprops.refresh --dry-run      # what would be fetched and rebuilt; no
                                                     # request, nothing written
    uv run python -m nbaprops.refresh --check        # the check block only; no request, nothing
                                                     # written

What it does, in order:

1. Which game days are missing. The window runs from LOOKBACK_DAYS before the newest game day
   in games.parquet (or --since) to --through (default: yesterday, US Eastern; game days are
   Eastern days, whatever the machine's own time zone). For each day the latest stored ESPN
   scoreboard is read from the manifests of every --data-dir. A day with no scoreboard, or
   whose stored scoreboard still has a game that is not over (scheduled, in progress,
   delayed), gets a new scoreboard (unless the stored one is less than REFETCH_MIN_AGE old).
   A game is finished when ESPN says STATUS_FINAL; postponed and cancelled games are over but
   never recorded. A finished game is complete when it is in games.parquet and has play-by-play
   in plays.parquet. An incomplete one is read from a stored summary if that summary is final
   with a box score and plays; otherwise its summary is fetched (again, if the stored copy is
   older than REFETCH_MIN_AGE). Requests go one at a time with REQUEST_PAUSE between them,
   through the same Recorder, raw store, manifest and request labels as nbaprops.outcomes, so
   nbaprops.outcomes, tidy and plays read the new files like any other. Fetches are stored
   under the FIRST --data-dir only; the others are read, never written. ESPN's public site API
   needs no key; there is no Odds API call anywhere in this job.

2. The tidy tables, incrementally. games, box_scores, plays and stints are built per game by
   the existing parsers (nbaprops.plays.load, which calls tidy.parse_summary, and
   nbaprops.lineups.build) for the new games only, and appended: every old row is kept as it
   is (a game that had no plays and now has them is replaced whole). Plays and stints are
   ordered as the full build orders them (by game id, then the game's own order), so an
   appended table equals a full rebuild. --full rebuilds the four tables from every stored
   summary instead (minutes, not seconds). Only finished games go in.

3. features_wide.parquet and its dictionary, in full (nbaprops.wide.build has no incremental
   mode; every feature uses earlier games only, so old rows do not change). The dictionary must
   be the one already on disk (922 features expected); if it is not, features are not written
   and the run fails, unless --accept-new-dictionary. docs/feature_dictionary.md is not
   written (the job runs on the production machine; regenerate it with nbaprops.wide).

4. injuries.parquet from the stored ESPN injury lists (nbaprops.injuries.build_table, read
   only) when --injuries-dir (default: the first --data-dir) has raw/espn_injuries; written
   only when it changed.

Writes are atomic: each table goes to a hidden temp file in the tidy dir and is renamed over
the old one only after every table has been built and checked (no game of the old tables may
be missing from the new ones). A crash leaves the old files; a reader never sees half a file.
Nothing is deleted. A run that finds nothing new writes nothing (no table, no refresh_info.json).
A lock file (.refresh.lock in the tidy dir) keeps two runs apart.

The check block ends every run: the latest game day in each table, games and player-games added,
row counts before and after, finished games still missing from a table, games not over yet, the
feature count and whether the dictionary changed, duplicates on each table's natural keys, how
many cells of old feature rows changed, requests made, and time and peak memory per stage. It
is printed and, when anything was written, saved to <tidy-dir>/refresh_info.json.

Exit code 1, with lines starting FAIL, in two kinds of case. Blocking (nothing is written):
duplicate keys in a table, a feature count other than 922 or a feature missing from the table,
a dictionary that differs from the one on disk, or a game of the old tables missing from the new.
Data gaps (the games that did come in are written, since a fuller table is better than an older
one, and the run still fails): the newest finished game day is not in every table, a finished
game in the window has no box score, an ESPN request failed, or a day in the window has no
scoreboard. Exit code 3 when another run holds the lock.

Expectation (written 2026-12-11 before any run):
About 7 to 8 missing game days and 50 to 60 games to fetch, two to three ESPN requests a game.
The tidy rebuild takes 2 to 6 minutes in full and features_wide about 15 to 60 seconds, so the
whole job is under 10 minutes and under 8 GB. Old games' rows and all 922 features are
unchanged after the append. A second run makes no requests. The Mini is missing the pre-2023
raw history, a few GB.

Observed (2026-12-11, laptop, into a scratch copy of data/tidy_long, real folders untouched):
7 missing game days (2026-12-04 to 2026-12-10) and 30 games, not 50 to 60 (2, 2, 7, 4, 2, 0 and
13 games a day). One scoreboard and one summary a game: 46 requests over two runs, 9 of them
timeouts (Errno 60) on the first run, which fetched 3 of 7 scoreboards and 17 summaries, wrote
them and exited 1 with FAIL lines for the four days without a scoreboard; the second run
fetched just those 4 scoreboards and 13 summaries and exited 0. Added: 30 games, 772 box-score
rows, 14,699 plays, 1,053 stints, 662 feature rows. Time: 266 s and 66 s, nearly all of it
ESPN; without the waits about 45 s (tables 2 s, features 31 s, writes 5 to 8 s). A --full
rebuild took 140 s (tables 98 s). Memory was NOT under 8 GB: 11.2 GB peak incremental (features
build 10.3), 14.1 GB peak with --full; reading the old tables alone is 2.5 GB. Old games' rows
are identical in games, box_scores, plays and stints (schemas too); in features_wide every
feature and target of the 224,978 old rows is unchanged except the six game-market features of
187 rows (9 games of 2026-11-20 to 2026-11-27), and those differ the same way when features are
rebuilt from the unchanged old tables: game_lines.parquet was rebuilt after features_wide was,
not an effect of the append. The incremental tables equal a --full rebuild (plays, stints,
features byte for byte; games and box_scores the same rows in another order). A run straight
after made no request and changed no file, mtimes included. The Mini lacks 2.6 GB of ESPN
files (2.5 GB for 2018-19 to 2022-23, 117 MB for 2026-10-30 to 2026-12-03).
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import logging
import os
import re
import resource
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import lineups, outcomes, plays, wide
from nbaprops.http import Http, Response, UrllibHttp
from nbaprops.recorder import Recorder, utcnow
from nbaprops.snapshots import ET
from nbaprops.storage import Manifest, RawStore
from nbaprops.tidy import local_path

log = logging.getLogger("nbaprops")

LOOKBACK_DAYS = 7  # days before the newest stored game day that are looked at again
REFETCH_MIN_AGE = timedelta(hours=1)  # a stored scoreboard or summary younger than this is
# not fetched again, so a second run straight after makes no request
REQUEST_PAUSE = 1.0  # seconds between ESPN requests
FINAL = "STATUS_FINAL"
OVER = {FINAL, "STATUS_POSTPONED", "STATUS_CANCELED"}  # nothing more will happen that day
EXPECTED_FEATURES = 922
TABLES = ("games", "box_scores", "plays", "stints")
KEYS = {
    "games": ["espn_game_id"],
    "box_scores": ["espn_game_id", "espn_player_id"],
    "plays": ["espn_game_id", "play_id"],
    "stints": ["espn_game_id", "stint"],
    "features_wide": ["espn_game_id", "espn_player_id"],
}
# plays columns nbaprops.wide (with gamefeatures and pairs) never reads; dropped before the
# feature build to save memory (play_id stays: it is the key the duplicate check uses)
UNUSED_PLAY_COLUMNS = ["text", "wallclock", "sequence", "clock_seconds", "sub_out_id",
                       "steal_id", "block_id", "text_distance"]  # fmt: skip
TMP_PREFIX = ".refresh-tmp-"
LOCK_NAME = ".refresh.lock"
INFO_NAME = "refresh_info.json"
_SCOREBOARD = re.compile(r"GET scoreboard dates=(\d{8})")
_SUMMARY = re.compile(r"GET summary event=(\d+)")


class RefreshError(RuntimeError):
    """A data problem that must stop the run before anything is written."""


# --------------------------------------------------------------------------- small helpers


def say(msg: str) -> None:
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def peak_gb() -> float:
    """Peak resident memory of this process so far (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1e9 if sys.platform == "darwin" else 1e6), 2)


def eastern_yesterday(now: datetime) -> date:
    """The last full US Eastern day before `now` (an aware datetime)."""
    return now.astimezone(ET).date() - timedelta(days=1)


def day_of(tip_utc: pd.Series) -> pd.Series:
    """Eastern game day of each tip-off."""
    return pd.to_datetime(tip_utc, utc=True).dt.tz_convert(ET).dt.date


class CountingHttp:
    """Counts the requests sent through it (the check block reports them)."""

    def __init__(self, inner: Http):
        self.inner = inner
        self.count = 0

    def get(self, url: str, params=None) -> Response:
        self.count += 1
        return self.inner.get(url, params)

    def post_json(self, url: str, payload) -> Response:  # not used here; part of the protocol
        self.count += 1
        return self.inner.post_json(url, payload)


# --------------------------------------------------------------------------- stored ESPN files


@dataclass
class Stored:
    """Latest stored ESPN scoreboard per day and summary per game, across the data dirs."""

    boards: dict[date, tuple[str, str]] = field(default_factory=dict)  # day -> (fetched_at, path)
    summaries: dict[str, tuple[str, str]] = field(default_factory=dict)  # id -> (fetched_at, path)

    def add(self, row: dict, data_dir: Path) -> None:
        if row["source"] != outcomes.SOURCE or row["status"] != "200" or not row.get("path"):
            return
        path = local_path(Path(data_dir), row["path"])
        stamp = row["fetched_at"]
        if m := _SCOREBOARD.match(row["request"]):
            day = datetime.strptime(m.group(1), "%Y%m%d").date()
            if day not in self.boards or stamp >= self.boards[day][0]:
                self.boards[day] = (stamp, path)
        elif m := _SUMMARY.match(row["request"]):
            gid = m.group(1)
            if gid not in self.summaries or stamp >= self.summaries[gid][0]:
                self.summaries[gid] = (stamp, path)


def read_stored(data_dirs: list[Path]) -> Stored:
    stored = Stored()
    for d in data_dirs:
        for row in Manifest(d).rows():
            stored.add(row, d)
    return stored


def board_events(path: str) -> list[dict]:
    body = json.loads(Path(path).read_bytes())
    return [
        {
            "id": str(e["id"]),
            "status": e["status"]["type"]["name"],
            "label": f"{e.get('shortName', '')} {e.get('date', '')}",
        }
        for e in body.get("events", [])
    ]


def summary_state(path: str) -> dict:
    """What a stored summary holds: final or not, box-score rows, plays."""
    s = json.loads(Path(path).read_bytes())
    comp = s.get("header", {}).get("competitions", [{}])[0]
    return {
        "final": comp.get("status", {}).get("type", {}).get("name") == FINAL,
        "box": outcomes.count_box_rows(s),
        "plays": len(s.get("plays") or []),
    }


def age(stamp: str, now: datetime) -> timedelta:
    return now - datetime.fromisoformat(stamp)


# --------------------------------------------------------------------------- tables on disk


def read_tables(tidy: Path) -> dict[str, pd.DataFrame | None]:
    out = {}
    for name in TABLES:
        path = tidy / f"{name}.parquet"
        out[name] = pd.read_parquet(path) if path.exists() else None
    return out


def ids_of(table: pd.DataFrame | None) -> set[str]:
    return set() if table is None else set(table.espn_game_id.astype(str).unique())


# --------------------------------------------------------------------------- step 1: fetch


@dataclass
class Plan:
    days: list[date]
    boards_to_fetch: list[date] = field(default_factory=list)
    summaries_to_fetch: list[tuple[str, date, str]] = field(default_factory=list)  # id, day, label
    to_parse: dict[str, str] = field(default_factory=dict)  # id -> summary path
    finals: dict[str, date] = field(default_factory=dict)  # every finished game in the window
    not_over: list[dict] = field(default_factory=list)  # games in the window not over yet
    no_board: list[date] = field(default_factory=list)  # days still without a scoreboard
    eligible: set[str] = field(default_factory=set)  # finished, in the window, NBA phases


def plan_boards(stored: Stored, days: list[date], now: datetime) -> list[date]:
    """Days whose scoreboard must be fetched: none stored, or a game on it not over yet."""
    todo = []
    for day in days:
        if day not in stored.boards:
            todo.append(day)
            continue
        stamp, path = stored.boards[day]
        events = board_events(path)
        if any(e["status"] not in OVER for e in events) and age(stamp, now) >= REFETCH_MIN_AGE:
            todo.append(day)
    return todo


def plan_games(plan: Plan, stored: Stored, have: set[str], with_plays: set[str], now: datetime):
    """Finished games in the window that are not complete: read from a stored summary, or fetch."""
    for day in plan.days:
        if day not in stored.boards:
            plan.no_board.append(day)
            continue
        for e in board_events(stored.boards[day][1]):
            if e["status"] not in OVER:
                plan.not_over.append({"id": e["id"], "day": str(day), "status": e["status"]})
            if e["status"] != FINAL:
                continue
            plan.finals[e["id"]] = day
            if e["id"] in have and e["id"] in with_plays:
                continue
            kept = stored.summaries.get(e["id"])
            state = summary_state(kept[1]) if kept else None
            if state and state["final"] and state["box"] and state["plays"]:
                plan.to_parse[e["id"]] = kept[1]
            elif kept is None or age(kept[0], now) >= REFETCH_MIN_AGE:
                plan.summaries_to_fetch.append((e["id"], day, e["label"]))
            elif state and state["final"] and state["box"] and e["id"] not in have:
                plan.to_parse[e["id"]] = kept[1]  # no plays yet; box score now, plays later


def fetch_board(rec: Recorder, day: date) -> None:
    key = day.strftime("%Y%m%d")
    rec.fetch(
        outcomes.SOURCE,
        f"GET scoreboard dates={key}",
        lambda: rec.http.get(f"{outcomes.BASE}/scoreboard", [("dates", key), ("limit", "50")]),
        count_rows=lambda body: len(body.get("events", [])),
    )
    rec.sleep(REQUEST_PAUSE)


def fetch_summary(rec: Recorder, gid: str, label: str) -> None:
    rec.fetch(
        outcomes.SOURCE,
        f"GET summary event={gid} ({label})",
        lambda: rec.http.get(f"{outcomes.BASE}/summary", [("event", gid)]),
        count_rows=outcomes.count_box_rows,
    )
    rec.sleep(REQUEST_PAUSE)


# --------------------------------------------------------------------------- step 2: tables


def parse_games(paths: dict[str, str]) -> dict[str, pd.DataFrame]:
    """New games -> games, box_scores, plays (with stint) and stints, by the existing parsers.
    Games that are not final in their summary are left out."""
    rows = [
        {"source": outcomes.SOURCE, "status": "200", "request": f"GET summary event={g}", "path": p}
        for g, p in paths.items()
    ]
    if not rows:
        return {}
    new_plays, games, box = plays.load(rows)
    final = set(games.loc[games.status == FINAL, "espn_game_id"])
    games = games[games.espn_game_id.isin(final)].reset_index(drop=True)
    box = box[box.espn_game_id.isin(final)].reset_index(drop=True)
    new_plays = new_plays[new_plays.espn_game_id.isin(final)].reset_index(drop=True)
    stints = pd.DataFrame(columns=lineups.STINT_COLUMNS)
    if len(new_plays):
        new_plays["stint"], stints = lineups.build(new_plays, box)
    else:
        new_plays["stint"] = pd.Series(dtype="int32")
    return {"games": games, "box_scores": box, "plays": new_plays, "stints": stints}


def _plays_types(df: pd.DataFrame) -> pd.DataFrame:
    """The dtypes nbaprops.plays.load gives (categories over the whole table)."""
    for c in plays.CATEGORIES:
        df[c] = df[c].astype(object).astype("category")
    for c in ("home", "made"):
        df[c] = df[c].astype("boolean")
    for c in ("points_attempted", "x", "y", "text_distance"):
        df[c] = df[c].astype("Int16")
    df["stint"] = df["stint"].astype("int32")
    return df


def merge_tables(old: dict, new: dict) -> tuple[dict, list[str], list[str]]:
    """Old tables plus new games. A new game already in the old tables replaces them only when
    it brings plays the old copy lacked. Returns (tables, added ids, replaced ids)."""
    have = ids_of(old["games"])
    old_play_ids = ids_of(old["plays"])
    new_ids = list(new["games"].espn_game_id) if new else []
    add = [g for g in new_ids if g not in have]
    with_plays = ids_of(new["plays"]) if new else set()
    replace = [g for g in new_ids if g in have and g not in old_play_ids and g in with_plays]
    take = set(add) | set(replace)
    out = {}
    for name in TABLES:
        o = old[name]
        n = new[name][new[name].espn_game_id.isin(take)] if new else None
        if o is None:
            merged = n
        elif n is None or n.empty:
            merged = o
        else:
            o = o[~o.espn_game_id.isin(set(replace))]
            if name == "plays":
                o, n = (
                    o.astype({c: object for c in plays.CATEGORIES}),
                    n.astype({c: object for c in plays.CATEGORIES}),
                )
            merged = pd.concat([o, n], ignore_index=True)
        if merged is not None and name in ("plays", "stints"):
            # the full build's order: game id, then the game's own order (kept by a stable sort)
            merged = merged.sort_values("espn_game_id", kind="stable").reset_index(drop=True)
        if merged is not None and name == "plays":
            merged = _plays_types(merged)
        out[name] = merged
    return out, add, replace


# --------------------------------------------------------------------------- writing


def atomic_write(frame_or_text, path: Path) -> Path:
    """Write to a hidden temp file next to `path`; the caller renames it with commit()."""
    if path.is_symlink():
        raise RefreshError(f"{path} is a link; refusing to replace it (write the real file)")
    tmp = path.parent / f"{TMP_PREFIX}{path.name}"
    if isinstance(frame_or_text, str):
        tmp.write_text(frame_or_text)
    else:
        frame_or_text.to_parquet(tmp, index=False)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    return tmp


def commit(pending: list[tuple[Path, Path]]) -> None:
    for tmp, path in pending:
        os.replace(tmp, path)


def clear_temps(tidy: Path) -> None:
    for tmp in tidy.glob(f"{TMP_PREFIX}*"):
        tmp.unlink()


@contextmanager
def locked(tidy: Path):
    tidy.mkdir(parents=True, exist_ok=True)
    with open(tidy / LOCK_NAME, "a") as f:  # "a": opening does not touch the mtime
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- the check block


def duplicates(table: pd.DataFrame | None, keys: list[str]) -> int:
    return 0 if table is None else int(table.duplicated(keys).sum())


def latest_day(ids: pd.Series, game_days: pd.Series) -> str | None:
    days = ids.astype(str).map(game_days).dropna()
    return str(days.max()) if len(days) else None


def old_rows_changed(old: pd.DataFrame, new: pd.DataFrame, names: list[str]) -> dict:
    """Cells of the old feature rows that differ in the new table (NaN equal to NaN), for the
    features and, apart, for the targets."""
    keys = KEYS["features_wide"]
    a = old.set_index(keys)
    b = new.set_index(keys).reindex(a.index)

    def changed(cols: list[str]) -> np.ndarray:
        x, y = a[cols].to_numpy(dtype="float64"), b[cols].to_numpy(dtype="float64")
        return (~((x == y) | (np.isnan(x) & np.isnan(y)))).sum(axis=0)

    cols = [c for c in names if c in a.columns and c in b.columns]
    targets = [c for c in wide.TARGETS if c in a.columns and c in b.columns]
    per = changed(cols)
    return {
        "old_rows": int(len(a)),
        "old_rows_missing_now": int(len(a) - a.index.isin(new.set_index(keys).index).sum()),
        "features_compared": len(cols),
        "cells_changed": int(per.sum()),
        "features_changed": {c: int(n) for c, n in zip(cols, per, strict=True) if n},
        "target_cells_changed": int(changed(targets).sum()),
    }


def check_block(
    tables: dict,
    features: pd.DataFrame | None,
    dictionary: pd.DataFrame | None,
    plan: Plan,
    old_dictionary: pd.DataFrame | None,
) -> tuple[dict, list[str], list[str]]:
    """The figures, the data gaps and the blocking problems (both empty when all is well)."""
    games = tables["games"]
    fails: list[str] = []  # data gaps: what was gained is still written, the exit is 1
    blockers: list[str] = []  # nothing is written
    info: dict = {}
    if games is None:
        fails.append("no games table")
        game_days = pd.Series(dtype=object)
    else:
        game_days = pd.Series(
            day_of(games.tip_utc).to_numpy(), index=games.espn_game_id.astype(str)
        )
    per_table = {}
    present = {}
    for name in (*TABLES, "features_wide"):
        t = features if name == "features_wide" else tables[name]
        if t is None:
            per_table[name] = {"rows": 0, "latest_day": None, "duplicates": 0}
            present[name] = set()
            continue
        ids = t.espn_game_id.astype(str)
        present[name] = set(ids.unique())
        dup = duplicates(t, KEYS[name])
        per_table[name] = {
            "rows": int(len(t)),
            "games": len(present[name]),
            "latest_day": latest_day(pd.Series(sorted(present[name])), game_days),
            "duplicates": dup,
        }
        if dup:
            blockers.append(f"{name}: {dup} duplicate rows on {KEYS[name]}")
    info["tables"] = per_table

    newest = max(plan.finals.values()) if plan.finals else None
    info["newest_finished_day"] = None if newest is None else str(newest)
    missing = []
    for gid, day in sorted(plan.finals.items(), key=lambda kv: (kv[1], kv[0])):
        need = list(TABLES) + (["features_wide"] if gid in plan.eligible else [])
        gone = [n for n in need if gid not in present[n]]
        if gone:
            missing.append({"id": gid, "day": str(day), "missing_from": gone})
    info["finished_games_missing"] = missing
    for m in missing:
        if {"games", "box_scores"} & set(m["missing_from"]):
            fails.append(f"finished game {m['id']} on {m['day']} has no box score")
    if newest is not None:
        on_newest = [g for g, d in plan.finals.items() if d == newest]
        for name in (*TABLES, "features_wide"):
            want = [g for g in on_newest if name != "features_wide" or g in plan.eligible]
            if want and not any(g in present[name] for g in want):
                fails.append(f"newest finished day {newest} is not in {name}")
    info["games_not_over"] = plan.not_over
    info["days_without_scoreboard"] = [str(d) for d in plan.no_board]
    if plan.no_board:
        fails.append(f"no scoreboard for {', '.join(str(d) for d in plan.no_board)}")

    if dictionary is not None:
        n = len(dictionary)
        info["features"] = n
        if n != EXPECTED_FEATURES:
            blockers.append(f"{n} features, {EXPECTED_FEATURES} expected")
        if features is not None:
            absent = [c for c in dictionary.name if c not in features.columns]
            if absent:
                blockers.append(f"features_wide lacks {len(absent)} dictionary features")
    if old_dictionary is not None and dictionary is not None:
        same = old_dictionary.reset_index(drop=True).equals(dictionary.reset_index(drop=True))
        info["dictionary_unchanged"] = bool(same)
    return info, fails, blockers


def print_check(info: dict, fails: list[str]) -> None:
    note = " (tables as they are on disk)" if info.get("mode") in ("check", "dry-run") else ""
    print(f"\n=== refresh check{note} ===", flush=True)
    for name, t in info.get("tables", {}).items():
        before = t.get("rows_before")
        grow = "" if before is None else f" (before {before:,}, +{t['rows'] - before:,})"
        print(
            f"{name:14s} rows {t['rows']:>10,}{grow}  latest game day {t['latest_day']}"
            f"  duplicates {t['duplicates']}"
        )
    for key in (
        "newest_finished_day",
        "games_added",
        "games_replaced",
        "player_games_added",
        "features",
        "dictionary_unchanged",
        "requests",
        "scoreboards_fetched",
        "summaries_fetched",
        "fetch_failures",
        "elapsed_seconds",
        "peak_memory_gb",
    ):
        if key in info:
            print(f"{key}: {info[key]}")
    if "old_feature_rows" in info:
        o = info["old_feature_rows"]
        print(
            f"old feature rows: {o['old_rows']:,}, missing now {o['old_rows_missing_now']},"
            f" feature cells changed {o['cells_changed']:,}, target cells changed"
            f" {o['target_cells_changed']}"
        )
        if o["features_changed"]:
            top = sorted(o["features_changed"].items(), key=lambda kv: -kv[1])[:15]
            print(
                f"  {len(o['features_changed'])} features changed (all in {INFO_NAME}); most:",
                ", ".join(f"{k} ({v})" for k, v in top),
            )
            print(
                "  (old rows change when a game is added BEFORE them, e.g. a day filled in"
                " late, or when an input such as game_lines.parquet changed; appending newer"
                " games alone changes none)"
            )
    print(f"finished games missing from a table: {len(info.get('finished_games_missing', []))}")
    for m in info.get("finished_games_missing", [])[:20]:
        print(f"  {m['id']} {m['day']}: {', '.join(m['missing_from'])}")
    if info.get("games_not_over"):
        print(f"games not over yet (not recorded): {len(info['games_not_over'])}")
        for g in info["games_not_over"][:20]:
            print(f"  {g['id']} {g['day']} {g['status']}")
    for stage in info.get("stages", []):
        print(f"stage {stage['stage']:10s} {stage['seconds']:7.1f} s  peak {stage['peak_gb']} GB")
    if fails:
        for reason in fails:
            print(f"FAIL: {reason}", flush=True)
    else:
        print("OK", flush=True)


# --------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.refresh", description=__doc__)
    p.add_argument(
        "--data-dir",
        action="append",
        type=Path,
        help="repeat to combine data dirs; fetches go to the first (default: data)",
    )
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument(
        "--through",
        type=date.fromisoformat,
        default=None,
        help="last game day to bring in (default: yesterday, US Eastern)",
    )
    p.add_argument(
        "--since",
        type=date.fromisoformat,
        default=None,
        help=f"first day to look at (default: {LOOKBACK_DAYS} days before the newest"
        " game day in games.parquet)",
    )
    p.add_argument("--dry-run", action="store_true", help="list; no request, nothing written")
    p.add_argument("--check", action="store_true", help="the check block only; nothing written")
    p.add_argument(
        "--full", action="store_true", help="rebuild the four tidy tables from every stored summary"
    )
    p.add_argument(
        "--accept-new-dictionary",
        action="store_true",
        help="write features even when the dictionary differs from the one on disk",
    )
    p.add_argument(
        "--injuries-dir",
        type=Path,
        default=None,
        help="data dir with raw/espn_injuries (default: the first --data-dir)",
    )
    p.add_argument(
        "--no-old-row-check",
        action="store_true",
        help="skip comparing old feature rows (saves memory and about 10 s)",
    )
    return p.parse_args(argv)


def window(args, games: pd.DataFrame | None, stored: Stored, now: datetime) -> list[date]:
    through = args.through or eastern_yesterday(now)
    if through > now.astimezone(ET).date():
        raise RefreshError(f"--through {through} is in the future (Eastern)")
    if args.since is not None:
        start = args.since
    elif games is not None and len(games):
        start = day_of(games.tip_utc).max() - timedelta(days=LOOKBACK_DAYS)
    elif stored.boards:
        start = max(stored.boards) - timedelta(days=LOOKBACK_DAYS)
    else:
        start = through
    if start > through:
        raise RefreshError(f"nothing to look at: the window starts {start}, after {through}")
    return [start + timedelta(days=k) for k in range((through - start).days + 1)]


def run(
    argv: list[str] | None = None,
    http: Http | None = None,
    clock=utcnow,
    build_features=wide.build,
    sleep=time.sleep,
) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_dirs = args.data_dir or [Path("data")]
    tidy = args.tidy_dir
    if args.dry_run or args.check:  # read only: no lock file, nothing written
        try:
            return _run(args, data_dirs, tidy, http, clock, build_features, sleep)
        except RefreshError as e:
            say(f"FAIL: {e}")
            return 1
    with locked(tidy) as ok:
        if not ok:
            say(f"FAIL: another refresh holds {tidy / LOCK_NAME}")
            return 3
        try:
            return _run(args, data_dirs, tidy, http, clock, build_features, sleep)
        except RefreshError as e:
            say(f"FAIL: {e}")
            clear_temps(tidy)
            return 1
        except Exception as e:  # a crash must leave a FAIL line, no temp file and a non-zero exit
            log.exception("refresh crashed")
            say(f"FAIL: crashed ({type(e).__name__}: {e}); old tables left as they were")
            clear_temps(tidy)
            return 1


def _run(args, data_dirs, tidy, http, clock, build_features, sleep) -> int:
    t0 = time.time()
    stages: list[dict] = []
    lap = [time.time()]

    def stage(name: str) -> None:
        now_t = time.time()
        stages.append({"stage": name, "seconds": round(now_t - lap[0], 1), "peak_gb": peak_gb()})
        say(f"stage {name}: {now_t - lap[0]:.1f} s, peak memory so far {peak_gb()} GB")
        lap[0] = now_t

    now = clock()
    writing = not (args.dry_run or args.check)
    if writing:
        clear_temps(tidy)
    old = read_tables(tidy)
    stored = read_stored(data_dirs)
    days = window(args, old["games"], stored, now)
    say(
        f"window {days[0]} to {days[-1]} ({len(days)} days); data dirs: "
        + ", ".join(str(d) for d in data_dirs)
        + ("" if not writing else f"; fetches go to {data_dirs[0]}")
    )
    have, with_plays = ids_of(old["games"]), ids_of(old["plays"])
    old_ids = {n: ids_of(old[n]) for n in TABLES}
    old_rows = {n: None if old[n] is None else len(old[n]) for n in TABLES}
    stage("read")

    # ---- step 1: what is missing, and fetch it
    counting = CountingHttp(http or UrllibHttp())
    rec = Recorder(
        counting, RawStore(data_dirs[0]), Manifest(data_dirs[0]), clock=clock, sleep=sleep
    )
    boards = [] if args.check else plan_boards(stored, days, now)
    if args.dry_run:
        say(f"would fetch scoreboards for {len(boards)} days: {', '.join(map(str, boards))}")
    elif boards:
        say(f"fetching scoreboards for {len(boards)} days: {', '.join(map(str, boards))}")
        for day in boards:
            fetch_board(rec, day)
        stored = read_stored(data_dirs)
    plan = Plan(days=days, boards_to_fetch=boards)
    plan_games(plan, stored, have, with_plays, now)
    if args.dry_run:
        plan.no_board = [d for d in plan.no_board if d not in boards]
        say(
            f"would fetch {len(plan.summaries_to_fetch)} summaries"
            + (f" (and those of the {len(boards)} days above)" if boards else "")
            + (
                ": " + ", ".join(g for g, _, _ in plan.summaries_to_fetch)
                if plan.summaries_to_fetch
                else ""
            )
        )
    elif writing and plan.summaries_to_fetch:
        say(f"fetching {len(plan.summaries_to_fetch)} game summaries")
        for gid, _, label in plan.summaries_to_fetch:
            fetch_summary(rec, gid, label)
        stored = read_stored(data_dirs)
        again = Plan(days=days)
        plan_games(again, stored, have, with_plays, clock())
        plan.to_parse.update(again.to_parse)
        plan.no_board = again.no_board
    stage("fetch")

    # ---- step 2: which games go into the tables
    if args.full:
        to_parse = {g: p for g, (_, p) in stored.summaries.items()}
    else:
        # every stored summary not in the tables yet (old seasons on a first run included),
        # plus the incomplete finished games of the window
        to_parse = {g: p for g, (_, p) in stored.summaries.items() if g not in have}
        to_parse.update(plan.to_parse)
    tables, added, replaced = old, [], []
    if args.dry_run:
        say(
            f"would parse {len(to_parse)} stored game summaries"
            + (" (full rebuild)" if args.full else "")
            + (
                " and rebuild games, box_scores, plays, stints, features_wide"
                if to_parse or boards
                else "; nothing to rebuild"
            )
        )
    elif writing:
        say(f"parsing {len(to_parse)} game summaries" + (" (full rebuild)" if args.full else ""))
        new = parse_games(to_parse)
        tables, added, replaced = merge_tables({n: None for n in TABLES} if args.full else old, new)
        if args.full:
            added, replaced = sorted(ids_of(tables["games"]) - have), []
        del new
    stage("tables")
    plan.eligible = feature_games(tables["games"], set(plan.finals))

    changed = writing and (bool(added or replaced) or args.full)
    pending: list[tuple[Path, Path]] = []
    if changed:
        # the tidy tables go to temp files now (renamed at the end, only if the check passes),
        # so the old copies and the plays columns the features never read can be let go before
        # the feature build, the step that needs the most memory
        for name in TABLES:
            path = tidy / f"{name}.parquet"
            pending.append((atomic_write(tables[name], path), path))
        tables["plays"] = tables["plays"].drop(columns=UNUSED_PLAY_COLUMNS)
        old = None
        gc.collect()
        stage("tidy temp")
    old_dictionary = _read_optional(tidy / "features_wide_dictionary.parquet")
    dictionary = old_dictionary
    if changed:
        say("building features_wide (full)")
        lines = None
        if (tidy / "game_lines.parquet").exists():
            cols = ["kind", "espn_game_id", "snapshot_ts", "home_spread", "total"]
            lines = pd.read_parquet(tidy / "game_lines.parquet", columns=cols)
        else:
            say(
                "WARNING: no game_lines.parquet in the tidy dir: the game market group is left"
                " out and the feature count will be short"
            )
        inputs = wide.prepare(
            tables["games"], tables["box_scores"], tables["plays"], tables["stints"], lines
        )
        features, dictionary = build_features(tidy, inputs=inputs)
        del inputs
        stage("features")
        info, fails, blockers = check_block(tables, features, dictionary, plan, old_dictionary)
        if not info.get("dictionary_unchanged", True) and not args.accept_new_dictionary:
            blockers.append(
                "the feature dictionary differs from the one on disk (rerun with"
                " --accept-new-dictionary if the change is meant)"
            )
        if not args.no_old_row_check and (tidy / "features_wide.parquet").exists():
            old_features = pd.read_parquet(tidy / "features_wide.parquet")
            info["old_feature_rows"] = old_rows_changed(
                old_features, features, list(dictionary.name)
            )
            del old_features
            stage("compare")
        for name in TABLES:  # history only grows
            if not old_ids[name] <= ids_of(tables[name]):
                lost = len(old_ids[name] - ids_of(tables[name]))
                blockers.append(f"{name}: {lost} games of the old table would be lost")
    else:
        features = _read_optional(tidy / "features_wide.parquet", columns=KEYS["features_wide"])
        info, fails, blockers = check_block(tables, features, None, plan, None)
        if dictionary is not None:
            info["features"] = len(dictionary)
            if len(dictionary) != EXPECTED_FEATURES:
                fails.append(f"{len(dictionary)} features, {EXPECTED_FEATURES} expected")
            names = set(_parquet_names(tidy / "features_wide.parquet"))
            lacking = [c for c in dictionary.name if c not in names]
            if lacking:
                fails.append(f"features_wide lacks {len(lacking)} dictionary features")
        else:
            fails.append("no features_wide_dictionary.parquet")

    before_f = _parquet_rows(tidy / "features_wide.parquet")
    for name in TABLES:
        info["tables"][name]["rows_before"] = old_rows[name]
    info["tables"]["features_wide"]["rows_before"] = before_f
    info.update(
        {
            "run_at_utc": now.isoformat(),
            "mode": "check"
            if args.check
            else "dry-run"
            if args.dry_run
            else "full"
            if args.full
            else "incremental",
            "window": [str(days[0]), str(days[-1])],
            "games_added": len(added),
            "games_replaced": len(replaced),
            "player_games_added": (
                len(features) - before_f if changed and before_f is not None else 0
            ),
            "requests": counting.count,
            "scoreboards_fetched": len(boards) if writing else 0,
            "summaries_fetched": len(plan.summaries_to_fetch) if writing else 0,
            "fetch_failures": rec.failures,
        }
    )
    if rec.failures:
        fails.append(f"{rec.failures} ESPN requests failed (see the log above)")

    # ---- step 3: write, only when something changed and the check passed
    if changed and not blockers:
        say(
            "writing tables (temp files, then rename)"
            + (" despite: " + "; ".join(fails) if fails else "")
        )
        for name, frame in (("features_wide", features), ("features_wide_dictionary", dictionary)):
            path = tidy / f"{name}.parquet"
            pending.append((atomic_write(frame, path), path))
    elif changed:
        say("nothing written: " + "; ".join(blockers))
        pending = []
    elif writing:
        say("nothing new: no table written")
    if writing and not blockers:
        injuries = injuries_table(args.injuries_dir or data_dirs[0], tidy)
        if injuries is not None:
            path = tidy / "injuries.parquet"
            pending.append((atomic_write(injuries, path), path))
            info["injuries_rows"] = len(injuries)
    stage("write")
    info["stages"] = stages
    info["elapsed_seconds"] = round(time.time() - t0, 1)
    info["peak_memory_gb"] = peak_gb()
    fails = blockers + fails
    info["status"] = "FAIL" if fails else "OK"
    info["fail_reasons"] = fails
    info["written"] = bool(pending)
    if pending:
        path = tidy / INFO_NAME
        pending.append((atomic_write(json.dumps(info, indent=1, default=str), path), path))
    commit(pending)
    if writing:
        clear_temps(tidy)
    print_check(info, fails)
    return 1 if fails else 0


def feature_games(games: pd.DataFrame | None, ids: set[str]) -> set[str]:
    """Of `ids`, the games that get feature rows (wide.prepare's phases and real clubs)."""
    if games is None:
        return set()
    counts = pd.concat([games.home_team, games.away_team]).value_counts()
    real = set(counts[counts >= wide.REAL_TEAM_GAMES].index)
    ok = games[
        games.season_type.isin(wide.SEASON_PHASES)
        & games.home_team.isin(real)
        & games.away_team.isin(real)
    ]
    return set(ok.espn_game_id.astype(str)) & ids


def injuries_table(data_dir: Path, tidy: Path) -> pd.DataFrame | None:
    """injuries.parquet when the stored lists changed it; None when absent or unchanged."""
    if not (Path(data_dir) / "raw" / "espn_injuries").exists():
        return None
    from nbaprops import injuries

    table = injuries.build_table(Path(data_dir))
    path = tidy / "injuries.parquet"
    if path.exists() and not path.is_symlink():
        old = pd.read_parquet(path)
        if old.reset_index(drop=True).equals(table.reset_index(drop=True)):
            return None
    return table


def _read_optional(path: Path, columns=None) -> pd.DataFrame | None:
    return pd.read_parquet(path, columns=columns) if path.exists() else None


def _parquet_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def _parquet_names(path: Path) -> list[str]:
    if not path.exists():
        return []
    import pyarrow.parquet as pq

    return pq.read_schema(path).names


def main(argv: list[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
