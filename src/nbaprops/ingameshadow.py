"""The in-game shadow run (plan_ingame_live.md, step 6, build step 3).

    python -m nbaprops.ingameshadow --for 295 --every 30   # the Mini's job (launchd, 5 minutes)
    python -m nbaprops.ingameshadow --dry-run              # what it would forecast now; no write
    python -m nbaprops.ingameshadow --check [--out-dir DIR]   # read the store: counts, gaps
    python -m nbaprops.ingameshadow --replay --night 2026-12-12 --standin --tag dry \
        --out-dir SCRATCH      # the same pass over stored snapshots, as if live

What it is. A separate job from the capture. nbaprops.livegame (the capture) stores ESPN's live
game summaries under <data-dir>/raw/espn_live/ and lists each in <data-dir>/manifest.csv. This job
makes NO request of any kind: it reads those files, and for each game in progress with a snapshot it
has not yet forecast it runs the pass of nbaprops.ingameforecast (rows and steps from
nbaprops.ingamelive, then seven forecasts) and appends the result under <data-dir>/ingame_shadow/.
A failure here cannot stop the capture (another process, no shared state, no lock in common), and
it holds no lock the capture, the refresh or the game-day jobs need (its own file,
<out-dir>/.ingameshadow.lock, only keeps two copies of this job apart).

What it stores. Nothing reaches the page, no line is read, and NO OUTCOME is stored or read: it
never opens a snapshot tagged "final" (the finished box score), and no column holds a final result.
One parquet part per read (one game's snapshot), written atomically (a temporary file in the same
folder, then a rename):

    <out-dir>/<espn_game_id>/live_<snapshot stem>.parquet           a live read
    <out-dir>/<espn_game_id>/replay-<tag>_<snapshot stem>.parquet   a replayed read (--replay)
    <out-dir>/reads.jsonl     one line per read or skipped snapshot (counts, timings, kinds)
    <out-dir>/passes.jsonl    one line per pass (games, players, seconds, peak memory)
    <out-dir>/versions.jsonl  the model-file and code hashes, a line whenever they change
    <out-dir>/state.json      the live job's state (offset into the manifest, last read per game)

Why parquet parts and not one file or jsonl: a part is never rewritten (appending to one parquet
file means rewriting it, 150 reads a game), a crash leaves either the whole part or nothing, a
half-written file is never visible, the live name is fixed by the snapshot (so a restart cannot
write a read twice) and pandas reads the folder as one table. Columns (one row per player, model):

    source, replay_tag, snapshot, read_time (the snapshot's fetch time), made_at (when this
    forecast was made), espn_game_id, espn_player_id, player_name, team, home, period, clock
    (feed clock, game minutes), game_seconds, newest_play_wallclock, n_plays, model, range_table
    (the published trees' table used, else -1 or the step trees' band), kind (appeared, listed,
    no_pregame), on_floor (the models' input), on_floor_feed (the lineup after every play held),
    started, past_scored (clock past minute 42: outside what was scored), overtime,
    so_far_min, so_far_pts, so_far_reb, so_far_ast, so_far_fg3m, pre_minutes, pre_pts, pre_reb,
    pre_ast, pre_fg3m (the five pre-game inputs used), pre_source, pre_as_of, pre_run_at (the
    daily forecast they came from), models_version, code_version, then the 19 quantiles (5% to
    95%) of the FINAL TOTAL for each target: final_minutes_q05 ... final_fg3m_q95. The rest of the
    game is final minus so_far (floating point, float32). A "no_pregame" player has one row with
    model "none" and no quantiles: his counts are stored, no forecast is made (no model ever saw a
    missing pre-game input).

Shape of the process. Start-up (imports, model files, torch) is 1.2 to 1.7 s; one pass for a
12-game slate is 1.2 s (trees) to 1.8 s (all models) in a long-lived process and 3.2 to 4.7 s as
a process of its own (step 2's review). So: one process a launchd start every 5 minutes (as the
capture is), looping for --for seconds (295) with a pass every --every seconds (30), reading
only the newest unforecast snapshot of each game. The capture stores a snapshot about once a minute
per game, so the loop sees each at most --every seconds late. With no game in progress the
process exits 0 before it loads a model or imports pandas. A game is "in progress" when its newest
live snapshot is under --active-minutes old (45) and no final snapshot has been stored for it
(state.json keeps each game's newest snapshot time, so a start between two snapshots still sees
the game); the loop ends when nothing is in progress and nothing is waiting. A summary under a
live tag that already holds the finished game (ESPN's status, or an "End Game" play) is not read.
A snapshot already forecast is never forecast again (state.json plus the fixed part name). A
snapshot that cannot be read (a file caught half written, bad json, a rebuild error) is logged
and retried on the next pass up to 3 times, then skipped for good; the other games go on.
No daily forecast (or no row for a player) makes his row "no_pregame".
Without torch (or with --no-gru) only the two tree models run; with torch and
no --no-gru the step trees and the three GRUs run too. Memory is bounded: each pass writes its
parts and drops its frames, the models are loaded once per process and only the games in
progress hold a pre-game table.

--replay runs the same pass over the stored snapshots of past nights (--night, the ET date of a
game's first snapshot, repeatable; or "all"), on a simulated clock stepping --step seconds, with
the same planning and writing code, source "replay". It never touches live parts or state.json.
--standin (laptop only, a label on every row): a player with no real daily forecast for the game
gets his row in the earliest archived forecast, else his last 2024-25 walk-forward prediction
(tidy dir). The stand-ins exercise the code and time it; they are not pre-game inputs.

--check reads the store only (reads.jsonl and the part names; the manifest, read-only, for the
count of snapshots stored but not forecast) and prints counts, games, reads per game, the gaps
between reads, rows by model and kind, the share flagged past 42. It computes no score and reads
no outcome. No score is made from this store without Steve's say (2026-27 games are a test season).

Expected (written 2026-12-19, before the first run; gates nothing). A live pass for a game night
of 10 or more games: about 1.8 s a pass with all models after the first, start-up 1.7 s, peak under
2 GB for a whole process of replayed passes and about 0.7 GB for a live pass; a night stores
roughly 100 to 200 MB of parts (about 1,800 reads of 26 players and 7 models).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
import re
import resource
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger("nbaprops.ingameshadow")

SOURCE = "espn_live"
OUT_NAME = "ingame_shadow"
STATE_NAME = "state.json"
LOCK_NAME = ".ingameshadow.lock"
READS_NAME = "reads.jsonl"
PASSES_NAME = "passes.jsonl"
VERSIONS_NAME = "versions.jsonl"
MODEL_DIR = "data/ingame_shadow_models"
EVERY_DEFAULT = 30.0
ACTIVE_MINUTES = 45.0  # a game with no new snapshot for this long is not in progress
MAX_AGE_HOURS = 6.0  # a live snapshot older than this at the first look is not forecast
MAX_ATTEMPTS = 3
ET = ZoneInfo("America/New_York")
LABEL = re.compile(r"GET summary event=(\d+) .*\[(live|final)\]")
GRU_NAMES = ["gru_s42", "gru_s43", "gru_s44", "gru_mean"]
TREE_NAMES = ["trees", "trees_refit"]
ALL_NAMES = [*TREE_NAMES, "steptrees", *GRU_NAMES]
CODE_MODULES = [
    "ingameshadow", "ingameforecast", "ingamelive", "ingamemodel", "ingame", "possseq", "possnet",
    "posstrees", "possessions", "lineups", "livegame", "plays", "tidy",
]  # fmt: skip
INFO_COLUMNS = [
    "source", "replay_tag", "snapshot", "read_time", "made_at", "espn_game_id", "espn_player_id",
    "player_name", "team", "home", "period", "clock", "game_seconds", "newest_play_wallclock",
    "n_plays", "model", "range_table", "kind", "on_floor", "on_floor_feed", "started",
    "past_scored", "overtime", "so_far_min", "so_far_pts", "so_far_reb", "so_far_ast",
    "so_far_fg3m", "pre_minutes", "pre_pts", "pre_reb", "pre_ast", "pre_fg3m", "pre_source",
    "pre_as_of", "pre_run_at", "models_version", "code_version",
]  # fmt: skip


def utcnow() -> datetime:
    return datetime.now(UTC)


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


# ---------------------------------------------------------------------------------------
# Snapshots: the manifest, read from where it was last read


@dataclass(frozen=True)
class Snap:
    gid: str
    fetched_at: datetime
    tag: str  # "live" or "final"
    path: str

    @property
    def name(self) -> str:
        return Path(self.path).stem


def local_path(data_dir: Path, path: str) -> str:
    """A manifest path re-rooted under data_dir (as nbaprops.tidy.local_path)."""
    parts = Path(path).parts
    if len(parts) >= 4 and parts[-4] == "raw":
        return str(Path(data_dir).joinpath(*parts[-4:]))
    return path


def parse_snap_row(row: list[str], data_dir: Path) -> Snap | None:
    """One manifest row (source, fetched_at, status, row_count, request_cost, request, path) as a
    Snap, or None when it is not a stored espn_live summary."""
    if len(row) < 7 or row[0] != SOURCE or row[2] != "200" or not row[6]:
        return None
    m = LABEL.match(row[5])
    if not m:
        return None
    try:
        when = datetime.fromisoformat(row[1])
    except ValueError:
        return None
    return Snap(m.group(1), when, m.group(2), local_path(data_dir, row[6]))


class Index:
    """Stored summaries by game, each game's list in fetch-time order."""

    def __init__(self) -> None:
        self.by_game: dict[str, list[Snap]] = {}
        self.times: dict[str, list[datetime]] = {}

    def add(self, snap: Snap) -> None:
        lst, ts = self.by_game.setdefault(snap.gid, []), self.times.setdefault(snap.gid, [])
        i = bisect.bisect_right(ts, snap.fetched_at)
        lst.insert(i, snap)
        ts.insert(i, snap.fetched_at)

    def upto(self, gid: str, now: datetime) -> list[Snap]:
        return self.by_game[gid][: bisect.bisect_right(self.times[gid], now)]

    def drop_old(self, before: datetime) -> None:
        for gid in [g for g, t in self.times.items() if t and t[-1] < before]:
            del self.by_game[gid], self.times[gid]


def tail_manifest(data_dir: Path, offset: int, index: Index, since: datetime) -> int:
    """Add the espn_live summary rows after byte `offset` of the manifest to `index` (rows older
    than `since` are not kept) and return the new offset: the end of the last complete line, so a
    row being written is read next time. The capture only ever appends."""
    path = Path(data_dir) / "manifest.csv"
    try:
        size = path.stat().st_size
    except OSError:
        return offset
    if size < offset:  # the file was replaced: start again
        offset = 0
    if size == offset:
        return offset
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size - offset)
    cut = data.rfind(b"\n")
    if cut < 0:
        return offset
    for line in data[: cut + 1].decode("utf-8", "replace").splitlines():
        if not line.startswith(SOURCE + ","):
            continue
        for row in csv.reader([line]):
            s = parse_snap_row(row, data_dir)
            if s is not None and s.fetched_at >= since:
                index.add(s)
    return offset + cut + 1


def index_from_captured(data_dir: Path, nights: list[str] | None) -> Index:
    """Every stored summary (nbaprops.livegame.captured) of the chosen nights (the ET date of a
    game's first snapshot; None or ["all"] is every night): the replay's source."""
    from nbaprops.livegame import captured

    idx = Index()
    for gid, shots in captured(Path(data_dir)).items():
        snaps = [Snap(gid, datetime.fromisoformat(f), t, p) for f, t, p in shots]
        live = [s for s in snaps if s.tag == "live"]
        if not live:
            continue
        night = live[0].fetched_at.astimezone(ET).strftime("%Y-%m-%d")
        if nights and "all" not in nights and night not in nights:
            continue
        for s in snaps:
            idx.add(s)
    return idx


@dataclass
class Plan:
    pending: list[Snap] = field(default_factory=list)  # newest unforecast live snapshot per game
    active: set = field(default_factory=set)  # games in progress
    finished: set = field(default_factory=set)  # games with a final snapshot stored
    stale: list[Snap] = field(default_factory=list)  # too old to forecast: skipped for good


def plan_pass(
    index: Index, games_state: dict, now: datetime, active_minutes: float, max_age_hours: float
) -> Plan:
    """What to do at `now`. The newest live snapshot of a game, if not yet forecast (or given up
    on), is pending. A snapshot tagged final is never read; it only ends the game."""
    plan = Plan()
    for gid in index.by_game:
        snaps = index.upto(gid, now)
        live = [s for s in snaps if s.tag == "live"]
        if any(s.tag == "final" for s in snaps):
            plan.finished.add(gid)
        if not live:
            continue
        newest = live[-1]
        if gid not in plan.finished and now - newest.fetched_at <= timedelta(
            minutes=active_minutes
        ):
            plan.active.add(gid)
        last = games_state.get(gid, {}).get("last")
        if last and newest.fetched_at <= datetime.fromisoformat(last):
            continue
        if now - newest.fetched_at > timedelta(hours=max_age_hours):
            plan.stale.append(newest)
        else:
            plan.pending.append(newest)
    return plan


def remember(games_state: dict, index: Index, plan: Plan, now: datetime) -> bool:
    """Note in the state each game's newest live snapshot time ("seen") and whether a final
    snapshot is stored ("final"). A later start reads the manifest only from where the last one
    stopped, so without this it would see no game in progress until the capture stored another
    snapshot, and exit. True when something changed."""
    changed = False
    for gid in index.by_game:
        live = [s for s in index.upto(gid, now) if s.tag == "live"]
        g = games_state.setdefault(gid, {"reads": 0, "bad": {}})
        if live and g.get("seen") != live[-1].fetched_at.isoformat():
            g["seen"] = live[-1].fetched_at.isoformat()
            changed = True
        if gid in plan.finished and not g.get("final"):
            g["final"] = True
            changed = True
    return changed


def remembered_active(games_state: dict, now: datetime, active_minutes: float) -> set:
    """Games an earlier start saw in progress: newest live snapshot under active_minutes old
    and no final snapshot stored."""
    out = set()
    for gid, g in games_state.items():
        if g.get("final") or not g.get("seen"):
            continue
        if now - datetime.fromisoformat(g["seen"]) <= timedelta(minutes=active_minutes):
            out.add(gid)
    return out


def forget_old_games(games_state: dict, now: datetime, hours: float = 48.0) -> None:
    """Drop games whose newest snapshot is older than `hours`: the state file stays small."""
    for gid in list(games_state):
        g = games_state[gid]
        when = max([t for t in (g.get("seen"), g.get("last")) if t], default=None)
        if when and now - datetime.fromisoformat(when) > timedelta(hours=hours):
            del games_state[gid]


def game_over(body: dict) -> bool:
    """A summary stored under a live tag that already holds the finished game (ESPN's own status
    says so, or the log has its "End Game" play): it is the final box score under another name,
    so it is not read."""
    try:
        comp = ((body.get("header") or {}).get("competitions") or [{}])[0]
        st = (comp.get("status") or {}).get("type") or {}
        if st.get("state") == "post" or st.get("completed") is True:
            return True
        tail = (body.get("plays") or [])[-3:]
        return any(((p.get("type") or {}).get("text") or "") == "End Game" for p in tail)
    except (AttributeError, IndexError, TypeError):
        return False


# ---------------------------------------------------------------------------------------
# Models and versions


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def choose_models(requested: list[str] | None, torch_ok: bool, no_gru: bool, model_dir: Path):
    """(names to run, {dropped name: why}). Step trees import torch (nbaprops.posstrees reads
    possnet); the GRUs need torch and their files; --no-gru drops the GRUs only."""
    model_dir = Path(model_dir)
    names, dropped = [], {}
    for n in requested or ALL_NAMES:
        if n not in ALL_NAMES:
            raise ValueError(f"unknown model {n!r}; choose from {ALL_NAMES}")
        if n in GRU_NAMES and no_gru:
            dropped[n] = "--no-gru"
        elif n in ("steptrees", *GRU_NAMES) and not torch_ok:
            dropped[n] = "torch is not installed"
        elif n in TREE_NAMES + ["steptrees"] and not (model_dir / f"{n}.pkl").exists():
            dropped[n] = f"{n}.pkl is not in {model_dir}"
        elif n in GRU_NAMES:
            seeds = GRU_NAMES[:3] if n == "gru_mean" else [n]
            miss = [s for s in seeds if not (model_dir / "possnet" / s / "model.pt").exists()]
            if miss:
                dropped[n] = f"no model files for {miss} in {model_dir}"
                continue
            names.append(n)
        else:
            names.append(n)
    return names, dropped


def models_version(model_dir: Path) -> str:
    """A short hash of every file under the model folder (names and bytes)."""
    files = [p for p in sorted(Path(model_dir).rglob("*")) if p.is_file()]
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(model_dir)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def code_version() -> str:
    """A short hash of the source of the modules the pass runs (found without importing them)."""
    h = hashlib.sha256()
    for m in CODE_MODULES:
        spec = importlib.util.find_spec(f"nbaprops.{m}")
        if spec and spec.origin and os.path.exists(spec.origin):
            h.update(m.encode())
            h.update(Path(spec.origin).read_bytes())
    return h.hexdigest()[:12]


class Runtime:
    """The models and the pass. Loaded the first time there is something to forecast."""

    def __init__(self, model_dir: Path, requested: list[str] | None, no_gru: bool, device: str):
        self.model_dir = Path(model_dir)
        self.names, self.dropped = choose_models(
            requested, torch_available(), no_gru, self.model_dir
        )
        self.device = device
        self.models = None
        self.models_version = ""
        self.code_version = ""
        self.load_seconds = 0.0

    @property
    def with_steps(self) -> bool:
        return bool({"steptrees", *GRU_NAMES} & set(self.names))

    def load(self) -> None:
        if self.models is not None:
            return
        from nbaprops import ingameforecast as fc

        t0 = time.time()
        if not self.names:
            raise RuntimeError(f"no model can run: {self.dropped}")
        self.models = fc.load_models(self.model_dir, self.names, self.device)
        self.models_version = models_version(self.model_dir)
        self.code_version = code_version()
        self.load_seconds = time.time() - t0
        for n, why in self.dropped.items():
            log.warning("model %s is not run: %s", n, why)
        log.info("models %s loaded in %.1f s", self.names, self.load_seconds)

    def read(self, body: dict, pregame):
        """(LiveRead or None, newest play wallclock text) of one parsed summary."""
        from nbaprops import ingamelive as il
        from nbaprops.livegame import box_frame, plays_frame
        from nbaprops.tidy import parse_summary

        plays = plays_frame(body)
        box = box_frame(body)
        if len(plays) < il.MIN_PLAYS or len(box) == 0:
            return None, ""
        game = parse_summary(body)[0]
        pre = pregame(str(game["espn_game_id"]), game.get("tip_utc"), box.espn_player_id)
        r = il.read_frames(
            str(game["espn_game_id"]), plays, box, game, pre, with_steps=self.with_steps
        )
        wall = plays.wallclock.max()
        return r, ("" if wall is None or wall != wall else wall.isoformat())

    def forecast(self, reads: list):
        from nbaprops import ingameforecast as fc

        return fc.forecast_reads(reads, self.models, self.names)


# ---------------------------------------------------------------------------------------
# Pre-game inputs


class Pregame:
    """The five pre-game inputs for a game's players: the most recent daily forecast run BEFORE
    the game's tip that has a row for the game (nbaprops.daily: the archive of each day's first
    forecast and the current forecast; the <stat>_mean columns, before the absence shift).
    One table per game is built at the first read and kept while the game is in progress."""

    COLS = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m"]

    def __init__(self, data_dir: Path, standin: bool = False, tidy_dir: Path | None = None):
        self.dir = Path(data_dir) / "site_build"
        self.standin = standin
        self.tidy_dir = Path(tidy_dir) if tidy_dir else None
        self.cands: list[dict] | None = None
        self.tables: dict[str, object] = {}
        self.games: dict[str, object] = {}
        self.wf = None

    def candidates(self) -> list[dict]:
        """Forecast files with their run times (info json read, tables not), oldest run first."""
        if self.cands is not None:
            return self.cands
        import pandas as pd

        files = sorted((self.dir / "archive").glob("forecast_????-??-??.parquet"))
        files.append(self.dir / "forecast.parquet")
        out, seen = [], set()
        for p in files:
            info = (
                self.dir / "forecast_info.json"
                if p.name == "forecast.parquet"
                else p.with_name(p.name.replace("forecast_", "forecast_info_")).with_suffix(".json")
            )
            try:
                meta = json.loads(info.read_text())
                run_at = pd.Timestamp(meta["run_at_utc"])
                key = (str(meta["as_of"]), run_at)
            except (OSError, ValueError, KeyError):
                continue
            if key in seen or not p.exists():
                continue
            seen.add(key)
            out.append({"as_of": str(meta["as_of"]), "run_at": run_at, "path": p})
        self.cands = sorted(out, key=lambda c: c["run_at"])
        return self.cands

    def table(self, cand: dict):
        import pandas as pd

        key = str(cand["path"])
        if key not in self.tables:
            cols = ["espn_game_id", "espn_player_id"]
            stats = ["minutes", "pts", "reb", "ast", "fg3m"]
            t = pd.read_parquet(cand["path"], columns=[*cols, *[f"{s}_mean" for s in stats]])
            t["espn_player_id"] = t.espn_player_id.astype(str)
            t["espn_game_id"] = t.espn_game_id.astype(str)
            if cand["path"].name == "forecast.parquet":
                # the daily job replaces this file (table first, info last): if it did so since
                # the info was read, the table is a later run than the one checked against tip
                meta = json.loads((self.dir / "forecast_info.json").read_text())
                if pd.Timestamp(meta["run_at_utc"]) != cand["run_at"]:
                    self.cands = None
                    raise RuntimeError("the daily forecast was replaced while being read")
            self.tables = {key: t}  # one at a time: the tables are small, the cache stays small
        return self.tables[key]

    def walkforward(self):
        import pandas as pd

        if self.wf is None:
            w = pd.read_parquet(
                self.tidy_dir / "walkforward_ahead.parquet",
                columns=["espn_player_id", "tip_utc", "season", *self.COLS],
            )
            w = w[w.season <= 2025].sort_values("tip_utc")
            w = w.drop_duplicates("espn_player_id", keep="last")
            w["espn_player_id"] = w.espn_player_id.astype(str)
            self.wf = w.set_index("espn_player_id")
        return self.wf

    def for_game(self, gid: str, tip, ids):
        """One row per player id: the five inputs, pre_source, pre_as_of, pre_run_at."""
        import numpy as np
        import pandas as pd

        from nbaprops.ingameforecast import pregame_from_forecast

        if gid in self.games:
            have = self.games[gid]
            return have
        ids = [str(i) for i in dict.fromkeys(ids)]
        out = pd.DataFrame({"espn_player_id": ids})
        out["pre_source"], out["pre_as_of"], out["pre_run_at"] = "none", "", ""
        for c in self.COLS:
            out[c] = np.nan
        tipt = pd.Timestamp(tip)
        if tipt.tzinfo is None:
            tipt = tipt.tz_localize("UTC")
        got: set[str] = set()
        before = [c for c in self.candidates() if c["run_at"] < tipt]
        for cand in reversed(before):  # the latest forecast run before tip that holds the game
            t = self.table(cand)
            t = t[t.espn_game_id == gid]
            if len(t) == 0:
                continue
            pg = pregame_from_forecast(t).drop_duplicates("espn_player_id")
            pg = pg.set_index("espn_player_id")
            for i, pid in enumerate(ids):
                if pid in pg.index:
                    out.loc[i, self.COLS] = pg.loc[pid, self.COLS].to_numpy(float)
                    out.loc[i, ["pre_source", "pre_as_of", "pre_run_at"]] = [
                        "daily_forecast", cand["as_of"], cand["run_at"].isoformat()
                    ]  # fmt: skip
                    got.add(pid)
            break
        if self.standin and self.candidates():
            cand = self.candidates()[0]
            pg = pregame_from_forecast(self.table(cand)).drop_duplicates("espn_player_id")
            pg = pg.set_index("espn_player_id")
            for i, pid in enumerate(ids):
                if pid not in got and pid in pg.index:
                    out.loc[i, self.COLS] = pg.loc[pid, self.COLS].to_numpy(float)
                    out.loc[i, ["pre_source", "pre_as_of", "pre_run_at"]] = [
                        "standin_archive", cand["as_of"], cand["run_at"].isoformat()
                    ]  # fmt: skip
                    got.add(pid)
        if self.standin and self.tidy_dir is not None:
            wf = self.walkforward()
            for i, pid in enumerate(ids):
                if pid not in got and pid in wf.index:
                    out.loc[i, self.COLS] = wf.loc[pid, self.COLS].to_numpy(float)
                    out.loc[i, ["pre_source", "pre_as_of", "pre_run_at"]] = [
                        "standin_walkforward", "2025", ""
                    ]  # fmt: skip
                    got.add(pid)
        if not got:
            log.warning("game %s: no daily forecast before tip %s: every player is no_pregame",
                        gid, tipt)  # fmt: skip
        self.games[gid] = out
        return out

    def forget(self, keep: set) -> None:
        for g in [g for g in self.games if g not in keep]:
            del self.games[g]


# ---------------------------------------------------------------------------------------
# The rows that are stored


def wide_rows(read, fdf, meta: dict):
    """One game-read's stored rows: a row per (forecast player, model) with the 95 quantiles of
    the final total, plus one "none" row per no_pregame player. `fdf` is the long frame of
    ingameforecast.forecast_reads for this read's game."""
    import numpy as np
    import pandas as pd

    from nbaprops import ingameforecast as fc

    rows = read.rows.reset_index(drop=True)
    pid = rows.espn_player_id.astype(str)
    info = pd.DataFrame({
        "espn_player_id": pid,
        "player_name": rows.get("player_name", pd.Series([""] * len(rows))).astype(str),
        "team": rows.team.astype(str), "home": rows.home.astype(bool), "kind": rows.kind,
        "on_floor": rows.on_floor.astype(bool), "on_floor_feed": rows.on_floor_feed.astype(bool),
        "started": rows.started.astype(bool),
        "so_far_min": rows["min"].astype("float32"), "so_far_pts": rows.pts.astype("float32"),
        "so_far_reb": rows.reb.astype("float32"), "so_far_ast": rows.ast.astype("float32"),
        "so_far_fg3m": rows.fg3m.astype("float32"),
        "pre_minutes": rows.pred_minutes.astype("float32"),
        "pre_pts": rows.pred_pts.astype("float32"), "pre_reb": rows.pred_reb.astype("float32"),
        "pre_ast": rows.pred_ast.astype("float32"), "pre_fg3m": rows.pred_fg3m.astype("float32"),
        "pre_source": rows.get("pre_source", pd.Series(["none"] * len(rows))).astype(str),
        "pre_as_of": rows.get("pre_as_of", pd.Series([""] * len(rows))).astype(str),
        "pre_run_at": rows.get("pre_run_at", pd.Series([""] * len(rows))).astype(str),
    })  # fmt: skip
    qcols = [f"final_{t}_{q}" for t in fc.TARGETS for q in fc.Q_NAMES]
    parts = []
    for m, sub in fdf.groupby("model", sort=False):
        base = sub[sub.target == "minutes"][["espn_player_id", "range_table"]]
        base = base.reset_index(drop=True)
        mat = []
        for t in fc.TARGETS:
            st = sub[sub.target == t].set_index("espn_player_id")[fc.FINAL]
            mat.append(st.reindex(base.espn_player_id).to_numpy(np.float32))
        q = pd.DataFrame(np.concatenate(mat, axis=1), columns=qcols)
        d = pd.concat([base, q], axis=1)
        d["model"] = m
        parts.append(d)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["espn_player_id", "range_table", "model", *qcols])  # fmt: skip
    out = out.merge(info, on="espn_player_id", how="left")
    none = info[info.kind == "no_pregame"].copy()
    if len(none):
        none["model"], none["range_table"] = "none", -1
        out = pd.concat([out, none], ignore_index=True)
    const = {
        **meta,
        "period": int(read.period),
        "clock": float(read.clock),
        "game_seconds": float(read.game_seconds),
        "n_plays": int(read.n_plays),
        "espn_game_id": str(read.game_id),
        "past_scored": bool(read.clock > 42.0),
        "overtime": bool(read.period > 4),
    }
    out = out.assign(**const)
    out["range_table"] = out.range_table.fillna(-1).astype("int16")
    missing = [c for c in qcols if c not in out.columns]
    if missing:
        out = pd.concat(
            [out, pd.DataFrame(np.float32(np.nan), index=out.index, columns=missing)], axis=1
        )
    return out[[*INFO_COLUMNS, *qcols]]


def part_path(out_dir: Path, gid: str, source: str, tag: str, stem: str) -> Path:
    name = f"live_{stem}.parquet" if source == "live" else f"replay-{tag}_{stem}.parquet"
    return Path(out_dir) / gid / name


def write_part(df, path: Path, overwrite: bool = False) -> bool:
    """Write one part atomically. False (nothing written) if the part exists and `overwrite`
    is off: a live read is never written twice."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        return False
    tmp = path.with_name("." + path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
    return True


def append_line(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:  # one short line, one write: appends do not interleave
        f.write(json.dumps(obj, default=str) + "\n")


def read_state(out_dir: Path) -> dict:
    try:
        s = json.loads((Path(out_dir) / STATE_NAME).read_text())
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def write_state(out_dir: Path, state: dict) -> None:
    p = Path(out_dir) / STATE_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, p)


@contextmanager
def locked(out_dir: Path):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / LOCK_NAME, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------------------
# One pass


@dataclass
class Ctx:
    out_dir: Path
    rt: Runtime
    pregame: Pregame
    state: dict  # {"offset": int, "games": {gid: {"last", "snapshot", "reads", "bad"}}}
    source: str = "live"
    tag: str = ""
    persist: bool = True  # write state.json after a pass (not in a replay)
    clock: object = utcnow
    pass_no: int = 0


def note_done(ctx: Ctx, snap: Snap, ok: bool) -> None:
    g = ctx.state.setdefault("games", {}).setdefault(snap.gid, {"reads": 0, "bad": {}})
    g["last"], g["snapshot"] = snap.fetched_at.isoformat(), snap.name
    g["reads"] = g.get("reads", 0) + int(ok)
    g["bad"].pop(snap.name, None)


def note_bad(ctx: Ctx, snap: Snap, why: str) -> bool:
    """Count a failed attempt; True when it is the last one (the snapshot is given up on)."""
    g = ctx.state.setdefault("games", {}).setdefault(snap.gid, {"reads": 0, "bad": {}})
    n = g["bad"].get(snap.name, 0) + 1
    g["bad"][snap.name] = n
    log.warning("game %s snapshot %s: %s (attempt %d of %d)", snap.gid, snap.name, why, n,
                MAX_ATTEMPTS)  # fmt: skip
    if n >= MAX_ATTEMPTS:
        g["last"], g["snapshot"] = snap.fetched_at.isoformat(), snap.name
        return True
    return False


def run_pass(ctx: Ctx, pending: list[Snap]) -> dict:
    """Read each pending snapshot, forecast them together, write one part per read. A snapshot
    that cannot be read or forecast is logged and (after MAX_ATTEMPTS passes) skipped."""
    ctx.pass_no += 1
    ctx.rt.load()
    t0 = time.time()
    made_at = ctx.clock()
    reads, snaps, walls = [], [], []
    stats = {"games": 0, "reads": 0, "early": 0, "ended": 0, "bad": 0, "players": 0,
             "no_pregame": 0, "rows": 0}  # fmt: skip
    for s in pending:
        try:
            body = json.loads(Path(s.path).read_bytes())
            if isinstance(body, dict) and game_over(body):  # the finished game: never read
                note_done(ctx, s, False)
                g = ctx.state["games"][s.gid]
                g["final"] = True
                stats["ended"] += 1
                append_line(ctx.out_dir / READS_NAME, line_for(ctx, s, made_at, "ended"))
                continue
            r, wall = ctx.rt.read(body, lambda gid, tip, ids: ctx.pregame.for_game(gid, tip, ids))
        except Exception as e:  # a truncated file, bad json, a rebuild error: skip, go on
            if note_bad(ctx, s, f"{type(e).__name__}: {e}"):
                stats["bad"] += 1
                append_line(ctx.out_dir / READS_NAME, line_for(ctx, s, made_at, "bad"))
            continue
        if r is None:  # too few plays or too early in the game: nothing to read yet
            note_done(ctx, s, False)
            stats["early"] += 1
            append_line(ctx.out_dir / READS_NAME, line_for(ctx, s, made_at, "early"))
            continue
        reads.append(r)
        snaps.append(s)
        walls.append(wall)
    t_read = time.time() - t0
    t1 = time.time()
    fdf = None
    if reads:
        try:
            fdf = ctx.rt.forecast(reads)
        except Exception as e:  # one read's failure must not lose the others
            log.warning("batch forecast failed (%s: %s): one read at a time", type(e).__name__, e)
    for r, s, wall in zip(reads, snaps, walls, strict=True):
        try:
            one = fdf if fdf is not None else ctx.rt.forecast([r])
            one = one[one.espn_game_id == r.game_id]
            meta = {
                "source": ctx.source, "replay_tag": ctx.tag, "snapshot": s.name,
                "read_time": s.fetched_at.isoformat(), "made_at": made_at.isoformat(),
                "newest_play_wallclock": wall, "models_version": ctx.rt.models_version,
                "code_version": ctx.rt.code_version,
            }  # fmt: skip
            df = wide_rows(r, one, meta)
            path = part_path(ctx.out_dir, r.game_id, ctx.source, ctx.tag, s.name)
            wrote = write_part(df, path, overwrite=ctx.source != "live")
        except Exception as e:
            if note_bad(ctx, s, f"forecast or write: {type(e).__name__}: {e}"):
                stats["bad"] += 1
                append_line(ctx.out_dir / READS_NAME, line_for(ctx, s, made_at, "bad"))
            continue
        note_done(ctx, s, wrote)
        if wrote:
            kinds = r.rows.kind.value_counts().to_dict()
            models = sorted(set(df.model) - {"none"})
            line = line_for(ctx, s, made_at, "ok")
            line.update({
                "period": int(r.period), "clock": float(r.clock), "n_plays": int(r.n_plays),
                "players": len(r.rows), "kinds": {k: int(v) for k, v in kinds.items()},
                "models": models, "rows": len(df), "past_scored": bool(r.clock > 42.0),
                "overtime": bool(r.period > 4), "bytes": path.stat().st_size,
                "pre_sources": r.rows["pre_source"].value_counts().to_dict()
                if "pre_source" in r.rows else {},
            })  # fmt: skip
            append_line(ctx.out_dir / READS_NAME, line)
            stats["reads"] += 1
            stats["players"] += len(r.rows)
            stats["no_pregame"] += int(kinds.get("no_pregame", 0))
            stats["rows"] += len(df)
        del df
    stats["games"] = len({s.gid for s in pending})
    t_fc = time.time() - t1
    stats.update({"read_s": round(t_read, 3), "forecast_write_s": round(t_fc, 3),
                  "total_s": round(time.time() - t0, 3),
                  "peak_gb": round(peak_gb(), 3)})  # fmt: skip
    append_line(ctx.out_dir / PASSES_NAME, {"at": made_at.isoformat(), "source": ctx.source,
                                            "tag": ctx.tag, **stats})  # fmt: skip
    if ctx.persist:
        write_state(ctx.out_dir, ctx.state)
    return stats


def line_for(ctx: Ctx, s: Snap, made_at: datetime, status: str) -> dict:
    return {"status": status, "source": ctx.source, "tag": ctx.tag, "game": s.gid,
            "snapshot": s.name, "read_time": s.fetched_at.isoformat(),
            "made_at": made_at.isoformat()}  # fmt: skip


def note_versions(ctx: Ctx) -> None:
    """A versions.jsonl line when the model-file or code hash differs from the last line."""
    p = ctx.out_dir / VERSIONS_NAME
    cur = {"models_version": ctx.rt.models_version, "code_version": ctx.rt.code_version}
    last = {}
    if p.exists():
        lines = p.read_text().splitlines()
        if lines:
            last = json.loads(lines[-1])
    if {k: last.get(k) for k in cur} != cur:
        append_line(p, {"at": ctx.clock().isoformat(), **cur, "models": ctx.rt.names,
                        "dropped": ctx.rt.dropped, "model_dir": str(ctx.rt.model_dir)})  # fmt: skip


# ---------------------------------------------------------------------------------------
# The live job and the replay


def live(args, now_fn=utcnow, sleep=time.sleep, runtime: Runtime | None = None) -> int:
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir or Path(args.data_dir) / OUT_NAME)
    with locked(out_dir) as ok:
        if not ok:
            log.info("another ingameshadow run holds the lock: exit")
            return 0
        state = read_state(out_dir)
        state.setdefault("games", {})
        index = Index()
        pre = Pregame(data_dir, standin=args.standin, tidy_dir=args.tidy_dir)
        rt = runtime or Runtime(Path(args.model_dir), args.models, args.no_gru, args.device)
        ctx = Ctx(out_dir, rt, pre, state, "live", "", persist=not args.dry_run, clock=now_fn)
        start = now_fn()
        deadline = start + timedelta(seconds=args.seconds)
        passes = 0
        while True:
            began = now_fn()
            index.drop_old(began - timedelta(hours=24))
            offset = tail_manifest(
                data_dir, state.get("offset", 0), index, began - timedelta(hours=24)
            )
            plan = plan_pass(index, state["games"], began, args.active_minutes, MAX_AGE_HOURS)
            forget_old_games(state["games"], began)
            changed = remember(state["games"], index, plan, began)
            for s in plan.stale:  # first look at an old night, or a long outage: not forecast
                note_done(ctx, s, False)
                if not args.dry_run:
                    append_line(out_dir / READS_NAME, line_for(ctx, s, began, "stale"))
            if args.dry_run:
                seen = remembered_active(state["games"], began, args.active_minutes)
                print(f"in progress {sorted(plan.active | (seen - plan.finished))}; would forecast "
                      f"{[(s.gid, s.name) for s in plan.pending]}; stale {len(plan.stale)}; "
                      f"models {rt.names}")  # fmt: skip
                return 0
            if plan.pending:
                stats = run_pass(ctx, plan.pending)
                passes += 1
                if passes == 1:
                    note_versions(ctx)
                log.info("pass %d: %s", passes, stats)
                pre.forget(plan.active | {s.gid for s in plan.pending})
            state["offset"] = offset  # everything up to here is handled or waiting in state
            if plan.stale or plan.pending or changed:
                write_state(out_dir, state)
            # a game an earlier start saw in progress is still in progress (its "seen" time),
            # whether or not the capture has stored a new snapshot since this start
            active = plan.active | (
                remembered_active(state["games"], now_fn(), args.active_minutes) - plan.finished
            )
            if not active and not plan.pending:
                return 0
            if now_fn() + timedelta(seconds=args.every) > deadline:
                return 0
            sleep(max(0.0, args.every - (now_fn() - began).total_seconds()))


def replay(args) -> int:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir or data_dir / OUT_NAME)
    if not args.tag:
        raise SystemExit("--replay needs --tag (it names the replayed parts)")
    index = index_from_captured(data_dir, args.night)
    if not index.by_game:
        log.warning("no stored games for nights %s", args.night)
        return 0
    firsts = [index.by_game[g][0].fetched_at for g in index.by_game]
    lasts = [index.by_game[g][-1].fetched_at for g in index.by_game]
    t0, t1 = min(firsts), max(lasts)
    state: dict = {"games": {}}
    rt = Runtime(Path(args.model_dir), args.models, args.no_gru, args.device)
    pre = Pregame(data_dir, standin=args.standin, tidy_dir=args.tidy_dir)
    now_box = [t0]
    ctx = Ctx(out_dir, rt, pre, state, "replay", args.tag, persist=False,
              clock=lambda: now_box[0])  # fmt: skip
    first = True
    n_pass = 0
    step = timedelta(seconds=args.step)
    now = t0
    while now <= t1 + step:
        now_box[0] = now
        plan = plan_pass(index, state["games"], now, args.active_minutes, 1e9)
        if plan.pending:
            run_pass(ctx, plan.pending)
            n_pass += 1
            if first:
                note_versions(ctx)
                first = False
            pre.forget(plan.active | {s.gid for s in plan.pending})
        now += step
    print(f"replay {args.tag}: {len(index.by_game)} games, {n_pass} passes, models {rt.names}, "
          f"peak {peak_gb():.2f} GB")  # fmt: skip
    return 0


# ---------------------------------------------------------------------------------------
# --check: the store only


def check(args) -> int:
    out_dir = Path(args.out_dir or Path(args.data_dir) / OUT_NAME)
    lines = []
    p = out_dir / READS_NAME
    if p.exists():
        for ln in p.read_text().splitlines():
            try:
                lines.append(json.loads(ln))
            except ValueError:
                print("a line of reads.jsonl could not be read (skipped)")
    parts = [q for q in out_dir.glob("*/*.parquet") if not q.name.startswith(".")]
    print(f"store {out_dir}: {len(lines)} lines in {READS_NAME}, {len(parts)} part files")
    if not lines:
        return 0
    ok = [x for x in lines if x["status"] == "ok"]
    for src in sorted({x["source"] for x in lines}):
        tags = sorted({x.get("tag", "") for x in lines if x["source"] == src})
        for tag in tags:
            sel = [x for x in lines if x["source"] == src and x.get("tag", "") == tag]
            by = {}
            for x in sel:
                by[x["status"]] = by.get(x["status"], 0) + 1
            prefix = "live_" if src == "live" else f"replay-{tag}_"
            nparts = sum(1 for q in parts if q.name.startswith(prefix))
            print(f"\n[{src}{' ' + tag if tag else ''}] lines by status {by}; part files {nparts}"
                  f" (reads ok {by.get('ok', 0)})")  # fmt: skip
    games = sorted({x["game"] for x in ok})
    print(f"\ngames with reads: {len(games)}")
    print("reads per game and gaps between reads (seconds of read_time, one source and tag):")
    keyed = {}
    for x in ok:
        keyed.setdefault((x["source"], x.get("tag", ""), x["game"]), []).append(x)
    rows = []
    for (src, tag, g), xs in sorted(keyed.items()):
        t = sorted(datetime.fromisoformat(x["read_time"]) for x in xs)
        gaps = [(b - a).total_seconds() for a, b in zip(t, t[1:], strict=False)]
        gaps.sort()
        med = gaps[len(gaps) // 2] if gaps else float("nan")
        mx = gaps[-1] if gaps else float("nan")
        rows.append((src, tag, g, len(xs), med, mx, sum(x.get("bytes", 0) for x in xs) / 1e6))
        print(f"  {src:6s} {tag:8s} {g}: {len(xs):4d} reads, gap median {med:6.1f} s, "
              f"max {mx:7.1f} s, {rows[-1][-1]:6.1f} MB")  # fmt: skip

    def seconds_between(x):
        return (
            datetime.fromisoformat(x["made_at"]) - datetime.fromisoformat(x["read_time"])
        ).total_seconds()

    lag = sorted(seconds_between(x) for x in ok if x["source"] == "live")
    if lag:
        print("live: seconds from the snapshot's fetch to the forecast: median "
              f"{lag[len(lag) // 2]:.1f}, p90 {lag[int(len(lag) * 0.9)]:.1f}, "
              f"max {lag[-1]:.1f}")  # fmt: skip
    print("\nrows by model and kind (player-reads; no_pregame has no forecast):")
    tab: dict = {}
    for x in ok:
        for m in x.get("models", []):
            for k, n in x["kinds"].items():
                if k != "no_pregame":
                    tab[(m, k)] = tab.get((m, k), 0) + n
        tab[("none", "no_pregame")] = tab.get(("none", "no_pregame"), 0) + x["kinds"].get(
            "no_pregame", 0)  # fmt: skip
    for (m, k), n in sorted(tab.items()):
        print(f"  {m:12s} {k:11s} {n:9d}")
    n_ok = len(ok)
    print(f"\nshare of reads flagged past 42 (outside what was scored): "
          f"{sum(x['past_scored'] for x in ok) / max(n_ok, 1):.4f}; overtime: "
          f"{sum(x['overtime'] for x in ok) / max(n_ok, 1):.4f}")  # fmt: skip
    srcs: dict = {}
    for x in ok:
        for k, n in x.get("pre_sources", {}).items():
            srcs[k] = srcs.get(k, 0) + n
    print("pre-game source (player-reads):", srcs)
    total_mb = sum(x.get("bytes", 0) for x in ok) / 1e6
    print(f"bytes of parts: {total_mb:.1f} MB over {len(games)} games; "
          f"per game {total_mb / max(len(games), 1):.1f} MB")  # fmt: skip
    # snapshots stored by the capture but not forecast
    idx = Index()
    tail_manifest(Path(args.data_dir), 0, idx, datetime(2000, 1, 1, tzinfo=UTC))
    for src in sorted({x["source"] for x in ok}):
        done = {x["snapshot"] for x in lines if x["source"] == src}
        miss = {"waiting": 0, "superseded": 0}
        newest = {}
        for g in games:
            if g not in idx.by_game:
                continue
            live_snaps = [s for s in idx.by_game[g] if s.tag == "live"]
            for s in live_snaps:
                if s.name not in done:
                    miss[
                        "superseded" if len(live_snaps) and s != live_snaps[-1] else "waiting"
                    ] += 1
            newest[g] = live_snaps[-1].name if live_snaps else ""
        print(f"[{src}] live snapshots of these games in the manifest not forecast: "
              f"{miss['superseded'] + miss['waiting']} (older than the game's newest: "
              f"{miss['superseded']}; its newest: {miss['waiting']})")  # fmt: skip
    pl = out_dir / PASSES_NAME
    if pl.exists():
        ps = [json.loads(x) for x in pl.read_text().splitlines() if x.strip()]
        big = sorted(p["total_s"] for p in ps if p["games"] >= 10)
        allp = sorted(p["total_s"] for p in ps)
        print(f"\npasses {len(ps)}; total_s median {allp[len(allp) // 2]:.2f}, max {allp[-1]:.2f}; "
              f"with 10+ games {len(big)}"
              + (f", median {big[len(big) // 2]:.2f}" if big else "")
              + f"; peak GB (max) {max(p['peak_gb'] for p in ps):.2f}")  # fmt: skip
    return 0


# ---------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m nbaprops.ingameshadow", description=__doc__.splitlines()[0]
    )
    p.add_argument("--data-dir", default="data", help="the capture's data dir (raw/, manifest.csv)")
    p.add_argument("--out-dir", default=None, help="default <data-dir>/ingame_shadow")
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--tidy-dir", default=None, help="only for --standin")
    p.add_argument("--for", dest="seconds", type=float, default=0.0,
                   help="keep making passes for this many seconds (default: one pass)")  # fmt: skip
    p.add_argument("--every", type=float, default=EVERY_DEFAULT, help="seconds between passes")
    p.add_argument("--active-minutes", type=float, default=ACTIVE_MINUTES)
    p.add_argument("--models", type=lambda s: s.split(","), default=None,
                   help=f"comma list from {ALL_NAMES} (default all that can run)")  # fmt: skip
    p.add_argument("--no-gru", action="store_true", help="the tree models only (and step trees)")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--dry-run", action="store_true", help="say what would be forecast; write nothing"
    )
    p.add_argument("--check", action="store_true", help="read the store: counts and gaps, no score")
    p.add_argument(
        "--replay", action="store_true", help="the pass over stored snapshots of past nights"
    )
    p.add_argument(
        "--night", action="append", help="--replay: ET date of a game's first snapshot, or all"
    )
    p.add_argument("--tag", default="", help="--replay: names the replayed parts")
    p.add_argument("--step", type=float, default=60.0, help="--replay: simulated seconds per pass")
    p.add_argument(
        "--standin", action="store_true", help="laptop: label-and-fill missing pre-game inputs"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.standin and not args.tidy_dir:
        args.tidy_dir = "data/tidy_long"
    try:
        if args.check:
            return check(args)
        if args.replay:
            return replay(args)
        return live(args)
    except Exception as e:  # a crash leaves a line in the log and a non-zero exit
        log.exception("ingameshadow crashed: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
