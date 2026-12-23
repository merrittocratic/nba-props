"""The production game-day forecast: the tip-off model refitted on game-day inputs, for the games
of one day, re-made whenever a newer injury report is out.

    uv run --group model python -m nbaprops.gamedaylive prepare  --as-of 2026-12-14   # nightly
    uv run --group model python -m nbaprops.gamedaylive forecast --as-of 2026-12-14 \
        --now 2026-12-14T17:00:00Z --report-from view      # predict only (view = stored reports)
    uv run --group model python -m nbaprops.gamedaylive watch   # every 15 minutes (launchd)

The design is catalog Part R's "percut_six6": a separate fit per cut (eve, six, last) of the five
models (minutes and four per-36 rates) on the frozen tip-off kept lists without their late
features plus the 112 game-day features, at the tip-off model's tuned settings, unpruned. Ranges
are the simulation (version B) with settings fitted on the walk-forward files
data/gameday/walk_percut_six6_<cut>.parquet. The confirmed-five cut (conf) is not built: there is
no source for the confirmed five yet. The betting line is never an input.

Which fit serves a game (the orchestrator's rule, 2026-12-14), from the latest NBA injury report
that carries the game's Eastern date and was printed at or before `now`:
  eve   that report was printed before the game's Eastern date (up to 11:59 PM ET the day before);
  six   it was printed on the game's date and `now` is more than 60 minutes before tip;
  last  it was printed on the game's date and `now` is 60 minutes or less before tip.
A game with no such report gets no row (the ahead model's forecast stands). A game at or past its
tip gets no new forecast (its earlier row is kept). A fit is fed the latest report, which can be
later than the report it was trained on (the six fit sees a report printed 90 minutes before tip).

prepare (the nightly step, one process, cuts in sequence): builds the rows of the day's scheduled
games (nbaprops.upcoming), the game-day training features of every season to the day before
as-of (2019 to 2025 from data/gameday, 2026 on from the history and the reports view), fits the
starters model, the appearance model and the five models for each cut on every player-game before
the as-of day, and saves them (joblib) with the rows and the range settings. forecast never
fits. Starters chance and chance of appearing follow the walk-forward convention of the training
rows (a season is scored by a fit on the seasons before it).

Returning regulars (2026-12-23, catalog F9). upcoming's rotation rule gives no row to a regular
back from an absence (10+ starts for the team this season, fewer than 3 of its last 10 games and
not its last one). prepare builds a flagged row for each (upcoming.build(with_returning=True));
forecast keeps such a row only when the report of the moment clears him (cleared_returning: his
team has submitted and he is not listed Out or Doubtful), and drops the others before any
feature is built. The output column `returning` marks the rows kept. The ahead forecast has no
row for these players, so the page starts theirs from a blank row (sitepage.overlay).

Leak protection, in the code: no row of a game on or after the as-of day reaches a training
frame, the history, the starters or appearance tables; no target column of a scheduled game is
read (the scheduled rows carry none, and the targets of their placeholder rows are blank); no
report printed after `now` is used; every feature list passes gamedayfit.assert_clean_features.

prepare --refresh-reports (the nightly job passes it) first runs gamedayreports.refresh under the
same lock: new report files only, parsed and matched into the reports view, summary in
reports_refresh.json. A problem there is printed as WARN, the fit still runs, and the exit code
is 4.

Outputs (--out-dir, default data/gameday_live): prepared.json and the model files (prepare);
gameday_forecast.parquet and .json, gameday_info.json, gameday_last_run.json (forecast). Nothing is
written under data/tidy_long, data/sameday or data/gameday.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gameday as gd
from nbaprops import (
    gamedayfit,
    gamefeatures,
    refresh,
    sameday,
    scenarios,
    simulate,
    starters,
    upcoming,
    wide,
)
from nbaprops.starters import REPORT_SEASONS, STARTER_FEATURES, STATE_CODES
from nbaprops.statmodel import STATS, TARGETS

ET = "America/New_York"
CUTS = ("eve", "six", "last")
DESIGN = "percut_six6"
NEW_FIRST = 2026  # first season built here (2025-26); 2019 to 2025 are the stored pieces
LAST_MINUTES = 60  # at 60 minutes or less before tip the last fit serves
DRAWS = 2000
IDS = ["espn_game_id", "espn_player_id"]
LEVELS = ["q10", "q25", "q50", "q75", "q90"]
SERIES = ["minutes", *STATS, "pts+reb", "pts+reb+ast"]
SKEY = {"pts+reb": "ptsreb", "pts+reb+ast": "ptsrebast"}
STATE_NAMES = {0: "", 1: "Available", 2: "Probable", 3: "Questionable", 4: "Doubtful", 5: "Out"}
OUT_CODES = (4.0, 5.0)  # the model's rule: Out and Doubtful are out
KINDS = ("gameday",)
BANNED_OUT = ("data/tidy_long", "data/sameday", "data/gameday")
FORECAST = "gameday_forecast.parquet"
FORECAST_JSON = "gameday_forecast.json"
INFO = "gameday_info.json"
LAST_RUN = "gameday_last_run.json"
PREPARED = "prepared.json"
REPORT_COLS = ["report_stamp", "report_ts_utc", "game_date", "team", "status", "pid", "reason_cat"]
REPORT_TEXT = ["report_stamp", "team", "status", "pid", "reason_cat"]
STARTER_KEYS = ["espn_game_id", "team", "espn_player_id"]
PEOPLE = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc", "season",
          "season_type"]  # fmt: skip
STAGES: list[dict] = []


def say(msg: str) -> None:
    print(msg, flush=True)


def peak_gb() -> float:
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 1e9 if sys.platform == "darwin" else rss / 1e6, 2)


@contextlib.contextmanager
def stage(name: str):
    t0 = time.time()
    yield
    STAGES.append({"stage": name, "seconds": round(time.time() - t0, 1), "peak_gb": peak_gb()})
    say(f"[{name}] {time.time() - t0:.1f} s, peak memory so far {peak_gb()} GB")


# ---------------------------------------------------------------------------------- guards


def guard_out(path: Path | str) -> Path:
    """Refuse an output folder inside the frozen data folders (starters.guard_path's list plus
    data/gameday, whose files this module only reads)."""
    starters.guard_path(path)
    resolved = Path(path).resolve()
    repo = Path(__file__).resolve().parents[2]
    for name in BANNED_OUT:
        for base in (Path.cwd(), repo):
            banned = (base / name).resolve()
            if resolved == banned or banned in resolved.parents:
                raise ValueError(f"refusing to write inside {name}: {path}")
    return resolved


def day_start_utc(day: date) -> pd.Timestamp:
    """00:00 Eastern of a calendar day, as a UTC timestamp."""
    return pd.Timestamp(day).tz_localize(ET).tz_convert("UTC")


def eastern_day(ts: pd.Timestamp) -> date:
    return ts.tz_convert(ET).date()


def assert_before(frame: pd.DataFrame, as_of: date, what: str, col: str = "tip_utc") -> None:
    """No row of a game on or after the as-of day (Eastern)."""
    if len(frame) and (frame[col] >= day_start_utc(as_of)).any():
        raise AssertionError(f"{what}: a row of a game on or after {as_of} is in the frame")


def assert_reports_before(rep: pd.DataFrame, now: pd.Timestamp) -> None:
    if len(rep) and rep.report_ts_utc.max() > now:
        raise AssertionError(f"a report printed after {now} is in use")


def assert_no_targets(rows: pd.DataFrame, what: str) -> None:
    """Scheduled rows carry no outcome column."""
    bad = [c for c in TARGETS if c in rows]
    if bad:
        raise AssertionError(f"{what}: outcome columns {bad} on rows of scheduled games")


# ---------------------------------------------------------------------------------- the cut rule


def pick_cut(
    report_utc: pd.Timestamp | None, tip_utc: pd.Timestamp, game_day: date, now: pd.Timestamp
) -> str | None:
    """The fit that serves a game now: eve, six, last, or None (no report that carries the game's
    date, or the game is at or past its tip)."""
    if report_utc is None or pd.isna(report_utc) or now >= tip_utc:
        return None
    if report_utc > now:
        raise AssertionError("a report printed after now was offered")
    if report_utc < day_start_utc(game_day):  # printed before the game's Eastern date
        return "eve"
    if tip_utc - now > pd.Timedelta(minutes=LAST_MINUTES):
        return "six"
    return "last"


def plan_games(games: pd.DataFrame, rep_meta: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Per scheduled game: the latest report that carries its Eastern date and was printed at or
    before now, and the cut it calls for. games: espn_game_id, tip_utc. rep_meta: report_stamp,
    report_ts_utc, game_date (naive Eastern date)."""
    meta = rep_meta[rep_meta.report_ts_utc <= now][["report_stamp", "report_ts_utc", "game_date"]]
    meta = meta.drop_duplicates().sort_values("report_ts_utc", kind="stable")
    rows = []
    for g in games.drop_duplicates("espn_game_id").itertuples():
        day = eastern_day(g.tip_utc)
        have = meta[meta.game_date == pd.Timestamp(day)]
        stamp, rts = (have.report_stamp.iloc[-1], have.report_ts_utc.iloc[-1]) if len(have) else (
            "", pd.NaT)  # fmt: skip
        cut = pick_cut(rts if len(have) else None, g.tip_utc, day, now)
        rows.append({"espn_game_id": g.espn_game_id, "tip_utc": g.tip_utc, "game_date": day,
                     "report_stamp": stamp, "report_utc": rts, "cut": cut})  # fmt: skip
    return pd.DataFrame(
        rows, columns=["espn_game_id", "tip_utc", "game_date", "report_stamp", "report_utc", "cut"]
    )


def signature(plan: pd.DataFrame) -> dict:
    """{game id: [report stamp, cut]} of the games that get a forecast now."""
    live = plan[plan.cut.notna()]
    return {str(r.espn_game_id): [r.report_stamp, r.cut] for r in live.itertuples()}


def changed(previous: dict | None, new: dict) -> bool:
    """True when some game that gets a forecast now has a different (stamp, cut) than the last
    run's, or had none. A game that dropped out (it tipped) does not count."""
    if not new:
        return False
    if not previous:
        return True
    return any(previous.get(g) != v for g, v in new.items())


# ---------------------------------------------------------------------------------- reports


def load_view_reports(view_dir: Path, first_season: int = NEW_FIRST) -> pd.DataFrame:
    """The matched report rows of the reports view, seasons first_season on: report_stamp,
    report_ts_utc, game_date, team, status, pid, reason_cat. Report times come from the view's
    index (as starters.load_report_rows)."""
    view_dir = Path(view_dir)
    index = pd.read_parquet(view_dir / "injhist_report_index.parquet")
    rep = pd.read_parquet(
        view_dir / "injhist_matched.parquet",
        columns=["report_stamp", "game_date", "team", "status", "pid", "reason_cat", "season"],
        filters=[("season", ">=", first_season)],
    )
    times = index.set_index("stamp").report_ts_utc
    missing = set(rep.report_stamp) - set(times.index)
    if missing:
        raise ValueError(f"reports without a time in the index: {sorted(missing)[:3]}")
    rep["report_ts_utc"] = rep.report_stamp.map(times)
    return rep.drop(columns="season")[REPORT_COLS].reset_index(drop=True)


def match_live(df: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """A freshly parsed report (injhist.tidy_report_rows' rows) with player ids, in the layout of
    the view's matched rows. Names only; the pool is saved by prepare."""
    from nbaprops import injhist as ih

    df = df[df.game_date.notna()].copy()
    df["season"] = ih.season_of(df.game_date)
    players = df[df.player_name != ""]
    matched = ih.match_names(players, pool) if len(players) else players.assign(pid=None)
    empty = df[df.player_name == ""].assign(key="", pid=None, match_how="")
    out = pd.concat([matched, empty], ignore_index=True)
    return out[REPORT_COLS].reset_index(drop=True)


def reports_for(
    view_dir: Path | None, now: pd.Timestamp, live: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The report rows usable at `now`: the view's rows printed at or before now, plus the live
    report (already matched), de-duplicated by stamp. Nothing printed after now."""
    parts = []
    if view_dir is not None and (Path(view_dir) / "injhist_matched.parquet").exists():
        parts.append(load_view_reports(view_dir))
    if live is not None and len(live):
        stamps = set().union(*[set(p.report_stamp) for p in parts]) if parts else set()
        parts.append(live[~live.report_stamp.isin(stamps)])
    rep = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=REPORT_COLS)
    # a live report's ids and names arrive as Python objects (None where a name has no player);
    # the view's are strings. Joined to the box scores' string ids further on, a mixed column
    # stops the merge, so every text column is one string type here (a missing id stays missing).
    for c in REPORT_TEXT:
        rep[c] = rep[c].astype("str")
    rep = rep[rep.report_ts_utc <= now].reset_index(drop=True)
    assert_reports_before(rep, now)
    return rep


# ---------------------------------------------------------------------------------- the builder


class LiveBuilder(gd.Builder):
    """gameday.Builder for a history cut at the as-of day, plus (optionally) the games of that day
    as scheduled rows with placeholder players. It does not call Context.__init__ (which caps the
    seasons at 2025 and reads its own files). With `now` set, the report cut of every scheduled
    game is `now` (the latest report at or before it) instead of the training cut's clock time;
    history games keep their own cuts. The outcomes of scheduled games are never read."""

    def __init__(
        self,
        tidy: Path,
        games: pd.DataFrame,
        box: pd.DataFrame,
        plays: pd.DataFrame | None,
        stints: pd.DataFrame | None,
        rep: pd.DataFrame,
        as_of: date,
        seasons: list[int],
        schedule: pd.DataFrame | None = None,
        placeholders: pd.DataFrame | None = None,
        now: pd.Timestamp | None = None,
        stored: pd.DataFrame | None = None,
        report_seasons: tuple[int, ...] = REPORT_SEASONS,
    ):
        self.tidy = Path(tidy)
        self.as_of = as_of
        self.now = now
        self.live_from = day_start_utc(as_of)
        # the history: games on an Eastern day before as-of, and their box scores, plays, stints
        keep = games[gamefeatures.eastern_date(games.tip_utc).dt.date < as_of]
        ids = set(keep.espn_game_id.astype(str))
        box = box[box.espn_game_id.astype(str).isin(ids)]
        self.plays = None if plays is None else plays[plays.espn_game_id.astype(str).isin(ids)]
        self.stints = None if stints is None else stints[stints.espn_game_id.astype(str).isin(ids)]
        self.games = keep.copy()
        assert_before(self.games, as_of, "history games")
        self.p, self.tg = scenarios.build_p(self.games, box, schedule, placeholders)
        if self.p.loc[self.p.tip_utc >= self.live_from, "minutes"].notna().any():
            raise AssertionError("a player-game on or after the as-of day carries a result")
        self.tg["game_day"] = gamefeatures.eastern_date(self.tg.tip_utc)
        self.dressed = wide.dressed_tonight(box, self.tg)
        self.rot = wide.expected_rotation(self.p, self.dressed)
        keys = ["team", "team_game_no"]
        self.rot = self.rot.merge(self.tg[[*keys, "espn_game_id"]], on=keys)
        if now is not None:
            assert_reports_before(rep, now)
        self.rep = rep
        self.report_seasons = tuple(report_seasons)
        self.seasons = list(seasons)
        self.focus = None
        self._info, self._pstate, self._first = {}, None, None
        # gameday.Builder's own state
        self.attempts = scenarios.scoring_attempts(self.p)
        path = self.tidy / "features_wide_dictionary.parquet"
        self.dictionary = pd.read_parquet(path) if path.exists() else None
        self._stored = stored
        self._parts, self._five_true, self._last_five, self._started_prev = {}, None, None, None
        self.assisted = self._assisted_arrays()

    def is_live(self, tip_utc: pd.Series) -> pd.Series:
        return tip_utc >= self.live_from

    # -- report cuts: a scheduled game's cut is now ---------------------------------------------

    def _cut_utc(self, cut: str, tgs: pd.DataFrame) -> pd.Series:
        out = sameday.report_cut(cut, tgs.tip_utc, tgs.game_day)
        if self.now is not None:
            out = out.where(~self.is_live(tgs.tip_utc), self.now)
        return out

    def cut_info(self, cut: str, season: int) -> dict:
        """starters.Context.cut_info with the cut time of a scheduled game set to `now`."""
        key = (cut, season)
        if key in self._info:
            return self._info[key]
        tgs = self.tgs(season)
        tgs["cut_utc"] = self._cut_utc(cut, tgs)
        chosen = sameday.choose_reports(self.rep, tgs)
        if len(chosen) and not (chosen.report_ts_utc <= chosen.cut_utc).all():
            raise AssertionError("a report after its cut was chosen")
        if self.now is not None and len(chosen) and (chosen.report_ts_utc > self.now).any():
            raise AssertionError("a report printed after now was chosen")
        outs, _ = sameday.report_outs(self.rep, chosen)
        fallback = sameday.fallback_games(tgs, chosen)
        usable = chosen[~chosen.nys][["espn_game_id", "team", "report_stamp", "game_date"]]
        cols = ["report_stamp", "game_date", "team", "pid", "status", "reason_cat"]
        m = usable.merge(self.rep[cols], on=["report_stamp", "game_date", "team"])
        m = m[m.pid.notna() & m.status.isin(STATE_CODES)].copy()
        m["state_code"] = m.status.map(STATE_CODES).astype(float)
        m["reason_code"] = m.reason_cat.map(starters.REASON_CODES).fillna(0).astype(float)
        m = m.sort_values("state_code", kind="stable")
        m = m.drop_duplicates(["espn_game_id", "team", "pid"], keep="last")
        states = m.rename(columns={"pid": "espn_player_id"})[
            ["espn_game_id", "team", "espn_player_id", "state_code", "reason_code"]
        ]
        info = {"tgs": tgs, "chosen": chosen, "outs": outs, "fallback": fallback,
                "states": states.reset_index(drop=True)}  # fmt: skip
        self._info[key] = info
        return info

    def _days_listed(self, r: pd.DataFrame, tgs: pd.DataFrame, cut: str, season: int) -> np.ndarray:
        """starters.Context._days_listed with the cut time of a scheduled game set to `now`."""
        if season not in self.report_seasons:
            return np.full(len(r), np.nan)
        first = self._first_listed()
        day = tgs[["espn_game_id", "team", "game_day", "tip_utc"]].copy()
        day["cut_utc"] = self._cut_utc(cut, day)
        left = r[["espn_game_id", "team", "espn_player_id"]].assign(row=np.arange(len(r)))
        left = left.merge(
            day[["espn_game_id", "team", "game_day", "cut_utc"]],
            on=["espn_game_id", "team"],
            how="left",
        )
        known = left.game_day.notna().to_numpy()
        left = left[known]
        window = pd.Timedelta(days=starters.DAYS_LISTED_WINDOW)
        if not len(left):
            return np.full(len(r), np.nan)
        lo, hi = left.game_day.min() - window, left.game_day.max()
        first = first[(first.game_date >= lo) & (first.game_date <= hi)]
        first = first[first.pid.isin(set(left.espn_player_id))]
        m = left.merge(first, left_on="espn_player_id", right_on="pid")
        ok = (m.game_date < m.game_day) & (m.game_date >= m.game_day - window)
        m = m[ok & (m.report_ts_utc <= m.cut_utc)]
        counts = m.groupby("row").size().reindex(np.arange(len(r)), fill_value=0)
        return np.where(known, counts.to_numpy(dtype=float), np.nan)

    # -- the top playmaker of a scheduled game --------------------------------------------------

    def cut_part(self, season: int, cut: str | None) -> dict[str, np.ndarray]:
        """gameday.Builder.cut_part, with the playmaker features of scheduled games filled in.
        gamefeatures.playmaker_out pivots the season's minutes by team game, and a pivot drops a
        row with no value: a scheduled game (placeholder rows, no minutes) had no row, so its
        four playmaker features came out blank. They are built again here on a copy in which the
        placeholder rows hold 0 minutes and 0 assists. Every figure the playmaker test reads is
        shifted one game back, so the zeros of tonight's row are never read for tonight, and the
        rows of earlier games are left as the parent built them."""
        key = (season, cut)
        fresh = key not in self._parts
        out = super().cut_part(season, cut)
        if not fresh or cut is None:
            return out
        p_s, pos = self.season_rows(season)
        live = self.is_live(p_s.tip_utc).to_numpy()
        if not live.any():
            return out
        filled = p_s.copy()
        filled.loc[live, ["minutes", "ast"]] = 0.0
        f = {k: v[pos] for k, v in self.assisted.items()}
        box = gamefeatures.Out()
        universe = self.universe(season, cut, self.rot_season(season))
        gamefeatures.playmaker_features(filled, f, box, universe)
        for name, (values, _, _) in box.items.items():
            out[name] = np.where(live, np.asarray(values, dtype=float), np.asarray(out[name]))
        return out

    # -- no outcome of a scheduled game --------------------------------------------------------

    def _target_part(self, m: pd.DataFrame, cut: str, season: int) -> pd.DataFrame:
        """starters.Context._target_part, reading the starter flag of games before the as-of
        day only: a scheduled game's target is blank."""
        tonight = self.p[(self.p.season == season) & ~self.is_live(self.p.tip_utc)][
            ["team", "team_game_no", "espn_player_id", "starter"]
        ]
        m = m.merge(
            tonight.rename(columns={"starter": "target"}),
            on=["team", "team_game_no", "espn_player_id"],
            how="left",
        )
        live = self.is_live(m.tip_utc).to_numpy()
        m["target"] = np.where(live, np.nan, m.target.fillna(False).astype(float))
        m["standin"] = m.last_started_same_team.fillna(0.0) * (1.0 - m.out_by_rule)
        m["cut"] = cut
        return m

    def appear_rows(self, season: int, cut: str) -> pd.DataFrame:
        rows = super().appear_rows(season, cut)
        live = self.is_live(rows.tip_utc).to_numpy()
        rows["target_playing"] = np.where(live, np.nan, rows.target_playing)
        return rows


# ---------------------------------------------------------------------------------- the chances


def fit_starters(rows: pd.DataFrame, held: int):
    """(model, columns) of the starters model for season `held`: a fit on rows of earlier seasons
    (starters.walk_forward's rule)."""
    train = rows[(rows.season < held) & rows.target.notna()]
    if train.target.nunique() < 2:
        return None, []
    cols = [c for c in STARTER_FEATURES if train[c].notna().any()]
    return starters.make_model().fit(train[cols].to_numpy("float32"), train.target), cols


def starters_chance(model, cols: list[str], rows: pd.DataFrame) -> np.ndarray:
    if model is None:
        return np.full(len(rows), np.nan)
    return model.predict_proba(rows[cols].to_numpy("float32"))[:, 1]


def fit_appear(rows: pd.DataFrame, held: int, report_seasons: tuple[int, ...]):
    """(model, columns) of the appearance model for season `held` (gameday.appear_chance's fit)."""
    usable = (rows.team_submitted == 1.0).to_numpy()
    train = rows[(rows.season < held) & rows.season.isin(report_seasons) & usable]
    if train.target_playing.nunique() < 2:
        return None, []
    cols = [c for c in gd.APPEAR_FEATURES if train[c].notna().any()]
    model = gd.make_appear_model().fit(train[cols].to_numpy("float32"), train.target_playing)
    return model, cols


def appear_apply(rows: pd.DataFrame, model, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(chance, source) of rows from a saved appearance model, by gameday.appear_chance's rules:
    the rule's own answer where the team has no usable report, the model where it has (the fixed
    prior by state when there is no model)."""
    chance = np.full(len(rows), np.nan)
    source = np.full(len(rows), "", dtype=object)
    usable = (rows.team_submitted == 1.0).to_numpy()
    chance[~usable] = 1.0 - rows.out_by_rule.to_numpy()[~usable]
    source[~usable] = "fallback_rule"
    state = rows.state_code.map(gd.PRIOR_STATE).to_numpy(float)
    chance[usable] = state[usable]
    source[usable] = "prior_state"
    if model is not None and usable.any():
        chance[usable] = model.predict_proba(rows.loc[usable, cols].to_numpy("float32"))[:, 1]
        source[usable] = "model"
    return chance, source


# ---------------------------------------------------------------------------------- the inputs


def load_inputs(tidy: Path):
    """(games, box, plays, stints) as wide.load gives them, whole (the builders cut them)."""
    games, box, plays, stints, _ = wide.load(Path(tidy))
    return games, box, plays, stints


def read_wide_rows(tidy: Path, columns: list[str], as_of: date, first_season: int | None = None):
    """features_wide columns of games before the as-of day (Eastern), cut in the READ: a game on or
    after the as-of day is never loaded, so none of its target columns is read."""
    filters = [("tip_utc", "<", day_start_utc(as_of))]
    if first_season is not None:
        filters.append(("season", ">=", first_season))
    cols = list(dict.fromkeys([*columns, "tip_utc", "season"]))
    df = pd.read_parquet(Path(tidy) / "features_wide.parquet", columns=cols, filters=filters)
    assert_before(df, as_of, "features_wide")
    return df


def read_stored(gameday_dir: Path, name: str, cut: str, columns=None, seasons=None):
    """Stored 2019-2025 tables of data/gameday (read only)."""
    path = Path(gameday_dir) / name.format(cut=cut)
    return pd.read_parquet(path, columns=columns)


def stored_pieces(gameday_dir: Path, kind: str, cut: str) -> pd.DataFrame:
    """The 2019-2025 per-season pieces `starters_rows` or `appear_rows` of a cut, concatenated."""
    files = sorted((Path(gameday_dir) / "work").glob(f"{kind}_{cut}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"{gameday_dir}/work/{kind}_{cut}_*.parquet: run nbaprops.starters")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def feature_lists(tidy: Path, gameday_dir: Path) -> tuple[dict, gamedayfit.Source]:
    """The percut_six6 lists (frozen tip-off kept lists without the late features, the rebuilt
    late features and the new candidates) and the Source that loaded the tip-off tuned settings."""
    src = gamedayfit.Source(tidy, gameday_dir)
    lists = src.lists(DESIGN)
    for cols in lists.values():
        gamedayfit.assert_clean_features(cols, src.dictionary)
    return lists, src


# ---------------------------------------------------------------------------------- prepare


def new_seasons(as_of: date) -> list[int]:
    """Seasons built here: 2026 to the as-of day's season (ESPN labels a season by its end year)."""
    season = as_of.year + (1 if as_of.month >= 8 else 0)
    return list(range(NEW_FIRST, season + 1))


def build_cut_tables(b: LiveBuilder, cut: str, gameday_dir: Path, seasons: list[int]):
    """For one cut: the starters rows and appearance rows of the new seasons, the chances of every
    season by the walk-forward convention, the saved models of the last season, and the feature
    frames of the new seasons. Returns (frames, start_tab, appear_tab, models)."""
    last = max(seasons)
    with stage(f"starters rows {cut}"):
        old = stored_pieces(gameday_dir, "starters_rows", cut)
        new = pd.concat([b.candidates(cut, s) for s in seasons], ignore_index=True)
        for s in seasons:
            b._info.pop((cut, s), None)
        assert_before(new, b.as_of, f"starters rows {cut}")
        keep = [c for c in new if c in old]
        rows = pd.concat([old[keep], new[keep]], ignore_index=True)
        chance = pd.Series(np.nan, index=new.index)
        fits = {}
        for s in seasons:
            model, cols = fit_starters(rows, s)
            fits[s] = (model, cols)
            sel = (new.season == s).to_numpy()
            chance[sel] = starters_chance(model, cols, new[sel])
        start_tab = new.assign(chance=chance)[
            [*STARTER_KEYS, "tip_utc", "season", "season_type", "chance", "standin", "target"]
        ]
        start_old = read_stored(gameday_dir, "starters_{cut}.parquet", cut)
        start_tab = pd.concat([start_old, start_tab], ignore_index=True)
    with stage(f"appearance rows {cut}"):
        old = stored_pieces(gameday_dir, "appear_rows", cut)
        newa = pd.concat([b.appear_rows(s, cut) for s in seasons], ignore_index=True)
        for s in seasons:
            b._info.pop((cut, s), None)
        assert_before(newa, b.as_of, f"appearance rows {cut}")
        keep = [c for c in newa if c in old]
        rows_a = pd.concat([old[keep], newa[keep]], ignore_index=True)
        rep_seasons = tuple(range(2021, last + 1))
        chance_a, source_a = gd.appear_chance(
            rows_a, held=tuple(seasons), report_seasons=rep_seasons
        )
        sel = (rows_a.season >= NEW_FIRST).to_numpy()
        appear_new = rows_a[sel].assign(chance=chance_a[sel], chance_source=source_a[sel])
        appear_old = read_stored(gameday_dir, "appear_{cut}.parquet", cut)
        appear_tab = pd.concat([appear_old, appear_new[appear_old.columns]], ignore_index=True)
        a_model, a_cols = fit_appear(rows_a, last, rep_seasons)
    models = {"starters": fits[last], "appear": (a_model, a_cols)}
    frames = {}
    with stage(f"game-day features {cut}"):
        for s in seasons:
            frames[s] = gd.assemble(b, s, cut, start_tab, appear_tab)
            b._parts = {k: v for k, v in b._parts.items() if k[0] != s}
            for c in CUTS:
                b._info.pop((c, s), None)
    return frames, models


def training_frame(
    tidy: Path, gameday_dir: Path, cut: str, cols: list[str], new_frames: dict, as_of: date, src
) -> pd.DataFrame:
    """Every player-game before the as-of day with the cut's features: features_wide's non-late
    columns (read cut at the as-of day), the stored game-day features of 2019 to 2025 and the
    game-day features built here for later seasons."""
    gd_names = set(src.gd_dict.name)
    want_gd = [c for c in cols if c in gd_names]
    want_wide = [c for c in cols if c not in gd_names]
    stored = pd.read_parquet(
        Path(gameday_dir) / f"features_{cut}.parquet",
        columns=[*IDS, "season", *want_gd],
        filters=[("season", "<=", sameday.VALIDATION)],
    )
    built = [f[[*IDS, "season", *want_gd]] for f in new_frames.values()]
    gdf = pd.concat([stored, *built], ignore_index=True)
    w = read_wide_rows(
        tidy, [*IDS, "player_name", "team", "opponent", "season_type", *TARGETS, *want_wide], as_of
    )
    out = gdf.drop(columns="season").merge(w, on=IDS, how="inner", validate="one_to_one")
    missing = len(gdf) - len(out)
    if missing:
        say(f"  note: {missing:,} game-day feature rows have no features_wide row (dropped)")
    only_wide = len(w) - len(out)
    if only_wide:
        say(f"  note: {only_wide:,} features_wide rows have no game-day feature row (dropped)")
    for c in [*want_gd, *want_wide]:
        if out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    assert_before(out, as_of, f"training rows {cut}")
    return out.sort_values(["tip_utc", *IDS], kind="stable").reset_index(drop=True)


def prepare(args) -> int:
    import joblib

    tidy, gameday_dir, out = Path(args.tidy_dir), Path(args.gameday_dir), Path(args.out_dir)
    guard_out(out)
    out.mkdir(parents=True, exist_ok=True)
    as_of = args.as_of
    cuts = list(args.cuts)
    # the files below are replaced one by one: without prepared.json nothing reads them, so a
    # run that stops half way leaves "prepare has not run", never a mix of two days' files
    before = read_json(out / PREPARED) or {}
    (out / PREPARED).unlink(missing_ok=True)
    # cuts an earlier run fitted for this same as-of day stay usable (prepare --cuts one at a time)
    kept_cuts = {
        c: v
        for c, v in (before.get("cuts") or {}).items()
        if before.get("as_of") == str(as_of) and c not in cuts and fit_ready(out, before, c)
    }
    t0 = time.time()
    STAGES.clear()
    with stage("load history"):
        games, box, plays, stints = load_inputs(tidy)
    with stage("upcoming rows"):
        # with a flagged row for each returning regular: forecast uses one only when the report
        # of the moment clears him (cleared_returning)
        rows, _left, schedule = upcoming.build(
            tidy, as_of, 1, inputs=(games, box, plays, stints, None), with_returning=True
        )
    if rows.empty:
        say(f"as-of {as_of}: no scheduled game; nothing to prepare")
        refresh.commit(
            [
                (
                    refresh.atomic_write(
                        json.dumps({"as_of": str(as_of), "games": 0}), out / PREPARED
                    ),
                    out / PREPARED,
                )
            ]
        )
        return 0
    assert_no_targets(rows, "upcoming rows")
    seasons = new_seasons(as_of)
    view = Path(args.reports_dir)
    rep = load_view_reports(view)
    rep = rep[rep.report_ts_utc < day_start_utc(as_of)].reset_index(drop=True)
    assert_reports_before(rep, day_start_utc(as_of))
    lists, src = feature_lists(tidy, gameday_dir)
    stored = read_wide_rows(
        tidy, [*IDS, "assisted_share_10", "assisted_share_20"], as_of, first_season=NEW_FIRST
    )
    with stage("builder"), gd.sameday.reuse_floor():
        plays = plays[starters.PLAY_COLUMNS] if plays is not None else None
        b = LiveBuilder(tidy, games, box, plays, stints, rep, as_of, seasons, stored=stored,
                        report_seasons=tuple(range(2021, max(seasons) + 1)))  # fmt: skip
        del games, box, plays, stints
        gc.collect()
        built = {}
        for cut in cuts:
            built[cut] = build_cut_tables(b, cut, gameday_dir, seasons)
    del b, stored
    gc.collect()
    info = {"as_of": str(as_of), "cuts": dict(kept_cuts), "seasons_built": seasons}
    for cut in cuts:
        frames, models = built.pop(cut)
        cols = sorted({c for v in lists.values() for c in v})
        with stage(f"training rows {cut}"):
            train = training_frame(tidy, gameday_dir, cut, cols, frames, as_of, src)
        del frames
        with stage(f"fit {cut}"):
            fitted = gamedayfit.fit_models(train, lists)
        walk = pd.read_parquet(gameday_dir / f"walk_{DESIGN}_{cut}.parquet")
        params = simulate.fit_params(walk)
        days = gamefeatures.eastern_date(train.tip_utc).dt.date
        span = {"rows": int(len(train)), "first_game_day": str(days.min()),
                "last_game_day": str(days.max()),
                "rows_by_season": {str(int(k)): int(v)
                                   for k, v in train.season.value_counts().sort_index().items()},
                "walk_rows": int(len(walk))}  # fmt: skip
        tmp = out / f"{refresh.TMP_PREFIX}fit_{cut}.joblib"
        joblib.dump(
            {
                "models": fitted,
                "lists": lists,
                "params": params,
                **models,
                "as_of": str(as_of),
                "span": span,
            },
            tmp,
        )
        refresh.commit([(tmp, out / f"fit_{cut}.joblib")])
        info["cuts"][cut] = span
        del train, fitted, walk
        gc.collect()
    from nbaprops import gamedayreports as gr

    refresh.commit(
        [
            (refresh.atomic_write(frame, out / name), out / name)
            for name, frame in (
                ("upcoming_rows.parquet", rows),
                ("schedule.parquet", schedule),
                ("name_pool.parquet", gr.name_pool_all(tidy, day_start_utc(as_of))),
            )
        ]
    )
    info.update({"games": int(rows.espn_game_id.nunique()), "rows": int(len(rows)),
                 "returning_rows": int(rows.returning.sum()),
                 "built_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
                 "elapsed_seconds": round(time.time() - t0, 1), "peak_memory_gb": peak_gb(),
                 "stages": STAGES, "tidy_dir": str(tidy)})  # fmt: skip
    refresh.commit([(refresh.atomic_write(json.dumps(info, indent=1, default=str), out / PREPARED),
                     out / PREPARED)])  # fmt: skip
    say(f"prepared {as_of}: {info['games']} games, {info['rows']} rows, cuts {cuts}, "
        f"{info['elapsed_seconds']} s, peak {info['peak_memory_gb']} GB")  # fmt: skip
    return 0


# ---------------------------------------------------------------------------------- forecast


def predict_rows(models: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Predictions for rows with no outcome: gamedayfit.predict's arithmetic (rate per 36 x
    minutes / 36), with no target column read or needed."""
    out = frame[[c for c in PEOPLE if c in frame]].copy()
    raw = {n: m.predict(frame[cols].to_numpy(dtype="float32")) for n, (m, cols) in models.items()}
    out["pred_minutes"] = raw["minutes"]
    for stat in STATS:
        out[f"pred_rate36_{stat}"] = raw[f"rate_{stat}"]
        out[f"pred_{stat}"] = raw[f"rate_{stat}"] * raw["minutes"] / 36
    return out


def ranges_and_chances(params, preds: pd.DataFrame, draws: int) -> tuple[dict, pd.DataFrame]:
    from nbaprops import forecast, weeksheet

    q = forecast.simulate_quantiles(params, preds, draws, "B")
    # with the curve_ columns (the chance of every total), which the page reads our chance at
    # a sportsbook's line from
    chances = weeksheet.chance_columns(params, preds, draws, curves=True)
    return {k: v[:, forecast.LEVEL_INDEX] for k, v in q.items()}, chances


def stat_state(code: float) -> str:
    return "" if pd.isna(code) else STATE_NAMES[int(code)]


def make_table(
    frame: pd.DataFrame,
    preds: pd.DataFrame,
    q: dict,
    chances: pd.DataFrame,
    plan: pd.DataFrame,
    as_of: date,
    made_utc: str,
) -> pd.DataFrame:
    """One row per player and game in the output schema (the module docstring and the handover)."""
    f = frame.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "as_of": str(as_of),
            "season": f.season.astype(int),
            "espn_game_id": f.espn_game_id.astype(str),
            "espn_player_id": f.espn_player_id.astype(str),
            "player_name": f.player_name,
            "team": f.team,
            "opponent": f.opponent,
        }
    )
    tip = pd.to_datetime(f.tip_utc, utc=True)
    out["venue"] = np.where(f.get("home", pd.Series(np.nan, index=f.index)) == 1.0, "home", "away")
    out["game_date"] = tip.dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
    out["tip_utc"] = tip.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    out["tip_et"] = tip.dt.tz_convert(ET).dt.strftime("%H:%M")
    out["days_ahead"] = 0
    out["forecast_kind"] = "gameday"
    p = plan.set_index(plan.espn_game_id.astype(str))
    gid = out.espn_game_id
    out["cut"] = gid.map(p.cut)
    out["report_stamp"] = gid.map(p.report_stamp)
    out["report_utc"] = gid.map(p.report_utc).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    out["team_submitted"] = f.team_submitted.fillna(0.0).to_numpy() == 1.0
    state = f.own_state
    out["report_state"] = [stat_state(c) for c in state]
    out["listed_out"] = state.isin(OUT_CODES).to_numpy()
    out["starters_chance"] = f.starters_chance.to_numpy(float)
    out["appear_chance"] = f.own_appear_chance.to_numpy(float)
    for s in SERIES:
        key = SKEY.get(s, s)
        parts = [s] if s == "minutes" else s.split("+")
        mean = preds.pred_minutes if s == "minutes" else sum(preds[f"pred_{x}"] for x in parts)
        out[f"{key}_mean"] = mean.to_numpy(float)
        for i, name in enumerate(LEVELS):
            out[f"{key}_{name}"] = np.round(q[s][:, i]).astype(int)
    for c in chances.columns:
        out[c] = chances[c].to_numpy(object if c.startswith("curve_") else float)
    # a regular back from an absence, given a row because the report clears him
    out["returning"] = f.returning.to_numpy(dtype=bool) if "returning" in f else False
    out["made_utc"] = made_utc
    return out.sort_values(["tip_utc", "espn_game_id", "team", "espn_player_id"],
                           kind="stable").reset_index(drop=True)  # fmt: skip


def to_json(table: pd.DataFrame, info: dict) -> str:
    rows = json.loads(table.to_json(orient="records", double_precision=6, force_ascii=True))
    body = {"as_of": info["as_of"], "built_utc": info["built_utc"],
            "columns": list(table.columns), "rows": rows}  # fmt: skip
    return json.dumps(body, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def write_files(out: Path, table: pd.DataFrame, info: dict, last: dict) -> None:
    """The forecast table, its json, the info and the last-run record, each atomic; the last-run
    file goes last (it holds the signature the next run compares with)."""
    refresh.clear_temps(out)
    pending = [
        (refresh.atomic_write(table, out / FORECAST), out / FORECAST),
        (refresh.atomic_write(to_json(table, info), out / FORECAST_JSON), out / FORECAST_JSON),
        (refresh.atomic_write(json.dumps(info, indent=1, default=str), out / INFO), out / INFO),
    ]
    refresh.commit(pending)
    refresh.commit([(refresh.atomic_write(json.dumps(last, indent=1, default=str), out / LAST_RUN),
                     out / LAST_RUN)])  # fmt: skip


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def fit_ready(out: Path, prepared: dict, cut: str) -> bool:
    """True when prepare fitted this cut for prepared.json's as-of day. A fit_<cut>.joblib left by
    an earlier day's prepare (today's ran for other cuts only) is not used."""
    return cut in (prepared.get("cuts") or {}) and (out / f"fit_{cut}.joblib").exists()


def load_fit(out: Path, cut: str, as_of: date) -> dict:
    import joblib

    fit = joblib.load(out / f"fit_{cut}.joblib")
    if fit.get("as_of") != str(as_of):
        raise AssertionError(f"fit_{cut}.joblib was made for {fit.get('as_of')}, not {as_of}")
    return fit


def forecast(args, live: pd.DataFrame | None = None, quiet: bool = False) -> int:
    """Predict only. live: a freshly read report, already matched (watch passes it)."""
    import joblib

    out = Path(args.out_dir)
    guard_out(out)
    as_of = args.as_of
    now = pd.Timestamp(args.now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    prepared = read_json(out / PREPARED)
    if prepared is None or prepared.get("as_of") != str(as_of) or not prepared.get("games"):
        found = None if prepared is None else prepared.get("as_of")
        say(f"gameday forecast: prepare has not run for {as_of} (found {found}); nothing written")
        return 0
    sched = pd.read_parquet(out / "schedule.parquet")
    rep = reports_for(Path(args.reports_dir), now, live)
    meta = rep[["report_stamp", "report_ts_utc", "game_date"]].drop_duplicates()
    plan = plan_games(sched[["espn_game_id", "tip_utc"]], meta, now)
    unfit = sorted(c for c in plan.cut.dropna().unique() if not fit_ready(out, prepared, c))
    if unfit:  # prepare was run for some cuts only: those games wait
        say(f"gameday forecast: no fit of {as_of} for cut(s) {unfit}; their games get no row")
        plan.loc[plan.cut.isin(unfit), "cut"] = None
    sig = signature(plan)
    last = read_json(out / LAST_RUN) or {}
    prev = last.get("signature") if last.get("as_of") == str(as_of) else None
    if not changed(prev, sig):
        if not quiet:
            say(f"gameday forecast {as_of} at {now}: nothing changed (same report stamps and cuts"
                f" for {len(sig)} games); nothing written")  # fmt: skip
        return 0
    STAGES.clear()
    t0 = time.time()
    tidy = Path(args.tidy_dir)
    with refresh.locked(tidy) as ok:
        if not ok:
            say(f"gameday forecast: {tidy / refresh.LOCK_NAME} is held; try again next run")
            return 0
        return _forecast_locked(args, out, as_of, now, rep, plan, sig, sched, t0, joblib)


def cleared_returning(back: pd.DataFrame, rep: pd.DataFrame, now: pd.Timestamp) -> np.ndarray:
    """True for each returning regular's row the latest report at or before `now` clears.

    back: espn_game_id, team, espn_player_id, tip_utc of the flagged rows (upcoming.build's
    `returning`: a regular with 10+ starts this season who is not in the rotation, so he has
    been out). Cleared: his team has submitted its part of the report that carries the game,
    and that report does not list him Out or Doubtful. So Questionable, Probable, Available
    and "not listed" all pass; a team that has not submitted, or a game no report carries yet,
    does not. Measured on 2024-25 (catalog F9, eda/returning_player_report_test.py): this test
    gives a row to 55 to 64 of 70 first games back with about 40% of its rows sitting at the
    evening and six-hour reports (29% at the last report), against 71% sitting when "not listed
    Out" alone is asked. The report is chosen as the builder chooses it (sameday.choose_reports
    with the cut at `now`), so the test and the features read the same report."""
    if not len(back):
        return np.zeros(0, dtype=bool)
    keys = ["espn_game_id", "team"]
    tgs = back[[*keys, "tip_utc"]].drop_duplicates(keys).reset_index(drop=True)
    tgs["game_day"] = gamefeatures.eastern_date(tgs.tip_utc)
    tgs["cut_utc"] = now
    chosen = sameday.choose_reports(rep, tgs)
    if len(chosen) and (chosen.report_ts_utc > now).any():
        raise AssertionError("a report printed after now was chosen")
    usable = chosen[~chosen.nys][[*keys, "report_stamp", "game_date"]]
    outs = usable.merge(
        rep.loc[rep.status.isin(sameday.OUT_STATES), ["report_stamp", "game_date", "team", "pid"]],
        on=["report_stamp", "game_date", "team"],
    )
    submitted = set(map(tuple, usable[keys].astype(str).to_numpy()))
    listed_out = set(
        zip(outs.espn_game_id.astype(str), outs.team, outs.pid.astype(str), strict=True)
    )
    return np.array(
        [
            (str(r.espn_game_id), str(r.team)) in submitted
            and (str(r.espn_game_id), r.team, str(r.espn_player_id)) not in listed_out
            for r in back.itertuples()
        ],
        dtype=bool,
    )


def live_frame(b: LiveBuilder, cut: str, ids: set, season: int, starters_fit, appear_fit):
    """The game-day features of the scheduled games `ids` at one cut: the saved starters and
    appearance models give the chances (they were fitted on seasons before this one), then
    gameday.assemble. One row per placeholder player of those games."""
    b.focus = set(ids)
    for c in CUTS:
        b._info.pop((c, season), None)
    b._parts = {}
    s_model, s_cols = starters_fit
    cand = b.candidates(cut, season)
    if cand.target.notna().any():
        raise AssertionError("a scheduled game's starters row carries a target")
    cand["chance"] = starters_chance(s_model, s_cols, cand)
    start_tab = cand[[*STARTER_KEYS, "tip_utc", "season", "season_type", "chance"]]
    a_rows = b.appear_rows(season, cut)
    if a_rows.target_playing.notna().any():
        raise AssertionError("a scheduled game's appearance row carries a target")
    a_model, a_cols = appear_fit
    a_rows["chance"], a_rows["chance_source"] = appear_apply(a_rows, a_model, a_cols)
    appear_tab = a_rows[[*STARTER_KEYS, "season", "chance", "chance_source", "state_code"]]
    return gd.assemble(b, season, cut, start_tab, appear_tab)


def _forecast_locked(args, out, as_of, now, rep, plan, sig, sched, t0, joblib) -> int:
    tidy = Path(args.tidy_dir)
    rows = pd.read_parquet(out / "upcoming_rows.parquet")
    assert_no_targets(rows, "upcoming rows")
    if "returning" not in rows:  # a rows file from before the flag
        rows["returning"] = False
    back = rows.returning.to_numpy(dtype=bool)
    keep = ~back
    keep[back] = cleared_returning(rows[back], rep, now)
    say(
        f"returning regulars: {int(back.sum())} rows, {int(keep[back].sum())} cleared by the report"
    )
    # a row the report does not clear is dropped before anything is built from the rows, so the
    # other players' game-day features never see a player who is not expected to play
    rows = rows[keep].reset_index(drop=True)
    seasons = [int(rows.season.max())]
    with stage("load history"):
        games, box, plays, stints = load_inputs(tidy)
        plays = plays[starters.PLAY_COLUMNS] if plays is not None else None
    stored = read_wide_rows(
        tidy, [*IDS, "assisted_share_10", "assisted_share_20"], as_of, first_season=seasons[0]
    )
    stored = pd.concat(
        [stored[[*IDS, "assisted_share_10", "assisted_share_20"]],
         rows[[*IDS, "assisted_share_10", "assisted_share_20"]]], ignore_index=True)  # fmt: skip
    place = rows[["espn_game_id", "team", "espn_player_id", "player_name"]]
    with stage("builder"), gd.sameday.reuse_floor():
        b = LiveBuilder(tidy, games, box, plays, stints, rep, as_of, seasons, sched, place, now,
                        stored, tuple(range(2021, seasons[0] + 1)))  # fmt: skip
        del games, box, plays, stints
        gc.collect()
        tables, preds_all, qs, chs = [], [], [], []
        by_cut = plan[plan.cut.notna()].groupby("cut").espn_game_id.apply(set).to_dict()
        for cut, ids in by_cut.items():
            fit = load_fit(out, cut, as_of)
            with stage(f"features {cut}"):
                frame = live_frame(b, cut, ids, seasons[0], fit["starters"], fit["appear"])
                clash = (set(frame) - {*IDS, "tip_utc", "team", "season", "season_type"}) & set(
                    rows
                )
                if clash:
                    raise AssertionError(
                        f"game-day features clash with upcoming rows: {sorted(clash)[:5]}"
                    )
                part = rows[rows.espn_game_id.isin(ids)].merge(
                    frame.drop(columns=["tip_utc", "team", "season", "season_type"]),
                    on=IDS, how="left", validate="one_to_one")  # fmt: skip
                home = sched.drop_duplicates("espn_game_id").set_index("espn_game_id").home_team
                part["home"] = (part.team == part.espn_game_id.map(home)).astype(float)
                lacking = [c for n, (_, cols) in fit["models"].items() for c in cols
                           if c not in part]  # fmt: skip
                if lacking:
                    raise KeyError(
                        f"rows lack features of the {cut} fit: {sorted(set(lacking))[:5]}"
                    )
            with stage(f"predict {cut}"):
                preds = predict_rows(fit["models"], part)
                q, ch = ranges_and_chances(fit["params"], preds, args.draws)
            tables.append(part)
            preds_all.append(preds)
            qs.append(q)
            chs.append(ch)
            del fit
    frame = pd.concat(tables, ignore_index=True)
    preds = pd.concat(preds_all, ignore_index=True)
    q = {k: np.concatenate([x[k] for x in qs]) for k in qs[0]}
    chances = pd.concat(chs, ignore_index=True)
    made = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC")
    table = make_table(frame, preds, q, chances, plan, as_of, made)
    prev_path = out / FORECAST
    if prev_path.exists():  # keep the last forecast of games that have tipped since
        old = pd.read_parquet(prev_path)
        keep = old[(old.as_of == str(as_of)) & ~old.espn_game_id.isin(set(table.espn_game_id))]
        if len(keep):
            table = pd.concat([table, keep], ignore_index=True)
    check_table(table, plan)
    info = {
        "as_of": str(as_of), "now_utc": str(now), "built_utc": made, "kind": "gameday",
        "games": {str(r.espn_game_id): {"kind": "gameday", "cut": r.cut,
                                        "report_stamp": r.report_stamp,
                                        "report_utc": str(r.report_utc),
                                        "teams_not_submitted": sorted(
                                            table[(table.espn_game_id == str(r.espn_game_id))
                                                  & ~table.team_submitted].team.unique())}
                  for r in plan[plan.cut.notna()].itertuples()},
        "games_without_report": [str(g) for g in plan[plan.report_stamp == ""].espn_game_id],
        "games_past_tip": [str(r.espn_game_id) for r in plan.itertuples()
                           if r.cut is None and r.report_stamp != ""],
        "train": {c: (read_json(out / PREPARED).get("cuts") or {}).get(c) for c in by_cut},
        "prepared": read_json(out / PREPARED).get("built_utc"),
        "draws": args.draws, "report_from": args.report_from,
        "stages": STAGES, "elapsed_seconds": round(time.time() - t0, 1),
        "peak_memory_gb": peak_gb(), "rows": int(len(table)),
    }  # fmt: skip
    last = {"status": "OK", "as_of": str(as_of), "run_at_utc": str(now), "signature": sig,
            "rows": int(len(table)), "stages": STAGES}  # fmt: skip
    write_files(out, table, info, last)
    say(
        f"gameday forecast {as_of} at {now}: {len(table)} rows, {len(sig)} games, cuts"
        f" {sorted(by_cut)}, {info['elapsed_seconds']} s, peak {info['peak_memory_gb']} GB"
    )
    return 0


def check_table(table: pd.DataFrame, plan: pd.DataFrame) -> None:
    dup = int(table.duplicated(["espn_game_id", "espn_player_id"]).sum())
    if dup:
        raise AssertionError(f"{dup} duplicate player-game rows")
    must = [c for c in table if c.endswith(tuple(f"_{lv}" for lv in LEVELS))]
    must += [c for c in table if c.startswith("chance_")]
    blank = [c for c in must if table[c].isna().any()]
    if blank:
        raise AssertionError(f"blank values in range or chance columns: {blank[:5]}")
    asked = set(plan[plan.cut.notna()].espn_game_id.astype(str))
    lacking = asked - set(table.espn_game_id)
    if lacking:
        raise AssertionError(f"games with a cut have no player row: {sorted(lacking)[:5]}")


# ---------------------------------------------------------------------------------- watch


def live_report(args, now: pd.Timestamp) -> pd.DataFrame | None:
    """The latest report at or before now from the NBA site (at most a few requests; a file on
    disk costs none), matched to player ids with the pool prepare saved. None if there is none."""
    from nbaprops import gamedayreports as gr

    df, stamp = gr.latest_report(now.tz_convert(ET), Path(args.data_dir))
    if df is None:
        return None
    live = match_live(df, pd.read_parquet(Path(args.out_dir) / "name_pool.parquet"))
    live["report_stamp"] = stamp
    return live


def watch(args) -> int:
    """What the plist calls every 15 minutes: the latest report, and a forecast when the stamp or a
    game's cut changed. Quiet when nothing changed or prepare has not run today."""
    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now("UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    args.now = str(now)
    args.as_of = args.as_of or eastern_day(now)
    out = Path(args.out_dir)
    prepared = read_json(out / PREPARED)
    if prepared is None or prepared.get("as_of") != str(args.as_of) or not prepared.get("games"):
        say(f"gameday watch {now}: prepare has not run for {args.as_of}; exiting")
        return 0
    sched = pd.read_parquet(out / "schedule.parquet", columns=["tip_utc"])
    if not (sched.tip_utc > now).any():  # every game has tipped: no request, nothing to make
        return 0
    live = None
    if args.report_from == "latest":
        try:
            live = live_report(args, now)
        except Exception as e:  # the NBA site is down or a file did not parse: try next time
            say(f"gameday watch {now}: no live report ({type(e).__name__}: {e})")
            return 0
    return forecast(args, live=live, quiet=True)


REPORTS_REFRESH = "reports_refresh.json"


def refresh_reports(args) -> bool:
    """prepare --refresh-reports: gamedayreports.refresh before the fit, its summary written to
    <out>/reports_refresh.json. A problem (the NBA's server not answering, a file that does not
    parse, a missing dependency) is printed and recorded and the fit still runs on the view as it
    is: a view one night behind costs the report features of one night's games, no fit at all
    leaves the page on the ahead forecast. Returns False on a problem (prepare then exits 4)."""
    from nbaprops import gamedayreports as gr

    out = Path(args.out_dir)
    guard_out(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        r = gr.refresh(Path(args.tidy_dir), Path(args.data_dir), Path(args.reports_dir))
    except Exception as e:  # noqa: BLE001 - recorded; the fit below still runs
        r = {"ok": False, "problems": [f"{type(e).__name__}: {e}"]}
    r["as_of"] = str(args.as_of)
    tmp = out / (REPORTS_REFRESH + ".tmp")
    tmp.write_text(json.dumps(r, indent=1, default=str))
    tmp.replace(out / REPORTS_REFRESH)
    pulled, parsed = r.get("pull", {}), r.get("parse", {})
    say(f"reports refresh: {pulled.get('got', 0)} files fetched in "
        f"{pulled.get('requests this run', 0)} requests, {parsed.get('files read this run', 0)} "
        f"parsed, newest report {r.get('newest report in the view')}, "
        f"{r.get('seconds')} s")  # fmt: skip
    for line in r["problems"]:
        say(f"WARN: reports refresh: {line}; the fit uses the view as it is")
    return bool(r["ok"])


# ---------------------------------------------------------------------------------- command line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m nbaprops.gamedaylive", description=__doc__)
    ap.add_argument("command", choices=["prepare", "forecast", "watch"])
    ap.add_argument("--as-of", type=date.fromisoformat, default=None, help="default: today (ET)")
    ap.add_argument("--now", default=None, help="UTC time, e.g. 2026-12-03T17:00:00Z (forecast)")
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--reports-dir", type=Path, default=Path("data/gameday/reports_view"))
    ap.add_argument("--gameday-dir", type=Path, default=Path("data/gameday"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="live report files")
    ap.add_argument("--out-dir", type=Path, default=Path("data/gameday_live"))
    ap.add_argument("--cuts", nargs="+", default=list(CUTS), choices=list(CUTS))
    ap.add_argument("--report-from", choices=["view", "latest"], default=None,
                    help="forecast: stored reports (view) or the latest live one; "
                    "default view for forecast, latest for watch")  # fmt: skip
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--refresh-reports", action="store_true",
                    help="prepare: first bring the reports view up to date "
                    "(gamedayreports refresh: new report files only; needs the pdf "
                    "group)")  # fmt: skip
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "watch":
        args.report_from = args.report_from or "latest"
        return watch(args)
    args.report_from = args.report_from or "view"
    if args.as_of is None:
        args.as_of = eastern_day(pd.Timestamp.now("UTC"))
    if args.command == "prepare":
        with refresh.locked(Path(args.tidy_dir)) as ok:
            if not ok:
                say(f"FAIL: a refresh or daily run holds {Path(args.tidy_dir) / refresh.LOCK_NAME}")
                return 3
            fresh = refresh_reports(args) if args.refresh_reports else True
            code = prepare(args)
            return code if code or fresh else 4
    if args.now is None:
        raise SystemExit("forecast needs --now (UTC time)")
    if args.report_from == "latest":
        now = pd.Timestamp(args.now)
        now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
        return forecast(args, live=live_report(args, now))
    return forecast(args)


if __name__ == "__main__":
    raise SystemExit(main())
