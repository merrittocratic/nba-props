"""The starters model (plan section 2 of docs/plan_tipoff_gameday.md): the chance that each player
on a team's candidate roster starts tonight, known at a report cut before the five is confirmed.

    uv run --group model python -m nbaprops.starters --tidy-dir data/tidy_long \
        --view-dir data/sameday/tidy_view --out-dir data/gameday

Cuts (report time, as nbaprops.sameday): eve (last report printed by 11:59 PM ET the day before the
game's Eastern date), six (last report printed 6+ hours before tip), last (last report printed 30+
minutes before tip). The confirmed five (cut "conf") needs no model: it is the box score's flag.

Rows: every player on the team's candidate roster for the game, seasons 2019 to 2025: players who
played for the team in one of its previous 10 games, plus players the report at the cut lists for
the team. A player who is not on that roster but appears tonight has no row (he gets a blank
chance in nbaprops.gameday). Target: the box score's starter flag (0 for a player who does not
appear). The roster never reads tonight's box score.

Inputs, all from earlier games or from the report at the cut: started his last game (any team and
for this team), share started of his last 5, 10 and 20 games played, team games since his last start
for this team, minutes rank on the team, minutes, rebounds and assists per game over his last 10
(there is no position column in the box score: rebounds and assists stand in for it), games played
this season; from the report: his state, whether his team has submitted, usual starters (started
at least half of his last 10 games) the stand-in has out, how often he started in earlier games a
usual starter who is out tonight missed, hours from the report to tip, days listed, reason.

Model: sklearn HistGradientBoostingClassifier, fixed settings, random_state 42, one per cut,
walk-forward by season: season S is scored from a fit on seasons before S only (the first season has
no earlier one: its chance is blank). Nothing is written under data/tidy_long or data/sameday.

Outputs (--out-dir): starters_<cut>.parquet (keys, chance, the stand-in "started his last game and
not listed out", target), starters_scores.csv, work/starters_rows_<cut>_<season>.parquet (one piece
per season and cut, so a crash loses one piece). The fit reads every piece on disk for the cut and,
outside a smoke run, stops unless the pieces of all seasons 2019 to 2025 are there: after a crash,
rerun with --seasons for the missing ones, or --skip-build to fit from the pieces as they are.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gamefeatures, sameday, wide
from nbaprops.sameday import (
    assert_no_test_rows,
    choose_reports,
    fallback_games,
    report_cut,
    report_outs,
    standin_out,
)

VALIDATION = sameday.VALIDATION  # 2025: ESPN labels a season by its end year
LAST_DAY = sameday.LAST_DAY
FIRST_SEASON = 2019
REPORT_SEASONS = tuple(range(2021, VALIDATION + 1))  # 2020-21 to 2024-25 have reports
CUTS = ("eve", "six", "last")
HIST_GAMES = 10  # a player who played in one of the team's previous 10 games is a candidate
WHEN_OUT_GAMES = 40  # team games looked back for "started when a usual starter was out"
DAYS_LISTED_WINDOW = 14  # calendar days looked back for days listed
STATE_CODES = {"Available": 1, "Probable": 2, "Questionable": 3, "Doubtful": 4, "Out": 5}
REASONS = ["injury or illness", "g league or two-way", "other", "personal", "suspension", "rest"]
REASON_CODES = {r: i + 1 for i, r in enumerate(REASONS)}
GUARDED_DIRS = ("data/tidy_long", "data/sameday")
PLAY_COLUMNS = [
    "espn_game_id",
    "stint",
    "player_id",
    "assist_id",
    "category",
    "score_value",
    "points_attempted",
]
SMOKE_GAMES = 150  # games per season in a smoke run (January of the season's year)
STARTER_FEATURES = [
    "last_started",
    "last_started_same_team",
    "share_started_5",
    "share_started_10",
    "share_started_20",
    "team_games_since_start",
    "minutes_rank",
    "minutes_avg10",
    "reb_avg10",
    "ast_avg10",
    "games_played_season",
    "new_to_team",
    "played_last10_team_games",
    "state_code",
    "team_submitted",
    "usual_starters_out",
    "started_when_out_n",
    "games_when_out_n",
    "start_rate_when_out",
    "started_last_time_out",
    "hours_to_tip",
    "days_listed",
    "reason_code",
    "has_archive",
    "is_usual_starter",
    "out_by_rule",
]
HGB_SETTINGS = dict(
    max_iter=200,
    learning_rate=0.08,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42,
)
CLIP = (0.02, 0.98)

TIMINGS: list[tuple[str, float]] = []


# ---------------------------------------------------------------------------------- guards


def guard_path(path: Path | str) -> Path:
    """Refuse any path inside data/tidy_long or data/sameday (frozen inputs and step 1 outputs),
    whether the guard is met from the repo root or elsewhere. Both the path as written and the
    path with its links resolved are checked: data/sameday/tidy_view holds links into
    data/tidy_long, and data/tidy_long holds a link out of it (game_lines.parquet), so neither
    form alone is enough."""
    resolved = Path(path).resolve()
    written = Path(os.path.abspath(path))
    repo = Path(__file__).resolve().parents[2]
    for name in GUARDED_DIRS:
        for base in (Path.cwd(), repo):
            for banned in {(base / name).resolve(), Path(os.path.abspath(base / name))}:
                for cand in (resolved, written):
                    if cand == banned or banned in cand.parents:
                        raise ValueError(f"refusing to write inside {name}: {path}")
    return resolved


def write_parquet(df: pd.DataFrame, path: Path | str) -> None:
    path = guard_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def write_csv(df: pd.DataFrame, path: Path | str, **kw) -> None:
    path = guard_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kw)


def check_rows(df: pd.DataFrame, what: str) -> None:
    """The test seasons (2025-26 on, anything tipping after 2025-06-30) are never read."""
    assert_no_test_rows(df, what)


def peak_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, kB on Linux
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6


@contextlib.contextmanager
def timed(label: str):
    t0 = time.time()
    yield
    TIMINGS.append((label, time.time() - t0))
    print(f"[{label}] {time.time() - t0:.1f}s, peak memory so far {peak_gb():.2f} GB", flush=True)


def print_timings() -> None:
    print("\nelapsed and peak memory", flush=True)
    for label, secs in TIMINGS:
        print(f"  {label:<40s} {secs:9.1f} s", flush=True)
    print(f"  total {sum(s for _, s in TIMINGS):.1f} s, peak memory {peak_gb():.2f} GB", flush=True)


# ---------------------------------------------------------------------------------- inputs


def load_report_rows(view_dir: Path) -> pd.DataFrame:
    """sameday.load_reports' frame plus reason_cat: report_stamp, report_ts_utc, game_date, team,
    status, pid, reason_cat. Cut at season 2025 in the read and in memory, and at 2025-06-30."""
    index = pd.read_parquet(view_dir / "injhist_report_index.parquet")
    rep = pd.read_parquet(
        view_dir / "injhist_matched.parquet",
        columns=["report_stamp", "game_date", "team", "status", "pid", "reason_cat", "season"],
        filters=[("season", "<=", VALIDATION)],
    )
    rep = rep[rep.season <= VALIDATION]
    times = index.set_index("stamp").report_ts_utc
    missing = set(rep.report_stamp) - set(times.index)
    if missing:
        raise ValueError(f"reports without a time in the index: {sorted(missing)[:3]}")
    rep["report_ts_utc"] = rep.report_stamp.map(times)
    rep = rep[rep.report_ts_utc < LAST_DAY].reset_index(drop=True)
    return rep.drop(columns="season")


def load_history(tidy: Path, floor: bool) -> tuple:
    """(games, box, plays, stints) of seasons to 2024-25. Games and box scores are read whole and
    cut in memory (as scenarios.load_history); plays keep only the columns nbaprops.pairs reads and
    are loaded only when `floor` is true."""
    games = pd.read_parquet(tidy / "games.parquet")
    box = pd.read_parquet(tidy / "box_scores.parquet")
    games, box, _, _, _ = wide.prepare(games, box, None, None, None)
    games = games[games.season <= VALIDATION]
    check_rows(games, "games")
    keep = set(games.espn_game_id.astype(str))
    box = box[box.espn_game_id.astype(str).isin(keep)]
    plays = stints = None
    if floor:
        plays = pd.read_parquet(tidy / "plays.parquet", columns=PLAY_COLUMNS)
        plays = plays[plays.espn_game_id.astype(str).isin(keep)].reset_index(drop=True)
        stints = pd.read_parquet(tidy / "stints.parquet")
        stints = stints[stints.espn_game_id.astype(str).isin(keep)].reset_index(drop=True)
    return games.copy(), box, plays, stints


class Context:
    """History tables (seasons to 2024-25), reports, and the report-derived tables per cut."""

    def __init__(
        self,
        tidy: Path,
        view_dir: Path,
        floor: bool = False,
        smoke: bool = False,
        seasons: list[int] | None = None,
    ):
        from nbaprops import scenarios  # local: scenarios imports a lot

        self.tidy = Path(tidy)
        games, box, self.plays, self.stints = load_history(self.tidy, floor)
        self.games = games
        self.p, self.tg = scenarios.build_p(games, box)
        check_rows(self.p, "player-games")
        check_rows(self.tg, "team-games")
        self.tg["game_day"] = gamefeatures.eastern_date(self.tg.tip_utc)
        self.dressed = wide.dressed_tonight(box, self.tg)
        self.rot = wide.expected_rotation(self.p, self.dressed)
        keys = ["team", "team_game_no"]
        self.rot = self.rot.merge(self.tg[[*keys, "espn_game_id"]], on=keys)
        self.rep = load_report_rows(Path(view_dir))
        self.report_seasons = REPORT_SEASONS  # seasons with an injury report archive
        self.seasons = list(seasons) if seasons else list(range(FIRST_SEASON, VALIDATION + 1))
        if max(self.seasons) > VALIDATION:
            raise ValueError("test seasons (2025-26 on) are not allowed")
        self.focus = self._smoke_games() if smoke else None
        self._info: dict = {}
        self._pstate: pd.DataFrame | None = None
        self._first: pd.DataFrame | None = None

    # -- which team-games -------------------------------------------------------------------

    def _smoke_games(self) -> set:
        keep: list[str] = []
        for s in self.seasons:
            g = self.tg[(self.tg.season == s) & (self.tg.game_day.dt.month == 1)]
            g = g.drop_duplicates("espn_game_id").sort_values("tip_utc")
            keep += g.espn_game_id.head(SMOKE_GAMES).tolist()
        return set(keep)

    def tgs(self, season: int) -> pd.DataFrame:
        t = self.tg[self.tg.season == season]
        if self.focus is not None:
            t = t[t.espn_game_id.isin(self.focus)]
        cols = ["espn_game_id", "team", "opponent", "team_game_no", "game_day", "tip_utc"]
        out = t[[*cols, "season", "season_type", "home", "team_rest_days"]].copy()
        return out.reset_index(drop=True)

    # -- who is out, from the report ----------------------------------------------------------

    def cut_info(self, cut: str, season: int) -> dict:
        """chosen report, outs, fallback team-games and each listed player's state, for the
        team-games of one season (focus only in a smoke run)."""
        key = (cut, season)
        if key in self._info:
            return self._info[key]
        tgs = self.tgs(season)
        tgs["cut_utc"] = report_cut(cut, tgs.tip_utc, tgs.game_day)
        chosen = choose_reports(self.rep, tgs)
        if len(chosen) and not (chosen.report_ts_utc <= chosen.cut_utc).all():
            raise AssertionError("a report after its cut was chosen")
        outs, _ = report_outs(self.rep, chosen)
        fallback = fallback_games(tgs, chosen)
        usable = chosen[~chosen.nys][["espn_game_id", "team", "report_stamp", "game_date"]]
        cols = ["report_stamp", "game_date", "team", "pid", "status", "reason_cat"]
        m = usable.merge(self.rep[cols], on=["report_stamp", "game_date", "team"])
        m = m[m.pid.notna() & m.status.isin(STATE_CODES)].copy()
        m["state_code"] = m.status.map(STATE_CODES).astype(float)
        m["reason_code"] = m.reason_cat.map(REASON_CODES).fillna(0).astype(float)
        m = m.sort_values("state_code", kind="stable")
        m = m.drop_duplicates(["espn_game_id", "team", "pid"], keep="last")
        states = m.rename(columns={"pid": "espn_player_id"})[
            ["espn_game_id", "team", "espn_player_id", "state_code", "reason_code"]
        ]
        info = {
            "tgs": tgs,
            "chosen": chosen,
            "outs": outs,
            "fallback": fallback,
            "states": states.reset_index(drop=True),
        }
        self._info[key] = info
        return info

    def out_fn(self, cut: str | None, season: int | None = None):
        """rows (espn_game_id, team, team_game_no, espn_player_id) -> True where out tonight under
        the rule (Out and Doubtful, fallback where no usable report). cut None: the box score."""
        if cut is None:
            keys = ["team", "team_game_no", "espn_player_id"]
            return lambda rows: ~sameday._isin(rows, keys, self.dressed)

        def fn(rows: pd.DataFrame) -> np.ndarray:
            res = np.zeros(len(rows), dtype=bool)
            for s, idx in rows.groupby("season", sort=False).indices.items():
                info = self.cut_info(cut, int(s))
                sub = rows.iloc[idx]
                res[idx] = standin_out(sub, info["outs"], info["fallback"], self.dressed)
            return res

        return fn

    def report_detail(self, cut: str, season: int, rows: pd.DataFrame) -> pd.DataFrame:
        """Per row (espn_game_id, team, espn_player_id, tip_utc): the report's own state (blank
        when the team has not submitted or no report carries the game, 0 listed nowhere, 1
        Available, 2 Probable, 3 Questionable, 4 Doubtful, 5 Out), reason code, days listed
        (earlier game days in the last 14 on which a report at or before this cut listed him),
        whether his team has submitted, hours from the report to tip, and the archive flag."""
        info = self.cut_info(cut, season)
        chosen, states, tgs = info["chosen"], info["states"], info["tgs"]
        k = ["espn_game_id", "team"]
        usable = chosen[~chosen.nys][[*k, "report_ts_utc"]].assign(team_submitted=1.0)
        r = rows[[*k, "espn_player_id", "tip_utc"]].reset_index(drop=True)
        r = r.merge(usable, on=k, how="left")
        r["team_submitted"] = r.team_submitted.fillna(0.0)
        r = r.merge(states, on=[*k, "espn_player_id"], how="left")
        on = r.team_submitted == 1.0
        r["state_code"] = np.where(on, r.state_code.fillna(0.0), np.nan)
        r["reason_code"] = np.where(on, r.reason_code.fillna(0.0), np.nan)
        r["hours_to_tip"] = (r.tip_utc - r.report_ts_utc).dt.total_seconds() / 3600
        r["has_archive"] = float(season in self.report_seasons)
        r["days_listed"] = self._days_listed(r, tgs, cut, season)
        return r[["state_code", "reason_code", "team_submitted", "hours_to_tip", "has_archive",
                  "days_listed"]]  # fmt: skip

    def _first_listed(self) -> pd.DataFrame:
        """pid, game_date, report_ts_utc: the first report that listed a player (Out, Doubtful,
        Questionable or Probable) for a game day."""
        if self._first is None:
            rep = self.rep
            states = ["Out", "Doubtful", "Questionable", "Probable"]
            listed = rep[rep.pid.notna() & rep.status.isin(states)]
            self._first = listed.groupby(["pid", "game_date"], as_index=False).report_ts_utc.min()
        return self._first

    def _days_listed(self, r: pd.DataFrame, tgs: pd.DataFrame, cut: str, season: int) -> np.ndarray:
        if season not in self.report_seasons:
            return np.full(len(r), np.nan)
        first = self._first_listed()
        day = tgs[["espn_game_id", "team", "game_day", "tip_utc"]].copy()
        day["cut_utc"] = report_cut(cut, day.tip_utc, day.game_day)
        left = r[["espn_game_id", "team", "espn_player_id"]].assign(row=np.arange(len(r)))
        left = left.merge(
            day[["espn_game_id", "team", "game_day", "cut_utc"]],
            on=["espn_game_id", "team"],
            how="left",
        )
        known = left.game_day.notna().to_numpy()  # a row of a game outside tgs stays blank
        left = left[known]
        lo, hi = left.game_day.min() - pd.Timedelta(days=DAYS_LISTED_WINDOW), left.game_day.max()
        first = first[(first.game_date >= lo) & (first.game_date <= hi)]
        first = first[first.pid.isin(set(left.espn_player_id))]
        m = left.merge(first, left_on="espn_player_id", right_on="pid")
        window = pd.Timedelta(days=DAYS_LISTED_WINDOW)
        ok = (m.game_date < m.game_day) & (m.game_date >= m.game_day - window)
        m = m[ok & (m.report_ts_utc <= m.cut_utc)]
        counts = m.groupby("row").size().reindex(np.arange(len(r)), fill_value=0)
        return np.where(known, counts.to_numpy(dtype=float), np.nan)

    # -- history of each player ------------------------------------------------------------------

    def pstate(self) -> pd.DataFrame:
        """One row per player-game with his statistics INCLUDING that game, sorted by tip. A row
        is only ever read for a later tip (merge_asof, no exact matches)."""
        if self._pstate is not None:
            return self._pstate
        cols = ["espn_player_id", "team", "tip_utc", "team_game_no", "season", "starter",
                "minutes", "reb", "ast"]  # fmt: skip
        pr = self.p[cols].sort_values(["espn_player_id", "tip_utc"], kind="stable").copy()
        pid = pr.espn_player_id
        st = pr.starter.astype(float)
        out = pr[["espn_player_id", "team", "tip_utc", "team_game_no"]].copy()
        out["last_started"] = st
        for w in (5, 10, 20):
            roll = st.groupby(pid, sort=False).rolling(w, min_periods=1).mean()
            out[f"share_started_{w}"] = roll.reset_index(level=0, drop=True).reindex(pr.index)
        for c, name in (("minutes", "minutes_avg10"), ("reb", "reb_avg10"), ("ast", "ast_avg10")):
            roll = pr[c].groupby(pid, sort=False).rolling(10, min_periods=1).mean()
            out[name] = roll.reset_index(level=0, drop=True).reindex(pr.index)
        out["games_played_season"] = pr.groupby(["espn_player_id", "season"]).cumcount() + 1.0
        out["last_season"] = pr.season
        out["start_tgn"] = pr.team_game_no.where(pr.starter).groupby(pid, sort=False).ffill()
        out["start_team"] = pr.team.where(pr.starter).groupby(pid, sort=False).ffill()
        out = out.rename(columns={"team": "prev_team"})
        self._pstate = out.sort_values("tip_utc", kind="stable").reset_index(drop=True)
        return self._pstate

    def hist_counts(self, season: int) -> pd.DataFrame:
        """team, team_game_no, espn_player_id, played_last10_team_games: players who played for the
        team in one of its previous 10 games, for the team-games of `season`."""
        tg_s = self.tgs(season)[["team", "team_game_no"]]
        pr = self.p.loc[
            self.p.season.isin([season - 1, season]), ["team", "team_game_no", "espn_player_id"]
        ]
        parts = [pr.assign(team_game_no=pr.team_game_no + k) for k in range(1, HIST_GAMES + 1)]
        h = pd.concat(parts, ignore_index=True).merge(tg_s, on=["team", "team_game_no"])
        g = h.groupby(["team", "team_game_no", "espn_player_id"], as_index=False).size()
        return g.rename(columns={"size": "played_last10_team_games"})

    def candidates(self, cut: str, season: int) -> pd.DataFrame:
        """The roster rows of one season at one cut, with every starters feature and the target."""
        info = self.cut_info(cut, season)
        tgs = info["tgs"]
        key = ["team", "team_game_no"]
        base = self.hist_counts(season).merge(
            tgs[["espn_game_id", "tip_utc", "season", "season_type", *key]], on=key
        )
        listed = info["states"][["espn_game_id", "team", "espn_player_id"]].merge(
            tgs[["espn_game_id", "tip_utc", "season", "season_type", *key]],
            on=["espn_game_id", "team"],
        )
        listed["played_last10_team_games"] = 0
        both = pd.concat([base, listed], ignore_index=True)
        both = both.sort_values("played_last10_team_games", ascending=False, kind="stable")
        cand = both.drop_duplicates(["espn_game_id", "team", "espn_player_id"])
        cand = cand.sort_values("tip_utc", kind="stable").reset_index(drop=True)
        cand = self._prior_state(cand)
        cand = self._report_part(cand, cut, season)
        return self._target_part(cand, cut, season)

    def _prior_state(self, cand: pd.DataFrame) -> pd.DataFrame:
        right = self.pstate()
        cols = ["espn_player_id", "tip_utc", "last_started", "share_started_5", "share_started_10",
                "share_started_20", "minutes_avg10", "reb_avg10", "ast_avg10",
                "games_played_season", "last_season", "start_tgn", "start_team",
                "prev_team"]  # fmt: skip
        m = pd.merge_asof(
            cand, right[cols], on="tip_utc", by="espn_player_id", allow_exact_matches=False
        )
        same = pd.merge_asof(
            cand[["espn_player_id", "team", "tip_utc"]],
            right[["espn_player_id", "tip_utc", "last_started"]].assign(team=right.prev_team),
            on="tip_utc",
            by=["espn_player_id", "team"],
            allow_exact_matches=False,
        )
        m["last_started_same_team"] = same.last_started.to_numpy()
        # the count read off his last game belongs to that game's season: none yet this season
        # if that was an earlier one (or he has no earlier game)
        m["games_played_season"] = m.games_played_season.where(m.last_season == m.season, 0.0)
        m["new_to_team"] = np.where(
            m.prev_team.isna(), np.nan, (m.prev_team != m.team).astype(float)
        )
        since = m.team_game_no - m.start_tgn
        m["team_games_since_start"] = since.where(m.start_team == m.team)
        grp = m.groupby(["espn_game_id", "team"])
        m["minutes_rank"] = grp.minutes_avg10.rank(ascending=False, method="min")
        m["is_usual_starter"] = (m.share_started_10 >= 0.5).astype(float)
        return m.drop(columns=["start_tgn", "start_team", "prev_team", "last_season"])

    def _report_part(self, m: pd.DataFrame, cut: str, season: int) -> pd.DataFrame:
        det = self.report_detail(cut, season, m)
        for c in det.columns:
            m[c] = det[c].to_numpy()
        m["out_by_rule"] = self.out_fn(cut)(m).astype(float)
        usual_out = (m.is_usual_starter == 1.0) & (m.out_by_rule == 1.0)
        m["usual_starters_out"] = usual_out.groupby([m.espn_game_id, m.team]).transform("sum")
        m = self._when_out(m, usual_out)
        return m

    def _when_out(self, m: pd.DataFrame, usual_out: pd.Series) -> pd.DataFrame:
        """For each player: in earlier games a usual starter who is out tonight also missed, how
        often he started. Only games before tonight are read, and only true past box scores."""
        key = ["team", "team_game_no"]
        tonight = m.loc[usual_out, ["espn_game_id", *key, "espn_player_id"]]
        tonight = tonight.rename(columns={"espn_player_id": "who"})
        gone = self.rot[(self.rot.starts >= 0.5) & ~self.rot.playing]
        past = gone[["team", "team_game_no", "espn_player_id"]]
        past = past.rename(columns={"espn_player_id": "who", "team_game_no": "past_no"})
        j = tonight.merge(past, on=["team", "who"])
        j = j[(j.past_no < j.team_game_no) & (j.past_no >= j.team_game_no - WHEN_OUT_GAMES)]
        played = self.p[["team", "team_game_no", "espn_player_id", "starter"]]
        played = played.rename(columns={"team_game_no": "past_no"})
        j = j.merge(played, on=["team", "past_no"])
        j["starter"] = j.starter.astype(float)
        j = j.sort_values("past_no", kind="stable")
        g = j.groupby(["espn_game_id", "team", "espn_player_id"])
        res = g.agg(
            started_when_out_n=("starter", "sum"),
            games_when_out_n=("starter", "size"),
            started_last_time_out=("starter", "last"),
        ).reset_index()
        res["start_rate_when_out"] = res.started_when_out_n / res.games_when_out_n
        m = m.merge(res, on=["espn_game_id", "team", "espn_player_id"], how="left")
        no_usual = (m.usual_starters_out == 0).to_numpy()
        for c in ("started_when_out_n", "games_when_out_n"):
            m[c] = np.where(m[c].isna() & no_usual, 0.0, m[c])
        return m

    def _target_part(self, m: pd.DataFrame, cut: str, season: int) -> pd.DataFrame:
        """The target (flag of tonight's box score, 0 for a player who did not appear) and the
        stand-in 'started his last game for the team and is not listed out'."""
        tonight = self.p[self.p.season == season][
            ["team", "team_game_no", "espn_player_id", "starter"]
        ]
        m = m.merge(
            tonight.rename(columns={"starter": "target"}),
            on=["team", "team_game_no", "espn_player_id"],
            how="left",
        )
        m["target"] = m.target.fillna(False).astype(float)
        m["standin"] = m.last_started_same_team.fillna(0.0) * (1.0 - m.out_by_rule)
        m["cut"] = cut
        return m


# ---------------------------------------------------------------------------------- the model


def piece_path(out_dir: Path, cut: str, season: int) -> Path:
    return out_dir / "work" / f"starters_rows_{cut}_{season}.parquet"


def build_pieces(ctx: Context, cuts: list[str], out_dir: Path) -> None:
    for cut in cuts:
        for s in ctx.seasons:
            with timed(f"starters rows {cut} {s}"):
                rows = ctx.candidates(cut, s)
                check_rows(rows, f"starters rows {cut} {s}")
                write_parquet(rows, piece_path(out_dir, cut, s))
                print(f"  {len(rows):,} rows, {int(rows.target.sum()):,} starters", flush=True)
            ctx._info.pop((cut, s), None)  # free the season's report tables


def make_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**HGB_SETTINGS)


def walk_forward(rows: pd.DataFrame) -> pd.Series:
    """The chance for each row of season S from a fit on rows of seasons < S only. The first
    season (nothing earlier) is blank."""
    chance = pd.Series(np.nan, index=rows.index)
    seasons = sorted(rows.season.unique())
    for s in seasons[1:]:
        train = rows[rows.season < s]
        if train.target.nunique() < 2:
            continue
        # a feature blank in every training row (no report seasons yet) cannot be binned: left out
        cols = [c for c in STARTER_FEATURES if train[c].notna().any()]
        model = make_model().fit(train[cols].to_numpy("float32"), train.target)
        sel = rows.season == s
        chance[sel] = model.predict_proba(rows.loc[sel, cols].to_numpy("float32"))[:, 1]
    return chance


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def top_five(rows: pd.DataFrame, chance_col: str = "chance") -> np.ndarray:
    """1 for the five highest chances of each team-game (ties broken by row order)."""
    rank = rows.groupby(["espn_game_id", "team"])[chance_col].rank(ascending=False, method="first")
    return (rank <= 5).to_numpy(dtype=float)


def _score_row(cut, season, row_set, method, n, share, agreement=np.nan, loss=np.nan) -> dict:
    return {
        "cut": cut,
        "season": season,
        "row_set": row_set,
        "method": method,
        "n": n,
        "share_with_roster_row": share,
        "agreement": agreement,
        "log_loss": loss,
    }


def score_table(rows: pd.DataFrame, cut: str, scored: pd.DataFrame | None, season: int) -> list:
    """Rows of starters_scores.csv for one cut on one season (regular season). Two row sets: the
    model's own universe (every roster row) and the scored player rows (players who appeared; one
    who has no roster row is called a non-starter by every method and has no chance)."""
    sub = rows[(rows.season == season) & (rows.season_type == 2) & rows.chance.notna()].copy()
    if not len(sub):
        return []
    sub["top5"] = top_five(sub)
    sub["half"] = (sub.chance >= 0.5).astype(float)
    sets = {"model universe (every roster row)": sub}
    if scored is not None:
        # join on team as well: a player who changed teams has a roster row for each team and
        # meets his old team inside its 10-game roster window, so game and player alone would
        # count that player-game twice
        k = ["espn_game_id", "team", "espn_player_id"]
        if scored.duplicated(k).any():
            raise AssertionError("scored player rows: a player-game appears twice")
        got = scored[[*k, "starter"]].merge(sub.drop(columns=["season_type"]), on=k, how="left")
        if len(got) != len(scored):
            raise AssertionError("the roster join changed the number of scored player rows")
        for c in ("top5", "half", "standin"):
            got[c] = got[c].fillna(0.0)
        got["target"] = got.starter.astype(float)
        sets["scored player rows (players who appeared)"] = got
    methods = {
        "model top five per team-game": "top5",
        "model chance >= 0.5": "half",
        "stand-in: started his last game and not listed out": "standin",
    }
    out = []
    for name, d in sets.items():
        n_rows, in_u = len(d), d.chance.notna()
        share = float(in_u.mean())
        y = d.target.to_numpy(float)
        for method, col in methods.items():
            agree = float((d[col].to_numpy(float) == y).mean())
            out.append(_score_row(cut, season, name, method, n_rows, share, agreement=agree))
        ok = in_u.to_numpy()
        loss = log_loss(y[ok], d.chance.to_numpy(float)[ok])
        out.append(_score_row(cut, season, name, "model chance (log loss)", int(ok.sum()), share,
                              loss=loss))  # fmt: skip
        stand = np.clip(d.standin.to_numpy(float), *CLIP)
        out.append(_score_row(cut, season, name, "stand-in log loss (clipped to [0.02, 0.98])",
                              n_rows, share, loss=log_loss(y, stand)))  # fmt: skip
    return out


def scored_from_box(tidy: Path, sameday_dir: Path) -> pd.DataFrame:
    """The scored player rows (the 26,331 regular-season player-games of 2024-25 that step 1
    scored, data/sameday/rows_ahead.parquet, read only) with team and starter flag from the box
    score. For a rescore from stored starters_<cut>.parquet: no features_wide, no fit."""
    ids = ["espn_game_id", "espn_player_id"]
    keys = pd.read_parquet(Path(sameday_dir) / "rows_ahead.parquet", columns=[*ids, "stat"])
    keys = keys.loc[keys.stat == "minutes", ids].drop_duplicates()
    box = pd.read_parquet(Path(tidy) / "box_scores.parquet", columns=[*ids, "team", "starter"])
    out = keys.merge(box, on=ids, how="left", validate="one_to_one")
    if out.team.isna().any():
        raise AssertionError("scored player rows without a box score row")
    out["starter"] = out.starter.astype(bool)
    return out


def rescore(tidy: Path, sameday_dir: Path, cuts: list[str], out_dir: Path) -> pd.DataFrame:
    """starters_scores.csv again from the stored starters_<cut>.parquet files (no refit, the
    parquet files are only read)."""
    scored = scored_from_box(tidy, sameday_dir)
    table: list = []
    for cut in cuts:
        rows = pd.read_parquet(out_dir / f"starters_{cut}.parquet")
        check_rows(rows, f"starters_{cut}.parquet")
        table += score_table(rows, cut, scored, VALIDATION)
    return pd.DataFrame(table)


def fit_and_write(
    ctx_tidy: Path, cuts: list[str], seasons: list[int], out_dir: Path, smoke: bool
) -> None:
    scored = None
    if VALIDATION in seasons:
        base = pd.read_parquet(
            ctx_tidy / "features_wide.parquet",
            columns=["espn_game_id", "espn_player_id", "team", "season", "season_type", "starting"],
            filters=[("season", "=", VALIDATION)],
        )
        base = base[(base.season == VALIDATION) & (base.season_type == 2)]
        check_rows(base, "features_wide (scored rows)")
        scored = base.rename(columns={"starting": "starter"})
    table: list = []
    for cut in cuts:
        with timed(f"starters fit {cut}"):
            # every piece on disk for the cut (as gameday appear): a run with --seasons 2025
            # alone must not leave a table whose chances come from fewer seasons
            pieces = sorted((out_dir / "work").glob(f"starters_rows_{cut}_*.parquet"))
            have = sorted(int(p.stem.rsplit("_", 1)[1]) for p in pieces)
            want = list(range(FIRST_SEASON, VALIDATION + 1))
            if not smoke and have != want:
                raise FileNotFoundError(
                    f"starters pieces of cut {cut} exist for seasons {have}; the walk-forward"
                    f" fit needs {want} (run without --seasons first)"
                )
            rows = pd.concat([pd.read_parquet(p) for p in pieces], ignore_index=True)
            check_rows(rows, f"starters pieces {cut}")
            rows["chance"] = walk_forward(rows)
            keep = ["espn_game_id", "team", "espn_player_id", "tip_utc", "season", "season_type",
                    "chance", "standin", "target"]  # fmt: skip
            write_parquet(rows[keep], out_dir / f"starters_{cut}.parquet")
            sc = scored
            if smoke and scored is not None:
                sc = scored[scored.espn_game_id.isin(set(rows.espn_game_id))]
            table += score_table(rows, cut, sc, VALIDATION)
    if table:
        write_csv(pd.DataFrame(table), out_dir / "starters_scores.csv")
        show = pd.DataFrame(table)
        print(show[["cut", "row_set", "method", "n", "agreement", "log_loss"]]
              .round(4).to_string(index=False), flush=True)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--view-dir", type=Path, default=Path("data/sameday/tidy_view"))
    ap.add_argument(
        "--out-dir", type=Path, default=None, help="default data/gameday (smoke: /smoke)"
    )
    ap.add_argument("--seasons", type=int, nargs="+", default=None)
    ap.add_argument("--cut", nargs="+", default=list(CUTS), choices=list(CUTS))
    ap.add_argument("--smoke", action="store_true", help="January of each season, 150 games")
    ap.add_argument("--skip-build", action="store_true", help="fit from the pieces already written")
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="starters_scores.csv again from the stored starters_<cut>.parquet (no fit, seconds)",
    )
    ap.add_argument("--sameday-dir", type=Path, default=Path("data/sameday"), help="read only")
    args = ap.parse_args(argv)
    out_dir = args.out_dir or Path("data/gameday/smoke" if args.smoke else "data/gameday")
    guard_path(out_dir)
    if args.rescore:
        table = rescore(args.tidy_dir, args.sameday_dir, args.cut, out_dir)
        write_csv(table, out_dir / "starters_scores.csv")
        print(table[["cut", "row_set", "method", "n", "agreement", "log_loss"]]
              .round(4).to_string(index=False), flush=True)  # fmt: skip
        return 0
    seasons = args.seasons or list(range(FIRST_SEASON, VALIDATION + 1))
    if max(seasons) > VALIDATION:
        raise ValueError("test seasons (2025-26 on) are not allowed")
    if not args.skip_build:
        with timed("load context"):
            ctx = Context(
                args.tidy_dir, args.view_dir, floor=False, smoke=args.smoke, seasons=seasons
            )
        build_pieces(ctx, args.cut, out_dir)
    fit_and_write(args.tidy_dir, args.cut, seasons, out_dir, args.smoke)
    print_timings()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
