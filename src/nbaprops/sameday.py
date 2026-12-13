"""The tip-off model on game-day inputs (step 1 of docs/handover_sameday.md): the frozen tip-off
model scored on 2024-25 with its three late feature groups rebuilt from what was known on game
day.

    uv run --group model python -m nbaprops.sameday --tidy-dir data/tidy_long \
        --out-dir data/sameday --variant true six_morning last_nomarket

Variants (all on the 26,331 regular-season rows of 2024-25 that the injury archive covers):
  true             stored features untouched (the tip-off model as scored)
  true_all         the same on all 28,265 validation rows (reproduction check only)
  rebuilt_true     the late groups rebuilt here from the box score and the closing line; must equal
                   the stored columns (max difference per feature goes to rebuilt_true_diff.csv)
  <cut>_<market>[_truestart]
      cut     eve (last report printed by 11:59 PM ET the day before the game's Eastern date),
              six (last report printed 6+ hours before tip), last (last report printed 30+
              minutes before tip)
      market  morning (game-day morning spread and total) or nomarket (the six game market
              features left blank). The morning line is stamped about 10:55 AM ET on game day,
              which is AFTER the eve cut: eve_morning is "evening report plus game-day morning
              line", not an evening-before forecast (eve_nomarket is). scores.csv says so in
              its label column.
      _truestart  the two features that read tonight's starting five (starting,
              team_five_same_as_last) keep their real values: an upper bound
  ahead            yardstick: the ahead model's walk-forward predictions (tuned)
  ahead_adjust     yardstick: ahead plus absent.adjust_shift from absence_adjust_known_rows.parquet
                   ("known" = missed the previous game too, no injury list)

Who is out, from a report: Out and Doubtful are out; Questionable, Probable, Available and not
listed play. A team with no report carrying its game at the cut, or a "not yet submitted" row, uses
the fallback: a player who was not on the team's previous box score (wide.dressed_tonight) is out,
everyone else plays. Stand-in starters: a player starts if he started the last earlier game of
his team that he played in and the stand-in does not have him out; the team's stand-in five is
those players among the ones who played for the team in its previous 5 games.

The late groups are rebuilt with the builders in nbaprops.wide, nbaprops.pairs and
nbaprops.gamefeatures, given a substituted "who is out" and a substituted game line; every other
feature keeps its stored value. No season after 2024-25 reaches a fit, a prediction or a score:
features_wide and the walk-forward files are cut at season 2025 on read; games, box scores, plays
and stints are loaded whole by wide.load and cut to season 2025 in memory before anything is built
(scenarios.load_history), game lines are cut to those games, and the frames are checked.

Nothing is written under data/tidy_long; every output goes to --out-dir:
rows_<variant>.parquet, scores.csv, coverage_<variant>.csv, rebuilt_true_diff.csv, checks.csv.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import absent, gamefeatures, importance, pairs, scenarios, simulate, statmodel, wide
from nbaprops.quantiles import QUANTILES, quantile_report
from nbaprops.statmodel import COMBOS, MIN_RATE_MINUTES, STATS, TARGETS, VALIDATION

ET = "America/New_York"
LAST_DAY = pd.Timestamp("2025-06-30", tz="UTC")  # nothing at or after the test seasons is read
OUT_STATES = ("Out", "Doubtful")
NYS = "Not Yet Submitted"
TIP_LEAD = {"six": pd.Timedelta(hours=6), "last": pd.Timedelta(minutes=30)}
CUTS = ("eve", "six", "last")
MARKETS = ("morning", "nomarket")
SERIES = ["minutes", *STATS, *COMBOS]
RATE_MODELS = [f"rate_{s}" for s in STATS]
KEYS = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc", "season"]
MARKET_COLUMNS = ["game_total", "team_spread", "team_implied", "opp_implied", "abs_spread",
                  "implied_vs_avg"]  # fmt: skip
# the published tuned tip-off and ahead figures, all 28,265 rows of 2024-25 (project_summary.md)
DOCUMENTED = {
    "true_all": {"minutes": 4.330, "pts": 4.379, "reb": 1.827, "ast": 1.285, "fg3m": 0.872},
    "ahead": {"minutes": 4.732, "pts": 4.492, "reb": 1.870, "ast": 1.305, "fg3m": 0.883},
}
BASE_VARIANTS = ["true", "true_all", "rebuilt_true"]
YARDSTICKS = ["ahead", "ahead_adjust"]


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str  # base, report or yardstick
    cut: str | None = None
    market: str | None = None
    truestart: bool = False


def label_of(spec: Spec) -> str:
    """What a variant is, in words, for the label column of scores.csv."""
    if spec.kind != "report":
        return {
            "true": "tip-off model, stored features (after-the-fact inputs)",
            "true_all": "tip-off model, stored features, all validation rows (reproduction check)",
            "ahead": "ahead model (walk-forward, tuned)",
            "ahead_adjust": "ahead model plus absence correction; known = missed the previous"
            " game too (read from the box score, no injury list)",
        }.get(spec.name, spec.name)
    report = {
        "eve": "report by 11:59 PM ET the day before",
        "six": "last report 6+ hours before tip",
        "last": "last report 30+ minutes before tip (near tip, not a morning input)",
    }[spec.cut]
    if spec.market == "nomarket":
        market = "no game market"
    elif spec.cut == "eve":
        market = "plus game-day morning line (later than the report)"
    else:
        market = "game-day morning line stamped by the same cut"
    starters = "true starting five (upper bound)" if spec.truestart else "stand-in starters"
    return f"{report}; {market}; {starters}"


def report_variants() -> list[str]:
    return [f"{c}_{m}{s}" for c in CUTS for m in MARKETS for s in ("", "_truestart")]


def all_variants() -> list[str]:
    return [*BASE_VARIANTS, *report_variants(), *YARDSTICKS]


def parse_variant(name: str) -> Spec:
    if name in BASE_VARIANTS:
        return Spec(name, "base")
    if name in YARDSTICKS:
        return Spec(name, "yardstick")
    parts = name.split("_")
    truestart = parts[-1] == "truestart"
    if truestart:
        parts = parts[:-1]
    if len(parts) != 2 or parts[0] not in CUTS or parts[1] not in MARKETS:
        raise ValueError(f"unknown variant {name!r}; choose from {all_variants()}")
    return Spec(name, "report", parts[0], parts[1], truestart)


def assert_no_test_rows(df: pd.DataFrame, what: str) -> None:
    """The test seasons (2025-26 on) are never read into a score."""
    if "season" in df and len(df) and int(df.season.max()) > VALIDATION:
        raise ValueError(f"{what}: rows after season {VALIDATION} (test seasons) are not allowed")
    if "tip_utc" in df and len(df) and df.tip_utc.max() >= LAST_DAY:
        raise ValueError(f"{what}: rows tipping after 2025-06-30 are not allowed")


# ---------------------------------------------------------------------------------- the report


def load_reports(view_dir: Path) -> pd.DataFrame:
    """The matched injury report rows of the re-parsed view, report times from its index, cut at
    2025-06-30. Columns: report_stamp, report_ts_utc, game_date (Eastern, naive), team, status,
    pid."""
    index = pd.read_parquet(view_dir / "injhist_report_index.parquet")
    rep = pd.read_parquet(
        view_dir / "injhist_matched.parquet",
        columns=["report_stamp", "game_date", "team", "status", "pid", "season"],
        filters=[("season", "<=", VALIDATION)],
    )
    times = index.set_index("stamp").report_ts_utc
    missing = set(rep.report_stamp) - set(times.index)
    if missing:
        raise ValueError(f"reports without a time in the index: {sorted(missing)[:3]}")
    rep["report_ts_utc"] = rep.report_stamp.map(times)
    rep = rep[rep.report_ts_utc < LAST_DAY].reset_index(drop=True)
    return rep.drop(columns="season")


def report_cut(kind: str, tip_utc: pd.Series, game_day: pd.Series) -> pd.Series:
    """The latest moment (UTC) a report may be printed for this cut. eve: 11:59 PM ET the day
    before the game's Eastern date; six and last: tip minus 6 hours or 30 minutes."""
    if kind == "eve":
        midnight = pd.to_datetime(game_day).dt.tz_localize(ET)
        return (midnight - pd.Timedelta(minutes=1)).dt.tz_convert("UTC")
    return tip_utc - TIP_LEAD[kind]


def choose_reports(rep: pd.DataFrame, tgs: pd.DataFrame) -> pd.DataFrame:
    """Per team-game, the latest report printed at or before its cut that carries the game's
    Eastern day. tgs: espn_game_id, team, game_day (naive Eastern date), cut_utc (tz-aware).
    Returns espn_game_id, team, report_stamp, report_ts_utc, game_date, nys (the team's row in
    that report says not yet submitted), cut_utc. Team-games with no such report are absent."""
    carry = rep[["report_stamp", "report_ts_utc", "game_date"]].drop_duplicates()
    m = tgs[["espn_game_id", "team", "game_day", "cut_utc"]].merge(
        carry, left_on="game_day", right_on="game_date"
    )
    m = m[m.report_ts_utc <= m.cut_utc]
    m = m.sort_values("report_ts_utc", kind="stable")
    m = m.drop_duplicates(["espn_game_id", "team"], keep="last")
    nys = rep.loc[rep.status == NYS, ["report_stamp", "game_date", "team"]].drop_duplicates()
    m = m.merge(nys.assign(nys=True), on=["report_stamp", "game_date", "team"], how="left")
    m["nys"] = m.nys.fillna(False).astype(bool)
    if len(m) and not (m.report_ts_utc <= m.cut_utc).all():
        raise AssertionError("a report after its cut was chosen")
    cols = ["espn_game_id", "team", "report_stamp", "report_ts_utc", "game_date", "nys", "cut_utc"]
    return m[cols].reset_index(drop=True)


def report_outs(rep: pd.DataFrame, chosen: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(espn_game_id, team, espn_player_id) of players the chosen report has Out or Doubtful,
    and how many such rows of the archive had no matched player id."""
    rows = rep[rep.status.isin(OUT_STATES)]
    ok = rows.pid.notna()
    m = chosen[~chosen.nys][["espn_game_id", "report_stamp", "game_date", "team"]].merge(
        rows[ok][["report_stamp", "game_date", "team", "pid"]],
        on=["report_stamp", "game_date", "team"],
        how="inner",
    )
    out = m[["espn_game_id", "team", "pid"]].rename(columns={"pid": "espn_player_id"})
    return out.drop_duplicates().reset_index(drop=True), int((~ok).sum())


def fallback_games(tgs: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Team-games with no usable report at the cut: none carries the game, or not yet submitted."""
    usable = chosen.loc[~chosen.nys, ["espn_game_id", "team"]].assign(_u=1)
    m = tgs[["espn_game_id", "team"]].merge(usable, on=["espn_game_id", "team"], how="left")
    return m.loc[m._u.isna(), ["espn_game_id", "team"]].reset_index(drop=True)


def _isin(df: pd.DataFrame, keys: list[str], table: pd.DataFrame) -> np.ndarray:
    if len(table) == 0 or len(df) == 0:
        return np.zeros(len(df), dtype=bool)
    have = pd.MultiIndex.from_frame(table[keys].drop_duplicates())
    return np.asarray(pd.MultiIndex.from_frame(df[keys]).isin(have))


def standin_out(
    rows: pd.DataFrame, outs: pd.DataFrame, fallback: pd.DataFrame, prev_dressed: pd.DataFrame
) -> np.ndarray:
    """True where the stand-in has the player out tonight.

    rows: espn_game_id, team, team_game_no, espn_player_id. A player is out if the report lists
    him Out or Doubtful, or if his team is a fallback team and he was not on the team's PREVIOUS
    box score (prev_dressed: team, team_game_no, espn_player_id, wide.dressed_tonight's output;
    only team_game_no - 1 of each row is ever looked up, so tonight's box score is never read)."""
    listed = _isin(rows, ["espn_game_id", "team", "espn_player_id"], outs)
    on_fallback = _isin(rows, ["espn_game_id", "team"], fallback)
    before = rows.assign(team_game_no=rows.team_game_no - 1)
    was_there = _isin(before, ["team", "team_game_no", "espn_player_id"], prev_dressed)
    return listed | (on_fallback & ~was_there)


# ---------------------------------------------------------------------------------- starters


def previous_started(p: pd.DataFrame) -> pd.Series:
    """1 if the player started the last earlier game of his team that he played in, else 0
    (also 0 with no earlier game for the team). p is sorted by player and time, as wide's is;
    only earlier rows of a (player, team) are read, never tonight's flag."""
    s = p.starter.astype(float)
    return s.groupby([p.espn_player_id, p.team], sort=False).shift(1).fillna(0.0)


def five_strings(p: pd.DataFrame) -> pd.DataFrame:
    """espn_game_id, team, five: the box score's starters, sorted and joined."""
    five = (
        p[p.starter]
        .groupby(["espn_game_id", "team"])
        .espn_player_id.agg(lambda s: " ".join(sorted(s)))
    )
    return five.rename("five").reset_index()


def last_five(tg: pd.DataFrame, fives: pd.DataFrame) -> pd.DataFrame:
    """espn_game_id, team, last_five: the team's real starting five of its previous game
    (tg is in team, time order, as wide's)."""
    t = tg[["espn_game_id", "team"]].merge(fives, how="left", on=["espn_game_id", "team"])
    t["last_five"] = t.five.groupby(t.team, sort=False).shift(1)
    return t[["espn_game_id", "team", "last_five"]]


def standin_five(p: pd.DataFrame, tgs: pd.DataFrame, out_fn, lookback: int) -> pd.DataFrame:
    """The stand-in starting five of each team-game in tgs (espn_game_id, team, team_game_no):
    players who played for the team in one of its previous `lookback` games, started the last of
    those games, and are not out tonight (out_fn(rows) -> bool array). Returns espn_game_id,
    team, five_standin (sorted ids joined, "" if nobody)."""
    rows = p[["team", "team_game_no", "espn_player_id", "starter"]]
    parts = [rows.assign(team_game_no=rows.team_game_no + k, k=k) for k in range(1, lookback + 1)]
    cand = pd.concat(parts, ignore_index=True)
    cand = cand.merge(tgs[["espn_game_id", "team", "team_game_no"]], on=["team", "team_game_no"])
    cand = cand.sort_values("k", kind="stable")
    cand = cand.drop_duplicates(["team", "team_game_no", "espn_player_id"])  # latest game wins
    cand = cand[cand.starter.astype(bool)]
    cand = cand[~out_fn(cand)]
    five = cand.groupby(["espn_game_id", "team"]).espn_player_id.agg(lambda s: " ".join(sorted(s)))
    m = tgs[["espn_game_id", "team"]].merge(
        five.rename("five_standin").reset_index(), how="left", on=["espn_game_id", "team"]
    )
    m["five_standin"] = m.five_standin.fillna("")
    return m


def same_as_last(five_tonight: pd.Series, last: pd.Series) -> np.ndarray:
    """1.0 if tonight's five equals the previous game's real five, 0.0 if not, NaN with no
    previous five (as lineup_features' same_as_last)."""
    same = (five_tonight.to_numpy(object) == last.to_numpy(object)).astype(float)
    return np.where(last.isna().to_numpy(), np.nan, same)


# ---------------------------------------------------------------------------------- the game market


def market_table(
    games: pd.DataFrame, lines: pd.DataFrame, kind: str, same_day_cut: str | None = None
) -> pd.DataFrame:
    """espn_game_id, home_spread, total: the latest snapshot of `kind` stamped before tip-off,
    median across books (as wide.build does for the close).

    same_day_cut: None for the close (wide's rule). For the morning line, a snapshot must be
    stamped on the game's Eastern date and at or before the variant's cut: eve (before tip),
    six (tip - 6 hours) or last (tip - 30 minutes). games: espn_game_id, tip_utc."""
    g = games[["espn_game_id", "tip_utc"]].drop_duplicates()
    m = lines[lines.kind == kind].merge(g, on="espn_game_id")
    m = m[m.snapshot_ts < m.tip_utc]
    if same_day_cut is not None:
        day = gamefeatures.eastern_date(m.tip_utc)
        stamped = m.snapshot_ts.dt.tz_convert(ET).dt.normalize().dt.tz_localize(None)
        m = m[stamped == day]
        if same_day_cut in TIP_LEAD:
            m = m[m.snapshot_ts <= m.tip_utc - TIP_LEAD[same_day_cut]]
    latest = m.groupby("espn_game_id").snapshot_ts.transform("max")
    m = m[m.snapshot_ts == latest]
    return m.groupby("espn_game_id")[["home_spread", "total"]].median().reset_index()


def market_columns(
    p: pd.DataFrame, table: pd.DataFrame | None, team_pts_avg_season
) -> dict[str, np.ndarray]:
    """The six game market features for the rows of p, as wide.build writes them. table None
    (nomarket) leaves all six blank."""
    if table is None:
        return {c: np.full(len(p), np.nan) for c in MARKET_COLUMNS}
    m = p[["espn_game_id", "home"]].merge(table, on="espn_game_id", how="left")
    spread = np.where(m.home, m.home_spread, -m.home_spread)
    total = m.total.to_numpy()
    return {
        "game_total": total,
        "team_spread": spread,
        "team_implied": (total - spread) / 2,
        "opp_implied": (total + spread) / 2,
        "abs_spread": np.abs(spread),
        "implied_vs_avg": (total - spread) / 2 - np.asarray(team_pts_avg_season),
    }


def late_names(dictionary: pd.DataFrame) -> list[str]:
    return dictionary.loc[dictionary.group.isin(statmodel.LATE_GROUPS), "name"].tolist()


# ---------------------------------------------------------------------------------- the rebuild


@contextlib.contextmanager
def reuse_floor():
    """Inside this block the on-floor tables and pair games of nbaprops.pairs are computed once
    per process. pairs.features rebuilds them from the whole history on every call; here the
    history is the same on every call, so the result is kept (keyed by the input lengths)."""
    cache: dict = {}
    orig = (pairs.on_floor, pairs.shared_floor, pairs.pair_games)

    def on_floor(plays, stints):
        return ("lazy", plays, stints)

    def shared_floor(on):
        key = ("floor", len(on[1]), len(on[2]))
        if key not in cache:
            cache[key] = orig[1](orig[0](on[1], on[2]))
        return cache[key]

    def pair_games(p, floor=None):
        key = ("pg", len(p), None if floor is None else len(floor[0]))
        if key not in cache:
            cache[key] = orig[2](p, floor)
        return cache[key]

    pairs.on_floor, pairs.shared_floor, pairs.pair_games = on_floor, shared_floor, pair_games
    try:
        yield
    finally:
        pairs.on_floor, pairs.shared_floor, pairs.pair_games = orig


class Rebuild:
    """The history tables (seasons to 2024-25) and the builders for the three late groups."""

    def __init__(self, tidy: Path, view_dir: Path):
        self.tidy = tidy
        games, box, plays, stints = scenarios.load_history(tidy)
        assert_no_test_rows(games, "games")
        self.plays, self.stints = plays, stints
        self.p, self.tg = scenarios.build_p(games, box)
        assert_no_test_rows(self.p, "player-games")
        self.dressed = wide.dressed_tonight(box, self.tg)
        lines = pd.read_parquet(
            tidy / "game_lines.parquet",
            columns=["kind", "espn_game_id", "snapshot_ts", "home_spread", "total"],
            filters=[("kind", "in", ["close", "morning"])],
        )
        ids = set(games.espn_game_id.astype(str))
        self.lines = lines[lines.espn_game_id.isin(ids)].reset_index(drop=True)
        self.games = games[["espn_game_id", "tip_utc", "season", "season_type"]].copy()
        self.rep = load_reports(view_dir)
        in_2025 = self.p.season == VALIDATION
        self.p25 = self.p[in_2025].reset_index(drop=True)
        self.pos25 = np.flatnonzero(in_2025.to_numpy())
        tg25 = self.tg[self.tg.season == VALIDATION].copy()
        tg25["game_day"] = gamefeatures.eastern_date(tg25.tip_utc)
        self.tg25 = tg25.reset_index(drop=True)
        self.regular_games = set(self.tg25.loc[self.tg25.season_type == 2, "espn_game_id"])
        key = ["team", "team_game_no"]
        rotation = wide.expected_rotation(self.p, self.dressed)
        self.rotation = rotation.merge(self.tg25[[*key, "espn_game_id"]], on=key)  # 2025 games
        self.attempts = scenarios.scoring_attempts(self.p)
        self.stored: pd.DataFrame | None = None
        self._cut: dict = {}
        self._part: dict = {}
        self._starts: dict = {}
        self._market: dict = {}

    def load_stored(self, stored: pd.DataFrame) -> None:
        """The stored 2025 rows' assisted_share_10/20 and team_pts_avg_season, aligned to p25."""
        k = ["espn_game_id", "espn_player_id"]
        extra = ["assisted_share_10", "assisted_share_20", "team_pts_avg_season"]
        self.stored = self.p25[k].merge(stored[[*k, *extra]], on=k, how="left")

    # who is out ---------------------------------------------------------------------------

    def out_fn(self, cut: str | None):
        """rows (espn_game_id, team, team_game_no, espn_player_id) -> True where out tonight.
        cut None: the box score's own answer (not on tonight's available list)."""
        if cut is None:
            keys = ["team", "team_game_no", "espn_player_id"]
            return lambda rows: ~_isin(rows, keys, self.dressed)
        info = self.cut_info(cut)
        return lambda rows: standin_out(rows, info["outs"], info["fallback"], self.dressed)

    def cut_info(self, cut: str) -> dict:
        if cut not in self._cut:
            tgs = self.tg25[["espn_game_id", "team", "team_game_no", "game_day", "tip_utc"]].copy()
            tgs["cut_utc"] = report_cut(cut, tgs.tip_utc, tgs.game_day)
            chosen = choose_reports(self.rep, tgs)
            outs, unmatched = report_outs(self.rep, chosen)
            self._cut[cut] = {
                "tgs": tgs,
                "chosen": chosen,
                "outs": outs,
                "fallback": fallback_games(tgs, chosen),
                "unmatched_out_rows": unmatched,
            }
        return self._cut[cut]

    def universe(self, cut: str | None) -> pd.DataFrame:
        """Who is available tonight, for every 2025 team-game: the real list for cut None; else
        every player who played for the team in 2024-25 or is an expected-rotation candidate,
        minus the stand-in's outs. Only the playmaker test reads it (set membership)."""
        if cut is None:
            return self.dressed
        roster = self.p25[["team", "espn_player_id"]].drop_duplicates()
        roster = roster.merge(self.tg25[["espn_game_id", "team", "team_game_no"]], on="team")
        cols = ["espn_game_id", "team", "team_game_no", "espn_player_id"]
        both = pd.concat([roster[cols], self.rotation[cols]]).drop_duplicates()
        keep = ~self.out_fn(cut)(both)
        return both.loc[keep, ["team", "team_game_no", "espn_player_id"]]

    # the groups ---------------------------------------------------------------------------

    def cut_part(self, cut: str | None) -> dict[str, np.ndarray]:
        """Late features that depend on who is out only (everything but starting, the five
        comparison and the game market), for the 2025 rows."""
        if cut in self._part:
            return self._part[cut]
        rot = self.rotation.copy()
        rot["playing"] = ~self.out_fn(cut)(rot)
        out: dict[str, np.ndarray] = {}
        avail = wide.availability(rot, self.tg25)
        p25 = self.p25
        mine = p25[["espn_game_id", "team"]].merge(avail, on=["espn_game_id", "team"], how="left")
        theirs = p25[["espn_game_id", "opponent"]].merge(
            avail.rename(columns={"team": "opponent"}), on=["espn_game_id", "opponent"], how="left"
        )
        for c in wide.AVAILABILITY_WORDS:
            out[f"team_{c}"] = mine[c].to_numpy()
        for c in ("out_n", "out_minutes", "out_pts", "out_starters", "out_top_pts"):
            out[f"opp_{c}"] = theirs[c].to_numpy()
        result = pairs.features(self.p, rot, self.plays, self.stints, self.attempts)
        for name, (values, _) in result.items():
            out[name] = np.asarray(values)[self.pos25]
        f = {
            "assisted_share_10": self.stored["assisted_share_10"].to_numpy(float),
            "assisted_share_20": self.stored["assisted_share_20"].to_numpy(float),
        }
        box = gamefeatures.Out()
        gamefeatures.playmaker_features(p25, f, box, self.universe(cut))
        for name, (values, _, _) in box.items.items():
            out[name] = values
        self._part[cut] = out
        return out

    def start_part(self, cut: str | None, truestart: bool) -> dict[str, np.ndarray]:
        """`starting` and `team_five_same_as_last` for the 2025 rows."""
        key = None if (cut is None or truestart) else cut
        if key in self._starts:
            return self._starts[key]
        p25 = self.p25
        if key is None:
            box = gamefeatures.Out()
            gamefeatures.lineup_features(self.p, self.tg, box)
            five = np.asarray(box.items["team_five_same_as_last"][0])[self.pos25]
            out = {"starting": p25.starter.astype(float).to_numpy(), "team_five_same_as_last": five}
        else:
            fn = self.out_fn(key)
            out_now = fn(p25[["espn_game_id", "team", "team_game_no", "espn_player_id"]])
            started = previous_started(self.p).to_numpy()[self.pos25]
            tgs = self.tg25[["espn_game_id", "team", "team_game_no"]]
            five = standin_five(self.p, tgs, fn, pairs.LOOKBACK_GAMES)
            last = last_five(self.tg, five_strings(self.p))
            m = five.merge(last, on=["espn_game_id", "team"], how="left")
            m["same"] = same_as_last(m.five_standin, m.last_five)
            row = p25[["espn_game_id", "team"]].merge(
                m[["espn_game_id", "team", "same"]], on=["espn_game_id", "team"], how="left"
            )
            out = {"starting": started * (~out_now), "team_five_same_as_last": row.same.to_numpy()}
        self._starts[key] = out
        return out

    def market_part(self, cut: str | None, market: str) -> tuple[dict, float]:
        """The six market columns and the share of 2025 regular-season games that have a line."""
        key = (cut, market)
        if key in self._market:
            return self._market[key]
        if cut is None:
            table = market_table(self.games, self.lines, "close")
        elif market == "nomarket":
            table = None
        else:
            table = market_table(self.games, self.lines, "morning", cut)
        cols = market_columns(self.p25, table, self.stored["team_pts_avg_season"])
        share = np.nan
        if table is not None:
            regular = self.games[self.games.espn_game_id.isin(self.regular_games)]
            share = float(regular.espn_game_id.isin(set(table.espn_game_id)).mean())
        self._market[key] = (cols, share)
        return self._market[key]

    def late(self, spec: Spec, names: list[str]) -> pd.DataFrame:
        """The late groups of the 2025 rows (p25 order) for a variant."""
        cut = spec.cut
        cols: dict[str, np.ndarray] = {}
        cols.update(self.cut_part(cut))
        cols.update(self.start_part(cut, spec.truestart))
        cols.update(self.market_part(cut, spec.market or "morning")[0])
        if set(cols) != set(names):
            raise AssertionError(
                f"late columns differ: missing {sorted(set(names) - set(cols))[:5]},"
                f" extra {sorted(set(cols) - set(names))[:5]}"
            )
        frame = pd.DataFrame({c: np.asarray(cols[c], dtype="float32") for c in names})
        frame.index = pd.MultiIndex.from_frame(self.p25[["espn_game_id", "espn_player_id"]])
        return frame

    # what the stand-in got wrong ------------------------------------------------------------

    def coverage(self, spec: Spec) -> pd.DataFrame:
        cut = spec.cut
        info = self.cut_info(cut)
        reg = self.tg25[self.tg25.season_type == 2]
        n_tg = len(reg)
        chosen = info["chosen"]
        chosen = chosen[chosen.espn_game_id.isin(self.regular_games)]
        fb = info["fallback"]
        fb = fb[fb.espn_game_id.isin(self.regular_games)]
        rows: list[tuple[str, float]] = [
            ("team_games", n_tg),
            ("share_with_usable_report", 1 - len(fb) / n_tg),
            ("share_fallback", len(fb) / n_tg),
            ("share_not_yet_submitted", float(chosen.nys.sum()) / n_tg),
            ("share_no_report_carries_game", 1 - len(chosen) / n_tg),
            ("unmatched_out_rows_in_archive", info["unmatched_out_rows"]),
        ]
        if len(chosen):
            m = reg.merge(
                chosen[["espn_game_id", "team", "report_ts_utc"]], on=["espn_game_id", "team"]
            )
            hours = (m.tip_utc - m.report_ts_utc).dt.total_seconds() / 3600
            rows.append(("median_hours_report_before_tip", float(hours.median())))
            rows.append(("min_hours_report_before_tip", float(hours.min())))
        market = spec.market or "morning"
        if market == "morning":
            rows.append(("share_games_with_morning_line", self.market_part(cut, market)[1]))
        rot = self.rotation[self.rotation.espn_game_id.isin(self.regular_games)]
        actual_out = self.out_fn(None)(rot)
        mine = self.out_fn(cut)(rot)
        wrong_out, wrong_play = mine & ~actual_out, ~mine & actual_out
        bad = rot.assign(w=wrong_out | wrong_play).groupby(["espn_game_id", "team"]).w.any()
        rows += [
            ("rotation_rows", len(rot)),
            ("rotation_rows_really_out", int(actual_out.sum())),
            ("rotation_rows_standin_out", int(mine.sum())),
            ("players_wrongly_out", int(wrong_out.sum())),
            ("players_wrongly_playing", int(wrong_play.sum())),
            ("share_team_games_out_set_differs", float(bad.sum()) / n_tg),
        ]
        if not spec.truestart:
            real = self.start_part(None, True)
            mine_s = self.start_part(cut, False)
            sel = self.p25.espn_game_id.isin(self.regular_games).to_numpy()
            agree = real["starting"][sel] == mine_s["starting"][sel]
            rows.append(("share_rows_starter_flag_agrees", float(agree.mean())))
            a, b = real["team_five_same_as_last"], mine_s["team_five_same_as_last"]
            both = sel & ~np.isnan(a) & ~np.isnan(b)
            rows.append(("share_rows_five_same_as_last_agrees", float((a[both] == b[both]).mean())))
        return pd.DataFrame(rows, columns=["metric", "value"])


# ---------------------------------------------------------------------------------- scoring


def predict(models: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """The walk-forward prediction: rate per 36 x minutes / 36 (nbaprops.walkforward)."""
    out = frame[[*KEYS, "season_type", *TARGETS]].copy()
    raw = {n: m.predict(frame[cols].to_numpy(dtype="float32")) for n, (m, cols) in models.items()}
    out["pred_minutes"] = raw["minutes"]
    for stat in STATS:
        out[f"pred_rate36_{stat}"] = raw[f"rate_{stat}"]
        out[f"pred_{stat}"] = raw[f"rate_{stat}"] * raw["minutes"] / 36
    return out


def fit_models(train: pd.DataFrame, kept: dict[str, list[str]]) -> dict:
    """The five tip-off models at the tuned settings, once (as walkforward.predict_season)."""
    models = {}
    for name in ["minutes", *RATE_MODELS]:
        fit_rows = train[train.minutes >= MIN_RATE_MINUTES] if name != "minutes" else train
        cols = [c for c in kept[name] if fit_rows[c].notna().any()]
        models[name] = (importance.fit_model(name, train, cols, tuned=True), cols)
        print(f"fitted {name}: {len(cols)} features", flush=True)
    return models


def actual_of(val: pd.DataFrame, series: str) -> np.ndarray:
    return val[COMBOS.get(series, [series])].sum(axis=1).to_numpy(float)


def point_of(val: pd.DataFrame, series: str) -> np.ndarray:
    parts = COMBOS.get(series, [series])
    cols = ["pred_minutes" if s == "minutes" else f"pred_{s}" for s in parts]
    return sum(val[c].to_numpy(float) for c in cols)


def points_of(val: pd.DataFrame) -> dict:
    return {s: point_of(val, s) for s in SERIES}


def score_series(
    val: pd.DataFrame, points: dict, q: dict, variant: str, row_set: str, method: str
) -> pd.DataFrame:
    rows = []
    for s in SERIES:
        actual = actual_of(val, s)
        rep = quantile_report(actual, q[s], integer=True)
        rows.append(
            {
                "variant": variant,
                "row_set": row_set,
                "range_method": method,
                "series": s,
                "n": len(val),
                "mean_miss": float(np.abs(actual - points[s]).mean()),
                "median_miss": rep["miss (50% point)"],
                "pinball": rep["pinball loss"],
                "inside_10_90": rep["inside 80% range"],
            }
        )
    return pd.DataFrame(rows)


def rows_table(val: pd.DataFrame, points: dict, q: dict, variant: str) -> pd.DataFrame:
    i10, i90 = QUANTILES.index(0.1), QUANTILES.index(0.9)
    day = gamefeatures.eastern_date(val.tip_utc).to_numpy()
    parts = []
    for s in SERIES:
        parts.append(
            pd.DataFrame(
                {
                    "variant": variant,
                    "espn_game_id": val.espn_game_id.to_numpy(),
                    "espn_player_id": val.espn_player_id.to_numpy(),
                    "game_date": day,
                    "stat": s,
                    "actual": actual_of(val, s),
                    "prediction": points[s],
                    "q10": q[s][:, i10],
                    "q90": q[s][:, i90],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def update_csv(path: Path, new: pd.DataFrame, key_cols: list[str]) -> None:
    """Append `new` to a csv, replacing rows with the same key (so a variant can be re-run)."""
    if path.exists():
        old = pd.read_csv(path)
        new_keys = set(new[key_cols].astype(str).agg("|".join, axis=1))
        drop = old[key_cols].astype(str).agg("|".join, axis=1).isin(new_keys)
        new = pd.concat([old[~drop], new], ignore_index=True)
    new.to_csv(path, index=False)


def reproduction_check(val: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for stat, documented in DOCUMENTED[name].items():
        col = "pred_minutes" if stat == "minutes" else f"pred_{stat}"
        miss = float(np.abs(val[stat] - val[col]).mean())
        rows.append(
            {
                "variant": name,
                "series": stat,
                "mean_miss": miss,
                "documented": documented,
                "difference": miss - documented,
                "n": len(val),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- the run


def read_features(tidy: Path, columns: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(
        tidy / "features_wide.parquet", columns=columns, filters=[("season", "<=", VALIDATION)]
    )
    df = df[df.season <= VALIDATION].reset_index(drop=True)
    assert_no_test_rows(df, "features_wide")
    return df


def read_walk(tidy: Path, name: str) -> pd.DataFrame:
    wf = pd.read_parquet(tidy / name, filters=[("season", "<=", VALIDATION)])
    wf = wf[wf.season <= VALIDATION].reset_index(drop=True)
    assert_no_test_rows(wf, name)
    return wf


def order_rows(df: pd.DataFrame) -> pd.DataFrame:
    order = ["tip_utc", "espn_game_id", "espn_player_id"]
    return df.sort_values(order, kind="stable").reset_index(drop=True)


class Runner:
    def __init__(self, tidy: Path, out_dir: Path, draws: int, view_dir: Path | None):
        self.tidy, self.out, self.draws = tidy, out_dir, draws
        self.view = view_dir or out_dir / "tidy_view"
        self.dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
        self.late = late_names(self.dictionary)
        self.kept = statmodel.load_kept(tidy, self.dictionary)
        statmodel.load_tuned(tidy / "tuned_settings.json")
        self.need = sorted({c for n in ["minutes", *RATE_MODELS] for c in self.kept[n]})
        self.models = None
        self.rebuild: Rebuild | None = None
        self.params: dict = {}
        self.base: pd.DataFrame | None = None

    def stored(self) -> pd.DataFrame:
        """features_wide to 2024-25: kept features, the late columns, targets, keys."""
        if self.base is None:
            extra = ["assisted_share_10", "assisted_share_20", "team_pts_avg_season"]
            cols = sorted(set(self.need) | set(self.late) | set(extra))
            self.base = read_features(self.tidy, [*KEYS, "season_type", *TARGETS, *cols])
            print(f"features read: {len(self.base):,} rows, seasons <= {VALIDATION}", flush=True)
        return self.base

    def fitted(self) -> dict:
        if self.models is None:
            base = self.stored()
            self.models = fit_models(base[base.season <= statmodel.TRAIN_THROUGH], self.kept)
        return self.models

    def sim_params(self, walk_name: str):
        if walk_name not in self.params:
            self.params[walk_name] = simulate.fit_params(read_walk(self.tidy, walk_name))
        return self.params[walk_name]

    def rebuilder(self) -> Rebuild:
        if self.rebuild is None:
            self.rebuild = Rebuild(self.tidy, self.view)
            base = self.stored()
            self.rebuild.load_stored(base[base.season == VALIDATION])
        return self.rebuild

    def rows_2025(self, regular: bool) -> pd.DataFrame:
        base = self.stored()
        rows = base[base.season == VALIDATION]
        if regular:
            rows = rows[rows.season_type == 2]
        return order_rows(rows)

    def frame_for(self, spec: Spec, rows: pd.DataFrame) -> pd.DataFrame:
        """The 2025 rows with the late columns of the variant swapped in."""
        if spec.name in ("true", "true_all"):
            return rows
        late = self.rebuilder().late(spec, self.late)
        k = pd.MultiIndex.from_frame(rows[["espn_game_id", "espn_player_id"]])
        if not late.index.is_unique or not k.isin(late.index).all():
            raise AssertionError("rebuilt rows do not cover the stored rows")
        swapped = late.reindex(k)
        out = rows.copy()
        for c in self.late:
            out[c] = swapped[c].to_numpy()
        return out

    def run_rebuilt_true(self) -> None:
        rows = self.rows_2025(regular=False)
        late = self.rebuilder().late(parse_variant("rebuilt_true"), self.late)
        k = pd.MultiIndex.from_frame(rows[["espn_game_id", "espn_player_id"]])
        got = late.reindex(k)
        report = []
        for c in self.late:
            a, b = got[c].to_numpy(float), rows[c].to_numpy(float)
            both = ~np.isnan(a) & ~np.isnan(b)
            diff = np.abs(a[both] - b[both])
            report.append(
                {
                    "feature": c,
                    "rows": len(rows),
                    "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
                    "rows_differing_1e-4": int((diff > 1e-4).sum()),
                    "blank_in_one_only": int((np.isnan(a) != np.isnan(b)).sum()),
                }
            )
        table = pd.DataFrame(report)
        table.to_csv(self.out / "rebuilt_true_diff.csv", index=False)
        print(
            f"rebuilt_true: {len(table)} late features; max abs diff"
            f" {table.max_abs_diff.max():.3g}; features differing >1e-4:"
            f" {int((table['rows_differing_1e-4'] > 0).sum())}; features with a blank in one"
            f" only: {int((table.blank_in_one_only > 0).sum())}",
            flush=True,
        )

    def finish(self, spec: Spec, pred: pd.DataFrame, q: dict, row_set: str) -> pd.DataFrame:
        points = points_of(pred)
        rows_table(pred, points, q, spec.name).to_parquet(
            self.out / f"rows_{spec.name}.parquet", index=False
        )
        return score_series(pred, points, q, spec.name, row_set, "version B simulation")

    def run_one(self, name: str) -> None:
        spec = parse_variant(name)
        if name == "rebuilt_true":
            self.run_rebuilt_true()
            return
        regular = name != "true_all"
        rows = self.rows_2025(regular)
        if spec.kind == "yardstick":
            scores = self.run_yardstick(spec, rows)
        else:
            pred = predict(self.fitted(), self.frame_for(spec, rows)).reset_index(drop=True)
            params = self.sim_params("walkforward.parquet")
            q = simulate.simulate(params, pred, self.draws, True)
            scores = self.finish(spec, pred, q, "regular" if regular else "all")
            if name == "true_all":
                check = reproduction_check(pred, "true_all")
                update_csv(self.out / "checks.csv", check, ["variant", "series"])
                print(check.round(4).to_string(index=False), flush=True)
            if spec.kind == "report":
                cov = self.rebuilder().coverage(spec)
                cov.to_csv(self.out / f"coverage_{name}.csv", index=False)
        scores.insert(1, "label", label_of(spec))
        update_csv(
            self.out / "scores.csv", scores, ["variant", "row_set", "range_method", "series"]
        )
        show = scores[["series", "n", "mean_miss", "median_miss", "pinball", "inside_10_90"]]
        print(f"\n== {name} ==\n{show.round(4).to_string(index=False)}", flush=True)

    def run_yardstick(self, spec: Spec, rows: pd.DataFrame) -> pd.DataFrame:
        wf = read_walk(self.tidy, "walkforward_ahead_tuned.parquet")
        val = wf[wf.fold == "validation"]
        check = reproduction_check(val, "ahead")
        update_csv(self.out / "checks.csv", check, ["variant", "series"])
        print(check.round(4).to_string(index=False), flush=True)
        k = ["espn_game_id", "espn_player_id"]
        keep = [*k, "pred_minutes", *[f"pred_{s}" for s in STATS]]
        keep += [f"pred_rate36_{s}" for s in STATS]
        pred = rows[[*KEYS, "season_type", *TARGETS]].merge(val[keep], on=k, how="left")
        if len(pred) != len(rows) or pred.pred_minutes.isna().any():
            raise AssertionError("ahead predictions missing or repeated for some rows")
        q = simulate.simulate(
            self.sim_params("walkforward_ahead_tuned.parquet"), pred, self.draws, True
        )
        if spec.name == "ahead_adjust":
            adj = pd.read_parquet(self.tidy / "absence_adjust_known_rows.parquet")
            adj = adj[adj.season == VALIDATION]
            m = pred[k].merge(adj, on=k, how="left")
            if len(m) != len(pred) or m.n_out.isna().any():
                raise AssertionError("absence rows missing for some rows")
            shift = {}
            for stat in TARGETS:
                col = "pred_minutes" if stat == "minutes" else f"pred_{stat}"
                if np.abs(m[f"plain_{stat}"].to_numpy() - pred[col].to_numpy()).max() > 1e-6:
                    raise AssertionError(f"plain_{stat} does not match the ahead predictions")
                effect = m[f"effect_{stat}"].to_numpy()
                shift[stat] = np.array([absent.adjust_shift(stat, {stat: e}) for e in effect])
                # never below 0, as the page publishes it (absent.moved)
                pred[col] = np.clip(pred[col].to_numpy() + shift[stat], 0, None)
            for s in SERIES:
                total = sum(shift[part] for part in COMBOS.get(s, [s]))
                q[s] = np.clip(q[s] + total[:, None], 0, None)
        return self.finish(spec, pred, q, "regular")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/sameday"))
    ap.add_argument("--view-dir", type=Path, help="default: <out-dir>/tidy_view")
    ap.add_argument(
        "--variant", nargs="+", required=True, help=f"one or more of {all_variants()}, or 'all'"
    )
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args(argv)
    names = all_variants() if args.variant == ["all"] else args.variant
    for n in names:
        parse_variant(n)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runner = Runner(args.tidy_dir, args.out_dir, args.draws, args.view_dir)
    with reuse_floor():
        for n in names:
            runner.run_one(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
