"""Game-day features (plan section 3 of docs/plan_tipoff_gameday.md): the late feature groups
(availability, teammates out) rebuilt for every season 2019 to 2025 at each report cut, plus new
candidates. The game market group is dropped: no spread, total or prop line reaches any feature.

    uv run --group model python -m nbaprops.starters ...            # first: the starters chances
    uv run --group model python -m nbaprops.gameday appear   ...    # chance of appearing
    uv run --group model python -m nbaprops.gameday features ...    # the feature tables
    uv run --group model python -m nbaprops.gameday check    ...    # rebuilt = stored, true inputs

The order matters: `features` stops if the starters tables (nbaprops.starters) or the appearance
tables (`appear`) are missing or lack a season, and the two walk-forward fits stop in a full run if
the pieces of any season 2019 to 2025 are missing. A --seasons run writes pieces only.

Cuts: eve, six, last (report cuts, as nbaprops.sameday) and conf (the confirmed five: the last
report plus the TRUE starter flag and five-same flag from the box score, the product 30 minutes
before tip when the five is public). There is no morning report cut.

Who is out, three ways:
  (a) rule: Out and Doubtful are out (step 1's rule). The rebuilt features keep their dictionary
      names (the frozen kept lists resolve).
  (b) weighted: each rotation player weighted by his chance of appearing (command `appear`): the
      new "weighted absence" group (expected minutes, points and shots missing, for rotation
      players and for starters).
  (c) fallback where the team has not submitted a report at the cut (or no archive exists):
      "not on the team's previous box score is out". Part of (a); exposed as `uses_fallback`.

Starters, two ways: `starting` / `team_five_same_as_last` under the original names are the stand-in
("started his last game for the team and is not listed out", as step 1); `starters_chance` is the
starters model's chance (nbaprops.starters). At cut conf both are the true flags.

Chance of appearing (walk-forward, held seasons 2022 to 2025, fit on report seasons before the held
one): a classifier on the rotation players of a team-game: state at the cut, days listed, reason,
games played in the last 10 team games, games since he last played, minutes tier, back-to-back,
hours from report to tip. Seasons 2019 to 2021, and team-games with no usable report, use fixed
priors (chance_source says which). The target is "available tonight" (wide.dressed_tonight: played
or a coach's decision), the concept the stored availability features use.

Outputs (--out-dir, default data/gameday; smoke: data/gameday/smoke), nothing under data/tidy_long:
  work/*.parquet                  one piece per season and cut
  appear_<cut>.parquet            chance of appearing for every rotation player-game
  appear_scores.csv               log loss of the chance (and of the fixed priors) by cut and season
  features_<cut>.parquet          keys, every rebuilt late feature, every new candidate
  gameday_dictionary.csv          name, group, meaning, source (rebuilt or new)
  rebuilt_true_diff.csv           check: rebuilt with true inputs against features_wide, by season
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gamefeatures, pairs, sameday, scenarios, starters, wide
from nbaprops.starters import (
    REPORT_SEASONS,
    VALIDATION,
    check_rows,
    guard_path,
    print_timings,
    timed,
    write_csv,
    write_parquet,
)

CUTS = ("eve", "six", "last", "conf")
REPORT_CUTS = ("eve", "six", "last")
FIRST_SEASON = starters.FIRST_SEASON
APPEAR_HELD = (2022, 2023, 2024, 2025)
PRIOR_STATE = {0.0: 1.0, 1.0: 0.95, 2.0: 0.85, 3.0: 0.5, 4.0: 0.1, 5.0: 0.0}
APPEAR_FEATURES = [
    "state_code",
    "reason_code",
    "days_listed",
    "played_last10_team_games",
    "gap",
    "minutes",
    "starts",
    "back_to_back",
    "tier",
    "hours_to_tip",
    "home",
]
APPEAR_SETTINGS = dict(
    max_iter=150,
    learning_rate=0.08,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42,
)
KEYS = ["espn_game_id", "espn_player_id", "season", "tip_utc", "team"]
SAMPLE_GAMES = 150  # games per season in the rebuilt-versus-stored check
AVAIL_STATS = {"minutes": "minutes", "pts": "pts", "fga": "fga"}

NEW_FEATURES: dict[str, tuple[str, str]] = {
    "own_state": (
        "report detail",
        "His state on the report at the cut: 0 not listed, 1 Available, 2 Probable, 3 Questionable,"
        " 4 Doubtful, 5 Out (blank when his team has not submitted)",
    ),
    "own_reason": (
        "report detail",
        "The report's reason category for him (1 injury or illness, 2 G League or two-way, 3 other,"
        " 4 personal, 5 suspension, 6 rest; 0 not listed)",
    ),
    "days_listed": (
        "report detail",
        "Earlier game days in the last 14 on which a report printed by this cut listed him (Out,"
        " Doubtful, Questionable or Probable)",
    ),
    "team_submitted": (
        "report detail",
        "His team had submitted a report at the cut (1 or 0)",
    ),
    "uses_fallback": (
        "report detail",
        "The out list for his team comes from the fallback rule (not on the previous box score is"
        " out) because no usable report exists at the cut (1 or 0)",
    ),
    "hours_report_to_tip": (
        "report detail",
        "Hours between the report used and tip-off (blank with no report)",
    ),
    "mates_questionable": (
        "report detail",
        "Teammates listed Questionable on the report at the cut",
    ),
    "mates_doubtful": ("report detail", "Teammates listed Doubtful on the report at the cut"),
    "mates_probable": ("report detail", "Teammates listed Probable on the report at the cut"),
    "has_report_archive": (
        "report detail",
        "The season has an injury report archive (1 for 2020-21 on, 0 before)",
    ),
    "starters_chance": (
        "starters",
        "The starters model's chance he starts tonight (the true flag at the confirmed-five cut;"
        " blank for a player outside the team's candidate roster and in 2018-19)",
    ),
    "starters_chance_rank": (
        "starters",
        "His rank among his team's candidates by that chance (1 = most likely to start)",
    ),
    "starters_expected_n": (
        "starters",
        "His team's expected number of starters among its candidates (the sum of the chances)",
    ),
    "starters_expected_gap5": (
        "starters",
        "That expected number minus 5 (a team short of its five has a negative gap)",
    ),
    "starters_has_roster_row": (
        "starters",
        "He is on the team's candidate roster at the cut (played in one of its last 10 games or"
        " listed on the report) (1 or 0)",
    ),
    "own_appear_chance": (
        "weighted absence",
        "His own chance of being available tonight, if he is one of the expected rotation players",
    ),
}
for _side, _who in (("team", "His team"), ("opp", "Tonight's opponent")):
    for _grp, _what in (("rot", "rotation players"), ("start", "regular starters")):
        for _stat, _words in (
            ("n", "Expected number of"),
            ("minutes", "Expected minutes per game of"),
            ("pts", "Expected points per game of"),
            ("fga", "Expected shots per game of"),
        ):
            NEW_FEATURES[f"{_side}_wabs_{_grp}_{_stat}"] = (
                "weighted absence",
                f"{_who}: {_words} the {_what} missing tonight (each weighted by one minus his"
                " chance of being available; his own share is left out for his team)",
            )


# ---------------------------------------------------------------------------------- the builder


class Builder(starters.Context):
    """The history tables with plays and stints, and the late-group builders for any season."""

    def __init__(
        self,
        tidy: Path,
        view_dir: Path,
        smoke: bool = False,
        seasons: list[int] | None = None,
        stored: pd.DataFrame | None = None,
        floor: bool = True,
    ):
        super().__init__(tidy, view_dir, floor=floor, smoke=smoke, seasons=seasons)
        self.attempts = scenarios.scoring_attempts(self.p)
        path = Path(tidy) / "features_wide_dictionary.parquet"
        self.dictionary = pd.read_parquet(path) if path.exists() else None
        self._stored = stored
        self._parts: dict = {}
        self._five_true: np.ndarray | None = None
        self._last_five: pd.DataFrame | None = None
        self._started_prev: np.ndarray | None = None
        self.assisted = self._assisted_arrays()

    # -- stored inputs from features_wide (earlier-games-only columns) ----------------------

    def _assisted_arrays(self) -> dict[str, np.ndarray]:
        cols = ["assisted_share_10", "assisted_share_20"]
        stored = self._stored
        if stored is None:
            stored = read_wide(self.tidy, ["espn_game_id", "espn_player_id", *cols])
        k = ["espn_game_id", "espn_player_id"]
        m = self.p[k].merge(stored[[*k, *cols]], on=k, how="left")
        if len(m) != len(self.p):
            raise AssertionError("duplicate rows in the stored columns")
        return {c: m[c].to_numpy(float) for c in cols}

    def late_names(self) -> list[str]:
        """Dictionary names of the rebuilt groups (availability, teammates out)."""
        d = self.dictionary
        if d is None:
            return []
        return d.loc[d.group.isin(["availability", "teammates out"]), "name"].tolist()

    # -- one season, one set of "who is out" ------------------------------------------------

    def season_rows(self, season: int) -> tuple[pd.DataFrame, np.ndarray]:
        """(p rows of the season with a 0..n-1 index, their positions in the full p)."""
        pos = np.flatnonzero((self.p.season == season).to_numpy())
        return self.p.iloc[pos].reset_index(drop=True), pos

    def rot_season(self, season: int) -> pd.DataFrame:
        games = self.tg.loc[self.tg.season == season, "espn_game_id"]
        return self.rot[self.rot.espn_game_id.isin(set(games))].copy()

    def cut_part(self, season: int, cut: str | None) -> dict[str, np.ndarray]:
        """The late features that depend on who is out only (everything but `starting` and the
        five comparison), for the p rows of the season. cut None: the box score's own list."""
        key = (season, cut)
        if key in self._parts:
            return self._parts[key]
        p_s, pos = self.season_rows(season)
        tgs = self.tgs(season)
        rot_all = self.rot_season(season)
        out_fn = self.out_fn(cut)
        if cut is None:
            rot_all["playing"] = ~out_fn(rot_all)
        else:
            rot_all["playing"] = ~out_fn(rot_all.assign(season=season))
        rot = rot_all[rot_all.espn_game_id.isin(set(tgs.espn_game_id))]
        out: dict[str, np.ndarray] = {}
        avail = wide.availability(rot, tgs)
        mine = p_s[["espn_game_id", "team"]].merge(avail, on=["espn_game_id", "team"], how="left")
        theirs = p_s[["espn_game_id", "opponent"]].merge(
            avail.rename(columns={"team": "opponent"}), on=["espn_game_id", "opponent"], how="left"
        )
        for c in wide.AVAILABILITY_WORDS:
            out[f"team_{c}"] = mine[c].to_numpy()
        for c in ("out_n", "out_minutes", "out_pts", "out_starters", "out_top_pts"):
            out[f"opp_{c}"] = theirs[c].to_numpy()
        result = pairs.features(self.p, rot, self.plays, self.stints, self.attempts)
        for name, (values, _) in result.items():
            out[name] = np.asarray(values)[pos]
        f = {k: v[pos] for k, v in self.assisted.items()}
        box = gamefeatures.Out()
        gamefeatures.playmaker_features(p_s, f, box, self.universe(season, cut, rot_all))
        for name, (values, _, _) in box.items.items():
            out[name] = values
        self._parts[key] = out
        return out

    def universe(self, season: int, cut: str | None, rot_all: pd.DataFrame) -> pd.DataFrame:
        """Who is available tonight for every team-game of the season: the box score's list (cut
        None) or every player who played for the team in an EARLIER game of that season or is an
        expected rotation player, minus the rule's outs. Only the playmaker test reads it (set
        membership), and the playmaker is always someone with 10+ earlier games for the team
        this season, so step 1's wider roster (anyone who played for the team at any time in the
        season, tonight and later included) gave the same features; the roster here is built
        from earlier games only so that nothing about tonight or later can reach it."""
        if cut is None:
            return self.dressed
        p_s = self.p[self.p.season == season]
        first = p_s.groupby(["team", "espn_player_id"], as_index=False).team_game_no.min()
        first = first.rename(columns={"team_game_no": "first_no"})
        tg_s = self.tg.loc[self.tg.season == season, ["espn_game_id", "team", "team_game_no"]]
        roster = first.merge(tg_s, on="team")
        roster = roster[roster.first_no < roster.team_game_no]
        cols = ["espn_game_id", "team", "team_game_no", "espn_player_id"]
        both = pd.concat([roster[cols], rot_all[cols]]).drop_duplicates()
        keep = ~self.out_fn(cut)(both.assign(season=season))
        return both.loc[keep, ["team", "team_game_no", "espn_player_id"]]

    def start_part(self, season: int, cut: str | None, true_five: bool) -> dict[str, np.ndarray]:
        """`starting` and `team_five_same_as_last` for the p rows of the season. The stand-in:
        he started the last game of his team he played in and is not out; the team's stand-in
        five is the players of its previous 5 games who started the last of those games and are
        not out."""
        p_s, pos = self.season_rows(season)
        if self._five_true is None:
            box = gamefeatures.Out()
            gamefeatures.lineup_features(self.p, self.tg, box)
            self._five_true = np.asarray(box.items["team_five_same_as_last"][0])
        if cut is None or true_five:
            return {
                "starting": p_s.starter.astype(float).to_numpy(),
                "team_five_same_as_last": self._five_true[pos],
            }
        if self._started_prev is None:
            self._started_prev = sameday.previous_started(self.p).to_numpy()
            self._last_five = sameday.last_five(self.tg, sameday.five_strings(self.p))
        fn = self.out_fn(cut)

        def out_with_season(rows: pd.DataFrame) -> np.ndarray:
            return fn(rows.assign(season=season))

        key = ["espn_game_id", "team", "team_game_no", "espn_player_id"]
        out_now = out_with_season(p_s[key])
        tgs = self.tgs(season)[["espn_game_id", "team", "team_game_no"]]
        five = sameday.standin_five(self.p, tgs, out_with_season, pairs.LOOKBACK_GAMES)
        m = five.merge(self._last_five, on=["espn_game_id", "team"], how="left")
        m["same"] = sameday.same_as_last(m.five_standin, m.last_five)
        row = p_s[["espn_game_id", "team"]].merge(
            m[["espn_game_id", "team", "same"]], on=["espn_game_id", "team"], how="left"
        )
        return {
            "starting": self._started_prev[pos] * (~out_now),
            "team_five_same_as_last": row.same.to_numpy(),
        }

    def late(self, season: int, cut: str | None, true_five: bool = False) -> pd.DataFrame:
        """The rebuilt late features of the season's p rows (dictionary names, float32)."""
        cols = dict(self.cut_part(season, cut))
        cols.update(self.start_part(season, cut, true_five))
        names = self.late_names()
        market = set(sameday.MARKET_COLUMNS)
        order = [n for n in names if n not in market]
        if not order:  # no dictionary (tests): every column built
            order = sorted(cols)
        if set(cols) != set(order):
            miss = sorted(set(order) - set(cols))[:5]
            extra = sorted(set(cols) - set(order))[:5]
            raise AssertionError(f"late columns differ: missing {miss}, extra {extra}")
        return pd.DataFrame({c: np.asarray(cols[c], dtype="float32") for c in order})

    # -- new candidates -----------------------------------------------------------------------

    def new_features(
        self,
        season: int,
        cut: str,
        starters_tab: pd.DataFrame | None,
        appear_tab: pd.DataFrame | None,
        p_s: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """The new candidates for p rows (default: the season's) at a cut (conf uses the last
        report). The rows must belong to games of self.tgs(season)."""
        if p_s is None:
            p_s = self.season_rows(season)[0]
        rcut = "last" if cut == "conf" else cut
        det = self.report_detail(rcut, season, p_s)
        out = pd.DataFrame(
            {
                "own_state": det.state_code.to_numpy(),
                "own_reason": det.reason_code.to_numpy(),
                "days_listed": det.days_listed.to_numpy(),
                "team_submitted": det.team_submitted.to_numpy(),
                "uses_fallback": 1.0 - det.team_submitted.to_numpy(),
                "hours_report_to_tip": det.hours_to_tip.to_numpy(),
                "has_report_archive": det.has_archive.to_numpy(),
            }
        )
        out = pd.concat([out, self._mates_listed(rcut, season, p_s, det)], axis=1)
        out = pd.concat([out, self._starters_new(season, cut, p_s, starters_tab)], axis=1)
        out = pd.concat([out, self._weighted_new(season, cut, p_s, appear_tab)], axis=1)
        return out

    def _mates_listed(
        self, cut: str, season: int, p_s: pd.DataFrame, det: pd.DataFrame
    ) -> pd.DataFrame:
        states = self.cut_info(cut, season)["states"]
        k = ["espn_game_id", "team"]
        counts = states.groupby([*k, "state_code"]).size().unstack(fill_value=0)
        names = {3.0: "mates_questionable", 4.0: "mates_doubtful", 2.0: "mates_probable"}
        mine = p_s[[*k, "espn_player_id"]].merge(
            states[[*k, "espn_player_id", "state_code"]], on=[*k, "espn_player_id"], how="left"
        )
        base = p_s[k].merge(counts.reset_index(), on=k, how="left")
        submitted = det.team_submitted.to_numpy() == 1.0
        out = {}
        for code, name in names.items():
            have = base[code].fillna(0).to_numpy() if code in base else np.zeros(len(p_s))
            own = (mine.state_code.to_numpy() == code).astype(float)
            out[name] = np.where(submitted, have - own, np.nan)
        return pd.DataFrame(out)

    def _starters_new(self, season, cut, p_s, tab) -> pd.DataFrame:
        k = ["espn_game_id", "team"]
        if cut == "conf":
            roster = p_s[[*k, "espn_player_id"]].assign(chance=p_s.starter.astype(float))
        elif tab is None:
            roster = pd.DataFrame(columns=[*k, "espn_player_id", "chance"])
        else:
            roster = tab[tab.season == season][[*k, "espn_player_id", "chance"]]
        roster = roster.copy()
        roster["rank"] = roster.groupby(k).chance.rank(ascending=False, method="min")
        total = roster.groupby(k).chance.sum(min_count=1).rename("expected").reset_index()
        m = p_s[[*k, "espn_player_id"]].merge(
            roster[[*k, "espn_player_id", "chance", "rank"]],
            on=[*k, "espn_player_id"],
            how="left",
        )
        m = m.merge(total, on=k, how="left")
        has = (
            roster.assign(one=1.0)[[*k, "espn_player_id", "one"]]
            if len(roster)
            else pd.DataFrame(columns=[*k, "espn_player_id", "one"])
        )
        m = m.merge(has, on=[*k, "espn_player_id"], how="left")
        return pd.DataFrame(
            {
                "starters_chance": m.chance.to_numpy(float),
                "starters_chance_rank": m["rank"].to_numpy(float),
                "starters_expected_n": m.expected.to_numpy(float),
                "starters_expected_gap5": m.expected.to_numpy(float) - 5.0,
                "starters_has_roster_row": m.one.fillna(0.0).to_numpy(float),
            }
        )

    def _weighted_new(self, season, cut, p_s, tab) -> pd.DataFrame:
        names = [n for n in NEW_FEATURES if "wabs_" in n] + ["own_appear_chance"]
        if tab is None:
            return pd.DataFrame({n: np.full(len(p_s), np.nan) for n in names})
        k = ["espn_game_id", "team", "espn_player_id"]
        chance = tab[tab.season == season][[*k, "chance"]]
        rot = self.rot_season(season)
        rot = rot.merge(chance, on=k, how="left")
        rot = rot[rot.chance.notna()].copy()
        miss = 1.0 - rot.chance
        sums = {"rot_n": miss}
        for s in AVAIL_STATS:
            sums[f"rot_{s}"] = miss * rot[s]
        is_start = (rot.starts >= 0.5).astype(float)
        sums["start_n"] = miss * is_start
        for s in AVAIL_STATS:
            sums[f"start_{s}"] = miss * rot[s] * is_start
        frame = pd.DataFrame(sums).assign(
            espn_game_id=rot.espn_game_id.to_numpy(), team=rot.team.to_numpy()
        )
        team = frame.groupby(["espn_game_id", "team"], as_index=False).sum()
        out: dict[str, np.ndarray] = {}
        mine = p_s[["espn_game_id", "team", "espn_player_id"]].merge(
            team, on=["espn_game_id", "team"], how="left"
        )
        theirs = p_s[["espn_game_id", "opponent"]].merge(
            team.rename(columns={"team": "opponent"}), on=["espn_game_id", "opponent"], how="left"
        )
        own = p_s[["espn_game_id", "team", "espn_player_id"]].merge(
            pd.concat([rot[k], pd.DataFrame(sums)], axis=1), on=k, how="left"
        )
        for col in sums:
            out[f"team_wabs_{col}"] = (mine[col] - own[col].fillna(0.0)).to_numpy(float)
            out[f"opp_wabs_{col}"] = theirs[col].to_numpy(float)
        mine_c = p_s[k].merge(chance, on=k, how="left")
        out["own_appear_chance"] = mine_c.chance.to_numpy(float)
        return pd.DataFrame(out)[names]

    # -- the chance of appearing ---------------------------------------------------------------

    def appear_rows(self, season: int, cut: str) -> pd.DataFrame:
        """One row per expected rotation player of every team-game of the season, with the
        features of the appearance classifier and the target (available tonight)."""
        info = self.cut_info(cut, season)
        tgs = info["tgs"]
        rot = self.rot_season(season)
        rot = rot[rot.espn_game_id.isin(set(tgs.espn_game_id))].copy()
        key = ["espn_game_id", "team"]
        rot = rot.merge(
            tgs[[*key, "tip_utc", "season", "season_type", "team_rest_days", "home"]], on=key
        )
        det = self.report_detail(cut, season, rot)
        for c in det.columns:
            rot[c] = det[c].to_numpy()
        rot["out_by_rule"] = self.out_fn(cut)(rot).astype(float)
        counts = self.hist_counts(season)
        rot = rot.merge(counts, on=["team", "team_game_no", "espn_player_id"], how="left")
        rot["played_last10_team_games"] = rot.played_last10_team_games.fillna(0.0)
        rot["back_to_back"] = (rot.team_rest_days <= 1.5).astype(float)
        rot["tier"] = np.digitize(rot.minutes.fillna(0), [14, 24, 30]).astype(float)
        rot["target_playing"] = rot.playing.astype(float)
        cols = ["espn_game_id", "team", "espn_player_id", "team_game_no", "tip_utc", "season",
                "season_type", "state_code", "team_submitted", "out_by_rule", "target_playing",
                *[c for c in APPEAR_FEATURES if c not in ("state_code",)]]  # fmt: skip
        rot["cut"] = cut
        return rot[[*dict.fromkeys(cols), "cut"]].reset_index(drop=True)


# ---------------------------------------------------------------------------------- appear model


def read_wide(tidy: Path, columns: list[str]) -> pd.DataFrame:
    """features_wide columns, cut at season 2025 in the read and in memory."""
    return sameday.read_features(Path(tidy), list(dict.fromkeys([*columns, "season"])))


def make_appear_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**APPEAR_SETTINGS)


def appear_chance(
    rows: pd.DataFrame,
    held: tuple[int, ...] = APPEAR_HELD,
    report_seasons: tuple[int, ...] = REPORT_SEASONS,
) -> tuple[np.ndarray, np.ndarray]:
    """(chance, source) for every rotation row. Held seasons (default 2022 to 2025) are scored by
    a fit on the report seasons before them (usable reports only); everything else gets a fixed
    prior. `held` and `report_seasons` default to the values of the 2019-2025 build."""
    chance = np.full(len(rows), np.nan)
    source = np.full(len(rows), "", dtype=object)
    usable = (rows.team_submitted == 1.0).to_numpy()
    # fallback where no usable report: out by the rule -> 0, else 1
    fb = ~usable
    chance[fb] = 1.0 - rows.out_by_rule.to_numpy()[fb]
    source[fb] = "fallback_rule"
    state = rows.state_code.map(PRIOR_STATE).to_numpy(float)
    chance[usable] = state[usable]
    source[usable] = "prior_state"
    for s in held:
        train = rows[(rows.season < s) & (rows.season.isin(report_seasons)) & usable]
        sel = (rows.season == s).to_numpy() & usable
        if not sel.any() or train.target_playing.nunique() < 2:
            continue
        cols = [c for c in APPEAR_FEATURES if train[c].notna().any()]
        model = make_appear_model().fit(train[cols].to_numpy("float32"), train.target_playing)
        chance[sel] = model.predict_proba(rows.loc[sel, cols].to_numpy("float32"))[:, 1]
        source[sel] = "model"
    return chance, source


def appear_scores(rows: pd.DataFrame, cut: str) -> list[dict]:
    out = []
    reg = (rows.season_type == 2) & (rows.season == VALIDATION)
    for name, sel in (
        ("model rows, usable report", reg & (rows.chance_source == "model")),
        ("all rotation rows incl. fallback", reg),
    ):
        d = rows[sel]
        if not len(d):
            continue
        y = d.target_playing.to_numpy(float)
        base = d.state_code.map(PRIOR_STATE).to_numpy(float)
        entry = {"cut": cut, "season": VALIDATION, "row_set": name, "n": len(d)}
        chance = d.chance.to_numpy(float)
        if name.startswith("all"):  # fallback rows are 0 or 1: clipped as the stand-in is
            chance = np.clip(chance, *starters.CLIP)
        method = "chance (clipped to [0.02, 0.98])" if name.startswith("all") else "chance"
        out.append({**entry, "method": method, "log_loss": starters.log_loss(y, chance)})
        ok = ~np.isnan(base)
        if ok.any():
            out.append(
                {**entry, "method": "fixed prior by state (same rows)", "n": int(ok.sum()),
                 "log_loss": starters.log_loss(y[ok], base[ok])}
            )  # fmt: skip
    return out


def build_appear(b: Builder, cuts: list[str], out_dir: Path) -> None:
    table: list[dict] = []
    for cut in cuts:
        if cut == "conf":
            continue
        for s in b.seasons:
            with timed(f"appear rows {cut} {s}"):
                rows = b.appear_rows(s, cut)
                check_rows(rows, f"appear rows {cut} {s}")
                write_parquet(rows, out_dir / "work" / f"appear_rows_{cut}_{s}.parquet")
            b._info.pop((cut, s), None)
        with timed(f"appear fit {cut}"):
            pieces = sorted((out_dir / "work").glob(f"appear_rows_{cut}_*.parquet"))
            have = sorted(int(p.stem.rsplit("_", 1)[1]) for p in pieces)
            want = list(range(FIRST_SEASON, VALIDATION + 1))
            if b.focus is None and have != want:  # a full run: the fit needs every season
                raise FileNotFoundError(
                    f"appear pieces of cut {cut} exist for seasons {have}; the walk-forward fit"
                    f" needs {want} (run without --seasons first)"
                )
            rows = pd.concat([pd.read_parquet(p) for p in pieces], ignore_index=True)
            check_rows(rows, f"appear pieces {cut}")
            chance, source = appear_chance(rows)
            rows["chance"], rows["chance_source"] = chance, source
            keep = ["espn_game_id", "team", "espn_player_id", "season", "season_type", "tip_utc",
                    "chance", "chance_source", "state_code", "target_playing"]  # fmt: skip
            write_parquet(rows[keep], out_dir / f"appear_{cut}.parquet")
            table += appear_scores(rows, cut)
    if table:
        prev = out_dir / "appear_scores.csv"
        new = pd.DataFrame(table)
        if prev.exists():
            old = pd.read_csv(prev)
            old = old[~old.cut.isin(new.cut.unique())]
            new = pd.concat([old, new], ignore_index=True)
        write_csv(new, prev)
        print(new.round(4).to_string(index=False), flush=True)
        print(
            "Part O (different row universe, every earlier-games roster player): log loss 0.322"
            " with the report at 5:30 PM ET the day before, 0.296 at 11:59 PM, 0.204 near tip.",
            flush=True,
        )


# ---------------------------------------------------------------------------------- features


def read_starters(out_dir: Path, cut: str, required: bool = False) -> pd.DataFrame | None:
    """The starters model's table of a cut (none at conf: the box score's flag is used). With
    required, a missing table stops the build instead of leaving the starters features blank."""
    if cut == "conf":
        return None
    path = out_dir / f"starters_{cut}.parquet"
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{path}: run nbaprops.starters first")
        return None
    tab = pd.read_parquet(path)
    check_rows(tab, f"starters_{cut}")
    return tab


def read_appear(out_dir: Path, cut: str, required: bool = False) -> pd.DataFrame | None:
    """The chance table of a cut; at conf, the last report's chance with 1.0 for the true five."""
    path = out_dir / f"appear_{'last' if cut == 'conf' else cut}.parquet"
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{path}: run nbaprops.gameday appear first")
        return None
    tab = pd.read_parquet(path)
    check_rows(tab, f"appear_{cut}")
    return tab


def confirm_five(b: Builder, tab: pd.DataFrame | None) -> pd.DataFrame | None:
    """The appearance chance at cut conf: a player in the confirmed five is certainly available."""
    if tab is None:
        return None
    tab = tab.copy()
    five = b.p.loc[b.p.starter, ["espn_game_id", "team", "espn_player_id"]]
    k = ["espn_game_id", "team", "espn_player_id"]
    flag = tab[k].merge(five.assign(_f=1), on=k, how="left")._f.notna().to_numpy()
    tab.loc[flag, "chance"] = 1.0
    tab.loc[flag, "chance_source"] = "confirmed_five"
    return tab


def assemble(
    b: Builder,
    season: int,
    cut: str,
    start: pd.DataFrame | None,
    appear: pd.DataFrame | None,
) -> pd.DataFrame:
    """One season's feature table at a cut from the builder and the two chance tables. Pure: it
    reads no file and checks no season guard (the wrappers do), so the live forecast can call it
    for rows of the current season. `appear` at cut conf is the last report's table; the
    confirmed five is applied here."""
    p_s, _ = b.season_rows(season)
    rcut = "last" if cut == "conf" else cut
    late = b.late(season, rcut, true_five=cut == "conf")
    if cut == "conf":
        appear = confirm_five(b, appear)
    keep = np.ones(len(p_s), dtype=bool)
    if b.focus is not None:  # smoke: only the sampled games
        keep = p_s.espn_game_id.isin(b.focus).to_numpy()
    p_f = p_s[keep].reset_index(drop=True)
    new = b.new_features(season, cut, start, appear, p_f)
    keys = p_f[[*KEYS, "season_type"]]
    frame = pd.concat([keys, late[keep].reset_index(drop=True), new], axis=1)
    if len(frame) != len(p_f) or frame.duplicated(["espn_game_id", "espn_player_id"]).any():
        raise AssertionError(f"features {cut} {season}: rows lost or repeated")
    return frame


def feature_piece(
    b: Builder, season: int, cut: str, out_dir: Path, required: bool = False
) -> pd.DataFrame:
    """One season's feature table at a cut. required (the command line): the starters and
    appearance tables must exist and hold the season, so a build run out of order stops instead
    of writing blank starters and weighted-absence columns."""
    appear = read_appear(out_dir, cut, required)
    start = read_starters(out_dir, cut, required)
    if required:
        for name, tab in (("starters", start), ("appear", appear)):
            if tab is not None and not (tab.season == season).any():
                raise ValueError(f"{name} table of cut {cut} has no row of season {season}")
    frame = assemble(b, season, cut, start, appear)
    check_rows(frame, f"features {cut} {season}")
    return frame


def build_features(b: Builder, cuts: list[str], out_dir: Path) -> None:
    for s in b.seasons:  # seasons outer: conf reuses last's rebuilt parts
        for cut in cuts:
            with timed(f"features {cut} {s}"):
                frame = feature_piece(b, s, cut, out_dir, required=True)
                write_parquet(frame, out_dir / "work" / f"features_{cut}_{s}.parquet")
                print(f"  {len(frame):,} rows, {frame.shape[1]} columns", flush=True)
        b._parts = {k: v for k, v in b._parts.items() if k[0] != s}
        for c in CUTS:
            b._info.pop((c, s), None)
    for cut in cuts:
        pieces = sorted((out_dir / "work").glob(f"features_{cut}_*.parquet"))
        seasons = [int(p.stem.rsplit("_", 1)[1]) for p in pieces]
        complete = all(s in seasons for s in range(FIRST_SEASON, VALIDATION + 1))
        if complete or out_dir.name == "smoke":
            full = pd.concat([pd.read_parquet(p) for p in pieces], ignore_index=True)
            check_rows(full, f"features_{cut}")
            write_parquet(full, out_dir / f"features_{cut}.parquet")
            print(f"wrote features_{cut}.parquet: {len(full):,} rows", flush=True)
        else:
            print(f"features_{cut}.parquet not written: pieces for {seasons} only", flush=True)
    if b.dictionary is not None:
        write_csv(dictionary_table(b), out_dir / "gameday_dictionary.csv")


def dictionary_table(b: Builder) -> pd.DataFrame:
    d = b.dictionary
    names = set(b.late_names()) - set(sameday.MARKET_COLUMNS)
    rebuilt = d[d.name.isin(names)][["name", "group", "meaning"]].assign(source="rebuilt")
    new = pd.DataFrame(
        [
            {"name": n, "group": g, "meaning": m, "source": "new"}
            for n, (g, m) in NEW_FEATURES.items()
        ]
    )
    out = pd.concat([rebuilt, new], ignore_index=True)
    if not all(str(v).isascii() for col in out.columns for v in out[col]):
        raise ValueError("non-ASCII text in the dictionary")
    return out


# ---------------------------------------------------------------------------------- check


def check_true(b: Builder, out_dir: Path, games_per_season: int = SAMPLE_GAMES) -> pd.DataFrame:
    """Rebuild the late groups with the TRUE inputs for a sample of games of each season and
    compare with features_wide's stored columns."""
    stored_cols = [c for c in b.late_names() if c not in sameday.MARKET_COLUMNS]
    stored = read_wide(b.tidy, ["espn_game_id", "espn_player_id", *stored_cols])
    rng = np.random.default_rng(42)
    sample: set = set()
    for s in b.seasons:
        ids = b.tg.loc[b.tg.season == s, "espn_game_id"].drop_duplicates().to_numpy()
        take = rng.choice(ids, size=min(games_per_season, len(ids)), replace=False)
        sample |= set(take)
    b.focus = sample
    rows = []
    for s in b.seasons:
        with timed(f"check true inputs {s}"):
            p_s, _ = b.season_rows(s)
            late = b.late(s, None)
            late.index = pd.MultiIndex.from_frame(p_s[["espn_game_id", "espn_player_id"]])
            sel = p_s.espn_game_id.isin(sample).to_numpy()
            got = late[sel]
            ref = stored.set_index(["espn_game_id", "espn_player_id"]).reindex(got.index)
            for c in stored_cols:
                a, r = got[c].to_numpy(float), ref[c].to_numpy(float)
                both = ~np.isnan(a) & ~np.isnan(r)
                diff = np.abs(a[both] - r[both])
                rows.append(
                    {"season": s, "feature": c, "rows": int(sel.sum()),
                     "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
                     "rows_differing_1e-4": int((diff > 1e-4).sum()),
                     "blank_in_one_only": int((np.isnan(a) != np.isnan(r)).sum())}
                )  # fmt: skip
            b._parts.pop((s, None), None)
    table = pd.DataFrame(rows)
    top = table.groupby("season", as_index=False).agg(
        max_abs_diff=("max_abs_diff", "max"),
        features_differing=("rows_differing_1e-4", lambda s: int((s > 0).sum())),
        blank_in_one_only=("blank_in_one_only", "sum"),
    )
    top.insert(1, "feature", "__all__")
    out = pd.concat([top, table], ignore_index=True)
    write_csv(out, out_dir / "rebuilt_true_diff.csv")
    print(top.to_string(index=False), flush=True)
    return out


# ---------------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["appear", "features", "check"])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--view-dir", type=Path, default=Path("data/sameday/tidy_view"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seasons", type=int, nargs="+", default=None)
    ap.add_argument("--cut", nargs="+", default=None, choices=list(CUTS))
    ap.add_argument("--smoke", action="store_true", help="January of each season, 150 games")
    ap.add_argument("--sample-games", type=int, default=SAMPLE_GAMES, help="for check")
    args = ap.parse_args(argv)
    out_dir = args.out_dir or Path("data/gameday/smoke" if args.smoke else "data/gameday")
    guard_path(out_dir)
    seasons = args.seasons or list(range(FIRST_SEASON, VALIDATION + 1))
    if max(seasons) > VALIDATION:
        raise ValueError("test seasons (2025-26 on) are not allowed")
    cuts = args.cut or (list(REPORT_CUTS) if args.command == "appear" else list(CUTS))
    with timed("load history"):
        # the appearance rows need no plays or stints (only the pair features read them)
        floor = args.command != "appear"
        b = Builder(args.tidy_dir, args.view_dir, smoke=args.smoke, seasons=seasons, floor=floor)
    with sameday.reuse_floor():
        if args.command == "appear":
            build_appear(b, cuts, out_dir)
        elif args.command == "features":
            build_features(b, cuts, out_dir)
        else:
            check_true(b, out_dir, args.sample_games)
    print_timings()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
