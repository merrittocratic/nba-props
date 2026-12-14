"""The tip-off model refitted on game-day inputs: fits, pruning, walk-forward ranges and the
ladder (plan sections 4, 5 and 6 of docs/plan_tipoff_gameday.md).

    uv run --group model python -m nbaprops.gamedayfit fit    --design percut_six6 --cut six
    uv run --group model python -m nbaprops.gamedayfit winner
    uv run --group model python -m nbaprops.gamedayfit prune  --design percut_six6 --cut six
    uv run --group model python -m nbaprops.gamedayfit walk   --design percut_six6 --cut six
    uv run --group model python -m nbaprops.gamedayfit ranges --design percut_six6 --cut six
    uv run --group model python -m nbaprops.gamedayfit ladder

Add --smoke to every command: the small tables in data/gameday/smoke, few trees, fewer draws.

Inputs: data/gameday/features_<cut>.parquet (nbaprops.gameday: the rebuilt late groups and the new
candidates at each cut) and data/tidy_long/features_wide.parquet (every non-late feature, read
only). The cuts are eve (last report printed the day before), six (6+ hours before tip), last
(last report 30+ minutes before tip) and conf (the last report plus the confirmed five).

Feature list of a model ("wide"): the frozen tip-off kept list with every late feature taken out
(availability, teammates out, game market: the game market group is dropped from this work), plus
all 80 rebuilt late features and all 32 new candidates of nbaprops.gameday, taken from the table at
the row's cut. Non-late features are features_wide's, unchanged. The betting line never reaches a
feature: it is read by the ladder only, as a yardstick.

Designs (trained on seasons to 2023-24, scored on the 26,331 regular-season rows of 2024-25):
  percut_six6   a separate fit per cut, seasons 2019 to 2024 (2019 and 2020 on the fallback rule)
  percut_four   a separate fit per cut, seasons 2021 to 2024 (the four with reports)
  anytime_six6  one fit on rows stacked from all four cuts (each training player-game four times),
                with hours from the cut to tip and a five-confirmed flag as inputs, 2019 to 2024
  anytime_four  the same on 2021 to 2024
Tuned settings of the frozen tip-off model (tuned_settings.json, read only) for every fit.
Early stopping: a per-cut fit uses scikit-learn's own held-out tenth of the rows, as the frozen
model did. A stacked fit holds out a tenth of the PLAYER-GAMES instead (`stop_rows`, seed 42):
its four copies of a player-game share one target, and a split by row would put copies on both
sides and stop too late.

A development result: every score here is on 2024-25, the season the kept lists were chosen on.
The test seasons (2025-26 on, anything tipping after 2025-06-30) are never read. Nothing is written
under data/tidy_long or data/sameday.

Outputs (--out-dir, default data/gameday), `version` = <design>_<cut> or <design>_<cut>_pruned:
  preds_<version>.parquet     the 2024-25 regular-season predictions (five models), with keys
  rows_<version>.parquet      long rows, ranges from the OLD settings (walkforward.parquet)
  rows_<version>_wf.parquet   long rows, ranges from walk-forward settings (command ranges)
  walk_<version>.parquet      walk-forward predictions for 2021 to 2024 (command walk)
  winner.csv, winner.json     the design choice (command winner)
  kept_<design>_<cut or anytime>_<model>.txt, prune_*.parquet/csv   pruning (command prune)
  ladder.csv, ladder.md, ladder_gap.csv                             the ladder
  work/prune_rounds_*_<model>.parquet, work/walk_*_<season>.parquet finished pieces: prune resumes
                              by model and walk by held season (prune --force starts again)
The ladder gives every version against the line at every timing (open_*, morning_*, close_*
columns, each on the rows that have that line) and repeats its own timing as paired_* (eve with
the open, six with the morning line, last and conf with the close; the ahead model with the open
and the tip-off model on after-the-fact inputs with the close).

A full run (no --smoke) stops rather than score something else: a features_<cut>.parquet that
does not hold every features_wide row of 2019 to 2025, or scored rows that are not exactly the
player-games of step 1's data/sameday/rows_ahead.parquet (26,331).
Row file columns: version, range_method, espn_game_id, espn_player_id, game_date, stat, actual,
point (rate x minutes / 36, as step 1; the mean-type prediction), q10, q50, q90, pos (the
randomised position of the actual in the 19-quantile table, seed 42: inside 10-90 is
pos >= 0.1 and pos < 0.9, below 10% is pos < 0.1). Every ladder number except the line columns
(which read pricecompare_rows) is recomputable from the row files alone.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gamefeatures, importance, prune, sameday, simulate, statmodel
from nbaprops.quantiles import QUANTILES, SEED, cdf_at
from nbaprops.starters import (
    guard_path,
    peak_gb,
    print_timings,
    timed,
    write_csv,
    write_parquet,
)
from nbaprops.statmodel import COMBOS, MIN_RATE_MINUTES, STATS, TARGETS

VALIDATION = sameday.VALIDATION
TRAIN_THROUGH = statmodel.TRAIN_THROUGH
CUTS = ("eve", "six", "last", "conf")
DESIGNS = {  # name: (kind, first training season)
    "percut_six6": ("percut", 2019),
    "percut_four": ("percut", 2021),
    "anytime_six6": ("anytime", 2019),
    "anytime_four": ("anytime", 2021),
}
PAIRED_LINE = {"eve": "open", "six": "morning", "last": "close", "conf": "close"}
# yardsticks with no cut: the ahead model is a day-ahead forecast (paired with the open, as
# catalog Part M), the tip-off model on after-the-fact inputs with the close
YARDSTICK_LINE = {"ahead": "open", "ahead_adjust": "open", "true": "close"}
TIMINGS = ("open", "morning", "close")
SERIES = ["minutes", *STATS, *COMBOS]
RATE_MODELS = [f"rate_{s}" for s in STATS]
MODELS = ["minutes", *RATE_MODELS]
STACK_INPUTS = ["hours_cut_to_tip", "five_confirmed"]
IDS = ["espn_game_id", "espn_player_id"]
FRAME_KEYS = [
    "espn_game_id",
    "espn_player_id",
    "player_name",
    "team",
    "opponent",
    "tip_utc",
    "season",
]
PRED_KEYS = [*FRAME_KEYS, "season_type"]
WALK_FIRST = 2021  # as nbaprops.walkforward
Q10, Q50, Q90 = (QUANTILES.index(q) for q in (0.1, 0.5, 0.9))
# names that must never reach a feature list: the game market group and anything from the line file
MARKET_WORDS = ("spread", "implied", "game_total", "odds", "over_price", "under_price")
PRICECOMPARE_COLUMNS = [
    "timing", "market", "point", "fair", "fair_power", "vig", "hours", "snapshot_ts", "book",
    "over_price", "under_price", "line_type", "prop_actual", "n_books", "modal",
    "pred_minutes_ahead", "pred_minutes_tipoff", "ahead_B", "ahead_A", "tipoff_B", "tipoff_A",
    "half_ahead", "half_tipoff", "push", "over", "tier_ahead", "tier_tipoff", "band", "half",
    "blend_ahead", "blend_tipoff",
]  # fmt: skip
# step 1 rows (data/sameday), read only: name -> (family, cut it forecasts at, label)
YARDSTICKS = {
    "ahead": ("yardstick", None, "ahead model"),
    "ahead_adjust": ("yardstick", None, "ahead model + absence correction"),
    "true": ("yardstick", None, "tip-off model on after-the-fact inputs"),
    "eve_nomarket": ("step 1 stand-in", "eve", "step 1: evening report, stand-in five"),
    "six_nomarket": ("step 1 stand-in", "six", "step 1: six-hour report, stand-in five"),
    "last_nomarket": ("step 1 stand-in", "last", "step 1: last report, stand-in five"),
    "last_morning": ("step 1 stand-in", "last", "step 1: last report, stand-in five, morning line"),
    "eve_nomarket_truestart": ("step 1 bound", "eve", "step 1: evening report, true five (bound)"),
    "six_nomarket_truestart": ("step 1 bound", "six", "step 1: six-hour report, true five (bound)"),
    "last_nomarket_truestart": ("step 1 bound", "last", "step 1: last report, true five (bound)"),
}
ROW_COLS = ["version", "range_method", *IDS, "game_date", "stat", "actual", "point", "q10",
            "q50", "q90", "pos"]  # fmt: skip
LAST_DAY_NAIVE = pd.Timestamp("2025-06-30")
BOOTSTRAP = 1000
SMOKE_ITER = 40
ALL_SEASONS = list(range(2019, VALIDATION + 1))  # what a full features_<cut>.parquet must hold
REMOVED_COLS = ["model", "round", "kind", "name", "group", "importance"]


# ---------------------------------------------------------------------------------- guards


def write_text(text: str, path: Path | str) -> None:
    path = guard_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def check_frame(df: pd.DataFrame, what: str) -> pd.DataFrame:
    """No test-season row (season 2026 on, or tipping after 2025-06-30) in any frame."""
    if "season" in df:
        df = df[df.season <= VALIDATION]
    sameday.assert_no_test_rows(df, what)
    return df.reset_index(drop=True)


def assert_clean_features(cols: list[str], dictionary: pd.DataFrame) -> None:
    """No game market feature, no betting-line column, no pricecompare column in a feature list."""
    market = set(dictionary.loc[dictionary.group == "game market", "name"])
    market |= set(sameday.MARKET_COLUMNS) | set(PRICECOMPARE_COLUMNS)
    bad = [c for c in cols if c in market or any(w in c.lower() for w in MARKET_WORDS)]
    if bad:
        raise ValueError(f"game market or line columns in a feature list: {bad[:5]}")


# ---------------------------------------------------------------------------------- inputs


def hours_cut_to_tip(tip_utc: pd.Series, cut: str) -> np.ndarray:
    """Hours between the cut's latest report time and tip-off: 6 at six, 0.5 at last and conf,
    and at eve the hours from 11:59 PM ET the day before. A function of the tip time only."""
    kind = "last" if cut == "conf" else cut
    day = gamefeatures.eastern_date(tip_utc)
    cut_utc = sameday.report_cut(kind, tip_utc, day)
    return ((tip_utc - cut_utc).dt.total_seconds() / 3600.0).to_numpy()


def add_cut_inputs(frame: pd.DataFrame, cut: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["hours_cut_to_tip"] = hours_cut_to_tip(frame.tip_utc, cut).astype("float32")
    frame["five_confirmed"] = np.float32(1.0 if cut == "conf" else 0.0)
    return frame


def stack_cuts(frames: dict[str, pd.DataFrame], seasons: tuple[int, int]) -> pd.DataFrame:
    """The any-time training rows: every cut's rows of seasons seasons[0] to seasons[1], each
    stacked with its own cut inputs and its own late columns (a `cut` column says which)."""
    parts = []
    for cut, frame in frames.items():
        sel = frame[(frame.season >= seasons[0]) & (frame.season <= seasons[1])]
        parts.append(add_cut_inputs(sel, cut).assign(cut=cut))
    return pd.concat(parts, ignore_index=True)


def order_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["tip_utc", *IDS], kind="stable").reset_index(drop=True)


def feature_lists(
    kept: dict[str, list[str]], dictionary: pd.DataFrame, gd_dict: pd.DataFrame, anytime: bool
) -> dict[str, list[str]]:
    """Per model: the frozen kept list without any late feature, then every rebuilt late feature
    and every new candidate (and, for the any-time designs, the two cut inputs)."""
    late = set(sameday.late_names(dictionary))
    rebuilt = gd_dict.loc[gd_dict.source == "rebuilt", "name"].tolist()
    new = gd_dict.loc[gd_dict.source == "new", "name"].tolist()
    extra = STACK_INPUTS if anytime else []
    out = {}
    for model in MODELS:
        base = [c for c in kept[model] if c not in late]
        out[model] = list(dict.fromkeys([*base, *rebuilt, *new, *extra]))
        assert_clean_features(out[model], dictionary)
    return out


def read_lines(tidy: Path) -> pd.DataFrame:
    """The headline line rows: consensus, main, modal line, 2024-25, one row per player-game,
    market and timing (columns timing, espn_game_id, espn_player_id, stat, line)."""
    cols = ["timing", *IDS, "market", "point", "book", "line_type", "modal", "fold", "season"]
    df = pd.read_parquet(
        tidy / "pricecompare_rows.parquet",
        columns=cols,
        filters=[("season", "<=", VALIDATION), ("fold", "=", "validation")],
    )
    return headline_lines(check_frame(df, "pricecompare_rows"))


def headline_lines(df: pd.DataFrame) -> pd.DataFrame:
    h = df[(df.book == "consensus") & (df.line_type == "main") & df.modal.astype(bool)]
    h = h.rename(columns={"market": "stat", "point": "line"})[["timing", *IDS, "stat", "line"]]
    if h.duplicated(["timing", *IDS, "stat"]).any():
        raise AssertionError("more than one headline line per player-game, market and timing")
    return h.reset_index(drop=True)


def attach_line(rows: pd.DataFrame, lines: pd.DataFrame, timing: str) -> pd.DataFrame:
    """Rows (long) with the line at one timing, blank where there is none; no row is added."""
    one = lines[lines.timing == timing][[*IDS, "stat", "line"]]
    out = rows.merge(one, on=[*IDS, "stat"], how="left", validate="many_to_one")
    if len(out) != len(rows):
        raise AssertionError("the line join changed the number of rows")
    return out


# ---------------------------------------------------------------------------------- source


class Source:
    """The tables a fit reads: the dictionaries, the frozen kept lists, tuned settings, the
    per-cut frames. Frames are built per request from exactly the columns asked for."""

    def __init__(
        self, tidy: Path, out_dir: Path, smoke: bool = False, sameday_dir: Path | None = None
    ):
        self.tidy, self.out, self.smoke = Path(tidy), Path(out_dir), smoke
        self.sameday = Path(sameday_dir) if sameday_dir else Path("data/sameday")  # read only
        self.dictionary = pd.read_parquet(self.tidy / "features_wide_dictionary.parquet")
        self.gd_dict = pd.read_csv(self.out / "gameday_dictionary.csv")
        self.kept = statmodel.load_kept(self.tidy, self.dictionary)
        statmodel.load_tuned(self.tidy / "tuned_settings.json")
        if smoke:  # few trees: plumbing, not accuracy
            statmodel.BOOSTED["max_iter"] = SMOKE_ITER
            for entry in statmodel.TUNED.values():
                if "max_iter" in entry:
                    entry["max_iter"] = min(entry["max_iter"], SMOKE_ITER)
        self.group_of = dict(zip(self.dictionary.name, self.dictionary.group, strict=True))
        self.group_of.update(zip(self.gd_dict.name, self.gd_dict.group, strict=True))
        self.group_of.update({c: "cut inputs" for c in STACK_INPUTS})
        self._wide, self._wide_key = None, None
        self.params_old = None

    def lists(self, design: str, cut: str | None = None, pruned: bool = False) -> dict:
        kind = DESIGNS[design][0]
        if not pruned:
            return feature_lists(self.kept, self.dictionary, self.gd_dict, kind == "anytime")
        key = "anytime" if kind == "anytime" else cut
        out = {}
        for model in MODELS:
            path = self.out / f"kept_{design}_{key}_{model}.txt"
            out[model] = path.read_text().split()
            assert_clean_features(out[model], self.dictionary)
        return out

    def frame(self, cut: str, columns: list[str]) -> pd.DataFrame:
        """Every player-game at one cut: keys, targets and the requested columns. Late columns
        come from features_<cut>.parquet, the rest from features_wide (season <= 2025 in the read
        and again in memory). Rows sorted by tip, game, player."""
        gd_names = set(self.gd_dict.name)
        want_gd = [c for c in columns if c in gd_names]
        want_wide = [c for c in columns if c not in gd_names and c not in STACK_INPUTS]
        gd = pd.read_parquet(
            self.out / f"features_{cut}.parquet",
            columns=[*IDS, "season", "tip_utc", "team", "season_type", *want_gd],
            filters=[("season", "<=", VALIDATION)],
        )
        gd = check_frame(gd, f"features_{cut}")
        ids = list(gd.espn_game_id.unique()) if self.smoke else None
        wide = self.wide_read([*IDS, "player_name", "opponent", *TARGETS, *want_wide], ids)
        # the season column of the wide read is its guard's; the cut table's is the one kept
        out = gd.merge(wide.drop(columns="season"), on=IDS, how="inner", validate="one_to_one")
        if len(out) != len(gd):
            raise AssertionError(f"{cut}: {len(gd) - len(out)} rows of the cut table not in wide")
        if not self.smoke:
            # a full run: the cut table must hold every player-game features_wide has for the
            # seasons it covers, or a fit would train and score on a silently smaller table
            covered = wide.season.isin(set(gd.season.unique()))
            if int(covered.sum()) != len(gd) or sorted(gd.season.unique()) != ALL_SEASONS:
                raise AssertionError(
                    f"features_{cut}.parquet: {len(gd):,} rows, seasons"
                    f" {sorted(gd.season.unique())}; features_wide has {int(covered.sum()):,}"
                    f" rows in those seasons and the fits need {ALL_SEASONS}"
                )
        for c in [*want_gd, *want_wide]:
            if out[c].dtype == "float64":
                out[c] = out[c].astype("float32")
        out = add_cut_inputs(out, cut)
        return order_rows(check_frame(out, f"frame {cut}"))

    def wide_read(self, columns: list[str], ids: list | None) -> pd.DataFrame:
        """features_wide columns, read once and reused by the next cut (the four frames of an
        any-time fit ask for the same columns)."""
        key = (tuple(columns), None if ids is None else len(ids))
        if self._wide_key != key:
            self._wide, self._wide_key = None, None  # free the old read first
            self._wide, self._wide_key = read_wide(self.tidy, columns, ids), key
        return self._wide

    def drop_wide(self) -> None:
        """Let the cached features_wide read go (before a large fit)."""
        self._wide, self._wide_key = None, None

    def old_params(self):
        if self.params_old is None:
            wf = sameday.read_walk(self.tidy, "walkforward.parquet")
            self.params_old = simulate.fit_params(wf)
        return self.params_old


def read_wide(tidy: Path, columns: list[str], game_ids: list | None = None) -> pd.DataFrame:
    """features_wide columns cut at season 2025 in the read and in memory (as
    sameday.read_features), with the `season` column they were cut on; game_ids limits a smoke
    read to the smoke games."""
    columns = list(dict.fromkeys([*columns, "season"]))
    if game_ids is None:
        return sameday.read_features(Path(tidy), columns)
    df = pd.read_parquet(
        Path(tidy) / "features_wide.parquet",
        columns=columns,
        filters=[("season", "<=", VALIDATION), ("espn_game_id", "in", game_ids)],
    )
    df = df[df.season <= VALIDATION].reset_index(drop=True)
    sameday.assert_no_test_rows(df, "features_wide")
    return df


# ---------------------------------------------------------------------------------- fit, predict


def stop_rows(rows: pd.DataFrame, share: float, seed: int = 42) -> np.ndarray:
    """True for the rows of a random `share` of the player-games (every copy of a player-game
    together). The early-stopping check rows of a stacked fit."""
    key = rows.espn_game_id.astype(str) + "|" + rows.espn_player_id.astype(str)
    codes, uniq = pd.factorize(key, sort=True)
    held = np.random.default_rng(seed).uniform(size=len(uniq)) < share
    return held[codes]


def fit_stacked(name: str, train: pd.DataFrame, cols: list[str], tuned: bool = True):
    """importance.fit_model for stacked any-time rows. Same settings, target and weights; the
    only difference is which rows check early stopping. A stacked table holds each player-game
    once per cut with the same result, so sklearn's own random tenth of ROWS would put copies of
    one player-game on both sides and the check would stop too late. Here a tenth of the
    PLAYER-GAMES is held out whole (seed 42)."""
    model = statmodel.boosted(name=name) if tuned else statmodel.boosted()
    rows, weight = train, None
    if name.startswith("rate_"):
        stat = name.removeprefix("rate_")
        rows = train[train.minutes >= MIN_RATE_MINUTES]
        y = (rows[stat] / rows.minutes * 36).to_numpy(float)
        weight = rows.minutes.to_numpy(float)
    else:
        y = rows[name].to_numpy(float)
    x = rows[cols].to_numpy(dtype="float32")
    share = model.validation_fraction
    if model.early_stopping is not True or not share:
        return model.fit(x, y, sample_weight=weight)
    held = stop_rows(rows, float(share))
    if not held.any() or held.all():
        return model.fit(x, y, sample_weight=weight)
    return model.fit(
        x[~held],
        y[~held],
        sample_weight=None if weight is None else weight[~held],
        X_val=x[held],
        y_val=y[held],
        sample_weight_val=None if weight is None else weight[held],
    )


def fit_one(name: str, train: pd.DataFrame, cols: list[str], tuned: bool, stacked: bool):
    if stacked:
        return fit_stacked(name, train, cols, tuned)
    return importance.fit_model(name, train, cols, tuned=tuned)


def usable_columns(name: str, train: pd.DataFrame, cols: list[str]) -> list[str]:
    """The columns of a list with at least one value in the rows the model is fitted on."""
    fit_rows = train[train.minutes >= MIN_RATE_MINUTES] if name != "minutes" else train
    return [c for c in cols if fit_rows[c].notna().any()]


def fit_models(
    train: pd.DataFrame, lists: dict[str, list[str]], tuned: bool = True, stacked: bool = False
) -> dict:
    """The five models at the tuned settings (as sameday.fit_models, with these lists).
    stacked=True (any-time designs): early stopping is checked on whole player-games."""
    models = {}
    for name in MODELS:
        cols = usable_columns(name, train, lists[name])
        models[name] = (fit_one(name, train, cols, tuned, stacked), cols)
        trees = getattr(models[name][0], "n_iter_", None)
        print(
            f"  fitted {name}: {len(cols)} features, {len(train):,} rows, {trees} trees",
            flush=True,
        )
    return models


class StackedPruner(prune.Pruner):
    """prune.Pruner for stacked any-time rows: each trial fit checks early stopping on whole
    player-games (fit_stacked), at the same fixed settings."""

    def fit(self, cols: list[str]):
        model = fit_stacked(self.name, self.train, cols, tuned=False)
        x = self.valid[cols].to_numpy(dtype="float32")
        return model, x, statmodel.mae(self.y, model.predict(x) * self.scale)


def predict(models: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Keys, actuals and the walk-forward-format predictions (rate per 36 x minutes / 36)."""
    out = frame[[*PRED_KEYS, *TARGETS]].copy()
    raw = {n: m.predict(frame[cols].to_numpy(dtype="float32")) for n, (m, cols) in models.items()}
    out["pred_minutes"] = raw["minutes"]
    for stat in STATS:
        out[f"pred_rate36_{stat}"] = raw[f"rate_{stat}"]
        out[f"pred_{stat}"] = raw[f"rate_{stat}"] * raw["minutes"] / 36
    return out


def regular_2025(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame.season == VALIDATION) & (frame.season_type == 2)].reset_index(drop=True)


def walk_predict(
    frames: dict[str, pd.DataFrame], lists: dict, held: int, first: int, anytime: bool
) -> dict[str, pd.DataFrame]:
    """Season `held` at each cut in `frames`, from a fit on seasons first .. held - 1 only.
    Percut: pass one frame (its own cut). Any-time: pass every cut; one fit serves all."""
    if anytime:
        train = stack_cuts(frames, (first, held - 1))
    else:
        (only,) = frames.values()
        train = only[(only.season >= first) & (only.season < held)]
    if len(train) and int(train.season.max()) >= held:
        raise AssertionError("a walk-forward fit must not see the held season")
    models = fit_models(train, lists, stacked=anytime)
    del train
    out = {}
    for cut, frame in frames.items():
        score = frame[frame.season == held]
        part = predict(models, score)
        part.insert(len(FRAME_KEYS), "fold", "walk")
        out[cut] = part
    return out


# ---------------------------------------------------------------------------------- rows


def point_of(pred: pd.DataFrame, series: str) -> np.ndarray:
    parts = COMBOS.get(series, [series])
    cols = ["pred_minutes" if s == "minutes" else f"pred_{s}" for s in parts]
    return sum(pred[c].to_numpy(float) for c in cols)


def actual_of(pred: pd.DataFrame, series: str) -> np.ndarray:
    return pred[COMBOS.get(series, [series])].sum(axis=1).to_numpy(float)


def position(actual: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The randomised position of a count result in its 19-quantile table (as
    quantiles.quantile_report with integer=True, same seed)."""
    below, above = cdf_at(q, actual - 0.5), cdf_at(q, actual + 0.5)
    below = np.where(actual <= 0, 0.0, below)
    return below + np.random.default_rng(SEED).uniform(size=len(actual)) * (above - below)


def rows_long(pred: pd.DataFrame, q: dict[str, np.ndarray], version: str, method: str):
    day = gamefeatures.eastern_date(pred.tip_utc).to_numpy()
    parts = []
    for s in SERIES:
        actual = actual_of(pred, s)
        parts.append(
            pd.DataFrame(
                {
                    "version": version,
                    "range_method": method,
                    "espn_game_id": pred.espn_game_id.to_numpy(),
                    "espn_player_id": pred.espn_player_id.to_numpy(),
                    "game_date": day,
                    "stat": s,
                    "actual": actual,
                    "point": point_of(pred, s),
                    "q10": q[s][:, Q10],
                    "q50": q[s][:, Q50],
                    "q90": q[s][:, Q90],
                    "pos": position(actual, q[s]),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def write_version(
    out: Path, version: str, pred: pd.DataFrame, params, draws: int, method: str, suffix: str = ""
) -> pd.DataFrame:
    q = simulate.simulate(params, pred.reset_index(drop=True), draws, True)
    rows = rows_long(pred.reset_index(drop=True), q, version, method)
    write_parquet(rows, out / f"rows_{version}{suffix}.parquet")
    return rows


def brief(rows: pd.DataFrame) -> str:
    g = rows[rows.stat.isin(["minutes", "pts"])]
    miss = (g.actual - g.point).abs().groupby(g.stat).mean()
    return ", ".join(f"{k} {v:.3f}" for k, v in miss.items())


# ---------------------------------------------------------------------------------- command: fit


def cut_list(design: str, cuts: list[str] | None) -> list[str]:
    return list(cuts) if cuts else list(CUTS)


def run_fit(src: Source, design: str, cuts: list[str] | None, force: bool, draws: int) -> None:
    kind, first = DESIGNS[design]
    lists = src.lists(design)
    cols = sorted({c for v in lists.values() for c in v})
    want = cut_list(design, cuts)
    todo = [c for c in want if force or not (src.out / f"rows_{design}_{c}.parquet").exists()]
    if not todo:
        print(f"{design}: row files exist for {want}; use --force to refit", flush=True)
        return
    params = src.old_params()
    if kind == "percut":
        for cut in todo:
            with timed(f"fit {design} {cut}"):
                frame = src.frame(cut, cols)
                train = frame[(frame.season >= first) & (frame.season <= TRAIN_THROUGH)]
                models = fit_models(train, lists)
                pred = predict(models, regular_2025(frame))
                finish_fit(src, f"{design}_{cut}", pred, params, draws)
                del frame, train, models
        return
    with timed(f"fit {design} (stacked, scored at {todo})"):
        frames = {c: src.frame(c, cols) for c in CUTS}
        check_same_rows(frames)
        train = stack_cuts(frames, (first, TRAIN_THROUGH))
        # only the scored rows are needed from here on: let the four full frames go
        frames = {c: regular_2025(f) for c, f in frames.items()}
        src.drop_wide()
        models = fit_models(train, lists, stacked=True)
        del train
        for cut in todo:
            finish_fit(src, f"{design}_{cut}", predict(models, frames[cut]), params, draws)


def check_same_rows(frames: dict[str, pd.DataFrame]) -> None:
    ref = next(iter(frames.values()))
    for cut, f in frames.items():
        same = (
            len(f) == len(ref) and (f.espn_game_id.to_numpy() == ref.espn_game_id.to_numpy()).all()
        )
        same = same and (f.espn_player_id.to_numpy() == ref.espn_player_id.to_numpy()).all()
        if not same:
            raise AssertionError(f"cut {cut} does not have the same rows as the other cuts")


def step1_keys(sameday_dir: Path) -> pd.DataFrame:
    """The player-games step 1 scored (data/sameday/rows_ahead.parquet, read only)."""
    rows = pd.read_parquet(Path(sameday_dir) / "rows_ahead.parquet", columns=[*IDS, "stat"])
    return rows.loc[rows.stat == "minutes", IDS].drop_duplicates().reset_index(drop=True)


def check_scored_rows(src: Source, keys: pd.DataFrame, what: str) -> None:
    """The scored player-games must be exactly step 1's (26,331 regular-season rows of 2024-25);
    a smoke run scores a subset of them."""
    if keys.duplicated(IDS).any():
        raise AssertionError(f"{what}: a player-game is scored twice")
    path = src.sameday / "rows_ahead.parquet"
    if not path.exists():
        if src.smoke:
            return
        raise FileNotFoundError(f"{path}: step 1's rows are needed to check the scored rows")
    ref = step1_keys(src.sameday)
    both = len(keys[IDS].merge(ref, on=IDS))
    if both != len(keys) or (not src.smoke and len(keys) != len(ref)):
        raise AssertionError(
            f"{what}: {len(keys):,} scored player-games, {both:,} of them among step 1's"
            f" {len(ref):,}; the ladder needs the same rows"
        )


def finish_fit(src: Source, version: str, pred: pd.DataFrame, params, draws: int) -> None:
    pred = check_frame(pred, f"predictions {version}")
    check_scored_rows(src, pred[IDS], version)
    write_parquet(pred, src.out / f"preds_{version}.parquet")
    rows = write_version(src.out, version, pred, params, draws, "old_settings")
    print(f"{version}: {len(pred):,} rows; mean miss {brief(rows)}", flush=True)


# ---------------------------------------------------------------------------------- winner


def read_yardstick_rows(sameday_dir: Path, name: str, keys: pd.DataFrame | None) -> pd.DataFrame:
    path = Path(sameday_dir) / f"rows_{name}.parquet"
    df = pd.read_parquet(path).rename(columns={"variant": "version", "prediction": "point"})
    df["range_method"] = "step1_old_settings"
    df["q50"] = np.nan
    df["pos"] = np.nan
    df["version"] = name
    if keys is not None:
        df = df.merge(keys[IDS].drop_duplicates(), on=IDS, how="inner")
    return df


def choose_winner(table: pd.DataFrame) -> pd.DataFrame:
    """Per design: the average over the four cuts of (mean miss / the ahead model's mean miss),
    averaged over minutes and points. Lowest first. A design with a missing cut is not ranked."""
    per = table.groupby("design").agg(
        cuts=("cut", "nunique"), ratio=("ratio", "mean"),
        ratio_minutes=("ratio_minutes", "mean"), ratio_pts=("ratio_pts", "mean"),
    )  # fmt: skip
    per["ranked"] = per.cuts == len(CUTS)
    return per.sort_values(["ranked", "ratio"], ascending=[False, True]).reset_index()


def run_winner(src: Source) -> None:
    ahead = pd.read_parquet(src.sameday / "rows_ahead.parquet")
    ahead = ahead[ahead.stat.isin(["minutes", "pts"])]
    rows = []
    for design in DESIGNS:
        for cut in CUTS:
            path = src.out / f"preds_{design}_{cut}.parquet"
            if not path.exists():
                continue
            pred = check_frame(pd.read_parquet(path), str(path))
            check_scored_rows(src, pred[IDS], str(path))
            rec = {"design": design, "cut": cut, "n": len(pred)}
            for stat in ("minutes", "pts"):
                a = ahead[ahead.stat == stat].merge(pred[IDS], on=IDS, how="inner")
                col = "pred_minutes" if stat == "minutes" else "pred_pts"
                m = pred.merge(a[[*IDS]], on=IDS, how="inner")
                if len(m) != len(pred) or len(a) != len(pred):
                    raise AssertionError(f"{path}: the ahead rows do not cover the scored rows")
                ours = float((m[stat] - m[col]).abs().mean())
                theirs = float((a.actual - a.prediction).abs().mean())
                rec[f"miss_{stat}"], rec[f"ahead_miss_{stat}"] = ours, theirs
                rec[f"ratio_{stat}"] = ours / theirs
            rec["ratio"] = (rec["ratio_minutes"] + rec["ratio_pts"]) / 2
            rows.append(rec)
    if not rows:
        raise FileNotFoundError("no preds_<design>_<cut>.parquet files: run fit first")
    table = pd.DataFrame(rows)
    ranking = choose_winner(table)
    write_csv(table, src.out / "winner_by_cut.csv")
    write_csv(ranking, src.out / "winner.csv")
    best = ranking[ranking.ranked]
    pick = best.design.iloc[0] if len(best) else None
    note = (
        "A development choice on 2024-25, the season the kept lists were chosen on. Ratio = mean"
        " miss / the ahead model's mean miss on the same rows, averaged over the four cuts, then"
        " over minutes and points."
    )
    write_text(json.dumps({"winner": pick, "note": note}, indent=1) + "\n", src.out / "winner.json")
    print(table.round(4).to_string(index=False))
    print("\n" + ranking.round(4).to_string(index=False))
    print(f"\nwinner: {pick}. {note}", flush=True)


def winner_design(out: Path) -> str:
    pick = json.loads((out / "winner.json").read_text())["winner"]
    if not pick:
        raise ValueError("winner.json names no design (a design lacks a cut): run winner first")
    return pick


# ---------------------------------------------------------------------------------- command: prune


def valid_and_train(src: Source, design: str, cut: str | None, cols: list[str]):
    kind, first = DESIGNS[design]
    if kind == "percut":
        frame = src.frame(cut, cols)
        return frame[(frame.season >= first) & (frame.season <= TRAIN_THROUGH)], regular_2025(frame)
    frames = {c: src.frame(c, cols) for c in CUTS}
    check_same_rows(frames)
    src.drop_wide()
    train = stack_cuts(frames, (first, TRAIN_THROUGH))
    valid = pd.concat(
        [regular_2025(f).assign(cut=c) for c, f in frames.items()],
        ignore_index=True,
    )
    return train, valid


def prune_paths(src: Source, design: str, key: str, name: str) -> tuple[Path, Path]:
    """(rounds, removed) of one model's prune: one pair of files per model, so a run that stops
    part way keeps the models it finished."""
    work = src.out / "work"
    return (
        work / f"prune_rounds_{design}_{key}_{name}.parquet",
        work / f"prune_removed_{design}_{key}_{name}.parquet",
    )


def run_prune(
    src: Source, design: str, cut: str | None, models: list[str], draws: int, force: bool = False
) -> None:
    """prune.Pruner on one design (a percut design: one cut), model by model. A model whose
    rounds file exists is not pruned again unless --force. The rounds are judged on 2024-25, the
    season the refit is then scored on, so the pruned scores are optimistic."""
    kind, _ = DESIGNS[design]
    stacked = kind == "anytime"
    key = "anytime" if stacked else cut
    if key is None:
        raise ValueError("prune a percut design one cut at a time: --cut")
    full = src.lists(design)
    cols = sorted({c for v in full.values() for c in v})
    with timed(f"prune {design} {key}: read"):
        train, valid = valid_and_train(src, design, cut, cols)
        check_frame(train, "prune train")
        check_frame(valid, "prune validation")
    # a column blank in every fitted row cannot be binned: left out before pruning starts
    lists = {m: usable_columns(m, train, full[m]) for m in MODELS}
    names = pd.DataFrame({"name": cols, "group": [src.group_of[c] for c in cols]})
    todo = [m for m in models if force or not prune_paths(src, design, key, m)[0].exists()]
    skipped = [m for m in models if m not in todo]
    if skipped:
        print(f"already pruned (use --force to redo): {skipped}", flush=True)
    if todo:
        t0 = time.time()
        full_minutes = fit_one("minutes", train, lists["minutes"], False, stacked)
        one = time.time() - t0
        n_fits = 25 * len(todo)
        print(
            f"one fit of the minutes model on {len(train):,} rows takes {one:.0f} s; a prune"
            f" is about {n_fits} fits plus permutation importance: roughly"
            f" {one * n_fits * 1.5 / 60:.0f} minutes for {len(todo)} models",
            flush=True,
        )
        minutes_pred = full_minutes.predict(valid[lists["minutes"]].to_numpy(dtype="float32"))
        del full_minutes
        maker = StackedPruner if stacked else prune.Pruner
        for name in todo:
            with timed(f"prune {design} {key} {name}"):
                pr = maker(name, train, valid, names, minutes_pred, 0.0)
                pr.run(lists[name])
                r_path, m_path = prune_paths(src, design, key, name)
                write_parquet(pd.DataFrame(pr.removed, columns=REMOVED_COLS), m_path)
                write_parquet(pd.DataFrame(pr.rounds), r_path)  # last: it marks the model done
    done = [m for m in MODELS if prune_paths(src, design, key, m)[0].exists()]
    rounds = pd.concat(
        [pd.read_parquet(prune_paths(src, design, key, m)[0]) for m in done], ignore_index=True
    )
    removed = pd.concat(
        [pd.read_parquet(prune_paths(src, design, key, m)[1]) for m in done], ignore_index=True
    )
    write_parquet(rounds, src.out / f"prune_rounds_{design}_{key}.parquet")
    write_parquet(removed, src.out / f"prune_removed_{design}_{key}.parquet")
    picked, dropped = {}, []
    for name in MODELS:
        kept, chosen, miss, smallest = lists[name], 0, np.nan, lists[name]
        if name in done and (rounds.model == name).any():
            sel = prune.choose(rounds[rounds.model == name], removed, lists[name])
            kept, chosen, miss, smallest = sel[name]
        picked[name] = kept  # a model not pruned yet keeps its full list
        write_text("\n".join(kept) + "\n", src.out / f"kept_{design}_{key}_{name}.txt")
        write_text("\n".join(smallest) + "\n", src.out / f"kept_{design}_{key}_{name}_smallest.txt")
        for c in full[name]:
            dropped.append(
                {
                    "model": name,
                    "name": c,
                    "group": src.group_of[c],
                    "kept": c in set(kept),
                    "pruned": name in done,
                    "blank_in_training": c not in set(lists[name]),
                }
            )
        state = f"round {chosen}, miss {miss:.4f}" if name in done else "not pruned yet"
        print(f"{name}: {len(kept)} of {len(full[name])} kept ({state})", flush=True)
    table = pd.DataFrame(dropped)
    write_csv(table, src.out / f"prune_dropped_{design}_{key}.csv")
    print(table.groupby(["model", "group"]).kept.agg(["sum", "count"]).to_string(), flush=True)
    # refit on the kept lists (tuned settings) and score beside the unpruned version
    params = src.old_params()
    with timed(f"refit pruned {design} {key}"):
        models_fit = fit_models(train, picked, stacked=stacked)
        del train
        if not stacked:
            finish_fit(src, f"{design}_{cut}_pruned", predict(models_fit, valid), params, draws)
        else:
            for c in CUTS:
                sub = valid[valid.cut == c].reset_index(drop=True)
                finish_fit(src, f"{design}_{c}_pruned", predict(models_fit, sub), params, draws)


# ---------------------------------------------------------------------------------- walk, ranges


def versions_of(design: str, cuts: list[str] | None, pruned: bool) -> list[str]:
    return [f"{design}_{c}{'_pruned' if pruned else ''}" for c in cut_list(design, cuts)]


def walk_path(src: Source, design: str, cut: str, pruned: bool) -> Path:
    return src.out / f"walk_{design}_{cut}{'_pruned' if pruned else ''}.parquet"


def walk_part_path(src: Source, design: str, cut: str, pruned: bool, held: int) -> Path:
    """One held season of one cut: written as soon as its fit is done, so a run that stops part
    way keeps the seasons it finished."""
    tag = "_pruned" if pruned else ""
    return src.out / "work" / f"walk_{design}_{cut}{tag}_{held}.parquet"


def run_walk(src: Source, design: str, cuts: list[str] | None, pruned: bool, force: bool) -> None:
    """Walk-forward predictions for seasons 2021 to 2024 (2022 to 2024 for a four-season
    design): season S from a fit on seasons before S only, same lists and settings. A held
    season whose piece exists is not fitted again unless --force (after a change of the kept
    lists, use --force)."""
    kind, first = DESIGNS[design]
    want = cut_list(design, cuts)
    held_all = [s for s in range(max(WALK_FIRST, first + 1), TRAIN_THROUGH + 1)]
    todo = [c for c in want if force or not walk_path(src, design, c, pruned).exists()]
    if not todo:
        print("walk files exist; use --force", flush=True)
        return

    def have(cut: str, held: int) -> bool:
        return not force and walk_part_path(src, design, cut, pruned, held).exists()

    if kind == "percut":
        for cut in todo:
            lists = src.lists(design, cut, pruned)
            cols = sorted({c for v in lists.values() for c in v})
            frame = None
            for s in held_all:
                if have(cut, s):
                    print(f"  walk {design} {cut} {s}: piece exists", flush=True)
                    continue
                with timed(f"walk {design} {cut} {s}{' pruned' if pruned else ''}"):
                    if frame is None:
                        frame = src.frame(cut, cols)
                        frame = frame[frame.season <= TRAIN_THROUGH]  # 2024-25 is never needed
                    part = walk_predict({cut: frame}, lists, s, first, False)[cut]
                    write_parquet(
                        check_frame(part, "walk"), walk_part_path(src, design, cut, pruned, s)
                    )
            del frame
            save_walk(src, design, cut, pruned, held_all)
        return
    lists = src.lists(design, None, pruned)
    cols = sorted({c for v in lists.values() for c in v})
    frames = None
    for s in held_all:
        if all(have(c, s) for c in CUTS):
            print(f"  walk {design} {s}: pieces exist", flush=True)
            continue
        with timed(f"walk {design} (stacked) {s}{' pruned' if pruned else ''}"):
            if frames is None:
                frames = {c: src.frame(c, cols) for c in CUTS}
                check_same_rows(frames)
                src.drop_wide()
                frames = {c: f[f.season <= TRAIN_THROUGH] for c, f in frames.items()}
            res = walk_predict(frames, lists, s, first, True)
            for c in CUTS:
                write_parquet(
                    check_frame(res[c], "walk"), walk_part_path(src, design, c, pruned, s)
                )
    for c in todo:
        save_walk(src, design, c, pruned, held_all)


def save_walk(src: Source, design: str, cut: str, pruned: bool, held_all: list[int]) -> None:
    parts = [pd.read_parquet(walk_part_path(src, design, cut, pruned, s)) for s in held_all]
    wf = check_frame(pd.concat(parts, ignore_index=True), "walk")
    if sorted(wf.season.unique()) != held_all or int(wf.season.max()) > TRAIN_THROUGH:
        raise AssertionError(f"walk {design} {cut}: seasons {sorted(wf.season.unique())}")
    write_parquet(wf, walk_path(src, design, cut, pruned))
    print(f"  walk {design} {cut}: {len(wf):,} rows, seasons {sorted(wf.season.unique())}")


def run_ranges(src: Source, design: str, cuts: list[str] | None, pruned: bool, draws: int) -> None:
    for cut, version in zip(cut_list(design, cuts), versions_of(design, cuts, pruned), strict=True):
        wf = check_frame(pd.read_parquet(walk_path(src, design, cut, pruned)), "walk")
        pred = check_frame(pd.read_parquet(src.out / f"preds_{version}.parquet"), "predictions")
        check_scored_rows(src, pred[IDS], version)
        with timed(f"ranges {version}"):
            method = "walk_settings"
            try:
                params = simulate.fit_params(wf, folds=("walk",))
            except IndexError:
                if not src.smoke:
                    raise
                # smoke only: a few hundred trees-worth of rows leave a minute bin empty
                print("  smoke: walk rows too thin for fit_params; old settings used", flush=True)
                params, method = src.old_params(), "walk_settings_smoke_fallback_old"
            rows = write_version(src.out, version, pred, params, draws, method, suffix="_wf")
        print(f"{version} (walk-forward settings): mean miss {brief(rows)}", flush=True)


# ---------------------------------------------------------------------------------- the ladder


def series_metrics(g: pd.DataFrame) -> dict:
    """Every outcome score of the ladder, from the columns of a row file for one series."""
    a, p = g.actual.to_numpy(float), g.point.to_numpy(float)
    err = p - a
    q10, q50, q90 = (g[c].to_numpy(float) for c in ("q10", "q50", "q90"))

    def pin(q, tau):
        d = a - q
        return np.maximum(tau * d, (tau - 1) * d)

    out = {
        "n": len(g),
        "mean_miss": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "lean": float(err.mean()),
        "pinball_10_90": float(((pin(q10, 0.1) + pin(q90, 0.9)) / 2).mean()),
        "pinball": float(((pin(q10, 0.1) + pin(q50, 0.5) + pin(q90, 0.9)) / 3).mean()),
        "inside_closed": float(((a >= q10) & (a <= q90)).mean()),
    }
    pos = g.pos.to_numpy(float)
    out["inside_10_90"] = (
        float(((pos >= 0.1) & (pos < 0.9)).mean()) if np.isfinite(pos).all() else np.nan
    )
    out["below_10"] = float((pos < 0.1).mean()) if np.isfinite(pos).all() else np.nan
    return out


def half_point(p: np.ndarray) -> np.ndarray:
    """Our point in the line's form: the half-point number just above its floor (24.3 -> 24.5)."""
    return np.floor(p) + 0.5


def line_metrics(g: pd.DataFrame) -> dict:
    """Our miss and the line's miss on the rows that have a line (g has a `line` column)."""
    has = g[g.line.notna()]
    if not len(has):
        return {"n": 0, "ours": np.nan, "ours_half": np.nan, "line": np.nan, "pct": np.nan,
                "pct_half": np.nan}  # fmt: skip
    a, p, line = (has[c].to_numpy(float) for c in ("actual", "point", "line"))
    ours, line_miss = np.abs(a - p).mean(), np.abs(a - line).mean()
    half = np.abs(a - half_point(p)).mean()
    return {
        "n": len(has), "ours": float(ours), "ours_half": float(half), "line": float(line_miss),
        "pct": float((ours / line_miss - 1) * 100), "pct_half": float((half / line_miss - 1) * 100),
    }  # fmt: skip


def version_info(version: str) -> tuple[str, str | None, str]:
    """(family, cut, label) of a version name."""
    if version in YARDSTICKS:
        return YARDSTICKS[version]
    names = "|".join(DESIGNS)
    m = re.match(rf"^({names})_(eve|six|last|conf)(_pruned)?$", version)
    if not m:
        return "other", None, version
    design, cut, pruned = m.groups()
    label = f"refitted {design}, cut {cut}" + (", pruned" if pruned else "")
    return "tip-off model refitted on game-day inputs", cut, label


def gap_recovered(
    rows: dict[str, pd.DataFrame], ahead: str, tipoff: str, boot: int, seed: int = 42
) -> pd.DataFrame:
    """The share of the ahead-to-tip-off gap each version recovers, on mean miss and on mean
    squared error, with a bootstrap interval over game dates (as catalog Part Q). `rows` is keyed
    by version name; the two yardsticks are named by `ahead` and `tipoff`."""
    rng = np.random.default_rng(seed)
    out = []
    for stat in SERIES:
        sel = {
            k: v[v.stat == stat].sort_values(IDS).reset_index(drop=True) for k, v in rows.items()
        }
        ref = sel[ahead]
        for k, v in sel.items():
            if not (v[IDS].to_numpy() == ref[IDS].to_numpy()).all():
                raise AssertionError(f"{k}: rows are not in the same order as the ahead rows")
        uniq, inv = np.unique(ref.game_date.to_numpy(), return_inverse=True)
        counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=boot)
        counts = counts.astype(float)
        n_day = np.bincount(inv, minlength=len(uniq)).astype(float)
        for metric, f in (("mean miss", np.abs), ("squared error", np.square)):
            day = {
                k: np.bincount(inv, weights=f(v.point.to_numpy(float) - v.actual.to_numpy(float)),
                               minlength=len(uniq))
                for k, v in sel.items()
            }  # fmt: skip
            full = {k: s.sum() / n_day.sum() for k, s in day.items()}
            gap_boot = (counts @ day[ahead] - counts @ day[tipoff]) / (counts @ n_day)
            for k in sel:
                if k in (ahead, tipoff):
                    continue
                gap = full[ahead] - full[tipoff]
                share = (full[ahead] - full[k]) / gap if gap else np.nan
                num = (counts @ day[ahead] - counts @ day[k]) / (counts @ n_day)
                dist = np.where(gap_boot != 0, num / np.where(gap_boot != 0, gap_boot, 1), np.nan)
                lo, hi = np.nanquantile(dist, [0.025, 0.975])
                out.append(
                    {"version": k, "series": stat, "metric": metric, "share_recovered": share,
                     "lo": lo, "hi": hi, "ahead": full[ahead], "tipoff": full[tipoff],
                     "version_level": full[k]}
                )  # fmt: skip
    return pd.DataFrame(out)


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(
                "" if pd.isna(v) else f"{v:.{digits}f}" if isinstance(v, float) else str(v)
            )
        body.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(body) + "\n"


def collect_rows(src: Source) -> dict[str, pd.DataFrame]:
    """Every version's long rows, keyed by `version|range_method`, all on one row universe: in a
    full run exactly step 1's player-games (the 26,331 regular-season rows of 2024-25)."""
    new = {}
    for path in sorted(src.out.glob("rows_*.parquet")):
        df = pd.read_parquet(path)[ROW_COLS]
        if pd.to_datetime(df.game_date).max() >= LAST_DAY_NAIVE:
            raise ValueError(f"{path}: rows after 2025-06-30 (test seasons) are not allowed")
        if df.version.nunique() != 1:
            raise AssertionError(f"{path}: more than one version in a row file")
        for method, part in df.groupby("range_method"):
            if part.duplicated([*IDS, "stat"]).any():
                raise AssertionError(f"{path}: a player-game and series appears twice")
            new[f"{df.version.iloc[0]}|{method}"] = part.reset_index(drop=True)
    if not new:
        raise FileNotFoundError("no rows_<version>.parquet files in " + str(src.out))
    keys = next(iter(new.values()))[IDS].drop_duplicates()
    check_scored_rows(src, keys, "the ladder's rows")
    for name, df in new.items():
        got = df[IDS].drop_duplicates()
        if len(got) != len(keys) or len(got.merge(keys, on=IDS)) != len(keys):
            raise AssertionError(f"{name} is not on the same player-games as the others")
    yard = {}
    for name in YARDSTICKS:
        if (src.sameday / f"rows_{name}.parquet").exists():
            df = read_yardstick_rows(src.sameday, name, keys)
            if df[IDS].drop_duplicates().shape[0] != len(keys):
                raise AssertionError(f"step 1 rows {name} do not cover the ladder's player-games")
            if df.duplicated([*IDS, "stat"]).any():
                raise AssertionError(f"step 1 rows {name}: a player-game and series appears twice")
            yard[f"{name}|step1_old_settings"] = df[ROW_COLS]
    return {**yard, **new}


def published_inside(src: Source) -> dict:
    """Step 1's published share inside 10-90 (data/sameday/scores.csv), keyed by (variant,
    series), with the row count it was scored on. Step 1's row files keep only the 10th and 90th
    points, so this number cannot be recomputed from them."""
    path = src.sameday / "scores.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    table = table[table.row_set == "regular"].drop_duplicates(["variant", "series"], keep="last")
    return {(r.variant, r.series): (float(r.inside_10_90), int(r.n)) for r in table.itertuples()}


def run_ladder(src: Source, boot: int) -> None:
    rows = collect_rows(src)
    lines = read_lines(src.tidy)
    keys = next(iter(rows.values()))[IDS]
    lines = lines.merge(keys.drop_duplicates(), on=IDS, how="inner")
    published = published_inside(src)
    table = []
    for name, df in rows.items():
        version, method = name.split("|")
        family, cut, label = version_info(version)
        paired = PAIRED_LINE.get(cut) if cut else YARDSTICK_LINE.get(version)
        for stat in SERIES:
            g = df[df.stat == stat]
            rec = {"version": version, "label": label, "family": family, "cut": cut,
                   "range_method": method, "series": stat}  # fmt: skip
            rec.update(series_metrics(g))
            rec["inside_source"] = "row_file"
            if method == "step1_old_settings":
                # only when step 1 scored the same number of rows (not in a smoke run)
                inside, n = published.get((version, stat), (np.nan, -1))
                rec["inside_source"] = "step1_scores_csv" if n == len(g) else "not available"
                rec["inside_10_90"] = inside if n == len(g) else np.nan
            by_timing = {t: line_metrics(attach_line(g, lines, t)) for t in TIMINGS}
            rec["paired_timing"] = paired
            blank = line_metrics(g.assign(line=np.nan))
            for k, v in (by_timing[paired] if paired else blank).items():
                rec[f"paired_{k}"] = v
            for t in ("close", "open", "morning"):  # every version against every timing
                for k, v in by_timing[t].items():
                    rec[f"{t}_{k}"] = v
            table.append(rec)
    ladder = pd.DataFrame(table)
    order = {f: i for i, f in enumerate(["yardstick", "step 1 stand-in", "step 1 bound"])}
    cut_order = {c: i for i, c in enumerate(CUTS)}
    ladder = ladder.assign(
        _f=ladder.family.map(order).fillna(9), _c=ladder.cut.map(cut_order).fillna(-1)
    )
    ladder = ladder.sort_values(["_f", "_c", "version", "range_method"], kind="stable").drop(
        columns=["_f", "_c"]
    )
    ladder = ladder.sort_values("series", kind="stable", key=lambda c: c.map(SERIES.index))
    write_csv(ladder, src.out / "ladder.csv")
    gap = pd.DataFrame()
    ahead_key, tip_key = "ahead|step1_old_settings", "true|step1_old_settings"
    if ahead_key in rows and tip_key in rows:
        gap = gap_recovered(rows, ahead_key, tip_key, boot)
        gap[["version", "range_method"]] = gap.version.str.split("|", expand=True)
        write_csv(gap, src.out / "ladder_gap.csv")
    write_text(render_ladder(ladder, gap), src.out / "ladder.md")
    print(f"ladder: {len(ladder)} rows, {ladder.version.nunique()} versions", flush=True)


LADDER_KEY = """## Key (read this before quoting a number)

Versions (the `label` column):
- `ahead model`: the day-ahead model, no late groups. `ahead model + absence correction`: the same
  with the absence correction of catalog F8.
- `tip-off model on after-the-fact inputs`: the frozen tip-off model fed what the box score says
  (who started, who was out). A bound, not a forecast anyone could make before tip.
- `step 1: ...`: the frozen tip-off model on stand-in inputs from the injury report (catalog Part
  Q). "stand-in five" is "started his team's last game and is not listed out"; "true five (bound)"
  gives it the real starting five. `step 1: last report, stand-in five, morning line` is the same
  forecast as the plain last-report row, scored against the morning line by step 1.
- `refitted <design>, cut <cut>`: the tip-off model refitted on game-day inputs. Designs:
  `percut_six6` one fit per cut on 2018-19 to 2023-24 (the winner), `percut_four` one fit per cut on
  the four seasons with reports, `anytime_six6` and `anytime_four` one fit for all cuts. `, pruned`
  is the same with a shorter feature list.
- Cuts: `eve` the last report printed the evening before, `six` the last report 6+ hours before
  tip, `last` the last report 30+ minutes before tip, `conf` the last report plus the confirmed
  five (the true starting five is known).

`range_method` (how the 10th, 50th and 90th points were made from the point):
- `step1_old_settings`: step 1's published rows. Their share inside 10-90 is step 1's own number
  and the 50th point is missing, so `pinball` is blank there and `pinball_10_90` is the common
  column.
- `old_settings`: the range settings fitted for the frozen models (`walkforward.parquet`).
- `walk_settings`: range settings fitted on the refit's own walk-forward predictions of 2020-21 to
  2023-24. Only the winner (`percut_six6`) has them.
- The winner appears twice at every cut, once as `old_settings` and once as `walk_settings`:
  `percut_six6_eve`, `percut_six6_six`, `percut_six6_last`, `percut_six6_conf`, and the same four
  with `_pruned`. The two rows have the same point, so the same mean miss, RMSE and lean. Only
  the range columns (`pinball`, `pinball_10_90`, `inside_10_90`) differ. Quote the
  `walk_settings` row for ranges.

Line columns:
- Each cut is paired with the line nearest it in time: `eve` with the open, `six` with the morning
  line, `last` and `conf` with the close. The ahead model is paired with the open and the tip-off
  model on after-the-fact inputs with the close. `paired_timing` says which.
- Our report is usually printed after the line it is paired with (evening report after the open on
  75% of rows, six-hour after the morning line on 92%, last after the close on 99%), so the paired
  comparison flatters us a little, most at six hours.
- Line rows are only rows with a consensus line (a player with a posted prop), not all 26,331
  player-games. `paired_n` and `close_n` differ by timing, so percents cannot be compared down a
  column; compare versions on the same `close_n` columns.
- The line is a yardstick, never an input.

"""


def render_ladder(ladder: pd.DataFrame, gap: pd.DataFrame) -> str:
    text = [
        "# The ladder: the tip-off model refitted on game-day inputs\n",
        "\n" + LADDER_KEY,
        "All versions on the same regular-season player-games of 2024-25. A development result:"
        " the kept lists were chosen on this season. Mean miss, RMSE and lean are on the point"
        " (rate x minutes / 36); pinball is the average over the 10th, 50th and 90th points"
        " (step 1 rows have no 50th point: their pinball is blank and `pinball_10_90` is the"
        " common column). Line columns: miss of our point and of the line on rows with a headline"
        " line (consensus, main, modal), percent behind (+) or ahead (-) of the line; `half` is"
        " our point put in the line's form. The line is a yardstick, never an input.\n",
    ]
    for stat in ("minutes", "pts"):
        g = ladder[ladder.series == stat].copy()
        cols = ["label", "range_method", "n", "mean_miss", "rmse", "pinball_10_90", "pinball",
                "inside_10_90", "lean"]  # fmt: skip
        text.append(f"\n## {stat}: against outcomes\n\n" + md_table(g[cols]))
        if stat == "pts":
            cols = ["label", "paired_timing", "paired_n", "paired_ours", "paired_line",
                    "paired_pct", "paired_pct_half", "close_n", "close_ours", "close_line",
                    "close_pct", "close_pct_half"]  # fmt: skip
            text.append("\n## pts: against the line at the paired timing and the closing line\n\n")
            text.append(md_table(g[cols]))
    if len(gap):
        g = gap[gap.series.isin(["minutes", "pts"])]
        text.append("\n## Share of the ahead-to-tip-off gap recovered (95% over game dates)\n\n")
        text.append(md_table(g[["version", "series", "metric", "share_recovered", "lo", "hi"]]))
    return "".join(text)


# ---------------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["fit", "winner", "prune", "walk", "ranges", "ladder"])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--sameday-dir", type=Path, default=Path("data/sameday"), help="read only")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--design", choices=list(DESIGNS), default=None, help="default: the winner")
    ap.add_argument("--cut", nargs="+", choices=list(CUTS), default=None)
    ap.add_argument("--pruned", action="store_true", help="walk and ranges: the pruned lists")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, help="for prune")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="data/gameday/smoke, few trees and draws")
    args = ap.parse_args(argv)
    out = args.out_dir or Path("data/gameday/smoke" if args.smoke else "data/gameday")
    guard_path(out)
    draws = args.draws or (200 if args.smoke else 2000)
    boot = args.bootstrap or (100 if args.smoke else BOOTSTRAP)
    src = Source(args.tidy_dir, out, args.smoke, args.sameday_dir)
    design = args.design
    if args.command == "fit" and design is None:
        ap.error("fit needs --design")
    if args.command in ("prune", "walk", "ranges") and design is None:
        design = winner_design(out)
        print(f"design: the winner, {design}", flush=True)
    if args.command == "fit":
        run_fit(src, design, args.cut, args.force, draws)
    elif args.command == "winner":
        run_winner(src)
    elif args.command == "prune":
        cut = args.cut[0] if args.cut else None
        run_prune(src, design, cut, args.models, draws, args.force)
    elif args.command == "walk":
        run_walk(src, design, args.cut, args.pruned, args.force)
    elif args.command == "ranges":
        run_ranges(src, design, args.cut, args.pruned, draws)
    else:
        with timed("ladder"):
            run_ladder(src, boot)
    print_timings()
    print(f"peak memory {peak_gb():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
