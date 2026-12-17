"""Entry point: python -m nbaprops.ingamemodel [--tidy-dir data/tidy_long]

In-game stat models (work plan steps 1 and 2): baselines and boosted trees that predict the
rest of a game from what has happened so far, at every checkpoint (game minutes 6, 12, ...,
42 of ingame_checkpoints.parquet), for pts, reb, ast, fg3m and minutes. Final = so far + rest.

    uv run --group model python -m nbaprops.ingamemodel --tidy-dir data/tidy_long
    uv run --group model python -m nbaprops.ingamemodel --tidy-dir data/tidy_long --tip-off

Splits (season labels are end years, 2025 = 2024-25). Test seasons are never read: the
parquet read filters season <= 2025. Train through 2024, validate on 2025. The train games are
cut by game (never by row) into fit 80%, early-stopping 10% and calibration 10% with seed 42;
all checkpoints of a game share one part. Rows kept: season_type 2 and 3, not game
401838140, players with stint time. Everything is scored on the same rows: 2025, with a
pre-game prediction and a usual (10-game average, 5 games needed).

Pre-game predictions come only from data/tidy_long/walkforward_ahead.parquet (default: the
ahead model, no night-of-game inputs) or, with --tip-off, walkforward.parquet: predictions
from models that had not seen the game. Those exist for 2021-2025 only.

--dev (catalog T4): the same recipe one season earlier, train through 2022-23 (pre-game
predictions of 2020-21 to 2022-23 from walkforward_ahead.parquet) and score 2023-24, reading
nothing after 2023-24; outputs go to data/ingame_dev/ as *_dev.parquet. Defaults unchanged.

Models (all give 19 quantiles, 0.05 to 0.95, the grid of nbaprops.torchmodel):
  linear     the D8 straight line, per checkpoint: rest of game on usual, stat so far and
             minutes so far (minutes: usual minutes and minutes so far). "Usual" is the mean
             of the player's previous 10 games (5 needed), D8's definition, computed here
             from the player's earlier rows of the checkpoint table only. Fitted per
             checkpoint and target on all non-calibration train games of 2019-2024 that have
             a usual (not only regulars, as D8 did; a regulars-only reproduction of D8's
             points figures is printed). It does not use the pre-game prediction.
  pregame    stat so far + pre-game prediction x share of the game left, share = (48 -
             checkpoint) / 48 (48-minute game, overtime ignored). For minutes the same rule:
             minutes so far + predicted minutes x share left (no look at whether he has
             already used his minutes). Nothing is fitted, only the range.
  boosted    HistGradientBoostingRegressor, poisson loss (as the repo's boosted()), one model
             per target for the rest-of-game amount, all checkpoints pooled, checkpoint as a
             feature. Trained on 2021-2024 fit games (rows with a pre-game prediction).
             The number of trees is picked on the early-stopping games (grouped by game).

Ranges: from out-of-sample misses, not quantile loss. Each model's middle estimate is the
rest-of-game amount; the misses (actual rest minus middle) on the calibration games, which no
model fitted on, give 19 residual quantiles per checkpoint and per fifth of the predicted
rest amount (fewer if fifths tie; a cell under 200 rows falls back to its checkpoint). The
quantiles of the final total are so far + max(0, middle + residual quantile), made
non-decreasing. Why: one fit per target instead of 19, the same ranges method for the baselines
and the trees (so the table compares middles and ranges on equal terms), and widths that
depend on the size of the prediction. Widths are never fitted on 2025.

Inputs of the trees (INPUT_GROUPS): so far (stats so far), last stretch (last_*), fouls (pf,
last_pf), margin (margin, absolute margin), floor time (minutes on the floor so far, share
of the game, started, on_floor), pre-game (predictions of minutes and of each stat, and each
times the share left), and the checkpoint. Nothing named rest_ or final_ is an input.

Importance: permutation by group on 2025, per target. A group's columns are shuffled
together across the rows of the same checkpoint (so the checkpoint itself is never shuffled),
3 repeats, seed 42; importance is the rise in average miss of the final total, as a % of the
unshuffled miss.

Writes <tidy-dir>/ingame_predictions.parquet (2025 rows: keys, checkpoint, actual finals,
so far, and for each model and target <model>__<target>__mid and __q05 ... __q95, all as
FINAL totals), ingame_scores.parquet (long: model, target, checkpoint, n, miss, median_miss,
pinball, cover80, cover80_random; checkpoint 0 = all checkpoints) and ingame_importance.parquet.
cover80 is the share of finals with q10 <= final <= q90 (inclusive); it is misleading for
continuous quantiles on counts. median_miss (miss of the 50% quantile) and cover80_random
(randomised position) are the columns to compare models on. The sequence network can be
added as another model name in the same layout.

Expected (written 2026-12-03, before the first real run). Averages are for all players with
minutes, so a little lower than the D8 figures for regulars. Average miss of final points,
boosted trees: about 4.2 at 6 minutes, 3.7 at 12, 3.2 at 18, 2.7 at 24, 2.1 at 30, 1.6 at
36, 1.1 at 42; the D8-style line about 5 to 8% worse at 6 and 12 minutes and 1 to 3% worse at
24 and later; the pre-game x share-left rule worse than the line at every checkpoint after
6 minutes (it ignores the pace of the night). Trees beat the line at every checkpoint, by
the most at 6 and 12 minutes. Pre-game points miss on the same rows about 4.4; minutes about
4.4 before the game, about 3.4 at 6 and about 1.0 at 42. Rebounds, assists and threes follow
points in shape, with smaller misses (reb about 1.8 to 0.4, ast about 1.3 to 0.3, fg3m about
0.9 to 0.25). Share inside the 10%-90% range: 78% to 82% for every model, checkpoint and
target. Importance: for minutes at 18 and later, fouls, floor time and margin lead (a
foul-troubled player or a blowout cuts minutes); at 6 and 12 minutes the pre-game group
leads; for the four stats, the pre-game group leads at early checkpoints, and so far and
floor time lead late.

Observed (2026-12-03, ahead pre-game predictions, 192,605 validation rows = 27,515 player-games
x 7 checkpoints; trees chosen up to the 1500 cap: minutes 1482, pts 1099, reb 1297, ast 981,
fg3m 609). Final minutes means the stint total (min + rest_min) in fit, ranges and scoring;
box-score minutes are whole numbers and differ from it by 0.26 minutes on average. Average miss
of final points, line / pre-game rule / trees: 4.444 / 4.291 / 4.267 at 6; 4.047 / 3.958 /
3.912 at 12; 3.680 / 3.627 / 3.520 at 18; 3.220 / 3.212 / 3.115 at 24; 2.905 / 2.899 / 2.723
at 30; 2.378 / 2.380 / 2.201 at 36; 1.628 / 1.616 / 1.338 at 42. The pre-game prediction alone
misses 4.533 (points), 4.719 (minutes, against box minutes), 1.881, 1.318, 0.893 (reb, ast,
fg3m). A regulars-only D8 reproduction gives 5.45, 4.64, 3.70, 2.65 against D8's 5.41, 4.60,
3.68, 2.63. Trees beat the line at every checkpoint for every target; their gain on points is
4.0%, 3.3%, 4.3%, 3.3%, 6.3%, 7.4%, 17.8% at 6 to 42, and on minutes 9.9%, 8.2%, 13.0%, 7.3%,
17.2%, 16.4%, 42.4%. Share inside the 10%-90% range: 78.5% to 83.3% for the four stats (every
model, checkpoint and stat; the extremes are trees on points at 18 and trees on threes at
42), and 80.3% to 82.1% for minutes. Importance (rise in miss when shuffled): at 6 minutes the
pre-game group leads every target (minutes 76%, points 60%); by 42 floor time leads for
minutes (80%) and the stats (points 17%), then margin (minutes 39%, points 9%); fouls move
nothing beyond 0.5%.

Against expectation: the direction held (trees beat the line everywhere) but the size did
not. Trees' points misses are higher than guessed from 12 minutes on (3.91, 3.52, 3.12, 2.72,
2.20, 1.34 against 3.7, 3.2, 2.7, 2.1, 1.6, 1.1), because the rows are all players and the
pre-game miss is 4.53, not 4.4. The gain is smallest at 6 to 24 minutes and largest at 42
(17.8% points, 42% minutes), the opposite of the guess "most at 6 and 12": the line cannot
see who is on the floor or the margin, which decide the last six minutes (a reading of the
importance table, not a tested claim). The pre-game x share-left rule was NOT worse than the
line: better at 6 to 18 minutes on every stat and level from 24 on (except minutes, where
the line is 4% better at 24 and 2% at 30 and 36), because the line ignores the pre-game
prediction. Foul trouble did not matter: the fouls group is under 0.5% for every target
(floor time and margin lead for minutes late, as guessed). An earlier run scored minutes
against box-score minutes while fitting on stint minutes and showed 66% coverage for trees
at 42; that was the rounding of box minutes against narrow late ranges, not a weakness of the
ranges: scored on the quantity they are fitted on, minutes coverage is 80% to 82%.

Known limits: (1) on_floor, min and last_min come from the reconstructed stints; ESPN does
not log between-period changes, so who starts periods 2 to 4 is worked out from that whole
period's plays, and rare gaps (3 to 4 period starts a season from 2021) are filled from box
minutes; a live use must take them from the live feed. (2) The pre-game predictions are out of
sample for the fitted weights, but the pruned feature lists behind them were chosen on 2025,
so they are slightly flattered on the validation season (same for line-free rule and trees).
(3) The calibration games are a random 10% of the train games, not a later period, so the
ranges carry no allowance for drift between seasons; 2025 coverage is close to 80%.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

from nbaprops.ingame import CHECKPOINT_MINUTES
from nbaprops.statmodel import boosted

SEED = 42
TRAIN_THROUGH = 2024
VALIDATION = 2025
MAX_SEASON = 2025  # nothing after the validation season is read
FIRST_PREGAME_SEASON = 2021
GAME_MINUTES = 48
BAD_GAMES = ["401838140"]
SEASON_TYPES = [2, 3]
USUAL_WINDOW, USUAL_MIN = 10, 5
REGULAR_MINUTES = 20
QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]  # 5%, 10%, ... 95% (as torchmodel)
Q_NAMES = [f"q{int(round(t * 100)):02d}" for t in QUANTILES]
STATS = ["pts", "reb", "ast", "fg3m"]
TARGETS = ["minutes", *STATS]
KEYS = ["espn_game_id", "espn_player_id"]
MAX_ITER = 1500
MIN_CELL = 200
N_BINS = 5
REPEATS = 3
SPLIT_SHARES = (0.8, 0.1, 0.1)  # fit, early stopping, calibration
MODELS = ["linear", "pregame", "boosted"]
PREGAME_FILES = {False: "walkforward_ahead.parquet", True: "walkforward.parquet"}
DEV_TRAIN_THROUGH, DEV_VALIDATION = 2023, 2024  # --dev: train through 2022-23, score 2023-24
DEV_OUT_DIR = "data/ingame_dev"

SO_FAR = ["pts", "reb", "oreb", "dreb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta",
          "tov", "stl", "blk"]  # fmt: skip
LAST = ["last_min", "last_pts", "last_reb", "last_ast", "last_fg3m", "last_fga", "last_fta",
        "last_tov"]  # fmt: skip
PRE = ["pred_minutes", *[f"pred_{s}" for s in STATS]]
PRE_LEFT = [f"left_{c}" for c in PRE]
INPUT_GROUPS = {
    "so far": SO_FAR,
    "last stretch": LAST,
    "fouls": ["pf", "last_pf"],
    "margin": ["margin", "abs_margin"],
    "floor time": ["min", "floor_share", "started", "on_floor"],
    "pre-game": [*PRE, *PRE_LEFT],
    "checkpoint": ["checkpoint"],
}
FEATURES = [c for cols in INPUT_GROUPS.values() for c in cols]
RAW_COLUMNS = [
    "espn_game_id", "espn_player_id", "player_name", "team", "season", "season_type",
    "tip_utc", "checkpoint", "started", "on_floor", "margin", "min", "pf", *SO_FAR, *LAST,
    "last_pf", "rest_min", *[f"rest_{s}" for s in STATS], "final_min",
    *[f"final_{s}" for s in STATS],
]  # fmt: skip


def so_far_name(target: str) -> str:
    return "min" if target == "minutes" else target


def final_name(target: str) -> str:
    return "final_min" if target == "minutes" else f"final_{target}"


def rest_name(target: str) -> str:
    return "rest_min" if target == "minutes" else f"rest_{target}"


def pred_name(target: str) -> str:
    return "pred_minutes" if target == "minutes" else f"pred_{target}"


def usual_name(target: str) -> str:
    return "usual_minutes" if target == "minutes" else f"usual_{target}"


# ---------------------------------------------------------------------------------------
# Loading


def set_dev_fold() -> None:
    """Switch this module (and nbaprops.ingameseq, which reads these names) to the dev fold:
    fit on seasons through 2022-23, score 2023-24, and read nothing from 2024-25 on. Changes
    the module constants in place, so every use (splits, early stopping, calibration games,
    scored rows, the parquet read filters) follows. The defaults are untouched unless this is
    called."""
    global TRAIN_THROUGH, VALIDATION, MAX_SEASON
    TRAIN_THROUGH, VALIDATION, MAX_SEASON = DEV_TRAIN_THROUGH, DEV_VALIDATION, DEV_VALIDATION


def output_names(dev: bool, tip_off: bool = False) -> str:
    """File-name suffix of the outputs: _dev for the dev fold, _tipoff for the tip-off model."""
    return ("_dev" if dev else "") + ("_tipoff" if tip_off else "")


def load_checkpoints(tidy: Path) -> pd.DataFrame:
    """The checkpoint table, test seasons dropped in the read itself, bad rows removed."""
    d = pd.read_parquet(
        tidy / "ingame_checkpoints.parquet",
        columns=RAW_COLUMNS,
        filters=[("season", "<=", MAX_SEASON)],
    )
    return clean(d)


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Season types 2 and 3, not the junk game, players with some stint time."""
    d = d[d.season_type.isin(SEASON_TYPES) & ~d.espn_game_id.isin(BAD_GAMES)]
    d = d[d.season <= MAX_SEASON]
    d = d[(d["min"] + d.rest_min) > 0]  # stint minutes over the whole game
    d = d.assign(final_min_box=d["final_min"])  # box-score minutes (whole numbers), reference only
    # One definition of final minutes for fit, ranges and scoring: the stint total, so that
    # final = so far + rest holds exactly for minutes as it does for the stats.
    d["final_min"] = d["min"] + d.rest_min
    return d.reset_index(drop=True)


def add_usual(d: pd.DataFrame) -> pd.DataFrame:
    """Add usual_<stat> and usual_minutes: the player's mean over his previous 10 games.

    Computed from final totals of EARLIER games only (shifted by one game within player, in
    tip-off order), so tonight's own result is never in it. 5 previous games are needed.
    Usual minutes are stint minutes (final_min as defined in clean)."""
    one = d[d.checkpoint == d.checkpoint.min()][
        [*KEYS, "tip_utc", "final_min", *[f"final_{s}" for s in STATS]]
    ]
    one = one.sort_values(["espn_player_id", "tip_utc", "espn_game_id"], kind="stable")
    out = one[KEYS].copy()
    for target in TARGETS:
        col = final_name(target)
        out[usual_name(target)] = one.groupby("espn_player_id")[col].transform(
            lambda s: s.shift(1).rolling(USUAL_WINDOW, min_periods=USUAL_MIN).mean()
        )
    return d.merge(out, on=KEYS, how="left")


def add_pregame(d: pd.DataFrame, tidy: Path, tip_off: bool) -> pd.DataFrame:
    """Left-merge the walk-forward pre-game predictions (2021-2025; NaN before)."""
    path = tidy / PREGAME_FILES[tip_off]
    w = pd.read_parquet(path, columns=[*KEYS, *PRE], filters=[("season", "<=", MAX_SEASON)])
    return d.merge(w, on=KEYS, how="left")


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    """The tree inputs from checkpoint-time columns only. Never reads rest_ or final_."""
    x = pd.DataFrame(index=d.index)
    share_left = (GAME_MINUTES - d["checkpoint"].to_numpy(float)) / GAME_MINUTES
    for col in [*SO_FAR, *LAST, "pf", "last_pf", "margin", "min", "checkpoint", *PRE]:
        x[col] = d[col].astype("float32")
    x["abs_margin"] = d["margin"].abs().astype("float32")
    x["floor_share"] = (d["min"] / d["checkpoint"]).astype("float32")
    x["started"] = d["started"].astype("float32")
    x["on_floor"] = d["on_floor"].astype("float32")
    for col in PRE:
        x[f"left_{col}"] = (d[col] * share_left).astype("float32")
    return x[FEATURES]


# ---------------------------------------------------------------------------------------
# Split


def split_games(games, seed: int = SEED, shares=SPLIT_SHARES) -> pd.Series:
    """Part of each game: 'fit', 'stop' or 'calib', drawn by game with a fixed seed."""
    ids = np.array(sorted(set(games)))
    order = np.random.default_rng(seed).permutation(len(ids))
    n_fit, n_stop = int(len(ids) * shares[0]), int(len(ids) * shares[1])
    part = np.empty(len(ids), dtype=object)
    part[order[:n_fit]] = "fit"
    part[order[n_fit : n_fit + n_stop]] = "stop"
    part[order[n_fit + n_stop :]] = "calib"
    return pd.Series(part, index=ids)


# ---------------------------------------------------------------------------------------
# Models that give a middle estimate of the rest-of-game amount


def line_features(d: pd.DataFrame, target: str) -> np.ndarray:
    so = d[so_far_name(target)].to_numpy(float)
    cols = [d[usual_name(target)].to_numpy(float), so]
    if target != "minutes":
        cols.append(d["min"].to_numpy(float))
    return np.column_stack(cols)


def fit_line(train: pd.DataFrame, target: str) -> np.ndarray:
    """Least-squares fit of the rest amount on (usual, so far, minutes so far)."""
    x = np.column_stack([np.ones(len(train)), line_features(train, target)])
    return np.linalg.lstsq(x, train[rest_name(target)].to_numpy(float), rcond=None)[0]


def predict_line(coef: np.ndarray, d: pd.DataFrame, target: str) -> np.ndarray:
    x = np.column_stack([np.ones(len(d)), line_features(d, target)])
    return np.clip(x @ coef, 0.0, None)


def predict_pregame(d: pd.DataFrame, target: str) -> np.ndarray:
    share_left = (GAME_MINUTES - d["checkpoint"].to_numpy(float)) / GAME_MINUTES
    return d[pred_name(target)].to_numpy(float) * share_left


def best_trees(model, x: np.ndarray, y: np.ndarray) -> int:
    """Number of trees with the lowest poisson deviance on the early-stopping rows."""
    best, best_dev = 1, np.inf
    for i, p in enumerate(model.staged_predict(x), 1):
        dev = mean_poisson_deviance(y, np.clip(p, 1e-6, None))
        if dev < best_dev:
            best, best_dev = i, dev
    return best


def truncate(model, n: int) -> None:
    """Keep the first n trees (private attributes of HistGradientBoostingRegressor)."""
    model._predictors = model._predictors[:n]  # n_iter_ is computed from this list


def fit_trees(train_x, train_y, stop_x, stop_y):
    """Poisson boosted trees, trees counted on the early-stopping games, then trimmed."""
    model = boosted("poisson")
    model.set_params(early_stopping=False, max_iter=MAX_ITER)
    model.fit(train_x, train_y)
    n = best_trees(model, stop_x, stop_y)
    check = None
    for i, p in enumerate(model.staged_predict(stop_x[:2000]), 1):
        if i == n:
            check = p
            break
    truncate(model, n)
    assert np.allclose(model.predict(stop_x[:2000]), check), "tree trimming changed predictions"
    return model


def predict_trees(model, x: np.ndarray) -> np.ndarray:
    return np.clip(model.predict(x), 0.0, None)


# ---------------------------------------------------------------------------------------
# Ranges


def fit_ranges(
    checkpoint: np.ndarray, mid: np.ndarray, rest: np.ndarray, min_cell: int = MIN_CELL
) -> dict:
    """Residual quantiles of (actual rest - middle) per checkpoint and fifth of the middle.

    Fitted on rows the model did not fit. Returns {checkpoint: (edges, table, pooled)}
    where table[k] is the 19 quantiles for bin k, or the checkpoint's pooled quantiles when
    the bin has fewer than min_cell rows."""
    out = {}
    resid = rest - mid
    for c in np.unique(checkpoint):
        m = checkpoint == c
        pooled = np.quantile(resid[m], QUANTILES)
        edges = np.unique(np.quantile(mid[m], np.linspace(0, 1, N_BINS + 1)[1:-1]))
        bins = np.searchsorted(edges, mid[m], side="right")
        table = []
        for k in range(len(edges) + 1):
            r = resid[m][bins == k]
            table.append(np.quantile(r, QUANTILES) if len(r) >= min_cell else pooled)
        out[int(c)] = (edges, np.array(table), pooled)
    return out


def apply_ranges(ranges: dict, checkpoint: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """(rows, 19) quantiles of the REST amount: max(0, middle + residual), non-decreasing."""
    q = np.zeros((len(mid), len(QUANTILES)))
    for c in np.unique(checkpoint):
        edges, table, _ = ranges[int(c)]
        m = checkpoint == c
        bins = np.searchsorted(edges, mid[m], side="right")
        q[m] = table[bins] + mid[m][:, None]
    return np.maximum.accumulate(np.clip(q, 0.0, None), axis=1)


# ---------------------------------------------------------------------------------------
# Scoring


def pinball(actual: np.ndarray, quantiles: np.ndarray) -> float:
    """Pinball loss averaged over rows and the 19 quantiles (as torchmodel.pinball_np)."""
    diff = np.asarray(actual, float)[:, None] - quantiles
    taus = np.array(QUANTILES)[None, :]
    return float(np.maximum(taus * diff, (taus - 1) * diff).mean())


def cdf_at(quantiles: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(result <= x) read off the 19 quantiles by straight lines between them (as
    torchmodel.cdf_at, copied so this module needs no torch). The outer 5% tails get knots
    one neighbouring spacing beyond the 5% and 95% points; tied quantiles are a jump."""
    q = np.asarray(quantiles, float)
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], QUANTILES, [1.0]])
    x = np.asarray(x, float)
    idx = np.clip((knots <= x[:, None]).sum(axis=1), 1, len(levels) - 1)
    rows = np.arange(len(x))
    lo_v, hi_v = knots[rows, idx - 1], knots[rows, idx]
    width = hi_v - lo_v
    frac = np.where(width > 0, (x - lo_v) / np.where(width > 0, width, 1.0), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    return levels[idx - 1] + frac * (levels[idx] - levels[idx - 1])


def cover80_random(actual, quantiles, integer: bool, seed: int = SEED) -> float:
    """Share of results inside the 10%-90% range with a randomised position, so models with
    continuous quantiles and models with tied ones are scored alike (as torchmodel's
    quantile_report). A count y takes the stretch of the cdf from y - 0.5 to y + 0.5 and lands
    at a random place in it; a decimal result lands at its cdf value."""
    y = np.asarray(actual, float)
    if integer:
        below, above = cdf_at(quantiles, y - 0.5), cdf_at(quantiles, y + 0.5)
        below = np.where(y <= 0, 0.0, below)
        pos = below + np.random.default_rng(seed).uniform(size=len(y)) * (above - below)
    else:
        pos = cdf_at(quantiles, y)
    return float(((pos >= 0.1) & (pos < 0.9)).mean())


def score_rows(actual, mid, quantiles, integer: bool = False) -> dict:
    """miss: of the model's own middle (mean for line and trees, median for the network, so
    not like for like). median_miss: of the 50% quantile, the same footing for every model.
    cover80: inclusive share inside q10..q90 (misleading for continuous quantiles on counts).
    cover80_random: randomised position, the one to compare across models."""
    lo, hi = quantiles[:, QUANTILES.index(0.1)], quantiles[:, QUANTILES.index(0.9)]
    return {
        "n": len(actual),
        "miss": float(np.abs(actual - mid).mean()),
        "median_miss": float(np.abs(actual - quantiles[:, QUANTILES.index(0.5)]).mean()),
        "pinball": pinball(actual, quantiles),
        "cover80": float(((actual >= lo) & (actual <= hi)).mean()),
        "cover80_random": cover80_random(actual, quantiles, integer),
    }


def score_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Long score table from the predictions frame (columns <model>__<target>__mid / qNN)."""
    rows = []
    for model in sorted({c.split("__")[0] for c in pred if "__mid" in c}):
        for target in TARGETS:
            actual = pred[final_name(target)].to_numpy(float)
            mid = pred[f"{model}__{target}__mid"].to_numpy(float)
            q = pred[[f"{model}__{target}__{n}" for n in Q_NAMES]].to_numpy(float)
            for c in [0, *CHECKPOINT_MINUTES]:
                m = np.ones(len(pred), bool) if c == 0 else (pred.checkpoint == c).to_numpy()
                rows.append(
                    {"model": model, "target": target, "checkpoint": c}
                    | score_rows(actual[m], mid[m], q[m], target in STATS)
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# The run


def prediction_columns(model: str, target: str, d: pd.DataFrame, mid, rest_q) -> dict:
    so = d[so_far_name(target)].to_numpy(float)
    cols = {f"{model}__{target}__mid": (so + mid).astype("float32")}
    for j, name in enumerate(Q_NAMES):
        cols[f"{model}__{target}__{name}"] = (so + rest_q[:, j]).astype("float32")
    return cols


def run_models(d: pd.DataFrame, parts: pd.Series, verbose: bool = True):
    """Fit everything on the train games; return predictions for the validation rows."""
    d = d.assign(part=d.espn_game_id.map(parts))
    train = d[d.season <= TRAIN_THROUGH]
    valid = d[(d.season == VALIDATION) & d.pred_minutes.notna() & d.usual_minutes.notna()]
    has_pre = train.pred_minutes.notna()
    has_usual = train.usual_minutes.notna()
    calib = train[(train.part == "calib") & has_pre & has_usual]
    line_train = train[(train.part != "calib") & has_usual]
    tree_train = train[(train.part == "fit") & has_pre]
    tree_stop = train[(train.part == "stop") & has_pre]
    if verbose:
        print(
            f"rows: line fit {len(line_train):,}, trees fit {len(tree_train):,}, trees stop "
            f"{len(tree_stop):,}, calibration {len(calib):,}, validation {len(valid):,}",
            flush=True,
        )
    x_fit, x_stop = make_features(tree_train), make_features(tree_stop)
    x_cal, x_val = make_features(calib), make_features(valid)
    out = {
        "valid": valid,
        "columns": {},
        "models": {},
        "calib": calib,
        "x_val": x_val,
    }
    cal_cp, val_cp = calib.checkpoint.to_numpy(), valid.checkpoint.to_numpy()
    for target in TARGETS:
        cal_rest = calib[rest_name(target)].to_numpy(float)
        mids = {}
        # linear: one fit per checkpoint
        mid_cal, mid_val = np.zeros(len(calib)), np.zeros(len(valid))
        for c in CHECKPOINT_MINUTES:
            coef = fit_line(line_train[line_train.checkpoint == c], target)
            mid_cal[cal_cp == c] = predict_line(coef, calib[calib.checkpoint == c], target)
            mid_val[val_cp == c] = predict_line(coef, valid[valid.checkpoint == c], target)
        mids["linear"] = (mid_cal, mid_val)
        mids["pregame"] = (predict_pregame(calib, target), predict_pregame(valid, target))
        # boosted trees
        if verbose:
            print(f"fitting boosted trees for {target} ...", flush=True)
        model = fit_trees(
            x_fit.to_numpy(np.float32),
            tree_train[rest_name(target)].to_numpy(float),
            x_stop.to_numpy(np.float32),
            tree_stop[rest_name(target)].to_numpy(float),
        )
        out["models"][target] = model
        if verbose:
            print(f"  {target}: {model.n_iter_} trees", flush=True)
        mids["boosted"] = (
            predict_trees(model, x_cal.to_numpy(np.float32)),
            predict_trees(model, x_val.to_numpy(np.float32)),
        )
        for name, (m_cal, m_val) in mids.items():
            ranges = fit_ranges(cal_cp, m_cal, cal_rest)
            rest_q = apply_ranges(ranges, val_cp, m_val)
            out["columns"].update(prediction_columns(name, target, valid, m_val, rest_q))
    return out


def predictions_frame(valid: pd.DataFrame, columns: dict) -> pd.DataFrame:
    keep = [*KEYS, "player_name", "team", "season", "tip_utc", "checkpoint"]
    keep += ["margin", "pf", "min", *[so_far_name(t) for t in STATS]]
    base = valid[list(dict.fromkeys(keep))].reset_index(drop=True)
    finals = valid[[final_name(t) for t in TARGETS]].reset_index(drop=True)
    pregame = valid[PRE].reset_index(drop=True)
    return pd.concat([base, finals, pregame, pd.DataFrame(columns)], axis=1)


def group_importance(models: dict, valid: pd.DataFrame, x_val: pd.DataFrame) -> pd.DataFrame:
    """Permutation importance by input group on the validation rows (see module docstring)."""
    rows = []
    checkpoint = valid.checkpoint.to_numpy()
    cp_index = {c: np.flatnonzero(checkpoint == c) for c in CHECKPOINT_MINUTES}
    for target, model in models.items():
        actual = valid[final_name(target)].to_numpy(float)
        so = valid[so_far_name(target)].to_numpy(float)
        x0 = x_val.to_numpy(np.float32)
        base_miss = np.abs(actual - (so + predict_trees(model, x0)))
        for group, cols in INPUT_GROUPS.items():
            if group == "checkpoint":
                continue  # shuffled within a checkpoint it cannot change: skipped
            idx = [FEATURES.index(c) for c in cols]
            shuffled = np.zeros((REPEATS, len(valid)))
            for r in range(REPEATS):
                rng = np.random.default_rng(SEED + r)
                x = x0.copy()
                for rows_c in cp_index.values():
                    perm = rows_c[rng.permutation(len(rows_c))]
                    x[np.ix_(rows_c, idx)] = x0[np.ix_(perm, idx)]
                shuffled[r] = np.abs(actual - (so + predict_trees(model, x)))
            shuf = shuffled.mean(axis=0)
            for c in [0, *CHECKPOINT_MINUTES]:
                m = np.ones(len(valid), bool) if c == 0 else checkpoint == c
                b, s = base_miss[m].mean(), shuf[m].mean()
                rows.append(
                    {
                        "target": target,
                        "group": group,
                        "checkpoint": c,
                        "miss_base": b,
                        "miss_shuffled": s,
                        "increase_pct": (s / b - 1) * 100,
                    }
                )
    return pd.DataFrame(rows)


def d8_reproduction(d: pd.DataFrame) -> pd.DataFrame:
    """D8's points line on regulars only (usual minutes 20+), fitted through 2024, scored 2025.

    A check on the usual and the fit, not part of the model table: D8 reports 5.41 before the
    game, 4.60 after one quarter, 3.68 at half-time, 2.63 after three quarters (its rows come
    from a different table, so the figures need not match exactly)."""
    d = d[d.usual_minutes >= REGULAR_MINUTES]
    train, test = d[d.season <= TRAIN_THROUGH], d[d.season == VALIDATION]
    rows = {}
    pre = test[test.checkpoint == CHECKPOINT_MINUTES[0]]
    rows["before the game (usual)"] = float((pre.final_pts - pre.usual_pts).abs().mean())
    for c, label in [(12, "after one quarter"), (24, "at half-time"), (36, "after three quarters")]:
        coef = fit_line(train[train.checkpoint == c], "pts")
        t = test[test.checkpoint == c]
        final = t.pts + predict_line(coef, t, "pts")
        rows[label] = float((t.final_pts - final).abs().mean())
    return pd.Series(rows, name="average miss of final points, regulars")


def pregame_reference(valid: pd.DataFrame) -> pd.DataFrame:
    """Average miss of the pre-game prediction alone, on the validation rows."""
    one = valid[valid.checkpoint == CHECKPOINT_MINUTES[0]]
    actual = {t: one[final_name(t)] for t in TARGETS} | {"minutes": one["final_min_box"]}
    return pd.Series(
        {t: float((actual[t] - one[pred_name(t)]).abs().mean()) for t in TARGETS},
        name="pre-game prediction miss",
    )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--tip-off", action="store_true", help="use walkforward.parquet (tip-off)")
    p.add_argument(
        "--dev",
        action="store_true",
        help="dev fold: train through 2022-23, score 2023-24; outputs <out-dir>/*_dev.parquet",
    )
    p.add_argument(
        "--out-dir", default=None, help="outputs (default: tidy dir; --dev: data/ingame_dev)"
    )
    p.add_argument("--sample-games", type=int, default=0, help="smoke run: N games per season")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse(argv)
    tidy = Path(args.tidy_dir)
    if args.dev:
        set_dev_fold()
    out_dir = Path(args.out_dir or (DEV_OUT_DIR if args.dev else args.tidy_dir))
    d = load_checkpoints(tidy)
    d = add_pregame(add_usual(d), tidy, args.tip_off)
    if args.sample_games:
        keep = d.drop_duplicates("espn_game_id").groupby("season").head(args.sample_games)
        d = d[d.espn_game_id.isin(keep.espn_game_id)]
    print(
        f"pre-game predictions from {PREGAME_FILES[args.tip_off]}"
        f" ({'tip-off' if args.tip_off else 'ahead'} model); seasons read: "
        f"{d.season.min()} to {d.season.max()}; rows {len(d):,}",
        flush=True,
    )
    games = d[d.season <= TRAIN_THROUGH].espn_game_id.unique()
    parts = split_games(games)
    res = run_models(d, parts)
    valid = res["valid"]
    pred = predictions_frame(valid, res["columns"])
    scores = score_table(pred)
    imp = group_importance(res["models"], valid, res["x_val"])
    pd.set_option("display.width", 200)
    print("\nD8 reproduction (points, regulars only):")
    print(d8_reproduction(d).round(2).to_string())
    print("\nPre-game prediction miss on the validation rows (before any checkpoint):")
    print(pregame_reference(valid).round(3).to_string())
    for metric in ["miss", "median_miss", "pinball", "cover80", "cover80_random"]:
        for target in TARGETS:
            t = scores[scores.target == target].pivot(
                index="checkpoint", columns="model", values=metric
            )[MODELS]
            print(f"\n{metric}, {target} (checkpoint 0 = all checkpoints):")
            print(t.round(3 if metric != "cover80" else 3).to_string())
    print("\nRows scored per checkpoint:")
    print(scores[(scores.model == "boosted") & (scores.target == "pts")][["checkpoint", "n"]]
          .to_string(index=False))  # fmt: skip
    for target in TARGETS:
        t = imp[(imp.target == target) & imp.checkpoint.isin([0, 6, 24, 42])]
        t = t.pivot(index="group", columns="checkpoint", values="increase_pct")
        print(f"\nPermutation importance, {target} (rise in miss, % of unshuffled):")
        print(t.sort_values(0, ascending=False).round(2).to_string())
    if args.sample_games:
        print("\nsmoke run: nothing written")
        return
    suffix = output_names(args.dev, args.tip_off)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out_dir / f"ingame_predictions{suffix}.parquet", index=False)
    scores.to_parquet(out_dir / f"ingame_scores{suffix}.parquet", index=False)
    imp.to_parquet(out_dir / f"ingame_importance{suffix}.parquet", index=False)
    print(f"\nwrote ingame_predictions{suffix}, ingame_scores{suffix}, ingame_importance{suffix}")


if __name__ == "__main__":
    main()
