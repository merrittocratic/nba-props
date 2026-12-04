"""Forecast table for the games of the coming week: the ahead model, two kinds of range.

    uv run --group model python -m nbaprops.forecast --tidy-dir data/tidy_long
        [--as-of DATE] [--days 7] [--tuned PATH] [--draws 2000] [--out-dir DIR] [--score]

Steps. (1) nbaprops.upcoming builds the feature rows for the scheduled games (no late groups,
no betting line). (2) The ahead model is fitted on every player-game of features_wide.parquet
played on a day BEFORE the as-of date (Eastern time): minutes, and the per-36 rate models for
pts, reb, ast and fg3m (rows of 4+ minutes, weighted by minutes), each on its own
kept_features_ahead_<model>.txt list; a stat's prediction is rate x minutes / 36 (minutes x
rate), as in nbaprops.walkforward. (3) Ranges, two ways side by side:

  cur   the current method, as simulate.baselines does it (and statmodel.final_predictions): per
        series the range shape (negative binomial, skew-normal, similar predictions) is chosen
        by log loss on a calibration season of out-of-sample predictions (fitted on its first
        half, scored on its second), then fitted on the whole calibration season and applied
        to the new predictions. Combined totals use the summed mean. Minutes (the old method
        never gave them a range) always use the "similar predictions" shape, with no log-loss
        choice: a skew-normal fit for minutes would be degenerate, and a count shape fits
        them badly at the low end.
  simA, simB  the Monte Carlo of nbaprops.simulate (A: minutes first, then negative binomial
        counts; B: A plus the copula tying the four stats), parameters from simulate.fit_params.

Out-of-sample rows. Both methods are fitted on walk-forward predictions (walkforward_ahead.parquet
-- walkforward_ahead_tuned.parquet when --tuned settings are in use and that file exists), keeping
only rows from games before the as-of day AND from seasons before the as-of season. For an as-of
date in 2024-25 that is the walk fold, seasons 2021-2024, whose models never saw the season they
predict; the calibration season is the latest of them (2024). The live run, for a date in a
season after 2025, will use every row of that file (2021-2025: the walk fold plus the 2025
validation fold, whose models were fitted through 2024) and calibrate on 2025. Rows of the
current season are not used, because the file has none (walkforward stops at 2025).
The simulation's and the range shapes' parameters therefore come from models fitted on fewer
seasons than the forecast model itself; the ranges can be a touch wide. The 2024-25 trial uses
feature lists chosen on 2024-25 (kept_features_ahead_*.txt were pruned on that season), so its
misses may be a touch flattering.

Tuned settings. --tuned PATH loads a settings file ({model: {"best_params": {...}}}) into
statmodel.TUNED and every fit uses it. With no --tuned the forecast uses
<tidy-dir>/tuned_settings_ahead.json if that file exists, else the fixed settings; the choice is
printed. The settings file is not read for ranges: the out-of-sample misses behind them come
from the walkforward file named above.

Output: <out-dir>/forecast.parquet, LONG: one row per player, game and series (minutes, pts, reb,
ast, fg3m, pts+reb, pts+reb+ast). Columns: as_of, espn_game_id, espn_player_id, player_name, team,
opponent, tip_utc, game_date, days_ahead, series, pred_mean (the model's expected value: predicted
minutes, rate x minutes / 36, or the sum for a total), then for each method m in cur, simA, simB:
m_q10, m_q25, m_q50 (the middle estimate), m_q75, m_q90 -- whole numbers, the smallest k whose
chance of k or fewer reaches the level. Also <out-dir>/forecast_inputs.parquet (one row per
player-game: pred_minutes, pred_rate36_<stat>; what a likelihood or scenario step needs) and
<out-dir>/forecast_info.json (as-of date, tuned or not, the out-of-sample file, calibration season).

Draws for later steps. `draws` and `iter_draws` return the simulation's draws for any set of rows
given predicted minutes and per-36 rates, with the minutes input replaceable (`fixed_minutes`:
one number per row, or a set of draws per row), so a likelihood (step 4) or a scenario (step 5)
can call them and keep only what it needs. `iter_draws` yields chunk by chunk and stores nothing.
The random numbers of a chunk depend on its position in the call (seed [42, first row]), the same
rule as simulate.simulate, so the same rows in the same order give identical draws.

No test season is touched: unless --allow-after-2025 is given, an as-of date after
LAST_DAY_2025 (2025-06-30, after the 2024-25 Finals) stops the run before the schedule or any
feature is built, a schedule in a season after 2025 stops it too (second guard), and the
training read is cut at season 2025. --score joins the results of the
games in the table (only allowed for seasons through 2025) and prints, per days ahead, the
average miss of the middle estimate and the share of results inside the 10%-90% and 25%-75%
ranges, for the players who played.

Expected (written before the first run, 2026-12-03; trial as-of dates 2025-01-06 and 2025-02-08,
7 days each, ahead model with the fixed settings, 2,000 draws): accuracy falls with days ahead,
but by less than the 9% the late groups cost on minutes: average miss of the middle estimate at
days ahead 4 to 7 about 1% to 5% above days 0 to 1, for every series (the features are frozen at
the as-of day and the schedule features step with the week). Overall pts miss near 4.4 and
minutes near 4.5 (the walk-forward ahead model's level), so a little above the tip-off model's 4.35.
Share inside 10%-90% close to 80% (75% to 83%) and inside 25%-75% close to 50% (45% to 55%) at
every days ahead, since the ranges are fitted without regard to days ahead. The simulation's
points range a little narrow (about 78% inside 10%-90%, as in simulate.py). The two methods'
middle estimates within 0.1 of each other for single stats. Small sample (about 300 to 400
played rows per bucket per date), so shares move by a few points from noise alone.

Observed (2026-12-03; as-of 2025-01-06 and 2025-02-08, 7 days, fixed settings, 2,000 draws, ~4.5
minutes per run through the lock; both dates pooled, weighted by rows, played rows only; 381, 192,
355, 214 and 747 rows at days ahead 0, 1, 2, 3, 4-7; cur / simB). Average miss of the middle
estimate, days ahead 0 | 1 | 2 | 3 | 4-7 (cur unless named):
  minutes 4.89 | 4.78 | 4.61 | 4.75 | 4.97
  pts 4.59 | 4.58 | 4.35 | 4.69 | 4.78 (simB 4.51 | 4.57 | 4.38 | 4.67 | 4.79)
  reb 1.99 | 2.03 | 1.77 | 2.02 | 1.90
  ast 1.25 | 1.45 | 1.24 | 1.30 | 1.31
  fg3m 0.83 | 0.86 | 0.78 | 0.89 | 0.89
  pts+reb+ast 6.13 | 5.88 | 5.59 | 5.78 | 6.23 (simB 6.07 | 5.85 | 5.60 | 5.82 | 6.24)
Share inside 10%-90% (ends included): pts 0.86 | 0.87 | 0.86 | 0.84 | 0.84 (simB 0.85 | 0.85 |
0.85 | 0.84 | 0.80); minutes 0.84 | 0.81 | 0.86 | 0.82 | 0.80. Inside 25%-75%, pts 0.59 | 0.58 |
0.63 | 0.61 | 0.56.
Against expectation: (1) the fall with days ahead is small and not steady: points and the
points+rebounds+assists total are about 4% worse at days 4-7 than at days 0-1, minutes about 3%,
rebounds, assists and threes show no fall (day 2 is best for every series; with one day of
the week per bucket and 190 to 750 rows the day-to-day noise is about as large as the trend).
(2) The ranges are wider than 80% and 50%, not narrower: inside 10%-90% is 0.84-0.87 for pts,
0.87-0.90 for reb, 0.89-0.94 for ast, 0.93-0.95 for fg3m, inside 25%-75% 0.56-0.63 for pts,
0.57-0.66 for reb and 0.67-0.81 for ast and fg3m. Part of that is the ends being included for
whole numbers (low counts: assists and threes), part is that the ranges were fitted on 2021-2024
models that had less history than this model. The simulation's points range was NOT narrow
here (0.80-0.85 inside 10%-90%). (3) cur and simB middle estimates and misses agree to about
0.1 for singles, as expected; simA equals simB for minutes by construction. The days-0 row is
no better than days 1-3 even though nothing happened between: the tip-off day is also the first
game of every team, so the buckets differ in who plays (weekday mix), not only in distance.
Note (2026-12-03, later): the cur minutes figures above were produced when the minutes range
shape was chosen by log loss among the three shapes; cur minutes now always use "similar
predictions", so those minutes figures are stale until the trial is rerun.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats

from nbaprops import simulate, statmodel, upcoming
from nbaprops.gamefeatures import eastern_date
from nbaprops.importance import fit_model
from nbaprops.statmodel import COMBOS, MIN_RATE_MINUTES, STATS, TARGETS, VALIDATION
from nbaprops.torchmodel import QUANTILES

RATE_MODELS = [f"rate_{stat}" for stat in STATS]
SERIES = ["minutes", *STATS, *COMBOS]
LEVELS = [0.10, 0.25, 0.50, 0.75, 0.90]
LEVEL_NAMES = ["q10", "q25", "q50", "q75", "q90"]
LEVEL_INDEX = [QUANTILES.index(p) for p in LEVELS]
METHODS = ["cur", "simA", "simB"]
IDS = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
OOS_KEYS = ["espn_game_id", "espn_player_id", "tip_utc", "season", *TARGETS]
TUNED_DEFAULT = "tuned_settings_ahead.json"
MINUTES_SHAPE = "similar predictions"  # the one range shape used for minutes
LAST_DAY_2025 = date(
    2025, 6, 30
)  # after the 2024-25 Finals; an as-of date past it is a test season
BUCKETS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-7", 4, 7)]


# --------------------------------------------------------------------------- the data cut


def played_before(frame: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Rows of games played on an Eastern-time day before as_of (the same cut as
    upcoming.cut_history); every game on or after the as-of day is out."""
    return frame[eastern_date(frame.tip_utc).dt.date < as_of]


def training_frame(wide_rows: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """The player-games the ahead model may be fitted on."""
    return played_before(wide_rows, as_of)


def oos_rows(walk: pd.DataFrame, as_of: date, as_of_season: int) -> pd.DataFrame:
    """Walk-forward rows usable for the ranges: games before the as-of day, seasons before the
    as-of season. Each was predicted by a model that had not seen its season."""
    out = played_before(walk, as_of)
    return out[out.season < as_of_season].reset_index(drop=True)


# --------------------------------------------------------------------------- the point model


def fit_and_predict(
    train: pd.DataFrame, rows: pd.DataFrame, kept: dict[str, list[str]], tuned: bool = False
) -> pd.DataFrame:
    """Fit minutes and the four rate models on `train`; predict `rows` (the upcoming rows).

    Returns rows' id columns plus pred_minutes, pred_rate36_<stat> and pred_<stat>."""
    out = rows[[c for c in IDS + ["as_of", "game_date", "days_ahead"] if c in rows]].copy()
    for name in ["minutes", *RATE_MODELS]:
        fit_rows = train[train.minutes >= MIN_RATE_MINUTES] if name != "minutes" else train
        cols = [c for c in kept[name] if fit_rows[c].notna().any()]
        missing = [c for c in cols if c not in rows]
        if missing:
            raise KeyError(f"upcoming rows lack features of {name}: {missing[:5]}")
        model = fit_model(name, train, cols, tuned)
        pred = model.predict(rows[cols].to_numpy(dtype="float32"))
        out["pred_minutes" if name == "minutes" else f"pred_rate36_{name[5:]}"] = pred
    for stat in STATS:
        out[f"pred_{stat}"] = out[f"pred_rate36_{stat}"] * out.pred_minutes / 36
    return out


# --------------------------------------------------------------------------- the simulation


def iter_draws(
    params: simulate.Params,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    n_draws: int = 2000,
    version: str = "B",
    fixed_minutes: np.ndarray | None = None,
    chunk: int = simulate.CHUNK,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (first row, minutes (n, N), counts (n, 4, N)) chunk by chunk; nothing is stored.

    pred_minutes (n,) and rate36 (n, 4: pts, reb, ast, fg3m) are the model's predictions.
    version "A" (stats linked only through minutes) or "B" (plus the copula).
    fixed_minutes: None draws the minutes from their range; an array (n,) sets each row's
    minutes (a scenario: "he starts and plays 34"); an array (n, N) sets every draw."""
    pm = np.asarray(pred_minutes, float)
    rate = np.asarray(rate36, float)
    fixed = None if fixed_minutes is None else np.asarray(fixed_minutes, float)
    if version not in ("A", "B"):
        raise ValueError("version must be 'A' or 'B'")
    corr = params.corr if version == "B" else None
    for start in range(0, len(pm), chunk):
        sl = slice(start, start + chunk)
        rng = np.random.default_rng([simulate.SEED, start])
        if fixed is None:
            minutes, counts = simulate.draw(params, pm[sl], rate[sl], n_draws, rng, corr)
        elif fixed.ndim == 1:
            minutes, counts = simulate.draw(
                params, pm[sl], rate[sl], n_draws, rng, corr, fixed_minutes=fixed[sl]
            )
        else:  # a set of minutes draws per row
            minutes = fixed[sl]
            counts = _counts_given_minutes(params, pm[sl], rate[sl], minutes, rng, corr)
        yield start, minutes, counts


def _counts_given_minutes(params, pm, rate, minutes, rng, corr) -> np.ndarray:
    """Counts (n, 4, N) at given per-draw minutes (n, N), by simulate.draw's rule (the same
    random numbers as draw would use with those minutes fixed)."""
    n, n_draws = minutes.shape
    rng.random((n, n_draws))  # the uniforms the minutes draw would have used
    z = rng.standard_normal((n, n_draws, len(STATS)))
    if corr is not None:
        z = z @ np.linalg.cholesky(corr).T
    u = special.ndtr(z)
    tier = simulate.tier_of(pm)
    s = simulate.surprise(minutes, pm[:, None])
    counts = np.empty((n, len(STATS), n_draws), dtype=np.int32)
    for j in range(len(STATS)):
        mu = rate[:, j][:, None] * minutes / 36 * np.exp(params.beta[j] * s)
        r, p = simulate.nb_shape(mu, params.alpha[tier, j][:, None])
        counts[:, j, :] = stats.nbinom.ppf(u[:, :, j], r, p)
    return counts


def draws(
    params: simulate.Params,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    n_draws: int = 2000,
    version: str = "B",
    fixed_minutes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """All draws for a (small) set of rows: minutes (n, N) and counts (n, 4, N). Use iter_draws
    to reduce chunk by chunk when the set is large."""
    parts = list(iter_draws(params, pred_minutes, rate36, n_draws, version, fixed_minutes))
    return np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])


def simulate_quantiles(
    params: simulate.Params, preds: pd.DataFrame, n_draws: int, version: str
) -> dict[str, np.ndarray]:
    """19 quantiles per series for every row, from iter_draws (no draws kept)."""
    rate = preds[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    parts: dict[str, list] = {k: [] for k in SERIES}
    for _, minutes, counts in iter_draws(
        params, preds.pred_minutes.to_numpy(float), rate, n_draws, version
    ):
        for k, v in simulate.summarise(minutes, counts).items():
            parts[k].append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


# --------------------------------------------------------------------------- the current method


def current_quantiles(cal: pd.DataFrame, new: pd.DataFrame) -> tuple[dict, dict]:
    """The current method's 19 quantiles per series for `new`, shape chosen and fitted on `cal`
    (a calibration season of out-of-sample predictions, as simulate.baselines does for 2025)."""
    first_half = (cal.tip_utc.rank(method="first") <= len(cal) / 2).to_numpy()
    cal_min = cal.pred_minutes.to_numpy(float)
    new_min = new.pred_minutes.to_numpy(float)
    out, chosen = {}, {}
    for name in SERIES:
        parts = COMBOS.get(name, [name])
        cal_actual = cal[parts].sum(axis=1).to_numpy(float)
        if name == "minutes":
            cal_mean, mean = cal_min, new_min
            shape = MINUTES_SHAPE  # a skew-normal fit for minutes would be degenerate
        else:
            cal_mean = sum(cal[f"pred_{p}"].to_numpy(float) for p in parts)
            mean = sum(new[f"pred_{p}"].to_numpy(float) for p in parts)
            table = statmodel.compare_shapes(cal_actual, cal_mean, cal_min, first_half)
            shape = table["log loss"].idxmin()
        chosen[name] = shape
        cdf = statmodel.range_cdf(shape, cal_actual, cal_mean, cal_min, mean, new_min, simulate.TOP)
        out[name] = simulate.cdf_quantiles(cdf)
    return out, chosen


# --------------------------------------------------------------------------- the table


def long_table(preds: pd.DataFrame, results: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """One row per player-game and series; columns pred_mean and <method>_q10 ... q90."""
    keys = [c for c in ["as_of", *IDS, "game_date", "days_ahead"] if c in preds]
    frames = []
    for series in SERIES:
        parts = COMBOS.get(series, [series])
        mean = preds.pred_minutes if series == "minutes" else sum(preds[f"pred_{p}"] for p in parts)
        f = preds[keys].reset_index(drop=True).assign(series=series, pred_mean=mean.to_numpy())
        for method in METHODS:
            q = results[method][series][:, LEVEL_INDEX]
            for i, name in enumerate(LEVEL_NAMES):
                f[f"{method}_{name}"] = q[:, i]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def make_forecast(
    wide_rows: pd.DataFrame,
    rows: pd.DataFrame,
    walk: pd.DataFrame,
    kept: dict[str, list[str]],
    as_of: date,
    n_draws: int = 2000,
    tuned: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(long forecast table, point predictions, info) for the upcoming `rows`.

    wide_rows: features_wide rows (any games; those on or after as_of are dropped here).
    walk: walkforward_ahead rows (same). Nothing from a game on or after as_of is used."""
    train = training_frame(wide_rows, as_of)
    season = int(rows.season.min())
    oos = oos_rows(walk, as_of, season)
    preds = fit_and_predict(train, rows, kept, tuned)
    params = simulate.fit_params(oos.assign(fold="walk"))
    cal_season = int(oos.season.max())
    cal = oos[oos.season == cal_season]
    results = {
        "simA": simulate_quantiles(params, preds, n_draws, "A"),
        "simB": simulate_quantiles(params, preds, n_draws, "B"),
    }
    results["cur"], chosen = current_quantiles(cal, preds)
    info = {
        "as_of": str(as_of),
        "train_rows": len(train),
        "train_last_game_day": str(eastern_date(train.tip_utc).dt.date.max()),
        "oos_rows": len(oos),
        "oos_seasons": sorted(int(s) for s in oos.season.unique()),
        "calibration_season": cal_season,
        "range_shapes": chosen,
        "draws": n_draws,
        "tuned": tuned,
    }
    return long_table(preds, results), preds, info


# --------------------------------------------------------------------------- the trial score


def bucket_of(days_ahead: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=days_ahead.index, dtype=object)
    for label, lo, hi in BUCKETS:
        out[(days_ahead >= lo) & (days_ahead <= hi)] = label
    return out


def score_forecast(fc: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Join the results (rows for players who played) and score, per series, days-ahead bucket
    and method: n, average miss of the middle estimate, share of results inside 10%-90% and
    25%-75% (ends included; results are whole numbers), share under q10 and over q90."""
    results = actual[["espn_game_id", "espn_player_id", *TARGETS]].copy()
    for name, parts in COMBOS.items():
        results[name] = results[parts].sum(axis=1)
    long = results.melt(
        id_vars=["espn_game_id", "espn_player_id"], var_name="series", value_name="actual"
    )
    m = fc.merge(long, on=["espn_game_id", "espn_player_id", "series"])
    m["bucket"] = bucket_of(m.days_ahead)
    rows = {}
    for (series, bucket), g in m.groupby(["series", "bucket"]):
        for method in METHODS:
            a = g.actual
            rows[(series, bucket, method)] = {
                "n": len(g),
                "miss": float((a - g[f"{method}_q50"]).abs().mean()),
                "in 10-90": float(((a >= g[f"{method}_q10"]) & (a <= g[f"{method}_q90"])).mean()),
                "in 25-75": float(((a >= g[f"{method}_q25"]) & (a <= g[f"{method}_q75"])).mean()),
                "under q10": float((a < g[f"{method}_q10"]).mean()),
                "over q90": float((a > g[f"{method}_q90"]).mean()),
            }
    out = pd.DataFrame(rows).T
    out.index.names = ["series", "days ahead", "method"]
    return out


def print_score(score: pd.DataFrame) -> None:
    fmt = "{:.3f}".format
    print("\n=== trial: results that then happened, players who played ===")
    for series in SERIES:
        if series not in score.index.get_level_values(0):
            continue
        part = score.loc[series]
        print(f"\n{series}")
        print(part.to_string(float_format=fmt))


# --------------------------------------------------------------------------- command line


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.forecast", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: the tidy dir")
    p.add_argument("--as-of", type=date.fromisoformat, default=None, help="default: today (ET)")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--tuned", type=Path, help=f"settings file; default <tidy-dir>/{TUNED_DEFAULT}")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--score", action="store_true", help="join results (seasons through 2025 only)")
    p.add_argument(
        "--allow-after-2025", action="store_true", help="the real run: seasons after 2025 are open"
    )
    return p.parse_args(argv)


def choose_tuned(tidy: Path, given: Path | None) -> Path | None:
    path = given if given is not None else tidy / TUNED_DEFAULT
    if given is None and not path.exists():
        return None
    return path


def choose_walk_name(tidy: Path, tuned: bool) -> str:
    """The out-of-sample file the ranges are fitted on: the tuned walk-forward file when tuned
    settings are in use and the file exists, else walkforward_ahead.parquet. Shared with
    nbaprops.scenarios so its plain columns come from the same file as the forecast."""
    if tuned and (tidy / "walkforward_ahead_tuned.parquet").exists():
        return "walkforward_ahead_tuned.parquet"
    if tuned:
        print("walkforward_ahead_tuned.parquet not found; ranges use walkforward_ahead.parquet")
    return "walkforward_ahead.parquet"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tidy = args.tidy_dir
    out_dir = args.out_dir or tidy
    as_of = args.as_of or upcoming.parse_args([]).as_of

    if as_of > LAST_DAY_2025 and not args.allow_after_2025:
        print(
            f"STOP: as-of {as_of} is after the last day of season {VALIDATION}"
            f" ({LAST_DAY_2025}); test seasons are closed. Pass --allow-after-2025 when the"
            " go-ahead is given."
        )
        return 2

    tuned_path = choose_tuned(tidy, args.tuned)
    if tuned_path is None:
        print(f"settings: fixed (no --tuned and no {tidy / TUNED_DEFAULT})")
    else:
        statmodel.load_tuned(tuned_path)
        print(f"settings: tuned, from {tuned_path}: {sorted(statmodel.TUNED)}")
    tuned = tuned_path is not None

    rows, _, schedule = upcoming.build(tidy, as_of, args.days)
    if rows.empty:
        print(f"as of {as_of}: no scheduled games in the {args.days} days; nothing written")
        return 0
    if rows.season.max() > VALIDATION and not args.allow_after_2025:
        print(
            f"STOP: the schedule is in season {rows.season.max()}, after {VALIDATION}; test"
            " seasons are closed. Pass --allow-after-2025 when the go-ahead is given."
        )
        return 2

    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    kept = statmodel.load_kept(tidy, dictionary, ahead=True)
    need = sorted({c for name in ["minutes", *RATE_MODELS] for c in kept[name]})
    cut = pd.Timestamp(as_of + timedelta(days=1), tz="UTC")  # exact cut is made in training_frame
    filters = [("tip_utc", "<", cut)]
    if not args.allow_after_2025:
        filters.append(("season", "<=", VALIDATION))
    wide_rows = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=[*IDS, "season", *TARGETS, *need],
        filters=filters,
    )
    walk_name = choose_walk_name(tidy, tuned)
    print(f"out-of-sample rows for the ranges: {walk_name}")
    walk = pd.read_parquet(tidy / walk_name, filters=[("season", "<=", VALIDATION)])
    walk = walk[walk.season <= VALIDATION]

    fc, preds, info = make_forecast(wide_rows, rows, walk, kept, as_of, args.draws, tuned)
    info["settings_file"] = None if tuned_path is None else str(tuned_path)
    info["walkforward_file"] = walk_name
    gap = (as_of - date.fromisoformat(info["train_last_game_day"])).days
    print(
        f"fitted on {info['train_rows']:,} player-games, the latest on "
        f"{info['train_last_game_day']} ({gap} days before {as_of})"
    )
    if gap > 2:
        print("WARNING: the training rows are more than 2 days old; rebuild features_wide first")
    print(
        f"ranges: {info['oos_rows']:,} out-of-sample rows, seasons {info['oos_seasons']},"
        f" calibration season {info['calibration_season']}; shapes {info['range_shapes']}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(out_dir / "forecast.parquet", index=False)
    preds.to_parquet(out_dir / "forecast_inputs.parquet", index=False)
    (out_dir / "forecast_info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {out_dir / 'forecast.parquet'}: {len(fc):,} rows ({len(preds):,} player-games)")
    if args.score:
        ids = sorted(rows.espn_game_id.unique())
        actual = pd.read_parquet(
            tidy / "features_wide.parquet",
            columns=["espn_game_id", "espn_player_id", *TARGETS],
            filters=[("espn_game_id", "in", ids), ("season", "<=", VALIDATION)],
        )
        score = score_forecast(fc, actual)
        score.to_parquet(out_dir / "forecast_trial_score.parquet")
        print_score(score)
    return 0


if __name__ == "__main__":
    sys.exit(main())
