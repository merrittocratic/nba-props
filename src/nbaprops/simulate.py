"""Simulate each player-game: draw many versions of (minutes, pts, reb, ast, fg3m).

    uv run --group model python -m nbaprops.simulate --tidy-dir data/tidy_long
    uv run --group model python -m nbaprops.simulate --tidy-dir data/tidy_long --ahead
    (--draws 2000 is the default)
    uv run --group model python -m nbaprops.simulate --tidy-dir data/tidy_long --ahead \
        --test-seasons [--test-preds PATH]      (test seasons; see "Test seasons" below)

Work plan workstreams 0 (baselines for combined totals), 1 (versions A and B; version C,
the network quantiles, is NOT built tonight) and 3 (scoring tables; no charts tonight).
Inputs are the walk-forward predictions of nbaprops.walkforward (walkforward.parquet, or
walkforward_ahead.parquet with --ahead). Everything fitted below is fitted on fold "walk"
rows (seasons 2021-2024, predicted by models that had not seen them). Fold "validation"
(2025) rows are used only to draw and to score. Rows with season > 2025 are dropped on
load. Nothing here changes statmodel.final_predictions; the simulation runs beside it.

Versions
  A  Minutes first. Draw minutes from the minutes range around pred_minutes. Given the
     drawn minutes m, each stat is a count from a negative binomial with mean
     pred_rate36 x m / 36. The shared minutes draw is the only link between the stats.
  B  A plus a Gaussian copula: the four count draws are tied through correlated normal
     scores (correlation fitted on the walk fold). With the identity matrix B equals A
     exactly (same seed, same uniforms), which the tests check.
  statmodel  how statmodel gives a range today (baseline, see below).
  independent  convolution of the four single-stat statmodel ranges as if unrelated
     (combined totals only; its single stats are the statmodel ones).

Design notes
  (a) Minutes range. Walk-fold facts (108,936 player-games): 0.4% of rows have 0 minutes
  and 5.9% have under 4. The rows exist only for players with a box score line, so players
  who were inactive (true did-not-play) are NOT in the data and the range cannot give them
  mass. Spread is large and depends on the prediction: by predicted minutes, the share
  under 4 minutes is 46% for predictions under 8, 13% for 8-15, 1.3% for 15-22, and about
  0.1% above 22; the standard deviation of actual minutes is 4.8, 6.7, 6.4, 6.3, 5.7 in the
  bands under 8, 8-15, 15-22, 22-30, 30+. The mean shortfall (actual minus predicted) is
  -0.4 at the low end and about 0 at the top. A normal shape would be wrong at both ends,
  so the range is empirical: walk rows are cut into MINUTE_BINS equal-count bins of
  pred_minutes above LOW_CUT (8) and up to LOW_BINS finer equal-count bins below it (at
  least LOW_MIN_ROWS rows each); in each bin the quantiles of (actual - predicted) are
  stored on a grid of GRID points; a draw picks a random grid point and adds it to
  pred_minutes, rounds, and clips to 0..MAX_MINUTES. The first version used equal-count
  bins only and its lowest bin spanned predictions from 2 to 5, so residuals from rows
  predicted near 5 were added to predictions near 2.5 and clipped, piling mass on zero
  (17% zeros against 1% seen for predictions under 4). The fine bins below 8 fix that.
  (b) Counts. Stats are whole numbers. Given minutes, a stat is negative binomial with
  variance mu + alpha x mu^2, mu = pred_rate36 x minutes / 36 (the form statmodel uses,
  statmodel.fit_spread). alpha is fitted per stat AND per predicted-minutes tier (under 15,
  15 to under 28, 28 and over; the single alpha per stat was too narrow for bench points
  and too wide for starters) on walk rows with 4+ minutes, using the ACTUAL minutes, so it
  is the spread of the rate alone. Short nights are cold nights: mu is also multiplied by
  exp(beta x s) with s = (drawn minutes - predicted minutes) / 10 clipped to +-2, beta per
  stat fitted on walk rows by negative binomial likelihood (alpha and beta alternate once).
  This links the points and threes rates to the minutes surprise (beta near 0 for the
  others). Mean zero gives a count of 0. alpha, beta and the copula are fitted on rows with
  4+ actual minutes but applied to every draw, including draws under 4 minutes.
  (c) Copula. Randomised probability-integral-transform of each walk count under its
  fitted negative binomial (given actual minutes), then normal scores, then the 4 x 4
  correlation. Fitted on rows with 4+ minutes. Made positive definite by clipping eigen-
  values if needed. Minutes are not in the copula (they are linked through the shared draw).
  A and B have identical minutes and identical points quantiles in every row: the two share
  the minutes draw and the first Cholesky column leaves the points normal score unchanged.
  That is expected, not a bug; B differs from A in the other stats and the totals.
  (d) Step 0 baselines. statmodel.final_predictions gives a range to every stat AND to each
  combined total (pts+reb, pts+reb+ast) directly: the means are summed (sum of per-stat
  predictions), then ONE range shape is chosen by log loss among RANGE_SHAPES using
  compare_shapes (fitted on the first half of the calibration season, scored on the second)
  and fitted by range_cdf on the whole calibration season, applied to the summed mean and
  the predicted minutes. So the combined range is fitted on combined results, not built
  from the parts. Reproduced here with the calibration season = walk season 2024 (the
  season just before validation, as statmodel calibrates on the season before the one it
  scores), predictions = the walk-forward minutes x rate predictions (statmodel's own best
  family per stat may differ, so the centre can differ slightly from statmodel's). The
  quantile at p is the smallest k with cdf >= p.
  Independent baseline: the same single-stat cdfs convolved as unrelated (FFT on pmfs).
  Differences from statmodel: the middle estimate is the smallest k with cdf >= 0.5 (statmodel
  reports the half-point line k + 0.5); centres are walk-forward minutes x rate for every stat,
  not statmodel's best family per stat; the calibration season (2024) predictions come from
  a model with almost no game-market signal while the 2025 predictions have it. The cdf grid
  has a fixed cap (TOP) so no validation result sizes anything.

Scoring (validation season only). Per series: "miss" = mean |actual - 50% quantile|;
"pinball" = mean pinball loss over the 19 quantiles 5%..95% (torchmodel.pinball_np); the
other columns are torchmodel.quantile_report's randomised-position measures (share of
results under the 10/50/90% points and inside the 10%-90% range, target 10/50/90/80%).
Combined totals are also split by role tier of predicted minutes: bench (under 15),
rotation (15 up to 28), starters (28 and over). The share columns rebuild a cdf from 19
whole-number quantiles by straight lines and place the result inside it at random; plain
counts of results below the quantile columns read differently (they are not shown).

Test seasons (--test-seasons, off by default; NOT run on real data until the go-ahead of work
plan step 1). The draws and the baseline are made for rows after 2025 from parameters fitted on
walk + validation rows (folds "walk" and "validation" of the walk-forward file: seasons 2021
to 2025, each predicted by a model that had not seen it; fit_params(folds=...)). The current-
method baseline is calibrated on the validation season (2025: shape chosen on its first half
scored on its second, fitted on all of it), as statmodel.final_predictions does for the test
seasons. The test rows come from statmodel's output (statmodel_predictions[_ahead].parquet:
pred_minutes, pred_<stat>, results); the per-36 rate is implied, pred_rate36_<stat> =
pred_<stat> x 36 / pred_minutes, which is exact when minutes x rate is the family used for the
stat (statmodel.run's best family per stat may differ; then the rate is only implied). The
season is read off tip_utc (Eastern date; August onward starts the next season). Output:
simulated_test[_ahead].parquet, same layout as the validation file; the tables are printed for
all test rows and for the combined totals by season. Tests use synthetic rows only.

Output: <tidy-dir>/simulated_validation.parquet (or _ahead): per player-game and model
(A, B, statmodel, independent), quantiles 5%..95% (columns <series>_q05 ... q95) of
minutes, each stat and each total in COMBOS (independent has no minutes and singles are
the statmodel ones). No raw draws are stored. seed 42; a rerun is identical.

Expected (written before the first run, 2026-12-02): A and B single stats score about the
same as the statmodel baseline (miss within 1-2%, inside-80% within 3 points of 80%). For
pts+reb+ast: independent too narrow (inside the 10-90% range under 78%); statmodel
combined range roughly right (about 80%) since it is fitted on combined results; A
somewhat too narrow-to-right; B wider than A, nearest to 80%. Walk-fold copula
correlations: pts-fg3m 0.4 to 0.6, others between -0.1 and +0.2 (pts-reb and pts-ast
mildly negative given minutes, since rates trade off).

Observed (second run, after the minutes-bin, per-tier alpha and minutes-rate link fixes;
validation 2025, 28,265 player-games, tip-off variant). Fitted: alpha pts 0.358 / 0.166 /
0.076 (bench / rotation / starters), beta per 10 minutes pts 0.112, fg3m 0.132, reb 0.021,
ast 0.004; copula pts-fg3m 0.556, others 0.02 to 0.12 (positive, not negative as expected).
Share inside the 10%-90% range: pts A 78.1% (statmodel 80.5%), reb 79.9 / 80.2, ast
80.3 / 79.7, fg3m 80.0 / 79.7; pts+reb+ast A 78.4, B 79.6, statmodel 81.0, independent 72.6;
by tier (bench / rotation / starters) pts+reb+ast B 77.4 / 79.3 / 81.9 against statmodel
81.0 / 80.6 / 81.4. Average miss of the middle estimate: pts+reb+ast A 5.631, B 5.633,
statmodel 5.651 (A and B slightly ahead); pinball 2.092 / 2.092 / 2.091. So the expected
ordering held (independent too narrow, B nearer 80% than A) but the simulation points range
is still a little narrow (12.8% under the 10% point) and statmodel's combined range is still
the better calibrated for bench players. Minutes: inside 10-90% 81.2%. Low end of minutes:
fitted to the walk fold the simulated chance of 0 minutes for predictions 2-4 is 4-6%, as
in the walk fold (3-4%); the 2025 validation rows have only 1.2% zeros there, so the
remaining gap is a shift between walk seasons and 2025, not the binning.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from nbaprops import statmodel
from nbaprops.statmodel import COMBOS, STATS, VALIDATION
from nbaprops.torchmodel import QUANTILES, quantile_report

SEED = 42
MINUTE_BINS = 40
GRID = 1000
MAX_MINUTES = 60
CHUNK = 400
TIERS = [
    ("bench (under 15 min)", 0, 15),
    ("rotation (15 to under 28)", 15, 28),
    ("starters (28 and over)", 28, 99),
]
TIER_CUTS = np.array([15.0, 28.0])  # predicted-minute cut-offs for the per-tier spread
LOW_CUT = 8.0  # below this predicted minutes the minute bins are finer
LOW_BINS = 30
LOW_MIN_ROWS = 200  # at least this many walk rows per fine bin
SURPRISE_SCALE = 10.0  # minutes; the minutes surprise enters the rate as exp(beta x s)
SURPRISE_CLIP = 2.0
TOP = 150  # fixed cap of the baseline cdf grid (largest pts+reb+ast ever is far below)
SERIES = ["minutes", *STATS, *COMBOS]
QCOLS = [f"q{round(q * 100):02d}" for q in QUANTILES]
MODELS = ["A", "B", "statmodel", "independent"]


@dataclass
class Params:
    """Everything fitted on walk rows."""

    bin_edges: np.ndarray  # upper edges between minute bins (fine below LOW_CUT)
    resid_grid: np.ndarray  # (len(bin_edges) + 1, GRID) sorted actual - predicted minutes
    alpha: np.ndarray  # (3, 4) negative binomial spread per predicted-minutes tier and stat
    beta: np.ndarray  # (4,) link of the rate to the minutes surprise
    corr: np.ndarray  # (4, 4) copula correlation


def nb_shape(mu: np.ndarray, alpha: float):
    mu = np.clip(mu, 1e-9, None)
    r = 1.0 / alpha
    return r, r / (r + mu)


def tier_of(pred_minutes: np.ndarray) -> np.ndarray:
    return np.searchsorted(TIER_CUTS, pred_minutes, side="right")


def surprise(minutes: np.ndarray, pred_minutes: np.ndarray) -> np.ndarray:
    """Minutes surprise in units of SURPRISE_SCALE minutes, clipped."""
    return np.clip((minutes - pred_minutes) / SURPRISE_SCALE, -SURPRISE_CLIP, SURPRISE_CLIP)


def minute_edges(pred: np.ndarray) -> np.ndarray:
    coarse = np.quantile(pred, np.linspace(0, 1, MINUTE_BINS + 1)[1:-1])
    low = pred[pred < LOW_CUT]
    n_low = int(min(LOW_BINS, len(low) // LOW_MIN_ROWS))
    fine = np.quantile(low, np.linspace(0, 1, n_low + 1)[1:-1]) if n_low > 1 else np.array([])
    return np.unique(np.concatenate([fine, [LOW_CUT], coarse[coarse > LOW_CUT]]))


def fit_beta(y: np.ndarray, base: np.ndarray, s: np.ndarray, alpha: np.ndarray) -> float:
    """Link beta: mean = base x exp(beta x s), negative binomial log likelihood."""

    def loss(beta: float) -> float:
        mu = np.clip(base * np.exp(beta * s), 0.05, None)
        r = 1.0 / alpha
        return -stats.nbinom.logpmf(y, r, r / (r + mu)).mean()

    return float(optimize.minimize_scalar(loss, bounds=(-1.5, 1.5), method="bounded").x)


def fit_params(wf: pd.DataFrame, folds: tuple[str, ...] = ("walk",)) -> Params:
    """Fit on fold == "walk" rows only (validation rows are ignored by construction).

    folds=("walk", "validation") also uses the validation season's out-of-sample rows: for
    drawing test seasons only (see "Test seasons"); the default is unchanged."""
    walk = wf[wf.fold.isin(folds) & (wf.season <= VALIDATION)]
    pred = walk.pred_minutes.to_numpy(float)
    edges = minute_edges(pred)
    bins = np.searchsorted(edges, pred, side="right")
    resid = walk.minutes.to_numpy(float) - pred
    grid = np.empty((len(edges) + 1, GRID))
    for b in range(len(edges) + 1):
        grid[b] = np.quantile(resid[bins == b], (np.arange(GRID) + 0.5) / GRID)
    played = walk[walk.minutes >= statmodel.MIN_RATE_MINUTES]
    m = played.minutes.to_numpy(float)
    pm = played.pred_minutes.to_numpy(float)
    tier = tier_of(pm)
    s = surprise(m, pm)
    alpha = np.empty((len(TIER_CUTS) + 1, len(STATS)))
    beta = np.zeros(len(STATS))
    scores = np.empty((len(played), len(STATS)))
    rng = np.random.default_rng(SEED)
    v = rng.uniform(size=len(played))
    for j, stat in enumerate(STATS):
        y = played[stat].to_numpy(float)
        base = played[f"pred_rate36_{stat}"].to_numpy(float) * m / 36
        for it in range(2):  # alpha given beta, then beta given alpha, then alpha again
            mu = base * np.exp(beta[j] * s)
            for t in range(len(TIER_CUTS) + 1):
                alpha[t, j] = statmodel.fit_spread(y[tier == t], mu[tier == t])
            if it == 0:
                beta[j] = fit_beta(y, base, s, alpha[tier, j])
        mu = base * np.exp(beta[j] * s)
        r, p = nb_shape(mu, alpha[tier, j])
        hi = stats.nbinom.cdf(y, r, p)
        lo = np.where(y > 0, stats.nbinom.cdf(y - 1, r, p), 0.0)
        scores[:, j] = special.ndtri(np.clip(lo + v * (hi - lo), 1e-6, 1 - 1e-6))
    corr = np.corrcoef(scores, rowvar=False)
    w, vec = np.linalg.eigh(corr)
    if w.min() < 1e-6:
        corr = vec @ np.diag(np.clip(w, 1e-6, None)) @ vec.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
    return Params(edges, grid, alpha, beta, corr)


def draw(
    params: Params,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    corr: np.ndarray | None = None,
    fixed_minutes: np.ndarray | None = None,
):
    """Draws for n player-games. Returns minutes (n, N) and counts (n, 4, N).

    corr None or identity = version A; any other matrix = version B. The same rng state
    gives the same uniforms either way, so B with the identity equals A exactly."""
    n = len(pred_minutes)
    u_min = rng.random((n, n_draws))
    z = rng.standard_normal((n, n_draws, len(STATS)))
    if corr is not None:
        z = z @ np.linalg.cholesky(corr).T
    if fixed_minutes is None:
        b = np.searchsorted(params.bin_edges, pred_minutes, side="right")
        k = np.minimum((u_min * GRID).astype(int), GRID - 1)
        minutes = np.clip(
            np.rint(pred_minutes[:, None] + params.resid_grid[b[:, None], k]), 0, MAX_MINUTES
        )
    else:
        minutes = np.broadcast_to(np.asarray(fixed_minutes, float)[:, None], (n, n_draws))
    u = special.ndtr(z)
    counts = np.empty((n, len(STATS), n_draws), dtype=np.int32)
    tier = tier_of(pred_minutes)
    s = surprise(minutes, pred_minutes[:, None])
    for j in range(len(STATS)):
        mu = rate36[:, j][:, None] * minutes / 36 * np.exp(params.beta[j] * s)
        r, p = nb_shape(mu, params.alpha[tier, j][:, None])
        counts[:, j, :] = stats.nbinom.ppf(u[:, :, j], r, p)
    return minutes, counts


def summarise(minutes: np.ndarray, counts: np.ndarray) -> dict[str, np.ndarray]:
    """19 quantiles (n, 19) for minutes, each stat and each combined total."""
    series = {"minutes": minutes}
    for j, stat in enumerate(STATS):
        series[stat] = counts[:, j, :]
    for name, parts in COMBOS.items():
        series[name] = sum(counts[:, STATS.index(p), :] for p in parts)
    return {
        k: np.quantile(v, QUANTILES, axis=1, method="inverted_cdf").T for k, v in series.items()
    }


def simulate(params: Params, df: pd.DataFrame, n_draws: int, copula: bool) -> dict[str, np.ndarray]:
    """Version A (copula False) or B (copula True) quantiles for every row of df."""
    rate = df[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    pm = df.pred_minutes.to_numpy(float)
    parts: dict[str, list] = {k: [] for k in SERIES}
    for start in range(0, len(df), CHUNK):
        sl = slice(start, start + CHUNK)
        rng = np.random.default_rng([SEED, start])
        mins, counts = draw(params, pm[sl], rate[sl], n_draws, rng, params.corr if copula else None)
        for k, v in summarise(mins, counts).items():
            parts[k].append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def cdf_quantiles(cdf: np.ndarray) -> np.ndarray:
    """Smallest k with cdf >= p, for the 19 levels."""
    return np.stack([(cdf >= p - 1e-12).argmax(axis=1) for p in QUANTILES], axis=1).astype(float)


def baselines(
    wf: pd.DataFrame, cal_season: int = statmodel.TRAIN_THROUGH, target: pd.DataFrame | None = None
) -> tuple[dict, dict]:
    """statmodel-style ranges and the independent convolution, for validation rows.

    Test seasons: cal_season=VALIDATION and target=the test rows (pred_minutes, pred_<stat>)."""
    cal = wf[wf.season == cal_season]
    val = wf[wf.fold == "validation"] if target is None else target
    first_half = (cal.tip_utc.rank(method="first") <= len(cal) / 2).to_numpy()
    cal_min = cal.pred_minutes.to_numpy(float)
    val_min = val.pred_minutes.to_numpy(float)
    top = TOP
    model, cdfs, chosen = {}, {}, {}
    for name in [*STATS, *COMBOS]:
        parts = COMBOS.get(name, [name])
        cal_actual = cal[parts].sum(axis=1).to_numpy(float)
        cal_mean = sum(cal[f"pred_{p}"].to_numpy(float) for p in parts)
        mean = sum(val[f"pred_{p}"].to_numpy(float) for p in parts)
        table = statmodel.compare_shapes(cal_actual, cal_mean, cal_min, first_half)
        shape = table["log loss"].idxmin()
        chosen[name] = shape
        cdf = statmodel.range_cdf(shape, cal_actual, cal_mean, cal_min, mean, val_min, top)
        cdfs[name] = cdf
        model[name] = cdf_quantiles(cdf)
    # independent: convolve single-stat cdfs as if unrelated (FFT of the pmfs)
    pmfs = {
        s: np.diff(np.concatenate([np.zeros((len(val), 1)), cdfs[s]], axis=1), axis=1)
        for s in STATS
    }
    size = 1 << int(np.ceil(np.log2(top * 4 + 1)))
    ffts = {s: np.fft.rfft(pmfs[s], size, axis=1) for s in STATS}
    independent = {}
    for name, parts in COMBOS.items():
        prod = np.prod([ffts[p] for p in parts], axis=0)
        pmf = np.clip(np.fft.irfft(prod, size, axis=1)[:, : top * 2], 0, None)
        independent[name] = cdf_quantiles(np.cumsum(pmf, axis=1) / pmf.sum(axis=1, keepdims=True))
    return {"statmodel": model, "independent": independent}, chosen


def tidy_table(val: pd.DataFrame, results: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """One row per player-game and model, columns <series>_qNN."""
    frames = []
    for model, qs in results.items():
        cols = {f"{s}_{c}": q[:, i] for s, q in qs.items() for i, c in enumerate(QCOLS)}
        f = pd.DataFrame(cols, index=val.index)
        f.insert(0, "model", model)
        frames.append(pd.concat([val[["espn_game_id", "espn_player_id", "season"]], f], axis=1))
    return pd.concat(frames, ignore_index=True)


def score_table(val: pd.DataFrame, results: dict, series: list[str], mask=None) -> pd.DataFrame:
    rows = {}
    for model, qs in results.items():
        for s in series:
            if s not in qs:
                continue
            actual = val[COMBOS.get(s, [s])].sum(axis=1).to_numpy(float)
            q = qs[s]
            if mask is not None:
                actual, q = actual[mask], q[mask]
            rep = quantile_report(actual, q, integer=True)
            rows[(s, model)] = {
                "miss": rep["miss (50% point)"],
                "pinball": rep["pinball loss"],
                "under 10%": rep["below 10%"],
                "under 50%": rep["below 50%"],
                "under 90%": rep["below 90%"],
                "inside 10-90%": rep["inside 80% range"],
            }
    return pd.DataFrame(rows).T


def minutes_check(val: pd.DataFrame, q: np.ndarray) -> pd.DataFrame:
    """Actual vs simulated chance of 0 and of under 4 minutes, by predicted-minutes band.

    The simulated chance is read from the stored quantiles (smallest quantile level whose
    value exceeds the mark), so it is coarse (steps of 5%)."""
    pm = val.pred_minutes.to_numpy()
    act = val.minutes.to_numpy(float)
    rows = {}
    for lo, hi in [(0, 4), (4, 8), (8, 15), (15, 99)]:
        k = (pm >= lo) & (pm < hi)
        rows[f"pred {lo} to under {hi}"] = {
            "rows": int(k.sum()),
            "actual 0": (act[k] == 0).mean(),
            "actual under 4": (act[k] < 4).mean(),
            "actual mean": act[k].mean(),
            "sim median mean": q[k, 9].mean(),
            "sim q05 = 0": (q[k, 0] == 0).mean(),
            "sim q25 under 4": (q[k, 4] < 4).mean(),
        }
    return pd.DataFrame(rows).T


def print_params(params: Params) -> None:
    print(
        "negative binomial alpha by predicted-minutes tier (bench, rotation, starters), walk fold"
    )
    print(pd.DataFrame(params.alpha, index=[t[0] for t in TIERS], columns=STATS).round(4))
    print(
        "rate link beta per 10 minutes of minutes surprise: "
        f"{dict(zip(STATS, params.beta.round(3), strict=True))}"
    )
    print("copula correlation (pts, reb, ast, fg3m), walk fold")
    print(pd.DataFrame(params.corr, index=STATS, columns=STATS).round(3).to_string())


def season_of(tip_utc: pd.Series) -> pd.Series:
    """Season label (end year) of a game: the Eastern date's year, plus one from August on."""
    day = tip_utc.dt.tz_convert("America/New_York")
    return (day.dt.year + (day.dt.month >= 8)).astype(int)


def test_rows(preds: pd.DataFrame) -> pd.DataFrame:
    """statmodel's prediction rows as simulate input: season, fold "test", implied rates."""
    out = preds.reset_index(drop=True).copy()
    out["season"] = season_of(out.tip_utc)
    out["fold"] = "test"
    for s in STATS:
        out[f"pred_rate36_{s}"] = out[f"pred_{s}"] * 36 / out.pred_minutes.clip(lower=1e-6)
    return out


def check_predictions_fresh(tidy: Path, path: Path, ahead: bool, explicit: bool) -> None:
    """Print the predictions file's modified time; with the default path, stop if the file is
    older than the newest kept-features list of the same model (stale: made before the last
    prune, e.g. the leak-era statmodel_predictions.parquet). An explicit --test-preds is trusted."""
    stamp = datetime.fromtimestamp(path.stat().st_mtime)
    print(f"predictions file {path} last modified {stamp:%Y-%m-%d %H:%M:%S}")
    if explicit:
        return
    kept = [
        f
        for f in tidy.glob("kept_features_*.txt")
        if f.name.startswith("kept_features_ahead_") == ahead
        and not f.name.startswith("kept_features_union")
    ]
    if kept:
        newest = max(kept, key=lambda f: f.stat().st_mtime)
        if path.stat().st_mtime < newest.stat().st_mtime:
            raise SystemExit(
                f"STOP: {path.name} is older than {newest.name}; rerun statmodel (with"
                f"{' --ahead' if ahead else ''}) after the last prune, or pass --test-preds"
                " to use this file anyway"
            )


def run_test(tidy: Path, ahead: bool, n_draws: int, test_preds: Path | None = None) -> None:
    """Draws and baselines for the test seasons. Only after the go-ahead (work plan step 1)."""
    name = "walkforward_ahead.parquet" if ahead else "walkforward.parquet"
    wf = pd.read_parquet(tidy / name, filters=[("season", "<=", VALIDATION)])
    wf = wf[wf.season <= VALIDATION].reset_index(drop=True)
    params = fit_params(wf, folds=("walk", "validation"))
    print(f"model: {'ahead' if ahead else 'tip-off'}; parameters fitted on walk + validation rows")
    print_params(params)
    path = test_preds or tidy / (
        "statmodel_predictions_ahead.parquet" if ahead else "statmodel_predictions.parquet"
    )
    check_predictions_fresh(tidy, path, ahead, explicit=test_preds is not None)
    test = test_rows(pd.read_parquet(path))
    test = test[test.season > VALIDATION].reset_index(drop=True)
    print(f"test rows: {len(test):,} from {path}, seasons {sorted(test.season.unique())}")
    results = {
        "A": simulate(params, test, n_draws, False),
        "B": simulate(params, test, n_draws, True),
    }
    base, chosen = baselines(wf, cal_season=VALIDATION, target=test)
    print(f"statmodel range shapes chosen on validation season {VALIDATION}: {chosen}")
    results.update(base)
    out = tidy_table(test, results)
    out_path = tidy / ("simulated_test_ahead.parquet" if ahead else "simulated_test.parquet")
    out.to_parquet(out_path, index=False)
    print(f"wrote {out_path}: {len(out):,} rows")
    fmt = "{:.3f}".format
    print("\nSingle stats and combined totals, test seasons (all rows)")
    print(score_table(test, results, [*STATS, *COMBOS]).to_string(float_format=fmt))
    print("\nMinutes (simulation versions)")
    print(
        score_table(test, {k: results[k] for k in ("A", "B")}, ["minutes"]).to_string(
            float_format=fmt
        )
    )
    for season in sorted(test.season.unique()):
        print(f"\nCombined totals, season {season}")
        print(
            score_table(test, results, list(COMBOS), (test.season == season).to_numpy()).to_string(
                float_format=fmt
            )
        )


def run(tidy: Path, ahead: bool, n_draws: int) -> None:
    name = "walkforward_ahead.parquet" if ahead else "walkforward.parquet"
    wf = pd.read_parquet(tidy / name, filters=[("season", "<=", VALIDATION)])
    wf = wf[wf.season <= VALIDATION].reset_index(drop=True)
    params = fit_params(wf)
    print(f"model: {'ahead' if ahead else 'tip-off'}; {len(params.bin_edges) + 1} minute bins")
    print_params(params)
    val = wf[wf.fold == "validation"].reset_index(drop=True)
    results = {
        "A": simulate(params, val, n_draws, False),
        "B": simulate(params, val, n_draws, True),
    }
    base, chosen = baselines(wf)
    print(f"statmodel range shapes chosen on walk season 2024: {chosen}")
    results.update(base)
    out = tidy_table(val, results)
    path = tidy / (
        "simulated_validation_ahead.parquet" if ahead else "simulated_validation.parquet"
    )
    out.to_parquet(path, index=False)
    print(f"wrote {path}: {len(out):,} rows")
    fmt = "{:.3f}".format
    print("\nSingle stats and combined totals, validation 2025 (all rows)")
    print(score_table(val, results, [*STATS, *COMBOS]).to_string(float_format=fmt))
    print("\nMinutes by predicted-minutes band, version A vs actual (validation)")
    print(minutes_check(val, results["A"]["minutes"]).to_string(float_format=fmt))
    print("\nMinutes (simulation versions)")
    print(
        score_table(val, {k: results[k] for k in ("A", "B")}, ["minutes"]).to_string(
            float_format=fmt
        )
    )
    pm = val.pred_minutes.to_numpy()
    for label, lo, hi in TIERS:
        n_rows = int(((pm >= lo) & (pm < hi)).sum())
        print(f"\nCombined totals, {label}: predicted minutes {lo} to under {hi}, {n_rows:,} rows")
        print(
            score_table(val, results, list(COMBOS), (pm >= lo) & (pm < hi)).to_string(
                float_format=fmt
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--ahead", action="store_true")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument(
        "--test-seasons",
        action="store_true",
        help="draw for the test seasons (after the go-ahead only): parameters fitted on walk + "
        "validation rows, rows from statmodel_predictions[_ahead].parquet",
    )
    ap.add_argument("--test-preds", type=Path, help="statmodel predictions file for --test-seasons")
    args = ap.parse_args()
    if args.test_seasons:
        run_test(args.tidy_dir, args.ahead, args.draws, args.test_preds)
    else:
        run(args.tidy_dir, args.ahead, args.draws)


if __name__ == "__main__":
    main()
