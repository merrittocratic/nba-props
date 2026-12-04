"""Stat model: predict what a player does (minutes, points, rebounds, assists, threes).

    uv run --group model python -m nbaprops.statmodel            # add --mlflow to log
    uv run --group model python -m nbaprops.statmodel --skip-groups   # no group test

Inputs come from nbaprops.wide (about 700 features, no player-prop line). Model families,
side by side:

    10-game average    the player's own average over his previous 10 games (no model)
    ridge              linear regression with a penalty, on every feature
    boosted            gradient-boosted trees straight on the stat
    minutes x rate     one boosted model for minutes, one for the stat per 36 minutes,
                       multiplied together

Split by time:
    train       2018-19 through 2023-24
    validation  2024-25: compare the families and the feature groups here
    test        2025-26 onward: scored once, by models refitted on train + validation

The closing prop line is a yardstick only. On test player-games that had a line, the
model's miss is set beside the line's miss. A line is a half-point number near the middle
of the distribution, so the model is put in the same form first: the half-point number
that splits its own predicted range most evenly. Comparing a decimal prediction with a
half-point line flatters the model on low-count stats such as threes.

Every prediction gets a range. Three range shapes are compared for each stat (see
range_cdf): fitted on the first half of the validation season, scored on the second half
by log loss, and the winner is refitted on all of validation for the test seasons. A
single negative binomial shape was used at first; for points and the combined totals its
long high-side tail put the half-point line too low (13% of results fell below its 10%
point).

Two versions are scored against the line: every feature, and "earlier games only", which
drops the availability and game market groups (known shortly before tip-off).

Expected (written before the first run, 2026-11-29): on players with a line, points miss
by 4.95-5.00 (line 4.84; the 10-input model in nbaprops.negbin 5.09), rebounds 2.00-2.02
(line 1.99), assists about 1.55 (line 1.54), threes level with the line (1.13). Boosted
trees beat ridge by 1-2%. Minutes x rate is about level with boosted. Form, role and
availability carry most of it; shots and on-floor rates add under 0.5% each.

Expected for the range shapes (written before the run, 2026-11-30): for points and the
combined totals a shape other than the negative binomial wins, 9-11% of test results fall
below its 10% point and 49-51% below its middle, and the points half-point miss on line
rows drops from 4.98 to 4.92-4.94. Rebounds, assists and threes barely change.
Outcome: skew-normal won for points, rebounds and both combined totals; 9.1-9.8% fell
below the 10% point and 51-52% below the middle; the points miss dropped further than
expected, to 4.91 (1.3% behind the line). Rebounds went from 2.001 to 2.005.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nbaprops import skewnormal
from nbaprops.features import MARKETS

STATS = ["pts", "reb", "ast", "fg3m"]
TARGETS = ["minutes", *STATS]
COMBOS = {"pts+reb": ["pts", "reb"], "pts+reb+ast": ["pts", "reb", "ast"]}
TRAIN_THROUGH, VALIDATION = 2024, 2025  # ESPN labels a season by its end year
FAMILIES = ["10-game average", "ridge", "boosted", "minutes x rate"]
BOOSTED = dict(
    max_iter=600,
    learning_rate=0.04,
    max_leaf_nodes=24,
    min_samples_leaf=60,
    l2_regularization=1.0,
    max_features=0.5,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    random_state=42,
)
RIDGE_ALPHA = 300.0
MIN_RATE_MINUTES = 4  # the per-36 rate is too noisy to learn from shorter appearances
LATE_GROUPS = ["availability", "teammates out", "game market"]  # known shortly before tip-off
RANGE_SHAPES = ["negative binomial", "skew-normal", "similar predictions"]
SIMILAR_WINDOW = 1500  # calibration rows used per prediction by "similar predictions"
MIN_PROB = 1e-6
EXPERIMENT = "/Shared/nba-props-baseline"


TUNED: dict = {}  # model name -> settings from the tuning search (see load_tuned)


def boosted(loss: str = "poisson", name: str | None = None) -> HistGradientBoostingRegressor:
    """The boosted model at the fixed setting, or at the tuned setting for `name` if loaded."""
    return HistGradientBoostingRegressor(loss=loss, **(BOOSTED | TUNED.get(name, {})))


def model_name(target: str, rate: bool = False) -> str:
    """minutes, rate_<stat> (the per-36 model inside minutes x rate) or onestep_<stat>."""
    if target == "minutes":
        return "minutes"
    return f"rate_{target}" if rate else f"onestep_{target}"


def cols_for(cols, name: str) -> list[str]:
    """`cols` is one feature list for every model, or a dict of lists keyed by model name."""
    return cols[name] if isinstance(cols, dict) else cols


def load_kept(tidy: Path, dictionary: pd.DataFrame, ahead: bool = False) -> dict[str, list[str]]:
    """Feature lists per model from kept_features_<model>.txt (written by nbaprops.prune).

    The one-step model for a stat gets the union of the minutes list and that stat's rate
    list, in dictionary order. With ahead=True the lists are the ahead model's
    (kept_features_ahead_<model>.txt).
    """
    order = dictionary.name.tolist()
    tag = "ahead_" if ahead else ""

    def read(name: str) -> set[str]:
        return set((tidy / f"kept_features_{tag}{name}.txt").read_text().split())

    minutes = read("minutes")
    kept = {"minutes": [c for c in order if c in minutes]}
    for stat in STATS:
        rate = read(f"rate_{stat}")
        kept[f"rate_{stat}"] = [c for c in order if c in rate]
        kept[f"onestep_{stat}"] = [c for c in order if c in rate | minutes]
    return kept


def load_tuned(path: Path) -> None:
    """Read tuned settings ({model name: {"best_params": {...}}}) into TUNED.

    TUNED is cleared first, so settings from two files never mix."""
    TUNED.clear()
    for name, entry in json.loads(path.read_text()).items():
        TUNED[name] = dict(entry["best_params"])


def fit_predict(family: str, target: str, train: pd.DataFrame, score: pd.DataFrame, cols):
    """Fit one family for one target on `train`; return its predictions for `score`."""
    if family == "10-game average":
        recent = score[[f"{target}_avg10", f"{target}_season", f"{target}_career"]].astype(float)
        return recent.bfill(axis=1).iloc[:, 0].fillna(train[target].mean()).to_numpy()
    one = cols_for(cols, model_name(target))
    if family == "ridge":
        alpha = TUNED.get(f"ridge_{target}", {}).get("alpha", RIDGE_ALPHA)
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # columns that are entirely blank in a small fit
            model.fit(train[one], train[target])
        return np.clip(model.predict(score[one]), 0, None)
    if family == "boosted" or target == "minutes":
        return boosted(name=model_name(target)).fit(train[one], train[target]).predict(score[one])
    # minutes x rate
    mins, per36 = cols_for(cols, "minutes"), cols_for(cols, model_name(target, rate=True))
    minutes = boosted(name="minutes").fit(train[mins], train.minutes).predict(score[mins])
    long = train[train.minutes >= MIN_RATE_MINUTES]
    rate = boosted(name=model_name(target, rate=True)).fit(
        long[per36], long[target] / long.minutes * 36, sample_weight=long.minutes
    )
    return rate.predict(score[per36]) / 36 * minutes


def mae(actual, predicted) -> float:
    return float(np.abs(np.asarray(actual) - np.asarray(predicted)).mean())


def compare_families(train, score, cols) -> tuple[pd.DataFrame, dict]:
    """Average miss of every family on every target, plus the predictions."""
    table, preds = {}, {}
    for family in FAMILIES:
        row = {}
        for target in TARGETS:
            if family == "minutes x rate" and target == "minutes":
                preds[(family, target)] = preds[("boosted", target)]
            else:
                preds[(family, target)] = fit_predict(family, target, train, score, cols)
            row[target] = mae(score[target], preds[(family, target)])
        for combo, parts in COMBOS.items():
            total = sum(preds[(family, part)] for part in parts)
            row[combo] = mae(score[parts].sum(axis=1), total)
        table[family] = row
    return pd.DataFrame(table).T, preds


def without(cols, names) -> list[str] | dict[str, list[str]]:
    """`cols` (a list, or a dict of lists) with the given feature names taken out."""
    names = set(names)
    if isinstance(cols, dict):
        return {k: [c for c in v if c not in names] for k, v in cols.items()}
    return [c for c in cols if c not in names]


def group_test(train, score, dictionary: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Boosted model refitted with one feature group left out at a time.

    The figure is the percentage change in average miss on the validation season: above
    zero means the model got worse without the group, so the group was helping.
    """
    cols = dictionary.name.tolist() if cols is None else cols
    base = {t: mae(score[t], fit_predict("boosted", t, train, score, cols)) for t in TARGETS}
    rows = {}
    for group, names in dictionary.groupby("group", sort=False).name:
        kept = without(cols, names)
        rows[f"{group} ({len(names)})"] = {
            t: (mae(score[t], fit_predict("boosted", t, train, score, kept)) / base[t] - 1) * 100
            for t in TARGETS
        }
    return pd.DataFrame(rows).T


def fit_spread(actual: np.ndarray, mean: np.ndarray) -> float:
    """Negative binomial dispersion (variance = mean + alpha x mean^2) given the means."""
    mean = np.clip(mean, 0.05, None)

    def loss(log_alpha: float) -> float:
        r = np.exp(-log_alpha)
        return -stats.nbinom.logpmf(actual, r, r / (r + mean)).mean()

    return float(np.exp(optimize.minimize_scalar(loss, bounds=(-8, 2), method="bounded").x))


def range_cdf(shape, cal_actual, cal_mean, cal_minutes, mean, minutes, top: int) -> np.ndarray:
    """P(result <= k) for k = 0..top, one row per prediction.

    The shape is fitted on the calibration rows (results the model did not train on, with
    its predictions for them) and applied to `mean` and `minutes`:

    negative binomial    one dispersion number; a long tail on the high side
    skew-normal          location, width and skew each depend on the predicted stat and
                         the predicted minutes
    similar predictions  no assumed shape: the results of the SIMILAR_WINDOW calibration
                         rows whose prediction was closest, each moved by the gap between
                         its prediction and this one
    """
    mean = np.clip(np.asarray(mean, float), 0.05, None)
    cal_mean = np.clip(np.asarray(cal_mean, float), 0.05, None)
    grid = np.arange(top + 1)[None, :]
    if shape == "negative binomial":
        r = 1 / fit_spread(cal_actual, cal_mean)
        return stats.nbinom.cdf(grid, r, (r / (r + mean))[:, None])
    if shape == "skew-normal":

        def frame(m, mins):
            return pd.DataFrame({"log_pred": np.log(m), "log_min": np.log(np.clip(mins, 1, None))})

        cols = ["log_pred", "log_min"]
        model = skewnormal.fit(
            frame(cal_mean, cal_minutes).assign(actual=cal_actual), cols, cols, cols
        )
        loc, width, skew = model.params(frame(mean, minutes))
        return skewnormal.cdf(grid + 0.5, loc[:, None], width[:, None], skew[:, None])
    order = np.argsort(cal_mean)
    near_mean, near_actual = cal_mean[order], np.asarray(cal_actual, float)[order]
    window = min(SIMILAR_WINDOW, len(order))
    out = np.empty((len(mean), top + 1))
    for lo in range(0, len(mean), 4000):  # in chunks, to keep memory down
        m = mean[lo : lo + 4000]
        start = np.clip(np.searchsorted(near_mean, m) - window // 2, 0, len(order) - window)
        idx = start[:, None] + np.arange(window)[None, :]
        results = np.clip(np.rint(near_actual[idx] - near_mean[idx] + m[:, None]), 0, None)
        results.sort(axis=1)
        for k in range(top + 1):
            out[lo : lo + 4000, k] = (results <= k).mean(axis=1)
    return out


def range_report(actual, cdf: np.ndarray, seed: int = 42) -> dict:
    """The half-point line of each predicted range, and where the results fell in it.

    "log loss" is the average of -log(probability the range gave the actual result):
    lower is better, and it scores the whole range, not only its middle.
    """
    top = cdf.shape[1] - 1
    y = np.clip(np.asarray(actual).astype(int), 0, top)
    rows = np.arange(len(y))
    at_or_below = cdf[rows, y]
    below = np.where(y > 0, cdf[rows, np.maximum(y - 1, 0)], 0.0)
    u = np.random.default_rng(seed).uniform(size=len(y))
    position = below + u * (at_or_below - below)
    return {
        # The half-point line: the k + 0.5 that splits the range most evenly.
        "line": np.abs(cdf - 0.5).argmin(axis=1) + 0.5,
        "low": (cdf >= 0.1).argmax(axis=1).astype(float),
        "high": (cdf >= 0.9).argmax(axis=1).astype(float),
        "below 10%": float((position < 0.1).mean()),
        "below 50%": float((position < 0.5).mean()),
        "below 90%": float((position < 0.9).mean()),
        "inside 80% range": float(((position >= 0.1) & (position < 0.9)).mean()),
        "log loss": float(-np.log(np.clip(at_or_below - below, MIN_PROB, None)).mean()),
    }


def compare_shapes(actual, mean, minutes, first_half: np.ndarray) -> pd.DataFrame:
    """Each range shape fitted on the first half of the rows and scored on the second."""
    actual, mean, minutes = (np.asarray(v, float) for v in (actual, mean, minutes))
    a, b = first_half, ~first_half
    top = int(actual.max()) + 2
    rows = {}
    for shape in RANGE_SHAPES:
        cdf = range_cdf(shape, actual[a], mean[a], minutes[a], mean[b], minutes[b], top)
        report = range_report(actual[b], cdf)
        rows[shape] = {
            "half-point miss": mae(actual[b], report["line"]),
            **{k: v for k, v in report.items() if isinstance(v, float)},
        }
    return pd.DataFrame(rows).T


def final_predictions(best, fit_all, valid, valid_preds, test, cols):
    """Best family per target refitted on train + validation, scored on test.

    The range shape for each stat is chosen on validation (compare_shapes, lowest log
    loss), then fitted on all of validation and applied to test.

    Returns (predictions, range report by stat, shape comparison by stat, cdf by stat).
    predictions["mean"] is the decimal prediction, ["median"] the half-point line, and
    ["low"] / ["high"] the ends of the 80% range.
    """
    pred = {"mean": {}, "median": {}, "low": {}, "high": {}}
    spreads, shapes, cdfs = {}, {}, {}
    for t in TARGETS:
        pred["mean"][t] = fit_predict(best[t], t, fit_all, test, cols)
    for combo, parts in COMBOS.items():
        pred["mean"][combo] = sum(pred["mean"][part] for part in parts)
    first_half = (valid.tip_utc.rank(method="first") <= len(valid) / 2).to_numpy()
    valid_minutes = valid_preds[(best["minutes"], "minutes")]
    for stat in [*STATS, *COMBOS]:
        parts = COMBOS.get(stat, [stat])
        valid_actual = valid[parts].sum(axis=1).to_numpy()
        valid_mean = sum(valid_preds[(best[part], part)] for part in parts)
        actual = test[parts].sum(axis=1).to_numpy()
        shapes[stat] = compare_shapes(valid_actual, valid_mean, valid_minutes, first_half)
        shape = shapes[stat]["log loss"].idxmin()
        top = int(max(valid_actual.max(), actual.max())) + 2
        cdfs[stat] = range_cdf(
            shape, valid_actual, valid_mean, valid_minutes,
            pred["mean"][stat], pred["mean"]["minutes"], top,
        )  # fmt: skip
        report = range_report(actual, cdfs[stat])
        pred["median"][stat] = report.pop("line")
        pred["low"][stat], pred["high"][stat] = report.pop("low"), report.pop("high")
        spreads[stat] = {"shape": shape, **report}
    return pred, spreads, shapes, cdfs


def line_yardstick(tidy: Path, test: pd.DataFrame, pred: dict) -> pd.DataFrame:
    """Model miss against the closing line's miss, on test player-games that had a line."""
    close = pd.read_parquet(
        tidy / "features_close.parquet",
        columns=["espn_game_id", "player_key", "market", "line", "actual"],
    )
    rows = {}
    for market, (name, parts) in MARKETS.items():
        stat = "+".join(parts)
        if stat not in pred["mean"]:
            continue
        mine = test[["espn_game_id", "player_key"]].assign(
            mean=pred["mean"][stat], median=pred["median"].get(stat, np.nan)
        )
        both = close[close.market == market].merge(mine, on=["espn_game_id", "player_key"])
        rows[name] = {
            "player-games": len(both),
            "closing line": mae(both.actual, both.line),
            "model (decimal)": mae(both.actual, both["mean"]),
            "model (half-point)": mae(both.actual, both["median"]),
            "vs line (%)": (mae(both.actual, both["median"]) / mae(both.actual, both.line) - 1)
            * 100,
        }
    return pd.DataFrame(rows).T


def feature_columns(
    tidy: Path, dictionary: pd.DataFrame, kept: bool, ahead: bool
) -> tuple[pd.DataFrame, list[str] | dict[str, list[str]]]:
    """(dictionary, feature lists) the run uses.

    ahead=False (the default): the whole dictionary, or the tip-off pruned lists with kept.
    ahead=True: the ahead model, the same definition as nbaprops.prune --ahead and
    nbaprops.walkforward --ahead: the LATE_GROUPS leave the dictionary, and kept means
    kept_features_ahead_<model>.txt."""
    if ahead:
        dictionary = dictionary[~dictionary.group.isin(LATE_GROUPS)].reset_index(drop=True)
    cols = load_kept(tidy, dictionary, ahead=ahead) if kept else dictionary.name.tolist()
    return dictionary, cols


def run(
    tidy: Path,
    skip_groups: bool,
    use_mlflow: bool,
    validation_only: bool = False,
    kept: bool = False,
    tuned: Path | None = None,
    ahead: bool = False,
) -> None:
    # The ahead model scored on validation only never reads a test-season row.
    filters = [("season", "<=", VALIDATION)] if ahead and validation_only else None
    df = pd.read_parquet(tidy / "features_wide.parquet", filters=filters)
    full_dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    dictionary, cols = feature_columns(tidy, full_dictionary, kept, ahead)
    if ahead:
        print(f"ahead model: no late groups ({', '.join(LATE_GROUPS)}); {len(dictionary)} features")
    if kept:
        print("pruned feature lists:", {k: len(v) for k, v in cols.items()})
    if tuned is not None:
        load_tuned(tuned)
        print("tuned settings for:", sorted(TUNED))
    early = without(cols, full_dictionary[full_dictionary.group.isin(LATE_GROUPS)].name)
    train = df[df.season <= TRAIN_THROUGH]
    valid = df[df.season == VALIDATION]
    fit_all = df[df.season <= VALIDATION]
    test = df[df.season > VALIDATION].reset_index(drop=True)
    print(
        f"{len(dictionary)} features in the table | train {len(train):,} player-games,"
        f" validation {len(valid):,}, test {len(test):,}"
    )

    families, valid_preds = compare_families(train, valid, cols)
    print("\nValidation season (2024-25): average miss by model family")
    print(families.round(3).to_string())
    best = {t: families[t].idxmin() for t in TARGETS}
    print("best family per target:", best)

    late = {t: mae(valid[t], fit_predict("boosted", t, train, valid, early)) for t in TARGETS}
    with_late = families.loc["boosted", TARGETS]
    print("\nValidation: boosted model without the late groups (" + ", ".join(LATE_GROUPS) + ")")
    print(
        pd.DataFrame({"all features": with_late, "earlier games only": pd.Series(late)})
        .assign(change_pct=lambda d: (d["earlier games only"] / d["all features"] - 1) * 100)
        .round(3)
        .to_string()
    )

    groups = None
    if not skip_groups:
        groups = group_test(train, valid, dictionary, cols)
        print("\nValidation: % change in average miss when one feature group is left out")
        print("(above zero = the group was helping)")
        print(groups.round(2).to_string())

    if validation_only:
        return

    # Final models: the best family per target, refitted on train + validation.
    pred, spreads, shapes, cdfs = final_predictions(best, fit_all, valid, valid_preds, test, cols)
    report = {}
    for stat, values in pred["mean"].items():
        parts = COMBOS.get(stat, [stat])
        actual = test[parts].sum(axis=1)
        naive = sum(fit_predict("10-game average", part, fit_all, test, cols) for part in parts)
        report[stat] = {
            "family": best.get(stat, "sum of parts"),
            "average miss": mae(actual, values),
            "10-game average": mae(actual, naive),
        }
    report = pd.DataFrame(report).T
    spreads = pd.DataFrame(spreads).T
    print("\nTest seasons (2025-26 onward), every player-game played")
    print(report.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nValidation: range shapes, fitted on the first half and scored on the second")
    for stat, table in shapes.items():
        print(f"{stat}:")
        print(table.round(3).to_string())
    print("\nTest: where results fell in the predicted range (shape chosen on validation)")
    print(spreads.to_string(float_format=lambda v: f"{v:.3f}"))
    yard = line_yardstick(tidy, test, pred)
    print("\nTest: average miss on player-games that had a closing prop line (every feature)")
    print(yard.round(3).to_string())
    early_valid = {(best[t], t): fit_predict(best[t], t, train, valid, early) for t in TARGETS}
    early_pred = final_predictions(best, fit_all, valid, early_valid, test, early)[0]
    early_yard = line_yardstick(tidy, test, early_pred)
    print("\nSame, earlier games only (no availability or game market features)")
    print(early_yard.round(3).to_string())

    keys = ["espn_game_id", "espn_player_id", "player_key", "player_name", "team", "tip_utc"]
    out = test[[*keys, *TARGETS]].copy()
    for stat, values in pred["mean"].items():
        out[f"pred_{stat}"] = values
    for kind in ("median", "low", "high"):
        for stat, values in pred[kind].items():
            out[f"{kind}_{stat}"] = values
    tag = "_ahead" if ahead else ""  # the ahead run never overwrites the tip-off outputs
    out.to_parquet(tidy / f"statmodel_predictions{tag}.parquet", index=False)
    # The whole range for each stat: P(result <= k), rows in the same order as the table.
    np.savez_compressed(
        tidy / f"statmodel_ranges{tag}.npz", **{k: v.astype("float32") for k, v in cdfs.items()}
    )
    print(f"\nwrote {tidy / f'statmodel_predictions{tag}.parquet'} ({len(out):,} rows)")

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="statmodel-wide"):
            mlflow.log_params(
                {"features": len(dictionary), "train_through": TRAIN_THROUGH}
                | {"validation": VALIDATION}
                | {f"best_{t}": best[t] for t in TARGETS}
            )
            for stat, row in report.iterrows():
                mlflow.log_metric(f"test_miss_{stat}".replace("+", "_"), float(row["average miss"]))
            for stat, row in spreads.iterrows():
                tag = stat.replace("+", "_")
                mlflow.log_param(f"range_{tag}", row["shape"])
                mlflow.log_metric(f"range_below_10_{tag}", float(row["below 10%"]))
                mlflow.log_metric(f"range_log_loss_{tag}", float(row["log loss"]))
            for name, row in yard.iterrows():
                tag = name.replace("+", "_")
                mlflow.log_metric(f"line_rows_model_{tag}", float(row["model (half-point)"]))
                early_miss = float(early_yard.loc[name, "model (half-point)"])
                mlflow.log_metric(f"line_rows_model_early_{tag}", early_miss)
                mlflow.log_metric(f"line_rows_line_{tag}", float(row["closing line"]))
            mlflow.log_dict(
                json.loads(families.to_json(orient="index")), "validation_families.json"
            )
            if groups is not None:
                mlflow.log_dict(json.loads(groups.to_json(orient="index")), "group_test.json")
        print(f"logged to Databricks MLflow experiment {EXPERIMENT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_mini"))
    ap.add_argument("--skip-groups", action="store_true", help="skip the leave-one-group-out test")
    ap.add_argument(
        "--validation-only",
        action="store_true",
        help="stop after the validation tables; the test seasons are not scored",
    )
    ap.add_argument("--mlflow", action="store_true", help="log the run to Databricks MLflow")
    ap.add_argument(
        "--kept",
        action="store_true",
        help="use the pruned feature lists (kept_features_<model>.txt in --tidy-dir)",
    )
    ap.add_argument("--tuned", type=Path, help="JSON of tuned settings per model")
    ap.add_argument(
        "--ahead",
        action="store_true",
        help="the ahead model: late groups left out; with --kept, kept_features_ahead_<model>.txt; "
        "outputs statmodel_predictions_ahead.parquet and statmodel_ranges_ahead.npz",
    )
    args = ap.parse_args()
    run(
        args.tidy_dir,
        args.skip_groups,
        args.mlflow,
        args.validation_only,
        args.kept,
        args.tuned,
        args.ahead,
    )


if __name__ == "__main__":
    main()
