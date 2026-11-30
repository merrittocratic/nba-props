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
    train       2023 playoffs and 2023-24
    validation  2024-25: compare the families and the feature groups here
    test        2025-26 onward: scored once, by models refitted on train + validation

The closing prop line is a yardstick only. On test player-games that had a line, the
model's miss is set beside the line's miss. A line is a half-point number near the middle
of the distribution, so the model is put in the same form first: the half-point number
that splits its own predicted range most evenly (negative binomial range, fitted on
validation). Comparing a decimal prediction with a half-point line flatters the model on
low-count stats such as threes.

Two versions are scored against the line: every feature, and "earlier games only", which
drops the availability and game market groups (known shortly before tip-off).

Expected (written before the first run, 2026-11-29): on players with a line, points miss
by 4.95-5.00 (line 4.84; the 10-input model in nbaprops.negbin 5.09), rebounds 2.00-2.02
(line 1.99), assists about 1.55 (line 1.54), threes level with the line (1.13). Boosted
trees beat ridge by 1-2%. Minutes x rate is about level with boosted. Form, role and
availability carry most of it; shots and on-floor rates add under 0.5% each.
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
LATE_GROUPS = ["availability", "game market"]  # known shortly before tip-off
EXPERIMENT = "/Shared/nba-props-baseline"


def boosted(loss: str = "poisson") -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss=loss, **BOOSTED)


def fit_predict(family: str, target: str, train: pd.DataFrame, score: pd.DataFrame, cols):
    """Fit one family for one target on `train`; return its predictions for `score`."""
    if family == "10-game average":
        recent = score[[f"{target}_avg10", f"{target}_season", f"{target}_career"]].astype(float)
        return recent.bfill(axis=1).iloc[:, 0].fillna(train[target].mean()).to_numpy()
    if family == "ridge":
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # columns that are entirely blank in a small fit
            model.fit(train[cols], train[target])
        return np.clip(model.predict(score[cols]), 0, None)
    if family == "boosted" or target == "minutes":
        return boosted().fit(train[cols], train[target]).predict(score[cols])
    # minutes x rate
    minutes = boosted().fit(train[cols], train.minutes).predict(score[cols])
    long = train[train.minutes >= MIN_RATE_MINUTES]
    rate = boosted().fit(long[cols], long[target] / long.minutes * 36, sample_weight=long.minutes)
    return rate.predict(score[cols]) / 36 * minutes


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


def group_test(train, score, dictionary: pd.DataFrame) -> pd.DataFrame:
    """Boosted model refitted with one feature group left out at a time.

    The figure is the percentage change in average miss on the validation season: above
    zero means the model got worse without the group, so the group was helping.
    """
    cols = dictionary.name.tolist()
    base = {t: mae(score[t], fit_predict("boosted", t, train, score, cols)) for t in TARGETS}
    rows = {}
    for group, names in dictionary.groupby("group", sort=False).name:
        kept = [c for c in cols if c not in set(names)]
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


def spread_report(actual, mean, alpha: float, seed: int = 42) -> dict:
    """Median of each predicted range, and where the results fell in it."""
    mean = np.clip(np.asarray(mean, float), 0.05, None)
    r = 1 / alpha
    p = r / (r + mean)
    u = np.random.default_rng(seed).uniform(size=len(mean))
    position = stats.nbinom.cdf(actual - 1, r, p) + u * stats.nbinom.pmf(actual, r, p)
    # The model's own half-point line: the k + 0.5 that splits its range most evenly.
    median = stats.nbinom.ppf(0.5, r, p)
    lower = np.clip(median - 1, 0, None)
    even = np.abs(stats.nbinom.cdf(lower, r, p) - 0.5) < np.abs(
        stats.nbinom.cdf(median, r, p) - 0.5
    )
    return {
        "median": np.where(even, lower, median) + 0.5,
        "below 10%": float((position < 0.1).mean()),
        "below 50%": float((position < 0.5).mean()),
        "below 90%": float((position < 0.9).mean()),
        "inside 80% range": float(((position >= 0.1) & (position < 0.9)).mean()),
    }


def final_predictions(best, fit_all, valid, valid_preds, test, cols) -> tuple[dict, dict]:
    """Best family per target refitted on train + validation, scored on test.

    Returns ({"mean": ..., "median": ...} by stat, range report by stat). "median" holds
    the model's own half-point line.
    """
    pred, spreads = {"mean": {}, "median": {}}, {}
    for t in TARGETS:
        pred["mean"][t] = fit_predict(best[t], t, fit_all, test, cols)
    for combo, parts in COMBOS.items():
        pred["mean"][combo] = sum(pred["mean"][part] for part in parts)
    for stat in [*STATS, *COMBOS]:
        parts = COMBOS.get(stat, [stat])
        valid_mean = sum(valid_preds[(best[part], part)] for part in parts)
        alpha = fit_spread(valid[parts].sum(axis=1).to_numpy(), valid_mean)
        spread = spread_report(test[parts].sum(axis=1).to_numpy(), pred["mean"][stat], alpha)
        pred["median"][stat] = spread.pop("median")
        spreads[stat] = {"alpha": alpha, **spread}
    return pred, spreads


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


def run(tidy: Path, skip_groups: bool, use_mlflow: bool) -> None:
    df = pd.read_parquet(tidy / "features_wide.parquet")
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    cols = dictionary.name.tolist()
    early = dictionary[~dictionary.group.isin(LATE_GROUPS)].name.tolist()
    train = df[df.season <= TRAIN_THROUGH]
    valid = df[df.season == VALIDATION]
    fit_all = df[df.season <= VALIDATION]
    test = df[df.season > VALIDATION].reset_index(drop=True)
    print(
        f"{len(cols)} features | train {len(train):,} player-games, validation {len(valid):,},"
        f" test {len(test):,}"
    )

    families, valid_preds = compare_families(train, valid, cols)
    print("\nValidation season (2024-25): average miss by model family")
    print(families.round(3).to_string())
    best = {t: families[t].idxmin() for t in TARGETS}
    print("best family per target:", best)

    late = {t: mae(valid[t], fit_predict("boosted", t, train, valid, early)) for t in TARGETS}
    with_late = families.loc["boosted", TARGETS]
    print("\nValidation: boosted model without the two late groups (availability, game market)")
    print(
        pd.DataFrame({"all features": with_late, "earlier games only": pd.Series(late)})
        .assign(change_pct=lambda d: (d["earlier games only"] / d["all features"] - 1) * 100)
        .round(3)
        .to_string()
    )

    groups = None
    if not skip_groups:
        groups = group_test(train, valid, dictionary)
        print("\nValidation: % change in average miss when one feature group is left out")
        print("(above zero = the group was helping)")
        print(groups.round(2).to_string())

    # Final models: the best family per target, refitted on train + validation.
    pred, spreads = final_predictions(best, fit_all, valid, valid_preds, test, cols)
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
    print("\nTest: where results fell in the predicted range (negative binomial)")
    print(spreads.round(3).to_string())
    yard = line_yardstick(tidy, test, pred)
    print("\nTest: average miss on player-games that had a closing prop line (every feature)")
    print(yard.round(3).to_string())
    early_valid = {(best[t], t): fit_predict(best[t], t, train, valid, early) for t in TARGETS}
    early_pred, _ = final_predictions(best, fit_all, valid, early_valid, test, early)
    early_yard = line_yardstick(tidy, test, early_pred)
    print("\nSame, earlier games only (no availability or game market features)")
    print(early_yard.round(3).to_string())

    keys = ["espn_game_id", "espn_player_id", "player_key", "player_name", "team", "tip_utc"]
    out = test[[*keys, *TARGETS]].copy()
    for stat, values in pred["mean"].items():
        out[f"pred_{stat}"] = values
    for stat, values in pred["median"].items():
        out[f"median_{stat}"] = values
    for stat, row in spreads.iterrows():
        out[f"alpha_{stat}"] = row.alpha
    out.to_parquet(tidy / "statmodel_predictions.parquet", index=False)
    print(f"\nwrote {tidy / 'statmodel_predictions.parquet'} ({len(out):,} rows)")

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="statmodel-wide"):
            mlflow.log_params(
                {"features": len(cols), "train_through": TRAIN_THROUGH, "validation": VALIDATION}
                | {f"best_{t}": best[t] for t in TARGETS}
            )
            for stat, row in report.iterrows():
                mlflow.log_metric(f"test_miss_{stat}".replace("+", "_"), float(row["average miss"]))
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
    ap.add_argument("--mlflow", action="store_true", help="log the run to Databricks MLflow")
    args = ap.parse_args()
    run(args.tidy_dir, args.skip_groups, args.mlflow)


if __name__ == "__main__":
    main()
