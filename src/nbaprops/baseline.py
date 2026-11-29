"""Baseline model: does anything in the feature table beat the closing price?

Target: did the player go over the sportsbooks' closing line (pushes dropped). Three
models, each scored on seasons the model never saw:

    market        the no-vig closing price itself (the benchmark to beat)
    recalibrated  logistic regression on the price, the market and the postseason flag:
                  the known under lean (catalog A2, A6) and nothing else
    boosted       gradient-boosted trees (scikit-learn HistGradientBoostingClassifier) on
                  every feature the EDA catalog marked "include"

Train: seasons through 2024-25 (with their postseasons). Test: 2025-26 onward.

Expected (written before the first run, 2026-11-29): no model beats the price by enough
to bet. Log loss improves on the market by about 0.0005 at most; returns on the bets a
model selects sit between -3% and +1% and are not distinguishable from zero.

    uv run --group model python -m nbaprops.baseline
    uv run --group model python -m nbaprops.baseline --mlflow   # also log to Databricks

With --mlflow the run is logged to the Databricks workspace in ~/.databrickscfg (profile
DEFAULT). Training itself runs on this machine, so it uses no Databricks compute.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from nbaprops.features import FEATURES, MARKETS

LAST_TRAIN_SEASON = 2025  # ESPN labels a season by its end year: 2025 = 2024-25
MARKET_NAMES = [name for name, _ in MARKETS.values()]
BOOSTED_PARAMS = dict(
    max_iter=300,
    learning_rate=0.03,
    max_depth=3,
    min_samples_leaf=200,
    l2_regularization=1.0,
    random_state=42,
)
THRESHOLDS = [0.0, 0.02, 0.05]  # bet when the expected return per 1 staked exceeds this
EXPERIMENT = "/Shared/nba-props-baseline"


def design(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Model inputs: the listed columns plus one indicator per market."""
    x = df[cols].copy()
    for name in MARKET_NAMES:
        x[f"is_{name}"] = (df.market_name == name).astype(float)
    return x


def recal_design(df: pd.DataFrame) -> pd.DataFrame:
    x = design(df, ["logit_p", "post"])
    for name in MARKET_NAMES:
        x[f"post_x_{name}"] = x[f"is_{name}"] * df.post
    return x


def clustered_se(profit: pd.Series, games: pd.Series) -> float:
    """Standard error of mean profit per bet, treating bets in the same game as one cluster."""
    mean = profit.mean()
    by_game = (profit - mean).groupby(games).sum()
    k = len(by_game)
    return float(np.sqrt(k / (k - 1) * (by_game**2).sum()) / len(profit)) if k > 1 else np.nan


def bets(test: pd.DataFrame, q: np.ndarray, threshold: float) -> dict:
    """Bet the side whose expected return at the average sportsbook price beats the threshold."""
    ev_over = q * (1 + test.over_profit) - 1
    ev_under = (1 - q) * (1 + test.under_profit) - 1
    side = np.where(ev_over >= ev_under, "over", "under")
    ev = np.maximum(ev_over, ev_under)
    won = np.where(side == "over", test.over == 1, test.over == 0)
    payout = np.where(side == "over", test.over_profit, test.under_profit)
    profit = pd.Series(np.where(won, payout, -1.0), index=test.index)[ev > threshold]
    if profit.empty:
        return {"bets": 0}
    return {
        "bets": len(profit),
        "share_under": float((side[ev > threshold] == "under").mean()),
        "win_rate": float(won[ev > threshold].mean()),
        "return": float(profit.mean()),
        "se": clustered_se(profit, test.espn_game_id[profit.index]),
    }


def evaluate(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, betting = {}, {}
    for name, q in preds.items():
        scores[name] = {
            "log_loss": log_loss(test.over, q),
            "brier": brier_score_loss(test.over, q),
            "mean_pred": q.mean(),
        }
        if name != "market":  # the market never has an edge against its own price
            for t in THRESHOLDS:
                betting[(name, t)] = bets(test, q, t)
    return pd.DataFrame(scores).T, pd.DataFrame(betting).T


def run(features: Path, use_mlflow: bool) -> None:
    df = pd.read_parquet(features)
    train = df[df.season <= LAST_TRAIN_SEASON]
    test = df[df.season > LAST_TRAIN_SEASON]
    print(
        f"train {len(train):,} player-game-markets ({train.espn_game_id.nunique():,} games),"
        f" test {len(test):,} ({test.espn_game_id.nunique():,} games)"
    )

    recal = LogisticRegression(C=1.0, max_iter=1000).fit(recal_design(train), train.over)
    boosted = HistGradientBoostingClassifier(**BOOSTED_PARAMS).fit(
        design(train, FEATURES), train.over
    )
    x_test = design(test, FEATURES)
    preds = {
        "market": test.p_market.to_numpy(),
        "recalibrated": recal.predict_proba(recal_design(test))[:, 1],
        "boosted": boosted.predict_proba(x_test)[:, 1],
    }
    scores, betting = evaluate(test, preds)
    print(f"\nTest scores (lower log loss and Brier = better; over rate {test.over.mean():.4f})")
    print(scores.round(5).to_string())
    print("\nBets on the test seasons at the average sportsbook price (se clustered by game)")
    print(betting.round(4).to_string())
    print("\nBoosted model by phase and market, threshold 0.02")
    for label, mask in {
        "regular season": test.post == 0,
        "postseason": test.post == 1,
        **{name: test.market_name == name for name in MARKET_NAMES},
    }.items():
        print(f"  {label:15s}", bets(test[mask], preds["boosted"][mask.to_numpy()], 0.02))

    imp = permutation_importance(
        boosted, x_test, test.over, scoring="neg_log_loss", n_repeats=3, random_state=42
    )
    importance = pd.Series(imp.importances_mean, index=x_test.columns).sort_values(ascending=False)
    print("\nPermutation importance on the test seasons (rise in log loss when shuffled)")
    print(importance.head(12).round(5).to_string())

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="baseline"):
            mlflow.log_params(
                {
                    **BOOSTED_PARAMS,
                    "last_train_season": LAST_TRAIN_SEASON,
                    "features": len(FEATURES),
                }
            )
            mlflow.log_metrics({"train_rows": len(train), "test_rows": len(test)})
            for model, row in scores.iterrows():
                mlflow.log_metrics({f"{model}_{k}": float(v) for k, v in row.items()})
            for (model, t), row in betting.iterrows():
                tag = f"{model}_t{int(t * 100):02d}"
                mlflow.log_metrics({f"{tag}_{k}": float(v) for k, v in row.dropna().items()})
            mlflow.log_dict(importance.round(6).to_dict(), "permutation_importance.json")
            mlflow.sklearn.log_model(boosted, name="boosted", input_example=x_test.head(5))
        print(f"\nlogged to Databricks MLflow experiment {EXPERIMENT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", type=Path, default=Path("data/tidy_mini/features_close.parquet"))
    ap.add_argument("--mlflow", action="store_true", help="log the run to Databricks MLflow")
    args = ap.parse_args()
    run(args.features, args.mlflow)


if __name__ == "__main__":
    main()
