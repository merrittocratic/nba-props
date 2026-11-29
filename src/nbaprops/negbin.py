"""Negative binomial model: the full distribution of a player's stat, not just over/under.

For each market the stat is modelled as a count with

    mean        mu    = exp(b0 + b . x)          how much he is expected to produce
    dispersion  alpha = exp(g0 + g . z)          variance = mu + alpha x mu^2

alpha = 0 is a Poisson count; larger alpha means results are more spread out than that.
Both parts are fitted together by maximum likelihood (scipy L-BFGS, exact gradient),
one fit per market. From (mu, alpha) the model gives the probability of going over any
line, so one fit prices the main line and every rung of a ladder.

Two versions:
    anchored       sees the closing line and price; its job is the shape around the line
    features only  box-score and game-context inputs, never the line; shows how much the
                   line knows that our features do not

Train: seasons through 2024-25. Test: 2025-26 onward.

Expected (written before the first run, 2026-11-29): anchored matches the market's log
loss at the main line (within 0.0005) and does not beat it. Features only is worse than
a coin flip against the line (log loss above 0.693) and misses points by about 5% more
than the line does. At ladder rungs the anchored model is within about 2 points of the
books' no-vig prices for points and the combined markets, 3 to 5 points for rebounds,
assists and threes. Three-point share widens the points distribution (catalog B1). Bets
where the model disagrees with a ladder price lose money.

    uv run --group model python -m nbaprops.negbin
    uv run --group model python -m nbaprops.negbin --mlflow   # also log to Databricks
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from nbaprops.baseline import EXPERIMENT, LAST_TRAIN_SEASON, bets
from nbaprops.features import DFS, MARKETS, PG, implied, main_lines, profit

MARKET_NAMES = {key: name for key, (name, _) in MARKETS.items()}
# Mean and dispersion inputs per version. Blanks are filled with the training mean.
SPECS = {
    "anchored": (
        ["log_line", "logit_p", "post", "line_vs_avg10", "streak", "trend", "shortfall",
         "team_vs_season", "back_to_back"],
        ["log_line", "three_share", "volatility", "post"],
    ),
    "features only": (
        ["log_avg10", "log_season_avg", "level", "trend", "started_last", "post",
         "log_team_implied", "team_vs_season", "back_to_back", "home"],
        ["log_avg10", "three_share", "volatility", "post"],
    ),
}  # fmt: skip
MIN_ALPHA = 1e-4
LADDER_STEPS = ([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], ["3+ below", "2 below", "1 below", "main",
                                                     "1 above", "2 above", "3+ above"])  # fmt: skip
BET_THRESHOLD = 0.05


@dataclass
class Fit:
    """One market's fitted model: standardised inputs, mean and dispersion coefficients."""

    mean_cols: list[str]
    disp_cols: list[str]
    center: pd.Series
    scale: pd.Series
    beta: np.ndarray
    gamma: np.ndarray

    def _inputs(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        x = (df[cols].fillna(self.center[cols]) - self.center[cols]) / self.scale[cols]
        return np.column_stack([np.ones(len(df)), x.to_numpy(float)])

    def params(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Mean and dispersion for each row."""
        mu = np.exp(self._inputs(df, self.mean_cols) @ self.beta)
        alpha = np.exp(self._inputs(df, self.disp_cols) @ self.gamma)
        return mu, np.maximum(alpha, MIN_ALPHA)

    def over(self, params: tuple, line: np.ndarray) -> np.ndarray:
        return prob_over(*params, line)

    def coefficients(self) -> dict:
        def named(cols: list[str], values: np.ndarray) -> dict:
            return dict(zip(["intercept", *cols], values.round(4).tolist(), strict=True))

        return {
            "mean": named(self.mean_cols, self.beta),
            "dispersion": named(self.disp_cols, self.gamma),
        }


def add_inputs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_line"] = np.log(df.line)
    df["log_avg10"] = np.log(df.avg10 + 0.5)
    df["log_season_avg"] = np.log(df.season_avg.fillna(df.avg10) + 0.5)
    df["log_team_implied"] = np.log(df.team_implied)
    return df


def neg_loglik(theta: np.ndarray, x: np.ndarray, z: np.ndarray, y: np.ndarray):
    """Average negative log-likelihood and its gradient."""
    k = x.shape[1]
    mu = np.exp(np.clip(x @ theta[:k], -10, 10))
    r = np.exp(-np.clip(z @ theta[k:], -12, 5))  # r = 1 / alpha
    ll = (
        special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
        + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))
    )  # fmt: skip
    d_mean = (y - mu) * r / (r + mu)
    d_r = special.digamma(y + r) - special.digamma(r) + np.log(r / (r + mu)) + 1
    d_r -= (r + y) / (r + mu)
    grad = np.concatenate([x.T @ d_mean, z.T @ (-r * d_r)])
    return -ll.mean(), -grad / len(y)


def fit(train: pd.DataFrame, mean_cols: list[str], disp_cols: list[str]) -> Fit:
    cols = list(dict.fromkeys([*mean_cols, *disp_cols]))
    center, scale = train[cols].mean(), train[cols].std().replace(0, 1)
    model = Fit(mean_cols, disp_cols, center, scale, np.zeros(0), np.zeros(0))
    x, z = model._inputs(train, mean_cols), model._inputs(train, disp_cols)
    y = train.actual.to_numpy(float)
    start = np.zeros(x.shape[1] + z.shape[1])
    start[0] = np.log(y.mean())
    start[x.shape[1]] = np.log(0.1)
    res = optimize.minimize(neg_loglik, start, args=(x, z, y), jac=True, method="L-BFGS-B")
    model.beta, model.gamma = res.x[: x.shape[1]], res.x[x.shape[1] :]
    return model


def prob_over(mu: np.ndarray, alpha: np.ndarray, line: np.ndarray) -> np.ndarray:
    """P(stat > line), given no push (a whole-number line can land exactly on the line)."""
    r = 1 / alpha
    p = r / (r + mu)
    over = stats.nbinom.sf(np.floor(line), r, p)
    whole = np.mod(line, 1) == 0
    push = np.where(whole, stats.nbinom.pmf(np.floor(line), r, p), 0.0)
    return over / (1 - push)


def pit(mu: np.ndarray, alpha: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Where each result fell in its predicted distribution, 0 to 1 (uniform if calibrated).

    Counts are lumpy, so the position is drawn at random within the result's own step.
    """
    r = 1 / alpha
    p = r / (r + mu)
    u = np.random.default_rng(seed).uniform(size=len(y))
    return stats.nbinom.cdf(y - 1, r, p) + u * stats.nbinom.pmf(y, r, p)


def log_loss(y: np.ndarray, q: np.ndarray) -> float:
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


def ladder_rungs(tidy: Path) -> pd.DataFrame:
    """Every closing rung with both prices at sportsbooks that post more than one line."""
    cols = [
        "event_id", "espn_game_id", "kind", "book", "market", "player_key", "point",
        "over_price", "under_price", "actual", "result", "player_status",
    ]  # fmt: skip
    po = pd.read_parquet(
        tidy / "prop_outcomes.parquet",
        columns=cols,
        filters=[("kind", "==", "close"), ("market", "in", list(MARKETS))],
    )
    for c in ("kind", "book", "market", "result", "player_status"):
        po[c] = po[c].astype(str)
    po = po[
        (po.player_status == "played")
        & po.result.isin(["over", "under"])
        & (po.point > 0)
        & ~po.book.isin(DFS)
        & po.over_price.notna()
        & po.under_price.notna()
    ]
    io, iu = implied(po.over_price), implied(po.under_price)
    po["p_over"] = io / (io + iu)
    own = main_lines(po)[["book", *PG, "point"]].rename(columns={"point": "book_main"})
    po = po.merge(own, on=["book", *PG])
    po = po[po.groupby(["book", *PG]).point.transform("nunique") > 1]
    po["over"] = (po.result == "over").astype(int)
    po["over_profit"], po["under_profit"] = profit(po.over_price), profit(po.under_price)
    po["step"] = po.point - po.book_main
    keep = ["book", *PG, "point", "book_main", "step", "p_over", "over", "over_profit",
            "under_profit"]  # fmt: skip
    return po[keep].rename(columns={"p_over": "p_rung"})


def score_market(test: pd.DataFrame, fits: dict[str, Fit]) -> dict:
    y, over = test.actual.to_numpy(float), test.over.to_numpy(float)
    row = {
        "n": len(test),
        "miss: line": float(np.abs(y - test.line).mean()),
        "logloss: market": log_loss(over, test.p_market.to_numpy()),
        "over rate": float(over.mean()),
        "mean P(over): market": float(test.p_market.mean()),
    }
    for name, model in fits.items():
        mu, alpha = model.params(test)
        u = pit(mu, alpha, y)
        row |= {
            f"miss: {name}": float(np.abs(y - mu).mean()),
            f"logloss: {name}": log_loss(over, prob_over(mu, alpha, test.line.to_numpy())),
            f"mean P(over): {name}": float(prob_over(mu, alpha, test.line.to_numpy()).mean()),
            f"alpha: {name}": float(np.median(alpha)),
            f"below 10%: {name}": float((u < 0.1).mean()),
            f"below 50%: {name}": float((u < 0.5).mean()),
            f"below 90%: {name}": float((u < 0.9).mean()),
        }
    return row


def rung_probs(rungs: pd.DataFrame, test: pd.DataFrame, fits: dict) -> pd.DataFrame:
    """Each market's fitted over probability (q) at every rung of that market."""
    edges, labels = LADDER_STEPS
    parts = []
    for market, model in fits.items():
        rows = test[test.market == market]
        params = model.params(rows)
        names = [f"param{i}" for i in range(len(params))]
        r = rungs.merge(rows[PG].assign(**dict(zip(names, params, strict=True))), on=PG)
        r["q"] = model.over(tuple(r[n].to_numpy() for n in names), r.point.to_numpy())
        parts.append(r.drop(columns=names))
    r = pd.concat(parts, ignore_index=True)
    r["market_name"] = r.market.map(MARKET_NAMES)
    r["rung"] = pd.cut(r.step, [-np.inf, *edges, np.inf], labels=labels, right=False)
    r["off"] = (r.q - r.p_rung).abs()
    return r


def ladder_test(rungs: pd.DataFrame, test: pd.DataFrame, fits: dict[str, Fit]) -> pd.DataFrame:
    """Anchored model against the books' own prices at rungs off the main line."""
    r = rung_probs(rungs, test, fits)
    table = r.groupby(["market_name", "rung"], observed=True).agg(
        n=("over", "size"),
        over_rate=("over", "mean"),
        book_price=("p_rung", "mean"),
        model=("q", "mean"),
        avg_abs_diff=("off", "mean"),
    )
    print("\nLadder rungs on the test seasons: actual over rate, book no-vig price, model")
    print(table.round(3).to_string())
    off_main = r[r.rung != "main"]
    summary = {}
    for name, d in off_main.groupby("market_name"):
        summary[name] = {
            "rungs": len(d),
            "avg_abs_diff": d.off.mean(),
            "logloss: book": log_loss(d.over.to_numpy(float), d.p_rung.to_numpy()),
            "logloss: model": log_loss(d.over.to_numpy(float), d.q.to_numpy()),
            **{f"bet {k}": v for k, v in bets(d, d.q.to_numpy(), BET_THRESHOLD).items()},
        }
    return pd.DataFrame(summary).T


def run(tidy: Path, use_mlflow: bool) -> None:
    df = add_inputs(pd.read_parquet(tidy / "features_close.parquet"))
    train, test = df[df.season <= LAST_TRAIN_SEASON], df[df.season > LAST_TRAIN_SEASON]
    print(f"train {len(train):,} player-game-markets, test {len(test):,}")
    scores, anchored, coefs = {}, {}, {}
    for market, name in MARKET_NAMES.items():
        tr, te = train[train.market == market], test[test.market == market]
        # Features only needs a 10-game average; score both versions on the same rows.
        tr, te = tr[tr.avg10.notna()], te[te.avg10.notna()]
        fits = {v: fit(tr, *cols) for v, cols in SPECS.items()}
        scores[name] = score_market(te, fits)
        anchored[market] = fits["anchored"]
        coefs[name] = {v: f.coefficients() for v, f in fits.items()}
    scores = pd.DataFrame(scores).T
    print("\nTest seasons, by market (miss = average absolute error of the predicted mean)")
    show = ["n", "miss: line", "miss: anchored", "miss: features only"]
    print(scores[show].round(3).to_string())
    print("\nLog loss for over/under at the main line (lower = better; coin flip = 0.6931)")
    print(scores[[c for c in scores if c.startswith("logloss")]].round(5).to_string())
    print("\nOver rate at the main line against each model's average probability")
    print(
        scores[["over rate", *[c for c in scores if c.startswith("mean P")]]].round(4).to_string()
    )
    print("\nCalibration: share of results below the model's 10%, 50% and 90% points")
    print(scores[[c for c in scores if c.startswith("below")]].round(3).to_string())
    print("\nDispersion (median alpha), and anchored coefficients on standardised inputs")
    print(scores[[c for c in scores if c.startswith("alpha")]].round(4).to_string())
    for name, c in coefs.items():
        print(f"  {name:12s} mean {c['anchored']['mean']}")
        print(f"  {'':12s} dispersion {c['anchored']['dispersion']}")

    ladder = ladder_test(ladder_rungs(tidy), test[test.avg10.notna()], anchored)
    print(f"\nRungs off the main line; bets where expected return exceeds {BET_THRESHOLD:.0%}")
    print(ladder.round(4).to_string())

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="negbin"):
            mlflow.log_params({"last_train_season": LAST_TRAIN_SEASON, "model": "negbin"})
            for name, row in scores.iterrows():
                tag = name.replace("+", "_")
                metrics = {
                    f"{tag}_{k}".replace(": ", "_").replace(" ", "_").replace("%", "pct"): v
                    for k, v in row.items()
                }
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.log_dict(coefs, "coefficients.json")
            mlflow.log_dict(json.loads(ladder.to_json(orient="index")), "ladder_test.json")
        print(f"\nlogged to Databricks MLflow experiment {EXPERIMENT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_mini"))
    ap.add_argument("--mlflow", action="store_true", help="log the run to Databricks MLflow")
    args = ap.parse_args()
    run(args.tidy_dir, args.mlflow)


if __name__ == "__main__":
    main()
