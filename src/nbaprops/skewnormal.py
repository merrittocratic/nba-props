"""Skew-normal model for points and the combined markets: a shape the data can choose.

The negative binomial ties skew to spread, and for points, points+rebounds and
points+rebounds+assists it comes out too lopsided (see nbaprops.negbin). Here the stat is
a rounded draw from a skew-normal curve with

    location  loc   = exp(b0 + b . x)      where the curve sits
    width     width = exp(g0 + g . z)      how spread out it is
    shape     a = h0 + h . log(line)       0 = symmetric bell, above 0 = longer upper
                                           tail; allowed to change with the line

A result of y means the draw fell between y - 0.5 and y + 0.5 (anything below 0.5 is 0).
Inputs are the anchored set from nbaprops.negbin, so the two models differ only in shape.
Fitted by maximum likelihood (scipy L-BFGS, exact gradient), one fit per market.

Expected (written before the first run, 2026-11-29): the share of results below the
model's median moves from about 47% to 49-51%, and below its 90% point from about 91.5%
to 89.5-90.5%. Fitted skewness is positive, about half the negative binomial's. Average
P(over) at the main line is within 1 point of the actual over rate and log loss within
0.0005 of the market. At ladder rungs the average difference from book prices falls from
about 4 points to 2-3, the number of bets at the 5% threshold falls by at least half, and
the pooled return is between -1% and +2%, not distinguishable from zero: most of the
negative binomial's ladder result was its shape error.

Result: calibration, skewness and the bet count came out as expected. The rest did not.
The free fit is worse than the market at the main line (log loss 0.0015-0.0021 higher):
it prices the over 4 to 10 points too high for lines under 9.5 and about 2 too low for
lines over 14.5, and letting the shape change with the line did not cure that. The ladder
return rose to +3.7% (se 1.4%) instead of vanishing.

So a third version, "pinned", was added. Expected for it (written before its first run):
within 1.5 points of the over rate in every line band, main-line log loss within 0.0005
of the market, fewer bets than the free fit, pooled ladder return between 0% and +3%.
Result: the first three held; the return was +8.9% (se 2.2%) on 9,482 bets. Three
quarters of those bets are rungs where the sportsbook's own main line differs from the
market's most common line, and they carry the return; where the lines agree the return
is +2.7% (se 3.9%). The lead is a sportsbook out of step with the market, not the shape.

    uv run --group model python -m nbaprops.skewnormal
    uv run --group model python -m nbaprops.skewnormal --mlflow   # also log to Databricks
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special
from sklearn.linear_model import LogisticRegression

from nbaprops import negbin
from nbaprops.baseline import EXPERIMENT, LAST_TRAIN_SEASON, bets, clustered_se
from nbaprops.negbin import BET_THRESHOLD, MARKET_NAMES, SPECS, Fit, log_loss

SHAPE_MARKETS = ["player_points", "player_points_rebounds", "player_points_rebounds_assists"]
MIN_PROB = 1e-15
FAR_BELOW = -1e3  # stands in for "no lower edge" when the result is 0
SHAPE_COLS = ["log_line"]  # low lines sit near the floor of 0, so skew depends on the line
LINE_BANDS = [0, 9.5, 14.5, 19.5, 24.5, 34.5, np.inf]
RECAL_COLS = ["logit_p", "post"]


def cdf(t: np.ndarray, loc: np.ndarray, width: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Share of the skew-normal curve at or below t."""
    z = (t - loc) / width
    return np.clip(special.ndtr(z) - 2 * special.owens_t(z, shape), 0.0, 1.0)


def moments(loc: np.ndarray, width: np.ndarray, shape: np.ndarray):
    """Mean, standard deviation and skewness of the curve (before rounding)."""
    delta = shape / np.sqrt(1 + shape**2)
    m = delta * np.sqrt(2 / np.pi)
    sd = width * np.sqrt(1 - m**2)
    skew = (4 - np.pi) / 2 * m**3 / (1 - m**2) ** 1.5
    return loc + width * m, sd, skew


def prob_over(loc, width, shape, line: np.ndarray) -> np.ndarray:
    """P(stat > line), given no push (a whole-number line can land exactly on the line)."""
    k = np.floor(line)
    over = 1 - cdf(k + 0.5, loc, width, shape)
    whole = np.mod(line, 1) == 0
    push = np.where(whole, cdf(k + 0.5, loc, width, shape) - cdf(k - 0.5, loc, width, shape), 0.0)
    return over / (1 - push)


def pit(loc, width, shape, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Where each result fell in its predicted distribution, 0 to 1 (uniform if calibrated)."""
    lo = np.where(y > 0, cdf(y - 0.5, loc, width, shape), 0.0)
    hi = cdf(y + 0.5, loc, width, shape)
    return lo + np.random.default_rng(seed).uniform(size=len(y)) * (hi - lo)


@dataclass
class SkewFit(Fit):
    """One market's fit: beta gives the location, gamma the width, shape the skew."""

    shape_cols: list[str] = field(default_factory=list)
    shape: np.ndarray = field(default_factory=lambda: np.zeros(1))

    def params(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        loc = np.exp(self._inputs(df, self.mean_cols) @ self.beta)
        width = np.exp(self._inputs(df, self.disp_cols) @ self.gamma)
        return loc, width, self._inputs(df, self.shape_cols) @ self.shape

    def over(self, params: tuple, line: np.ndarray) -> np.ndarray:
        return prob_over(*params, line)

    def coefficients(self) -> dict:
        c = super().coefficients()
        names = ["intercept", *self.shape_cols]
        shape = dict(zip(names, self.shape.round(4).tolist(), strict=True))
        return {"location": c["mean"], "width": c["dispersion"], "shape": shape}


def neg_loglik(theta: np.ndarray, x: np.ndarray, z: np.ndarray, w: np.ndarray, y: np.ndarray):
    """Average negative log-likelihood and its gradient (x: location, z: width, w: shape)."""
    k, m = x.shape[1], z.shape[1]
    loc = np.exp(np.clip(x @ theta[:k], -10, 10))
    width = np.exp(np.clip(z @ theta[k : k + m], -5, 5))
    a = w @ theta[k + m :]
    hi = (y + 0.5 - loc) / width
    lo = np.where(y > 0, (y - 0.5 - loc) / width, FAR_BELOW)

    def below(v):  # share of the standard curve at or below v
        return special.ndtr(v) - 2 * special.owens_t(v, a)

    def density(v):
        return 2 * np.exp(-0.5 * v**2) / np.sqrt(2 * np.pi) * special.ndtr(a * v)

    def d_shape(v):  # change in below(v) per unit of shape
        return -np.exp(-0.5 * v**2 * (1 + a**2)) / (np.pi * (1 + a**2))

    prob = np.maximum(below(hi) - below(lo), MIN_PROB)
    f_hi, f_lo = density(hi), density(lo)
    d_loc = -(f_hi - f_lo) / width * loc / prob
    d_width = -(hi * f_hi - lo * f_lo) / prob
    d_a = (d_shape(hi) - d_shape(lo)) / prob
    grad = np.concatenate([x.T @ d_loc, z.T @ d_width, w.T @ d_a])
    return -np.log(prob).mean(), -grad / len(y)


def fit(
    train: pd.DataFrame, mean_cols: list[str], disp_cols: list[str], shape_cols: list[str]
) -> SkewFit:
    cols = list(dict.fromkeys([*mean_cols, *disp_cols, *shape_cols]))
    center, scale = train[cols].mean(), train[cols].std().replace(0, 1)
    model = SkewFit(mean_cols, disp_cols, center, scale, np.zeros(0), np.zeros(0), shape_cols)
    x, z = model._inputs(train, mean_cols), model._inputs(train, disp_cols)
    w = model._inputs(train, shape_cols)
    y = train.actual.to_numpy(float)
    k, m = x.shape[1], z.shape[1]
    start = np.zeros(k + m + w.shape[1])
    start[0], start[k], start[k + m] = np.log(y.mean()), np.log(y.std()), 0.5
    res = optimize.minimize(
        neg_loglik, start, args=(x, z, w, y), jac=True, method="L-BFGS-B", options={"maxiter": 2000}
    )
    model.beta, model.gamma, model.shape = res.x[:k], res.x[k : k + m], res.x[k + m :]
    return model


@dataclass
class PinnedFit:
    """A skew-normal fit moved sideways so its price at the main line equals a target.

    The target is the market's closing price after the under lean is taken out (a logistic
    regression of the result on the price and the postseason flag, training seasons only).
    Width and shape come from the free fit, so every difference from a sportsbook at
    another rung is about shape, or about that sportsbook against the market.
    """

    base: SkewFit
    recal: LogisticRegression

    def params(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, width, shape = self.base.params(df)
        line = df.line.to_numpy(float)
        target = self.recal.predict_proba(df[RECAL_COLS])[:, 1]
        lo, hi = line - 12 * width, line + 12 * width
        for _ in range(60):  # bisection: P(over) rises as the curve moves up
            mid = (lo + hi) / 2
            low = prob_over(mid, width, shape, line) < target
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        return (lo + hi) / 2, width, shape

    def over(self, params: tuple, line: np.ndarray) -> np.ndarray:
        return prob_over(*params, line)


def describe(model, params: tuple, y: np.ndarray):
    """Mean, standard deviation, skewness and each result's position, for either family."""
    if isinstance(model, SkewFit | PinnedFit):
        return *moments(*params), pit(*params, y)
    mu, alpha = params
    var = mu + alpha * mu**2
    return mu, np.sqrt(var), (2 * var - mu) / (mu * np.sqrt(var)), negbin.pit(mu, alpha, y)


def score(te: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main-line scores and calibration, then over rate against each price by line size."""
    y, over, line = te.actual.to_numpy(float), te.over.to_numpy(float), te.line.to_numpy()
    rows = {
        "market": {
            "logloss": log_loss(over, te.p_market.to_numpy()),
            "mean P(over)": te.p_market.mean(),
        }
    }
    bands = te[["over", "p_market"]].rename(columns={"over": "over rate", "p_market": "market"})
    for name, model in models.items():
        params = model.params(te)
        q = model.over(params, line)
        mean, sd, skew, u = describe(model, params, y)
        rows[name] = {
            "miss": np.abs(y - mean).mean(),
            "logloss": log_loss(over, q),
            "mean P(over)": q.mean(),
            "sd": np.median(sd),
            "skewness": np.median(skew),
            "below 10%": (u < 0.1).mean(),
            "below 50%": (u < 0.5).mean(),
            "below 90%": (u < 0.9).mean(),
        }
        bands[name] = q
    by_line = bands.groupby(pd.cut(te.line, LINE_BANDS), observed=True).mean()
    by_line.insert(0, "n", te.groupby(pd.cut(te.line, LINE_BANDS), observed=True).size())
    return pd.DataFrame(rows).T, by_line.rename_axis("closing line")


def under_returns(r: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Betting every under, by rung: what the books' prices alone give (no model)."""
    r = r.assign(under_ret=np.where(r.over == 0, r.under_profit, -1.0))
    rows = {}
    for key, d in r.groupby(["market_name", "rung"], observed=True):
        rows[key] = {
            "n": len(d),
            "over rate": d.over.mean(),
            "book price": d.p_rung.mean(),
            **{m: d[m].mean() for m in models},
            "under return": d.under_ret.mean(),
            "se": clustered_se(d.under_ret, d.espn_game_id),
        }
    return pd.DataFrame(rows).T


def by_book_line(r: pd.DataFrame, test: pd.DataFrame, model: str) -> pd.DataFrame:
    """Bets off the main line, split by the sportsbook's own main line against the market's."""
    d = r[r.rung != "main"].merge(test[[*negbin.PG, "line"]], on=negbin.PG)
    groups = {
        "book's main line = market's line": d.book_main == d.line,
        "book's main line higher": d.book_main > d.line,
        "book's main line lower": d.book_main < d.line,
    }
    rows = {}
    for name, mask in groups.items():
        placed = bets(d[mask], d.loc[mask, model].to_numpy(), BET_THRESHOLD)
        rows[name] = {"rungs": int(mask.sum()), **placed}
    return pd.DataFrame(rows).T


def ladder_summary(r: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Each model against book prices at rungs off the main line, by market and pooled."""
    off = r[r.rung != "main"]
    groups = {name: d for name, d in off.groupby("market_name")} | {"all three": off}
    rows = {}
    for name, d in groups.items():
        over = d.over.to_numpy(float)
        rows[(name, "book")] = {"rungs": len(d), "logloss": log_loss(over, d.p_rung.to_numpy())}
        for model in models:
            rows[(name, model)] = {
                "rungs": len(d),
                "avg_abs_diff": (d[model] - d.p_rung).abs().mean(),
                "logloss": log_loss(over, d[model].to_numpy()),
                **bets(d, d[model].to_numpy(), BET_THRESHOLD),
            }
    return pd.DataFrame(rows).T


def run(tidy: Path, use_mlflow: bool) -> None:
    df = negbin.add_inputs(pd.read_parquet(tidy / "features_close.parquet"))
    df = df[df.market.isin(SHAPE_MARKETS) & df.avg10.notna()]  # same rows as nbaprops.negbin
    train, test = df[df.season <= LAST_TRAIN_SEASON], df[df.season > LAST_TRAIN_SEASON]
    print(f"train {len(train):,} player-game-markets, test {len(test):,}")
    fits = {"negative binomial": {}, "skew-normal": {}, "pinned skew-normal": {}}
    scores, coefs = {}, {}
    for market in SHAPE_MARKETS:
        tr, te = train[train.market == market], test[test.market == market]
        free = fit(tr, *SPECS["anchored"], SHAPE_COLS)
        recal = LogisticRegression(C=1.0, max_iter=1000).fit(tr[RECAL_COLS], tr.over)
        fits["negative binomial"][market] = negbin.fit(tr, *SPECS["anchored"])
        fits["skew-normal"][market] = free
        fits["pinned skew-normal"][market] = PinnedFit(free, recal)
        name = MARKET_NAMES[market]
        scores[name], by_line = score(te, {m: f[market] for m, f in fits.items()})
        coefs[name] = free.coefficients()
        print(f"\n{name}: test seasons, main line ({len(te):,} rows; coin-flip log loss 0.6931)")
        print(scores[name].round(4).to_string(na_rep=""))
        print(f"  skew-normal coefficients {coefs[name]}")
        print("  over rate and average P(over) by size of the closing line")
        print(by_line.round(3).to_string())

    rungs = negbin.ladder_rungs(tidy)
    rungs = rungs[rungs.market.isin(SHAPE_MARKETS)]
    keys = ["book", *negbin.PG, "point"]
    r = None
    for model, by_market in fits.items():
        q = negbin.rung_probs(rungs, test, by_market).rename(columns={"q": model})
        r = q.drop(columns="off") if r is None else r.merge(q[[*keys, model]], on=keys)
    print("\nLadder rungs: over rate, book no-vig price, each model, return on every under")
    print(under_returns(r, list(fits)).round(3).to_string())
    summary = ladder_summary(r, list(fits))
    print(f"\nRungs off the main line; bets where expected return exceeds {BET_THRESHOLD:.0%}")
    print(summary.round(4).to_string(na_rep=""))
    split = by_book_line(r, test, "pinned skew-normal")
    print("\nPinned model's bets by the sportsbook's own main line against the market's line")
    print(split.round(4).to_string())

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="skewnormal"):
            mlflow.log_params({"last_train_season": LAST_TRAIN_SEASON, "model": "skewnormal"})
            for name, table in scores.items():
                for model in ("skew-normal", "pinned skew-normal"):
                    tag = f"{name}_{model}".replace("+", "_").replace("-", "_")
                    mlflow.log_metrics(
                        {f"{tag}_{k}".replace(" ", "_").replace("%", "pct").replace("(", "")
                         .replace(")", ""): float(v) for k, v in table.loc[model].items()}
                    )  # fmt: skip
            pooled = summary.loc[("all three", "pinned skew-normal")].dropna()
            mlflow.log_metrics({f"ladder_pinned_{k}": float(v) for k, v in pooled.items()})
            mlflow.log_dict(coefs, "coefficients.json")
            flat = summary.set_axis([" | ".join(i) for i in summary.index])
            mlflow.log_dict(json.loads(flat.to_json(orient="index")), "ladder_test.json")
            mlflow.log_dict(json.loads(split.to_json(orient="index")), "ladder_by_book_line.json")
        print(f"\nlogged to Databricks MLflow experiment {EXPERIMENT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_mini"))
    ap.add_argument("--mlflow", action="store_true", help="log the run to Databricks MLflow")
    args = ap.parse_args()
    run(args.tidy_dir, args.mlflow)


if __name__ == "__main__":
    main()
