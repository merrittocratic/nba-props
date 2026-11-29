"""Skew-normal model: probabilities add up, the gradient is exact, the fit recovers the truth."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # nbaprops.skewnormal needs the `model` dependency group
from scipy import optimize, stats  # noqa: E402

from nbaprops import skewnormal  # noqa: E402


def test_cdf_matches_scipy():
    t = np.array([3.0, 12.5, 30.0])
    got = skewnormal.cdf(t, np.full(3, 10.0), np.full(3, 6.0), np.full(3, 1.5))
    assert got == pytest.approx(stats.skewnorm.cdf(t, 1.5, loc=10.0, scale=6.0))


def test_prob_over_matches_direct_sum():
    loc, width, shape = np.full(2, 10.0), np.full(2, 6.0), np.full(2, 1.5)
    edges = np.arange(0, 200) + 0.5
    upper = stats.skewnorm.cdf(edges, 1.5, loc=10.0, scale=6.0)
    pmf = np.diff(np.concatenate([[0.0], upper]))  # pmf[y] = P(result = y)
    q = skewnormal.prob_over(loc, width, shape, np.array([12.5, 12.0]))
    assert q[0] == pytest.approx(pmf[13:].sum())
    # Whole-number line: a result of exactly 12 is a push and is left out.
    assert q[1] == pytest.approx(pmf[13:].sum() / (1 - pmf[12]))


def test_pinned_fit_prices_the_main_line_at_the_target():
    df, _ = simulated(4_000)
    df["line"] = np.where(np.arange(len(df)) % 2 == 0, 10.5, 11.0)  # half and whole lines
    df["logit_p"] = np.linspace(-0.4, 0.4, len(df))
    df["post"] = 0.0
    df["over"] = (df.actual > df.line).astype(int)
    recal = skewnormal.LogisticRegression().fit(df[skewnormal.RECAL_COLS], df.over)
    pinned = skewnormal.PinnedFit(skewnormal.fit(df, ["x"], ["x"], []), recal)

    q = pinned.over(pinned.params(df), df.line.to_numpy())

    assert q == pytest.approx(recal.predict_proba(df[skewnormal.RECAL_COLS])[:, 1], abs=1e-6)


def simulated(n: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    loc = np.exp(2.3 + 0.3 * x)
    draw = stats.skewnorm.rvs(2.0, loc=loc, scale=6.0, random_state=rng)
    y = np.clip(np.rint(draw), 0, None)
    return pd.DataFrame({"x": x, "actual": y}), loc


def test_gradient_is_exact():
    df, _ = simulated(500)
    x = np.column_stack([np.ones(len(df)), df.x])
    y = df.actual.to_numpy()
    theta = np.array([2.2, 0.25, 1.7, 0.1, 1.2, 0.3])
    err = optimize.check_grad(
        lambda t: skewnormal.neg_loglik(t, x, x, x, y)[0],
        lambda t: skewnormal.neg_loglik(t, x, x, x, y)[1],
        theta,
    )
    assert err < 1e-5


def test_fit_recovers_shape_and_calibration():
    df, loc = simulated(20_000)
    model = skewnormal.fit(df, ["x"], ["x"], [])
    params = model.params(df)

    assert model.shape[0] == pytest.approx(2.0, abs=0.3)
    assert np.median(params[1]) == pytest.approx(6.0, rel=0.08)
    assert np.corrcoef(np.log(params[0]), np.log(loc))[0, 1] > 0.99
    u = skewnormal.pit(*params, df.actual.to_numpy())
    assert (u < 0.5).mean() == pytest.approx(0.5, abs=0.02)
    assert (u < 0.9).mean() == pytest.approx(0.9, abs=0.02)
