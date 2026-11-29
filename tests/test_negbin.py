"""Negative binomial model: over probabilities are exact and the fit recovers known parameters."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # nbaprops.negbin needs the `model` dependency group
from scipy import stats  # noqa: E402

from nbaprops import negbin  # noqa: E402


def test_prob_over_matches_direct_sum():
    mu, alpha = np.array([12.0, 12.0]), np.array([0.2, 0.2])
    r = 1 / alpha[0]
    pmf = stats.nbinom.pmf(np.arange(200), r, r / (r + mu[0]))
    q = negbin.prob_over(mu, alpha, np.array([10.5, 10.0]))
    assert q[0] == pytest.approx(pmf[11:].sum())
    # Whole-number line: a result of exactly 10 is a push and is left out.
    assert q[1] == pytest.approx(pmf[11:].sum() / (1 - pmf[10]))


def test_fit_recovers_mean_and_dispersion():
    rng = np.random.default_rng(42)
    n = 20_000
    x = rng.normal(size=n)
    mu, alpha = np.exp(2.0 + 0.3 * x), 0.25
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
    df = pd.DataFrame({"x": x, "actual": y.astype(float)})

    model = negbin.fit(df, ["x"], ["x"])
    fitted_mu, fitted_alpha = model.params(df)

    assert fitted_mu.mean() == pytest.approx(mu.mean(), rel=0.02)
    assert np.corrcoef(np.log(fitted_mu), np.log(mu))[0, 1] > 0.999
    assert np.median(fitted_alpha) == pytest.approx(alpha, rel=0.1)
    u = negbin.pit(fitted_mu, fitted_alpha, y)
    assert (u < 0.5).mean() == pytest.approx(0.5, abs=0.02)
