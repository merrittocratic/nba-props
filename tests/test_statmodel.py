"""Stat model helpers: the range fit, the half-point line and the family runner."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # nbaprops.statmodel needs the `model` dependency group

from nbaprops import statmodel  # noqa: E402


def test_fit_spread_recovers_dispersion():
    rng = np.random.default_rng(42)
    mean = rng.uniform(5, 25, size=20_000)
    alpha = 0.2
    actual = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mean))
    assert statmodel.fit_spread(actual, mean) == pytest.approx(alpha, rel=0.1)


def test_range_shapes_give_a_half_point_line_and_calibrated_range():
    rng = np.random.default_rng(42)
    n = 12_000
    mean = rng.uniform(5, 25, size=n)
    minutes = rng.uniform(10, 36, size=n)
    actual = rng.negative_binomial(5, 1 / (1 + 0.2 * mean)).astype(float)
    cal, new = slice(0, n // 2), slice(n // 2, n)
    top = int(actual.max()) + 2

    for shape in statmodel.RANGE_SHAPES:
        cdf = statmodel.range_cdf(
            shape, actual[cal], mean[cal], minutes[cal], mean[new], minutes[new], top
        )
        report = statmodel.range_report(actual[new], cdf)
        assert np.all(report["line"] % 1 == 0.5), shape
        assert (actual[new] > report["line"]).mean() == pytest.approx(0.5, abs=0.04), shape
        assert report["below 50%"] == pytest.approx(0.5, abs=0.03), shape
        assert report["inside 80% range"] == pytest.approx(0.8, abs=0.03), shape
        assert np.all(report["low"] <= report["high"]), shape


def test_compare_shapes_prefers_the_shape_that_made_the_data():
    rng = np.random.default_rng(42)
    n = 12_000
    mean = rng.uniform(5, 25, size=n)
    actual = rng.negative_binomial(5, 1 / (1 + 0.2 * mean)).astype(float)
    first_half = np.arange(n) < n // 2

    table = statmodel.compare_shapes(actual, mean, np.full(n, 30.0), first_half)

    assert table.index.tolist() == statmodel.RANGE_SHAPES
    assert table["log loss"].idxmin() == "negative binomial"


def test_families_run_and_trees_learn_a_simple_signal(monkeypatch):
    monkeypatch.setitem(statmodel.BOOSTED, "max_iter", 40)
    rng = np.random.default_rng(42)
    n = 1500
    df = pd.DataFrame({"signal": rng.uniform(0, 1, n), "noise": rng.normal(size=n)})
    df["minutes"] = rng.poisson(15 + 15 * df.signal).astype(float)
    for stat in statmodel.STATS:
        df[stat] = rng.poisson(0.4 * df.minutes * (0.5 + df.signal)).astype(float)
    for target in statmodel.TARGETS:  # the 10-game average family reads these columns
        for tag in ("avg10", "season", "career"):
            df[f"{target}_{tag}"] = df[target].mean()
    train, score = df.iloc[:1000], df.iloc[1000:]

    table, preds = statmodel.compare_families(train, score, ["signal", "noise"])

    assert table.index.tolist() == statmodel.FAMILIES
    assert set(table.columns) == {*statmodel.TARGETS, *statmodel.COMBOS}
    assert table.loc["boosted", "pts"] < table.loc["10-game average", "pts"]
    assert table.loc["minutes x rate", "pts"] < table.loc["10-game average", "pts"]
    assert len(preds[("ridge", "pts")]) == len(score)
