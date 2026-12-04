"""Simulation: repeatable draws, ordered quantiles, identity copula, no validation use."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from scipy import stats  # noqa: E402

from nbaprops import simulate as sim  # noqa: E402
from nbaprops.statmodel import STATS  # noqa: E402


def fake(n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    pm = rng.uniform(3, 36, n)
    d = pd.DataFrame({"season": np.where(np.arange(n) < n * 3 // 4, 2023, 2025)})
    d["fold"] = np.where(d.season == 2023, "walk", "validation")
    d["pred_minutes"] = pm
    d["minutes"] = np.clip(np.rint(pm + rng.normal(0, 5, n)), 0, 48)
    shared = rng.normal(size=n)
    for s, rate in zip(STATS, [18, 8, 5, 2.5], strict=True):
        d[f"pred_rate36_{s}"] = rate
        mu = rate * d.minutes / 36 * np.exp(0.2 * shared)
        d[s] = rng.poisson(mu)
    return d


def test_draws_repeat_and_quantiles_ordered():
    d = fake()
    p = sim.fit_params(d)
    val = d[d.fold == "validation"].head(50)
    a = sim.simulate(p, val, 200, True)
    b = sim.simulate(p, val, 200, True)
    for k in a:
        assert np.array_equal(a[k], b[k])
        assert (np.diff(a[k], axis=1) >= 0).all()


def test_identity_copula_equals_version_a():
    d = fake()
    p = sim.fit_params(d)
    val = d[d.fold == "validation"].head(40)
    a = sim.simulate(p, val, 200, False)
    p.corr = np.eye(4)
    b = sim.simulate(p, val, 200, True)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_fixed_minutes_reproduces_single_stat_range():
    d = fake()
    p = sim.fit_params(d)
    n, mins = 20, 30.0
    rate = np.tile([18.0, 8.0, 5.0, 2.5], (n, 1))
    rng = np.random.default_rng(3)
    _, counts = sim.draw(p, np.full(n, mins), rate, 4000, rng, None, np.full(n, mins))
    r, pr = sim.nb_shape(np.array(18 * mins / 36), p.alpha[2, 0])
    q = np.quantile(counts[:, 0, :], [0.1, 0.5, 0.9], axis=1, method="inverted_cdf")
    expect = stats.nbinom.ppf([0.1, 0.5, 0.9], r, pr)
    assert np.abs(q.mean(axis=1) - expect).max() <= 0.5


def test_nothing_fitted_on_validation_rows():
    d = fake()
    p1 = sim.fit_params(d)
    d2 = d.copy()
    v = d2.fold == "validation"
    d2.loc[v, "minutes"] = 999.0
    d2.loc[v, "pred_minutes"] = 5.0
    for s in STATS:
        d2.loc[v, s] = 500
    p2 = sim.fit_params(d2)
    assert np.array_equal(p1.resid_grid, p2.resid_grid)
    assert np.array_equal(p1.alpha, p2.alpha)
    assert np.array_equal(p1.beta, p2.beta)
    assert np.array_equal(p1.corr, p2.corr)
    assert np.array_equal(p1.bin_edges, p2.bin_edges)


def test_minutes_range_has_mass_at_zero_for_low_predictions():
    d = fake()
    p = sim.fit_params(d)
    rng = np.random.default_rng(0)
    rate = np.tile([18.0, 8.0, 5.0, 2.5], (10, 1))
    mins, _ = sim.draw(p, np.full(10, 3.5), rate, 2000, rng)
    assert (mins == 0).mean() > 0


def test_baselines_ignore_validation_results():
    d = fake(2400)
    d["season"] = np.where(d.fold == "walk", 2024, 2025)
    d["tip_utc"] = pd.date_range("2024-01-01", periods=len(d), freq="h")
    for s in STATS:
        d[f"pred_{s}"] = d[f"pred_rate36_{s}"] * d.pred_minutes / 36
    d["espn_game_id"] = np.arange(len(d))
    d["espn_player_id"] = 1
    b1, _ = sim.baselines(d)
    d2 = d.copy()
    v = d2.fold == "validation"
    for c in ["minutes", *STATS]:
        d2.loc[v, c] = 777.0
    b2, _ = sim.baselines(d2)
    for m in b1:
        for k in b1[m]:
            assert np.array_equal(b1[m][k], b2[m][k])


def test_low_minute_predictions_do_not_pile_up_on_zero():
    rng = np.random.default_rng(5)
    n = 20000
    pm = rng.uniform(1, 9, n)
    act = np.clip(np.rint(pm + rng.normal(0, 2, n)), 0, 48)
    d = pd.DataFrame({"season": 2023, "fold": "walk", "pred_minutes": pm, "minutes": act})
    for s in STATS:
        d[f"pred_rate36_{s}"] = 5.0
        d[s] = rng.poisson(5.0 * act / 36)
    p = sim.fit_params(d)
    assert len(p.bin_edges) > 10
    rate = np.tile([5.0] * 4, (3, 1))
    mins, _ = sim.draw(p, np.array([2.0, 2.5, 3.0]), rate, 4000, np.random.default_rng(1))
    sel = (pm > 2.4) & (pm < 2.6)
    assert abs((mins[1] == 0).mean() - (act[sel] == 0).mean()) < 0.05


def _test_fixture(tmp_path):
    """Synthetic walk-forward file (walk 2023, validation 2025) and test-season predictions."""
    d = fake(3000)
    d["tip_utc"] = pd.date_range("2023-01-01", periods=len(d), freq="6h", tz="UTC")
    d["espn_game_id"] = np.arange(len(d))
    d["espn_player_id"] = 1
    for s in STATS:
        d[f"pred_{s}"] = d[f"pred_rate36_{s}"] * d.pred_minutes / 36
    d.to_parquet(tmp_path / "walkforward_ahead.parquet")
    t = fake(400).query("fold == 'validation'").reset_index(drop=True)
    t = t.drop(columns=[c for c in t if c.startswith("pred_rate36") or c in ("season", "fold")])
    t["tip_utc"] = pd.date_range("2025-11-01", periods=len(t), freq="3h", tz="UTC")
    t["espn_game_id"] = 10_000 + np.arange(len(t))
    t["espn_player_id"] = 1
    for s in STATS:
        t[f"pred_{s}"] = {"pts": 18, "reb": 8, "ast": 5, "fg3m": 2.5}[s] * t.pred_minutes / 36
    t.to_parquet(tmp_path / "statmodel_predictions_ahead.parquet")
    return d, t


def test_season_of_rolls_over_in_august():
    tip = pd.Series(pd.to_datetime(["2025-06-20", "2025-10-22", "2026-02-01"], utc=True))
    assert sim.season_of(tip).tolist() == [2025, 2026, 2026]


def test_fit_params_folds_default_is_walk_only_and_validation_is_opt_in():
    d = fake()
    base = sim.fit_params(d)
    assert np.array_equal(base.alpha, sim.fit_params(d, folds=("walk",)).alpha)
    both = sim.fit_params(d, folds=("walk", "validation"))
    assert not np.array_equal(base.resid_grid, both.resid_grid)


def test_test_seasons_run_is_repeatable_and_ignores_test_results(tmp_path):
    d, t = _test_fixture(tmp_path)
    sim.run_test(tmp_path, True, 50)
    first = pd.read_parquet(tmp_path / "simulated_test_ahead.parquet")
    assert set(first.model) == set(sim.MODELS)
    assert len(first) == len(sim.MODELS) * len(t)
    assert (first.season == 2026).all()
    q = first[first.model == "B"][[f"pts_{c}" for c in sim.QCOLS]].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all()
    sim.run_test(tmp_path, True, 50)
    pd.testing.assert_frame_equal(first, pd.read_parquet(tmp_path / "simulated_test_ahead.parquet"))
    # the test rows' own results change nothing: ranges depend only on predictions and the walk file
    t2 = t.copy()
    for c in ["minutes", *STATS]:
        t2[c] = 999.0
    t2.to_parquet(tmp_path / "statmodel_predictions_ahead.parquet")
    sim.run_test(tmp_path, True, 50)
    pd.testing.assert_frame_equal(first, pd.read_parquet(tmp_path / "simulated_test_ahead.parquet"))


def test_stale_default_predictions_are_refused_but_explicit_path_is_trusted(tmp_path):
    import os

    _test_fixture(tmp_path)
    preds = tmp_path / "statmodel_predictions_ahead.parquet"
    kept = tmp_path / "kept_features_ahead_minutes.txt"
    kept.write_text("x\n")
    old = preds.stat().st_mtime - 1000
    os.utime(preds, (old, old))  # predictions older than the kept list
    with pytest.raises(SystemExit, match="older than"):
        sim.run_test(tmp_path, True, 50)
    sim.run_test(tmp_path, True, 50, test_preds=preds)  # explicit path is used as given
    assert (tmp_path / "simulated_test_ahead.parquet").exists()
