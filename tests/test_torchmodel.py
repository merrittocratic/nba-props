"""Tests for nbaprops.torchmodel on a small fake table (CPU, a few seconds)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from nbaprops import torchmodel as tm  # noqa: E402

FEATURES = [f"f{i}" for i in range(12)]
CFG = tm.Config(hidden=(32, 16), player_dim=4, batch_size=128, max_epochs=6, device="cpu")


def fake_table(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(5.0, 2.0, size=(n, len(FEATURES))).astype(np.float32)
    x[rng.uniform(size=x.shape) < 0.15] = np.nan
    base = np.nan_to_num(x[:, 0], nan=5.0)
    df = pd.DataFrame(x, columns=FEATURES)
    df["season"] = np.repeat([2023, 2024, 2025, 2026], n // 4)[:n]
    df["espn_player_id"] = rng.integers(0, 40, size=n).astype(str)
    df["minutes"] = np.clip(base * 4 + rng.normal(0, 3, n), 0, 48)
    df["pts"] = rng.poisson(np.clip(base, 0.5, None)).astype(float)
    df["reb"] = rng.poisson(2.0, n).astype(float)
    df["ast"] = rng.poisson(1.5, n).astype(float)
    df["fg3m"] = rng.poisson(1.0, n).astype(float)
    df["tip_utc"] = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(np.arange(n), "h")
    return df


def test_quantiles_do_not_cross():
    t = fake_table()
    model = tm.fit(t[t.season <= 2024], FEATURES, CFG, epochs=2)
    q = tm.predict(model, t[t.season == 2025])
    assert q.shape == (len(t[t.season == 2025]), 5, len(tm.QUANTILES))
    assert (np.diff(q, axis=2) >= 0).all()
    assert (q >= 0).all()


def test_unknown_player_slot_used_for_unseen_player():
    t = fake_table()
    train = t[t.season <= 2024]
    model = tm.fit(train, FEATURES, CFG, epochs=1)
    new = t[t.season == 2025].head(20).assign(espn_player_id="never-seen")
    assert (tm.player_ids(new, model.player_index) == tm.UNKNOWN).all()
    assert tm.UNKNOWN not in model.player_index.values()
    assert np.isfinite(tm.predict(model, new)).all()


def test_standardisation_uses_training_rows_only():
    t = fake_table()
    train = t[t.season <= 2024]
    prep = tm.Preprocessor(train, FEATURES)
    np.testing.assert_allclose(prep.mean, np.nanmean(train[FEATURES].to_numpy(np.float32), axis=0))
    changed = t.copy()
    changed.loc[changed.season > 2024, FEATURES] = 1000.0  # later rows must not matter
    prep2 = tm.Preprocessor(changed[changed.season <= 2024], FEATURES)
    np.testing.assert_array_equal(prep.mean, prep2.mean)
    np.testing.assert_array_equal(prep.std, prep2.std)


def test_blank_feature_gives_no_nan():
    t = fake_table()
    train = t[t.season <= 2024].copy()
    prep = tm.Preprocessor(train, FEATURES)
    odd = t[t.season == 2025].copy()
    odd["f1"] = np.nan  # blank everywhere, though it has values in training
    z = prep.transform(odd)
    assert np.isfinite(z).all()
    assert z.shape[1] == len(FEATURES) + len(prep.flagged)
    assert (z[:, 1] == 0).all()
    assert (z[:, len(FEATURES) + list(prep.flagged).index(1)] == 1).all()
    model = tm.fit(train, FEATURES, CFG, epochs=1)
    assert np.isfinite(tm.predict(model, odd)).all()


def test_same_seed_same_predictions():
    t = fake_table()
    train, valid = t[t.season <= 2024], t[t.season == 2025]
    a = tm.predict(tm.fit(train, FEATURES, CFG, epochs=2), valid)
    b = tm.predict(tm.fit(train, FEATURES, CFG, epochs=2), valid)
    np.testing.assert_array_equal(a, b)


def test_training_lowers_pinball_loss():
    t = fake_table()
    model = tm.fit(t[t.season <= 2023], FEATURES, CFG, valid=t[t.season == 2024])
    losses = [h[1] for h in model.history]
    assert losses[-1] < losses[0]
    assert 1 <= model.best_epoch <= len(model.history)


def test_pinball_matches_hand_computation():
    taus = torch.tensor([0.1, 0.5, 0.9])
    pred = torch.tensor([[[1.0, 2.0, 3.0]]])  # one row, one target
    y = torch.tensor([[4.0]])
    # diffs 3, 2, 1: 0.1*3, 0.5*2, 0.9*1 = 0.3, 1.0, 0.9 -> mean 2.2 / 3
    assert tm.pinball(pred, y, taus).item() == pytest.approx(2.2 / 3)
    y = torch.tensor([[0.0]])  # diffs -1, -2, -3: 0.9*1, 0.5*2, 0.1*3 = 0.9, 1.0, 0.3
    assert tm.pinball(pred, y, taus).item() == pytest.approx(2.2 / 3)
    q = np.array([[1.0, 2.0, 3.0] + [3.0] * 16])
    manual = np.mean(
        [max(t * (4 - v), (t - 1) * (4 - v)) for t, v in zip(tm.QUANTILES, q[0], strict=True)]
    )
    assert tm.pinball_np([4.0], q) == pytest.approx(manual)


def test_rows_after_validation_season_never_reach_the_model(tmp_path):
    t = fake_table()
    keys = t.assign(espn_game_id="g", player_name="p", player_key="k", team="T", opponent="O")
    keys["season_type"] = 2
    keys.to_parquet(tmp_path / "features_wide.parquet")
    pd.DataFrame({"name": FEATURES, "group": "x", "meaning": "m"}).to_parquet(
        tmp_path / "features_wide_dictionary.parquet"
    )
    table, feats = tm.load_table(tmp_path, None)
    assert table.season.max() == tm.VALIDATION
    assert feats == FEATURES
    inner, stop, train, valid = tm.split(table)
    assert max(d.season.max() for d in (inner, stop, train, valid)) <= tm.VALIDATION
    assert (inner.season <= 2023).all() and (stop.season == 2024).all()
    assert (valid.season == 2025).all()


def test_report_and_cdf_from_quantiles():
    t = fake_table()
    valid, q, _ = tm.run_network(t, FEATURES, CFG, log=lambda *_: None)
    out = tm.report(valid, q)
    assert {"pts+reb (sum of medians)", "pts+reb+ast (sum of medians)"} <= set(out.index)
    assert out.loc["pts", "inside 80% range"] == pytest.approx(
        1 - out.loc["pts", "below 10%"] - (1 - out.loc["pts", "below 90%"])
    )
    frame = tm.quantile_frame(valid, q)
    assert "pts_q50" in frame.columns and "minutes_q95" in frame.columns
    row = np.array([np.arange(19, dtype=float)])
    assert tm.cdf_at(row, np.array([9.0]))[0] == pytest.approx(0.5)


def test_compare_boosted_runs_on_fake_table(monkeypatch):
    t = fake_table()
    monkeypatch.setattr(tm.statmodel, "BOOSTED", {**tm.statmodel.BOOSTED, "max_iter": 5})
    monkeypatch.setattr(tm.statmodel, "RANGE_SHAPES", ["negative binomial"])
    out = tm.compare_boosted(t, FEATURES, CFG, log=lambda *_: None)
    assert set(out.index.get_level_values("model")) == {"boosted, negative binomial", "network"}
    assert np.isfinite(out.to_numpy()).all()
