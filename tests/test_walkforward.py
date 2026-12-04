"""Walk-forward: each fold trains only on earlier seasons; nothing after 2025 is read."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import walkforward as wf  # noqa: E402


def fake(n_per_season: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for season in range(2019, 2028):
        n = n_per_season
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        # z only predicts the target from 2023 on; x predicts it in every season
        minutes = 20 + 4 * x + (6 * z if season >= 2023 else 0) + rng.normal(size=n)
        d = pd.DataFrame(
            {
                "espn_game_id": [f"g{season}{i}" for i in range(n)],
                "espn_player_id": [f"p{i}" for i in range(n)],
                "player_name": "n",
                "team": "A",
                "opponent": "B",
                "tip_utc": pd.Timestamp("2020-01-01", tz="UTC"),
                "season": season,
                "minutes": np.clip(minutes, 5, None),
                "x": x,
                "z": z,
            }
        )
        for stat in wf.STATS:
            d[stat] = np.clip(d.minutes * 0.3 + rng.normal(size=n), 0, None)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


KEPT = {name: ["x", "z"] for name in ["minutes", *wf.RATE_MODELS]}


def test_fold_plan():
    assert wf.fold_plan() == [
        (2021, "walk"),
        (2022, "walk"),
        (2023, "walk"),
        (2024, "walk"),
        (2025, "validation"),
    ]


def test_each_fold_trains_only_on_earlier_seasons(monkeypatch):
    df = fake()
    seen = []
    real = wf.fit_model

    def spy(name, train, cols):
        seen.append((train.season.max(), train.season.min()))
        return real(name, train, cols)

    monkeypatch.setattr(wf, "fit_model", spy)
    out = wf.walkforward(df, KEPT)
    # five models per fold; the training seasons stop before the predicted season
    expected = [s - 1 for s, _ in wf.fold_plan() for _ in range(5)]
    assert [m for m, _ in seen] == expected
    assert sorted(out.season.unique()) == [2021, 2022, 2023, 2024, 2025]
    assert set(out.fold) == {"walk", "validation"}


def test_later_only_signal_is_unavailable_to_earlier_folds():
    out = wf.walkforward(fake(), KEPT)
    err = {s: wf.mae(g.minutes, g.pred_minutes) for s, g in out.groupby("season")}
    # z starts to matter in 2023: the 2023 fold was trained on seasons where it did not,
    # so it misses far more than 2022; by 2025 the fit has seen z matter (2023-24)
    assert err[2022] < 1.5
    assert err[2023] > 3 * err[2022]
    assert err[2025] < err[2023]


def test_no_season_after_validation_is_used():
    df = fake()
    out = wf.walkforward(df, KEPT)
    assert out.season.max() == 2025
    poisoned = df.copy()
    poisoned.loc[poisoned.season > 2025, ["minutes", "x", "z"]] = np.nan
    again = wf.walkforward(poisoned, KEPT)
    pd.testing.assert_frame_equal(out, again)


def test_rerun_identical_and_columns():
    df = fake()
    a = wf.walkforward(df, KEPT)
    b = wf.walkforward(df, KEPT)
    pd.testing.assert_frame_equal(a, b)
    for stat in wf.STATS:
        np.testing.assert_allclose(
            a[f"pred_{stat}"], a[f"pred_rate36_{stat}"] * a.pred_minutes / 36
        )
    assert wf.residual_correlations(a).shape == (5, 5)


def test_all_nan_training_column_is_dropped():
    df = fake()
    df["w"] = np.where(df.season >= 2024, df.x, np.nan)  # no value before 2024
    kept = {name: ["x", "z", "w"] for name in KEPT}
    out = wf.walkforward(df, kept)  # would raise on an all-NaN column if not dropped
    assert out.pred_minutes.notna().all()
    assert sorted(out.season.unique()) == [2021, 2022, 2023, 2024, 2025]
