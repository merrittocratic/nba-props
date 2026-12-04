"""Permutation importance and pruning on a small fake table."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import importance, prune  # noqa: E402


def fake(rows: int = 6000):
    rng = np.random.default_rng(42)
    signal = rng.uniform(5, 35, rows)
    scoring = rng.uniform(5, 30, rows)
    df = pd.DataFrame({"season": np.where(np.arange(rows) < rows * 0.8, 2024, 2025)})
    df["minutes_avg"] = signal
    df["pts_rate"] = scoring
    for i in range(6):
        df[f"noise{i}"] = rng.normal(size=rows)
    df["minutes"] = np.clip(signal + rng.normal(0, 2, rows), 0, None)
    df["pts"] = rng.poisson(scoring * df.minutes / 36)
    for stat in ("reb", "ast", "fg3m"):
        df[stat] = rng.poisson(3, rows)
    names = ["minutes_avg", "pts_rate", *[f"noise{i}" for i in range(6)]]
    groups = ["form", "rates", *["team"] * 3, *["opponent"] * 3]
    dictionary = pd.DataFrame({"name": names, "group": groups, "meaning": names})
    return df[df.season == 2024], df[df.season == 2025], dictionary


def test_the_feature_that_carries_the_signal_scores_highest():
    train, valid, dictionary = fake()
    cols = dictionary.name.tolist()
    model = importance.fit_model("minutes", train, cols)
    x = valid[cols].to_numpy(dtype="float32")
    groups = {"form": [0], "team": [2, 3, 4]}
    base, by_feature, by_group = importance.permutation(
        model, x, valid.minutes.to_numpy(), 1.0, groups
    )
    assert by_feature.argmax() == 0 and by_feature[0] > 50
    assert by_group["form"] > 50 > abs(by_group["team"])
    assert base < 2.5


def test_a_feature_no_tree_splits_on_scores_exactly_zero():
    train, valid, dictionary = fake()
    train = train.assign(noise0=1.0)  # a constant cannot be split on
    cols = dictionary.name.tolist()
    model = importance.fit_model("minutes", train, cols)
    assert not importance.used_features(model, len(cols))[2]
    x = valid[cols].to_numpy(dtype="float32")
    _, by_feature, _ = importance.permutation(model, x, valid.minutes.to_numpy(), 1.0)
    assert by_feature[2] == 0


def test_rate_model_is_scored_on_the_stat_and_pruning_keeps_the_signal(monkeypatch):
    monkeypatch.setattr(prune, "MIN_FEATURES", 1)
    train, valid, dictionary = fake()
    cols = dictionary.name.tolist()
    minutes_pred = valid.minutes_avg.to_numpy()
    pruner = prune.Pruner("rate_pts", train, valid, dictionary, minutes_pred, tolerance=0.02)
    kept = pruner.run(cols)
    assert "pts_rate" in kept and len(kept) < len(cols)
    assert pruner.base < 4  # points, not points per 36
    gone = {r["name"] for r in pruner.removed}
    assert gone == set(cols) - set(kept)
    assert all(r["miss"] <= pruner.base * 1.02 for r in pruner.rounds if r["kept"])
