"""Step trees: inputs are per step, sampling is seeded, the predictions file keeps its columns.

Small synthetic inputs; the last test reads real 2021 data and is skipped without it."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")  # posstrees imports possnet

from nbaprops import possseq as ps  # noqa: E402
from nbaprops import posstrees as pt  # noqa: E402


def rand_inputs(n=40, seed=0):
    g = np.random.default_rng(seed)
    x = g.uniform(0, 10, size=(n, ps.N_IN)).astype(np.float32)
    s = g.uniform(0, 10, size=(n, len(ps.STATIC_COLUMNS))).astype(np.float32)
    return x, s


def test_feature_width_and_names():
    x, s = rand_inputs()
    f = pt.features(x, s)
    assert f.shape == (len(x), len(pt.FEATURE_NAMES))
    assert len(set(pt.FEATURE_NAMES)) == len(pt.FEATURE_NAMES)


def test_features_are_per_row():
    x, s = rand_inputs()
    f = pt.features(x, s)
    x2, s2 = x.copy(), s.copy()
    x2[10:] += 5.0  # change every row after row 9
    s2[10:] += 5.0
    f2 = pt.features(x2, s2)
    assert np.array_equal(f[:10], f2[:10])
    assert not np.array_equal(f[10:], f2[10:])
    assert np.array_equal(pt.features(x[7:8], s[7:8]), f[7:8])


def test_band_is_clipped_three_minute_bands():
    b = pt.band_of(np.array([0.0, 1.4, 1.6, 3.0, 44.9, 47.0, 60.0]))
    assert b.tolist() == [1, 1, 1, 1, 15, 15, 15]


def test_sampling_is_seeded_distinct_and_in_range():
    ln = np.array([5, 200, 198, 3])
    a = pt.sample_steps(ln, 10, np.random.default_rng(42))
    b = pt.sample_steps(ln, 10, np.random.default_rng(42))
    for u, v, n in zip(a, b, ln, strict=True):
        assert np.array_equal(u, v)
        assert len(set(u)) == len(u) == min(10, n)
        assert u.min() >= 0 and u.max() < n
        assert (np.diff(u) > 0).all()


def test_add_to_predictions_keeps_other_columns(tmp_path: Path):
    keys = pd.DataFrame({"espn_game_id": ["1", "1"], "espn_player_id": ["a", "b"],
                         "read_minute": np.array([6, 6], dtype=np.int16)})  # fmt: skip
    old = keys.assign(so_minutes=[1.0, 2.0], so_pts=[0.0, 1.0], so_reb=[0.0, 0.0],
                      so_ast=[0.0, 0.0], so_fg3m=[0.0, 0.0], gru_ens__pts__q50=[3.0, 4.0],
                      steptrees__pts__q50=[9.0, 9.0])  # fmt: skip
    old.to_parquet(tmp_path / "possession_predictions.parquet", index=False)
    new = keys.assign(**{f"{pt.MODEL}__pts__q50": [5.0, 6.0]})
    for t in pt.TARGETS:
        new[f"_so_{t}"] = old[f"so_{t}"].to_numpy()
    merged = pt.add_to_predictions(tmp_path, new)
    assert merged["gru_ens__pts__q50"].tolist() == [3.0, 4.0]
    assert merged["steptrees__pts__q50"].tolist() == [5.0, 6.0]
    assert not any(c.startswith("_so_") for c in merged.columns)
    bad = new.copy()
    bad["_so_pts"] = [7.0, 7.0]
    with pytest.raises(SystemExit):
        pt.add_to_predictions(tmp_path, bad)


def test_draw_on_real_season_is_repeatable():
    tidy = Path("data/tidy_long")
    if not (tidy / "possseq" / "2021" / "X.npy").exists():
        pytest.skip("no possseq data")
    ss = ps.load_season(tidy, 2021)
    ids = np.arange(20)
    a = pt.draw(ss, ids, 3, np.random.default_rng(42))
    b = pt.draw(ss, ids, 3, np.random.default_rng(42))
    for u, v in zip(a, b, strict=True):
        assert np.array_equal(u, v)
    assert a[0].shape == (60, len(pt.FEATURE_NAMES))
    assert np.isfinite(a[0]).all()
    assert (a[1] >= 0).all()
