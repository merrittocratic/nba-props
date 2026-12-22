"""nbaprops.ingameforecast: one forecast pass over live reads. Tiny fitted stand-in models on
random data and the small synthetic game of test_ingamelive; no data files."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from test_ingamelive import make, pregame, read  # noqa: E402

from nbaprops import ingameforecast as fc  # noqa: E402
from nbaprops import ingamelive as il  # noqa: E402
from nbaprops import ingamemodel as im  # noqa: E402
from nbaprops import possnet as pn  # noqa: E402
from nbaprops import posstrees as pt  # noqa: E402

RNG = np.random.default_rng(0)


def tiny_trees(n_features: int, tables: list[int]) -> dict:
    """Models and ranges for the five targets fitted on random rows (a stand-in)."""
    x = RNG.uniform(0, 10, size=(300, n_features)).astype("float32")
    models, ranges = {}, {}
    for t in fc.TARGETS:
        y = RNG.poisson(3.0, size=len(x)).astype(float)
        m = HistGradientBoostingRegressor(loss="poisson", max_iter=5).fit(x, y)
        mid = im.predict_trees(m, x)
        models[t] = m
        ranges[t] = im.fit_ranges(RNG.choice(tables, size=len(x)), mid, y, min_cell=20)
    return {"models": models, "ranges": ranges}


@pytest.fixture(scope="module")
def models():
    m = fc.Models()
    m.trees = tiny_trees(len(im.FEATURES), il.TABLE_CHECKPOINTS)
    m.refit = tiny_trees(len(im.FEATURES), il.TABLE_CHECKPOINTS)
    m.step = tiny_trees(len(pt.FEATURE_NAMES), list(range(1, 16)))
    import torch

    m.device = torch.device("cpu")
    for i, name in enumerate(fc.GRU_SEEDS):
        torch.manual_seed(i)
        net = pn.PossNet(pn.Config(kind="gru")).eval()
        norm = pn.Norm(
            torch.zeros(48), torch.ones(48), torch.zeros(8), torch.ones(8), torch.full((5,), 5.0)
        )
        m.nets[name] = (net, norm)
    return m


def later(clock: str, period: int = 1):
    """The synthetic game with one more play, so the feed clock is later."""
    return make(extra=[("Jump Shot", "h2 makes 5-foot jumper", period, clock, "1", ["h2"], 2)])


def test_every_model_every_target_and_final_never_below_so_far(models):
    r = read(make(), pregame(skip=("h5", "a7")))
    f = fc.forecast_reads([r], models)
    assert set(f.model) == set(fc.MODEL_NAMES) and set(f.target) == set(fc.TARGETS)
    rest, fin = f[fc.REST].to_numpy(), f[fc.FINAL].to_numpy()
    assert not np.isnan(rest).any() and not np.isnan(fin).any()
    assert (np.diff(rest, axis=1) >= -1e-9).all() and (np.diff(fin, axis=1) >= -1e-9).all()
    assert (rest >= 0).all() and (fin >= f.so_far.to_numpy()[:, None] - 1e-9).all()
    np.testing.assert_allclose(fin, f.so_far.to_numpy()[:, None] + rest, atol=1e-5)


def test_no_forecast_for_a_player_without_a_pregame_row(models):
    r = read(make(), pregame(skip=("h5", "a7")))
    assert (r.rows.kind == "no_pregame").sum() == 2
    f = fc.forecast_reads([r], models)
    assert not f.espn_player_id.isin(["h5", "a7"]).any()
    assert (f.kind != "no_pregame").all()
    assert f.groupby("model").espn_player_id.nunique().eq(12).all()
    none = fc.forecast_reads([read(make(), pregame().iloc[:0])], models)
    assert len(none) == 0


def test_a_listed_player_is_forecast_too(models):
    r = read(make(), pregame())
    f = fc.forecast_reads([r], models, ["trees"])
    assert {"appeared", "listed"} <= set(f.kind)


@pytest.mark.parametrize("clock, period", [("6:00", 1), ("3:00", 1), ("2:00", 1), ("11:00", 2)])
def test_range_table_is_the_nearest_checkpoints(models, clock, period):
    r = read(later(clock, period), pregame())
    f = fc.forecast_reads([r], models, ["trees", "trees_refit"])
    assert (f.range_table == r.rows.table_checkpoint.iloc[0]).all()
    assert (f.range_table == il.nearest_checkpoint(r.clock)).all()


def test_the_table_decides_the_range(models):
    """Same middle, different table: the quantiles follow the table that was asked for."""
    x = il.tree_features(read(make(), pregame()).rows)
    a = fc.tree_rest(models.trees, x, np.full(len(x), 6))
    b = fc.tree_rest(models.trees, x, np.full(len(x), 42))
    assert not np.allclose(a, b)
    np.testing.assert_allclose(a, fc.tree_rest(models.trees, x, np.full(len(x), 6)))


def test_a_read_past_42_is_forecast_and_flagged(models):
    plays = make(extra=[
        ("Jump Shot", "h2 makes 5-foot jumper", 4, "5:00", "1", ["h2"], 2),
        ("Jump Shot", "a1 misses 5-foot jumper", 4, "4:30", "2", ["a1"], 0),
    ])  # fmt: skip
    r = read(plays, pregame())
    f = fc.forecast_reads([r], models)
    assert f.past_42.all() and not f.overtime.any()
    fin = f[fc.FINAL].to_numpy()
    assert (fin >= f.so_far.to_numpy()[:, None] - 1e-9).all()
    assert (f[f.model.isin(fc.TREE_MODELS)].range_table == 42).all()


def test_gru_mean_is_the_sorted_mean_of_the_seeds(models):
    f = fc.forecast_reads([read(make(), pregame())], models)
    key = ["espn_player_id", "target"]
    seeds = [f[f.model == n].set_index(key)[fc.REST] for n in fc.GRU_SEEDS]
    mean = f[f.model == "gru_mean"].set_index(key)[fc.REST]
    want = np.sort(np.mean([s.loc[mean.index].to_numpy() for s in seeds], axis=0), axis=1)
    np.testing.assert_allclose(mean.to_numpy(), want, atol=1e-5)


def test_two_reads_in_one_pass_match_two_passes(models):
    a, b = read(make(), pregame()), read(later("2:00"), pregame())
    both = fc.forecast_reads([a, b], models)
    one = fc.forecast_reads([a], models)
    two = fc.forecast_reads([b], models)
    n = len(one)
    assert len(both) == n + len(two)
    key = ["clock", "target", "espn_player_id"]
    y = pd.concat([one, two])
    for name in fc.MODEL_NAMES:
        x1 = both[both.model == name].sort_values(key).reset_index(drop=True)
        y1 = y[y.model == name].sort_values(key).reset_index(drop=True)
        np.testing.assert_allclose(x1[fc.FINAL].to_numpy(), y1[fc.FINAL].to_numpy(), atol=1e-4)


def test_models_not_loaded_are_not_made(models):
    only = fc.Models(trees=models.trees)
    f = fc.forecast_reads([read(make(), pregame())], only)
    assert set(f.model) == {"trees"}


def test_pregame_from_forecast_renames_the_mean_columns():
    f = pd.DataFrame(
        {
            "espn_player_id": [1, 2],
            "minutes_mean": [30.0, 20.0],
            "pts_mean": [1.0, 2.0],
            "reb_mean": [3.0, 4.0],
            "ast_mean": [5.0, 6.0],
            "fg3m_mean": [7.0, 8.0],
        }
    )
    g = fc.pregame_from_forecast(f)
    assert g.espn_player_id.tolist() == ["1", "2"]
    assert g.pred_minutes.tolist() == [30.0, 20.0] and g.pred_fg3m.tolist() == [7.0, 8.0]
