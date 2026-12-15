"""Likelihoods: chances in [0, 1] and falling with the mark, direct count, double-double, repeat."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import forecast  # noqa: E402
from nbaprops import likelihoods as lk  # noqa: E402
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
        d[s] = rng.poisson(rate * d.minutes / 36 * np.exp(0.2 * shared))
    return d


@pytest.fixture(scope="module")
def setup():
    d = fake()
    params = sim.fit_params(d)
    val = d[d.fold == "validation"].head(30).reset_index(drop=True)
    pm = val.pred_minutes.to_numpy(float)
    rate = val[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    return params, pm, rate


def test_threshold_over_and_at_least():
    assert list(lk.threshold([24.5, 25.0], "over")) == [25, 26]
    assert list(lk.threshold([24.5, 25.0], "at_least")) == [25, 25]
    with pytest.raises(ValueError):
        lk.threshold(1, "under")


def test_series_names():
    assert lk.parts_of("pts+reb+ast") == ["pts", "reb", "ast"]
    assert lk.parts_of("minutes") == ["minutes"]
    for bad in ["pts+pts", "stl", "pts+blk"]:
        with pytest.raises(ValueError):
            lk.parts_of(bad)


def test_chance_from_draws_equals_direct_count_tiny_case():
    total = np.array([[1, 2, 3, 4], [5, 5, 5, 5]])
    assert list(lk.chance_from_draws(total, 2.5)) == [0.5, 1.0]
    assert list(lk.chance_from_draws(total, 2, "over")) == [0.5, 1.0]  # 3 or more
    assert list(lk.chance_from_draws(total, 2, "at_least")) == [0.75, 1.0]
    assert list(lk.chance_from_draws(total, [4.5, 5], "over")) == [0.0, 0.0]
    assert list(lk.chance_from_draws(total, [3, 5], "at_least")) == [0.5, 1.0]


def test_series_total_sums_counts():
    minutes = np.full((2, 3), 30.0)
    counts = np.arange(2 * 4 * 3).reshape(2, 4, 3)
    assert np.array_equal(lk.series_total(minutes, counts, "pts+ast"), counts[:, 0] + counts[:, 2])
    assert np.array_equal(lk.series_total(minutes, counts, "minutes"), minutes)


def test_double_double_logic():
    # draws: (pts, reb, ast, fg3m) per draw, one row, four draws
    counts = np.zeros((1, 4, 4), dtype=int)
    counts[0, :, 0] = [10, 10, 2, 0]  # double-double
    counts[0, :, 1] = [10, 10, 10, 0]  # triple-double (also a double-double)
    counts[0, :, 2] = [9, 12, 3, 9]  # none (fg3m is not counted)
    counts[0, :, 3] = [30, 3, 3, 10]  # one ten only
    assert lk.event_draws(counts, "double_double")[0].tolist() == [True, True, False, False]
    assert lk.event_draws(counts, "triple_double")[0].tolist() == [False, True, False, False]


def test_actual_events_match_the_same_rule():
    df = pd.DataFrame(
        {
            "pts": [10, 10, 9, 30],
            "reb": [10, 10, 12, 3],
            "ast": [2, 10, 3, 3],
            "fg3m": [0, 0, 9, 10],
        }
    )
    ev = lk.actual_events(df)
    assert ev["double_double"].tolist() == [True, True, False, False]
    assert ev["triple_double"].tolist() == [False, True, False, False]


def test_chances_in_unit_interval_and_fall_with_the_mark(setup):
    params, pm, rate = setup
    ch = lk.ladder_chances(params, pm, rate, n_draws=300)
    for series, marks in lk.LADDERS.items():
        mat = np.stack([ch[(series, k)] for k in marks])
        assert (mat >= 0).all() and (mat <= 1).all()
        assert (np.diff(mat, axis=0) <= 1e-12).all()  # never rises with the mark
    for ev in lk.EVENTS:
        assert ((ch[(ev, 1)] >= 0) & (ch[(ev, 1)] <= 1)).all()
    assert (ch[("triple_double", 1)] <= ch[("double_double", 1)]).all()


def test_chance_over_matches_a_direct_count_of_the_draws(setup):
    params, pm, rate = setup
    minutes, counts = forecast.draws(params, pm, rate, 300, "B")
    total = counts[:, 0] + counts[:, 1]
    got = lk.chance_over(params, pm, rate, "pts+reb", 18.5, n_draws=300)
    assert np.array_equal(got, (total > 18.5).mean(axis=1))
    got = lk.chance_over(params, pm, rate, "pts+reb", 18, n_draws=300)
    assert np.array_equal(got, (total > 18).mean(axis=1))
    got = lk.chance_at_least(params, pm, rate, "pts+reb", 18, n_draws=300)
    assert np.array_equal(got, (total >= 18).mean(axis=1))
    per_row = np.linspace(5, 30, len(pm))
    got = lk.chance_over(params, pm, rate, "pts+reb", per_row, n_draws=300)
    assert np.array_equal(got, (total > per_row[:, None]).mean(axis=1))
    mins = lk.chance_over(params, pm, rate, "minutes", 20.5, n_draws=300)
    assert np.array_equal(mins, (minutes > 20.5).mean(axis=1))


def test_chunks_give_the_same_answer_as_one_pass(setup):
    params, pm, rate = setup
    parts = list(forecast.iter_draws(params, pm, rate, 100, "B", chunk=7))
    # later chunks seed by their first row, so only chunk 0 is comparable
    first = forecast.draws(params, pm[:7], rate[:7], 100)
    assert np.array_equal(parts[0][2], first[1])


def test_rerun_repeats_exactly(setup):
    params, pm, rate = setup
    a = lk.ladder_chances(params, pm, rate, n_draws=200)
    b = lk.ladder_chances(params, pm, rate, n_draws=200)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_versions_a_and_b_agree_on_single_stat_points_marks(setup):
    params, pm, rate = setup
    a = lk.ladder_chances(params, pm, rate, {"pts": lk.LADDERS["pts"]}, 300, "A", events=False)
    b = lk.ladder_chances(params, pm, rate, {"pts": lk.LADDERS["pts"]}, 300, "B", events=False)
    for k in a:
        assert np.array_equal(a[k], b[k])
    ra = lk.chance_over(params, pm, rate, "reb", 6.5, 300, "A")
    rb = lk.chance_over(params, pm, rate, "reb", 6.5, 300, "B")
    assert ra.shape == rb.shape


def test_long_chances_layout():
    keys = pd.DataFrame({"espn_player_id": ["a", "b"]})
    out = lk.long_chances(
        keys, {("pts", 20): np.array([0.1, 0.2]), ("reb", 5): np.array([0.3, 0.4])}
    )
    assert list(out.columns) == ["espn_player_id", "series", "at_least", "chance"]
    assert len(out) == 4
    assert out[(out.series == "reb") & (out.espn_player_id == "b")].chance.item() == 0.4


def test_check_table_layout_and_base_rate():
    d = fake(1500).assign(espn_game_id="g")
    d["espn_player_id"] = np.arange(len(d)).astype(str)
    walk, val = d[d.fold == "walk"], d[d.fold == "validation"].head(20)
    t = lk.check_table(walk, val, n_draws=100)
    n_marks = sum(len(v) for v in lk.LADDERS.values()) + len(lk.EVENTS)
    assert len(t) == 20 * n_marks
    assert set(t.happened.unique()) <= {0, 1}
    row = t[(t.series == "pts") & (t.at_least == 20)].iloc[0]
    assert row.base_rate == pytest.approx((walk.pts >= 20).mean())


def test_curve_columns_come_from_the_same_draws_as_the_chances(setup):
    from nbaprops import weeksheet as ws

    params, pm, rate = setup
    preds = pd.DataFrame({"pred_minutes": pm})
    for i, s in enumerate(STATS):
        preds[f"pred_rate36_{s}"] = rate[:, i]
    plain = ws.chance_columns(params, preds, 400)
    both = ws.chance_columns(params, preds, 400, curves=True)
    # the chances are unchanged by asking for the curves
    assert both[plain.columns].equals(plain)
    assert [c for c in both if c.startswith("curve_")] == [
        "curve_pts", "curve_reb", "curve_ast", "curve_fg3m", "curve_ptsreb", "curve_ptsrebast"
    ]  # fmt: skip
    for i in range(len(preds)):
        row = both.iloc[i]
        # "20 or more" is "more than 19.5", and the curve gives the same number
        assert ws.curve_chance(row.curve_pts, 19.5) == round(row.chance_pts_20plus, 3)
        assert ws.curve_chance(row.curve_reb, 9.5) == round(row.chance_reb_10plus, 3)
        assert ws.curve_chance(row.curve_fg3m, 2.5) == round(row.chance_fg3m_3plus, 3)
        # a whole-number line: more than 20 is 21 or more, never above the chance at 19.5
        assert ws.curve_chance(row.curve_pts, 20) <= ws.curve_chance(row.curve_pts, 19.5)
        # points and rebounds together are never less likely to clear a mark than points alone
        assert ws.curve_chance(row.curve_ptsreb, 19.5) >= ws.curve_chance(row.curve_pts, 19.5)


def test_curve_text_and_reading():
    from nbaprops import weeksheet as ws

    text = ws.curve_text(np.array([[1.0, 0.9004, 0.5, 0.0004, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]))
    assert text == ["1000,900,500", ""]
    assert ws.curve_chance(text[0], 0.5) == 1.0
    assert ws.curve_chance(text[0], 1.5) == 0.9
    assert ws.curve_chance(text[0], 2) == 0.5  # more than 2 is 3 or more
    assert ws.curve_chance(text[0], 7.5) == 0.0  # past the end of the text
    assert ws.curve_chance(text[0], -0.5) == 1.0
    assert ws.curve_chance(text[1], 0.5) == 0.0
    assert ws.curve_chance(None, 0.5) is None and ws.curve_chance(float("nan"), 0.5) is None
