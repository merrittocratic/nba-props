"""Pure functions of eda/gameday_vs_absent.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location(
    "gameday_vs_absent", Path(__file__).resolve().parents[1] / "eda" / "gameday_vs_absent.py"
)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def test_metrics():
    m = g.metrics(np.array([10.0, 20.0]), np.array([12.0, 17.0]))
    assert m["n"] == 2
    assert m["mean_miss"] == pytest.approx(2.5)
    assert m["mse"] == pytest.approx(6.5)
    assert m["lean"] == pytest.approx(-0.5)
    assert np.isnan(g.metrics(np.array([]), np.array([]))["mean_miss"])


def test_inside_is_closed():
    a = np.array([1.0, 5.0, 9.0, 12.0])
    assert g.inside(a, np.full(4, 5.0), np.full(4, 9.0)) == pytest.approx(0.5)


def test_shift_of_fixed_and_effect():
    n = 3
    eff = {p: np.array([0.0, 1.0, 1.0]) for p in g.PARTS}
    out = np.array([False, False, True])
    s = g.shift_of("pts", eff, n, out)
    full, share = g.absent.ADJUST["pts"]
    assert s[0] == pytest.approx(full)
    assert s[1] == pytest.approx(full + share)
    assert s[2] == pytest.approx(full)  # a listed-out player's own row: fixed amount only


def test_shift_of_combined_is_sum_of_parts():
    eff = {p: np.array([2.0]) for p in g.PARTS}
    off = np.array([False])
    total = g.shift_of("pts+reb+ast", eff, 1, off)
    parts = sum(g.shift_of(p, eff, 1, off) for p in ("pts", "reb", "ast"))
    assert total == pytest.approx(parts)


def test_apply_shift_never_below_zero():
    assert g.apply_shift(np.array([0.2, 5.0]), np.array([-0.5, -0.5])).tolist() == [0.0, 4.5]


def test_same_rows():
    a = pd.DataFrame({"espn_game_id": ["1", "2"], "espn_player_id": ["a", "b"]})
    g.same_rows(a, a.copy(), "x")
    with pytest.raises(AssertionError):
        g.same_rows(a, a.iloc[::-1].reset_index(drop=True), "x")


def test_boot_diff_sign_and_mask():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(20), 5)
    n_days = 20
    counts = rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=200).astype(float)
    err_a = np.full(100, 2.0)
    err_b = np.full(100, 1.0)  # b is better everywhere
    d = g.boot_diff(day, n_days, counts, err_a, err_b, np.ones(100, bool))
    assert d["diff"] == pytest.approx(-1.0)
    assert d["share_b_better"] == 1.0
    assert d["lo"] <= d["diff"] <= d["hi"]
    half = np.arange(100) < 50
    assert g.boot_diff(day, n_days, counts, err_a, err_b, half)["n"] == 50
    sq = g.boot_diff(day, n_days, counts, err_a, err_b, half, square=True)
    assert sq["diff"] == pytest.approx(1.0 - 4.0)
