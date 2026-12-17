"""Helpers of eda/ingame_vs_inplay.py on synthetic rows (no data files)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "ingame_vs_inplay", Path(__file__).resolve().parents[1] / "eda" / "ingame_vs_inplay.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_quantile_at_interpolates_and_clips():
    q = np.tile(np.arange(19, dtype=float), (3, 1))  # quantile k is k, at level 0.05 * (k + 1)
    tau = np.array([0.05, 0.075, 0.95])
    out = mod.quantile_at(q, tau)
    assert np.allclose(out, [0.0, 0.5, 18.0])
    assert np.allclose(mod.quantile_at(q, np.array([0.01, 0.5, 0.99])), [0.0, 9.0, 18.0])


def test_near_lines_takes_closest_before_never_after():
    c = pd.DataFrame(
        {
            "espn_game_id": ["g"] * 4,
            "espn_player_id": ["p"] * 4,
            "snapshot_ts": pd.to_datetime([1, 2, 3, 4], unit="s"),
            "m": [10.0, 11.5, 12.2, 8.0],
        }
    )
    out = mod.near_lines(c)
    at12 = out[out.checkpoint == 12]
    assert len(at12) == 1 and at12.m.iloc[0] == 11.5  # 12.2 is after the checkpoint
    assert abs(at12.before_min.iloc[0] - 0.5) < 1e-9
    assert set(out.checkpoint) == {12}  # 8.0 is more than 3 minutes before 12 and 6 is too far


def test_boot_gaps_zero_when_models_equal():
    rng = np.random.default_rng(1)
    err = pd.DataFrame({"a": rng.random(60), "b": 0.0})
    err["b"] = err["a"]
    res = mod.boot_gaps(err, np.repeat(np.arange(20), 3), "a", rng)
    assert abs(res.gap_pct.iloc[0]) < 1e-9 and abs(res.lo.iloc[0]) < 1e-9


def _quotes():
    t0 = pd.Timestamp("2025-01-01T01:00:00Z")
    return pd.DataFrame(
        {
            "espn_game_id": "g",
            "espn_player_id": "p",
            "snapshot_ts": t0,
            "book": ["a", "b", "c", "bovada", "d"],
            "point": [20.5, 20.5, 21.5, 9.5, 12.5],
            "fair_over": [0.5, 0.52, 0.5, 0.5, 0.5],
            "last_update": [t0 - pd.Timedelta(seconds=s) for s in (30, 60, 30, 0, 600)],
            "game_seconds": 1800.0,
        }
    )


def test_points_so_far_reads_only_plays_stamped_by_the_snapshot():
    q = _quotes()
    t0 = q.snapshot_ts.iloc[0]
    plays = pd.DataFrame(
        {
            "espn_game_id": "g",
            "espn_player_id": "p",
            "sequence": [1, 2, 3],
            "wallclock": [t0 - pd.Timedelta(minutes=9), t0, t0 + pd.Timedelta(seconds=1)],
            "score_value": [10, 3, 2],
        }
    )
    out = mod.add_points_so_far(q, plays)
    assert (out.pts_snap == 13).all()  # the basket one second after the snapshot is not read
    assert out.m.eq(30.0).all()
    assert sorted(out.age_min.round(2)) == [0.0, 0.5, 0.5, 1.0, 10.0]


def test_live_quotes_and_consensus():
    q = _quotes().assign(pts_snap=13.0, m=30.0)
    q["age_min"] = (q.snapshot_ts - q.last_update).dt.total_seconds() / 60
    live = mod.live_quotes(q)
    # the excluded book, the 10-minute-old stamp and the line under 13 points all go
    assert sorted(live.book) == ["a", "b", "c"]
    assert sorted(mod.live_quotes(q, books=False, fresh=False, above=False).book) == sorted(q.book)
    assert "d" not in set(mod.live_quotes(q, books=False, fresh=False, above=True).book)
    c = mod.consensus_of(live)
    assert len(c) == 1 and c.modal_line.iloc[0] == 20.5
    assert c.n_books_modal.iloc[0] == 2 and c.n_books.iloc[0] == 3
    assert abs(c.fair_over_modal.iloc[0] - 0.51) < 1e-9
    # a tie in books goes to the line whose mean chance is nearest 50%
    tie = mod.consensus_of(live[live.book.isin(["b", "c"])])
    assert tie.modal_line.iloc[0] == 21.5


def test_near_after_takes_first_at_or_after():
    c = pd.DataFrame(
        {
            "espn_game_id": ["g"] * 3,
            "espn_player_id": ["p"] * 3,
            "m": [11.9, 12.4, 13.0],
        }
    )
    out = mod.near_after(c)
    at12 = out[out.checkpoint == 12]
    assert len(at12) == 1 and at12.m.iloc[0] == 12.4
