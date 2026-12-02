"""Tests for nbaprops.ingame on a small hand-made game."""

import numpy as np
import pandas as pd

from nbaprops import ingame

G = "g1"


def play(period, left, cat, pid, made=None, pts=0, home=True, typ="", pa=None, assist=None):
    gs = (period - 1) * 720 + 720 - left if period <= 4 else 2880 + (period - 5) * 300 + 300 - left
    return {
        "espn_game_id": G, "period": period, "clock_seconds": left, "game_seconds": gs,
        "category": cat, "type": typ, "home": home, "player_id": pid, "assist_id": assist,
        "block_id": None, "steal_id": None, "made": made, "points_attempted": pa,
        "score_value": pts,
    }  # fmt: skip


def plays_table(q4_pts=2, ot=True):
    rows = [
        play(1, 600, "shot", "A", True, 2, pa=2, assist="B"),
        play(1, 300, "shot", "A", True, 3, pa=3),
        play(1, 0, "free_throw", "A", True, 1, pa=1),  # exactly at the end of Q1
        play(2, 400, "rebound", "B", typ="Offensive Rebound"),
        play(2, 100, "shot", "B", False, 0, pa=3),
        play(3, 0, "free_throw", "A", True, 1, pa=1),  # exactly at the end of Q3
        play(4, 500, "shot", "A", True, q4_pts, pa=2),
        play(4, 400, "foul", "B"),
        play(4, 300, "shot", "C", True, 2, pa=2, home=False),
        play(4, 350, "foul", "A", typ="Technical Foul"),  # does not count as a personal foul
        play(2, 720, "free_throw", "A", True, 1, pa=1),  # first instant of Q2: after the horn
        play(4, 720, "free_throw", "A", True, 1, pa=1),  # first instant of Q4
    ]
    if ot:
        rows.append(play(5, 100, "shot", "A", True, 3, pa=3))
    return pd.DataFrame(rows)


def stints_table():
    # A plays the whole game; B enters at 1200s (mid game) and sits at 2000s; C is away.
    def st(start, end, home_players, away=("C",)):
        return {"espn_game_id": G, "start_seconds": float(start), "end_seconds": float(end),
                "home_players": list(home_players), "away_players": list(away)}  # fmt: skip

    return pd.DataFrame(
        [st(0, 1200, ["A", "D"]), st(1200, 2000, ["A", "B"]), st(2000, 2880, ["A", "D"]),
         st(2880, 3180, ["A", "D"])]
    )  # fmt: skip


def box_table(plays):
    t = ingame.player_events(plays).groupby(ingame.KEYS)[ingame.STATS].sum().reset_index()
    t = t.set_index("espn_player_id")
    mins = {"A": 53.0, "B": 800 / 60, "C": 53.0, "D": (1200 + 880 + 300) / 60}
    rows = []
    for pid, m in mins.items():
        stats = (
            t.loc[pid, ingame.STATS].to_dict() if pid in t.index else dict.fromkeys(ingame.STATS, 0)
        )
        rows.append({"espn_game_id": G, "espn_player_id": pid, "player_name": pid,
                     "player_key": pid.lower(), "team": "H" if pid != "C" else "V",
                     "home": pid != "C", "starter": pid in ("A", "C"), "did_not_play": False,
                     "minutes": m, **stats})  # fmt: skip
    return pd.DataFrame(rows)


GAMES = pd.DataFrame(
    [{"espn_game_id": G, "tip_utc": pd.Timestamp("2026-01-01", tz="UTC"), "season": 2026,
      "season_type": 2, "home_team": "H", "away_team": "V", "home_score": 99, "away_score": 90}]
)  # fmt: skip


def run(plays):
    return ingame.build(plays, stints_table(), box_table(plays), GAMES)


def row(t, pid, cp):
    return t[(t.espn_player_id == pid) & (t.checkpoint == cp)].iloc[0]


def test_so_far_plus_rest_equals_totals():
    t = run(plays_table())
    for s in ingame.STATS:
        assert ((t[s] + t[f"rest_{s}"]) == t[f"final_{s}"]).all(), s
    assert np.allclose(t["min"] + t.rest_min, t.final_min)
    assert set(t.checkpoint) == set(ingame.CHECKPOINT_MINUTES)


def test_later_play_never_changes_features():
    a, b = run(plays_table(q4_pts=2)), run(plays_table(q4_pts=3, ot=False))
    feats = ["min", *ingame.STATS, "team_score", "opp_score", "margin", "on_floor"]
    early = a.checkpoint <= 36
    cols = ["espn_player_id", "checkpoint", *feats]
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])
    assert row(a, "A", 36).rest_pts != row(b, "A", 36).rest_pts


def test_boundary_rule_plays_at_quarter_end_count_as_so_far():
    t = run(plays_table())
    assert row(t, "A", 12).pts == 6  # 2 + 3 + free throw at 0.0 of Q1
    assert row(t, "A", 36).pts == 8  # plus Q2 12:00 and the free throw at 0.0 of Q3
    assert row(t, "A", 12).team_score == 6
    assert row(t, "A", 6).pts == 2  # the three at 7:00 elapsed is after the 6 minute mark
    assert row(t, "A", 12).last_pts == 4
    # plays stamped at 12:00 of the next period share the horn's game_seconds: not so far
    assert row(t, "A", 12).pts == 6 and row(t, "A", 12).team_score == 6
    assert row(t, "A", 12).rest_pts == row(t, "A", 12).final_pts - 6
    assert row(t, "A", 36).pts == 8 and row(t, "A", 36).team_score == 8  # Q4 12:00 FT excluded
    assert row(t, "A", 24).pts == 7  # the Q2 12:00 free throw is so far at half-time
    assert row(t, "A", 36).pf == 0 and row(t, "A", 42).pf == 0  # technical foul not counted


def test_late_entrant_has_zeros_and_is_listed():
    t = run(plays_table())
    b = row(t, "B", 12)
    assert b["min"] == 0 and b.pts == 0 and not b.on_floor
    assert np.isclose(b.rest_min, 800 / 60) and b.rest_oreb == 1
    assert row(t, "A", 12).rest_ast == 0 and row(t, "B", 12).rest_ast == 0
    assert (t.espn_player_id == "B").sum() == len(ingame.CHECKPOINT_MINUTES)
    assert row(t, "B", 24).on_floor and np.isclose(row(t, "B", 24)["min"], 4.0)


def test_overtime_in_rest_of_game_side():
    t = run(plays_table())
    assert t.checkpoint.max() * 60 < 2880
    a = row(t, "A", 42)
    assert a.rest_pts == 3 and a.rest_fg3m == 1  # only the overtime three is left
    assert row(t, "A", 42).rest_min == (3180 - 2520) / 60


def test_minutes_from_stints_sub_in_and_out():
    t = run(plays_table())
    # B is on from 1200s to 2000s: 0 at 18 minutes? checkpoint 18 = 1080s so none yet
    assert row(t, "B", 18)["min"] == 0
    assert np.isclose(row(t, "B", 24)["min"], 240 / 60)  # 1200-1440
    assert np.isclose(row(t, "B", 36)["min"], 800 / 60)  # whole stint done by 2160
    assert np.isclose(row(t, "B", 36).rest_min, 0)
    assert not row(t, "B", 36).on_floor and row(t, "A", 36).on_floor
