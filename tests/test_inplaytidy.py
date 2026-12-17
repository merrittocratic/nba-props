"""nbaprops.inplaytidy on synthetic snapshots: no data files needed."""

import pandas as pd

from nbaprops import inplaytidy as t


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_fair_over_removes_the_margin():
    f = t.fair_over(pd.Series([-110.0, 150.0, None]), pd.Series([-110.0, -180.0, -110.0]))
    assert abs(f.iloc[0] - 0.5) < 1e-9
    assert 0.38 < f.iloc[1] < 0.42  # +150 over, -180 under: about 40%
    assert pd.isna(f.iloc[2])  # one side missing


def test_local_path_keeps_the_part_from_raw():
    p = t.local_path(t.Path("/x/inplay"), "data/inplay/raw/odds_api_inplay/2026-10-30/a.json")
    assert str(p) == "/x/inplay/raw/odds_api_inplay/2026-10-30/a.json"


def _plays():
    return pd.DataFrame(
        {
            "espn_game_id": ["g1"] * 3,
            "sequence": [1, 2, 3],
            "period": [1, 1, 1],
            "game_seconds": [0.0, 60.0, 120.0],
            "wallclock": [
                ts("2025-01-01 00:00:00"),
                ts("2025-01-01 00:01:30"),
                ts("2025-01-01 00:03:00"),
            ],
        }
    )


def test_place_clock_takes_the_last_play_at_or_before_and_flags_the_ends():
    snaps = pd.DataFrame(
        {
            "event_id": ["e1"] * 4,
            "espn_game_id": ["g1"] * 4,
            "snapshot_ts": [
                ts("2024-12-31 23:59:00"),  # before the first play
                ts("2025-01-01 00:01:30"),  # exactly on a play: that play counts
                ts("2025-01-01 00:02:00"),  # between plays
                ts("2025-01-01 00:10:00"),  # after the last play
            ],
        }
    )
    out = t.place_clock(snaps, _plays()).sort_values("snapshot_ts").reset_index(drop=True)
    assert out["before_first_play"].tolist() == [True, False, False, False]
    assert out["after_last_play"].tolist() == [False, False, False, True]
    assert pd.isna(out.loc[0, "game_seconds"])
    assert out.loc[1, "game_seconds"] == 60.0
    assert out.loc[2, "game_seconds"] == 60.0 and out.loc[2, "secs_since_play"] == 30.0
    assert out.loc[3, "game_seconds"] == 120.0  # the last play's clock, flagged


def _lines(rows):
    cols = ["book", "player_key", "point", "fair_over"]
    df = pd.DataFrame(rows, columns=cols)
    return df.assign(
        event_id="e1",
        snapshot_ts=ts("2025-01-01 00:01:00"),
        season=2025,
        espn_game_id="g1",
        espn_player_id="p1",
        inplay_minute=0,
        game_seconds=600.0,
        before_first_play=False,
        after_last_play=False,
        appeared=True,
        final_pts=20.0,
    )


def test_consensus_modal_line_and_tie_break():
    lines = _lines(
        [
            ("a", "x", 20.5, 0.52),
            ("b", "x", 20.5, 0.50),
            ("c", "x", 21.5, 0.46),
            ("a", "y", 10.5, 0.60),  # tie 1 to 1: the line nearer 50% wins
            ("b", "y", 11.5, 0.48),
        ]
    )
    c = t.consensus(lines).set_index("player_key")
    assert c.loc["x", "modal_line"] == 20.5 and c.loc["x", "n_books_modal"] == 2
    assert c.loc["x", "n_books"] == 3 and c.loc["x", "min_line"] == 20.5
    assert abs(c.loc["x", "fair_over_modal"] - 0.51) < 1e-9
    assert c.loc["y", "modal_line"] == 11.5


def test_near_checkpoint_never_after_and_within_three_minutes():
    cons = pd.DataFrame(
        {
            "espn_game_id": ["g1"] * 4,
            "player_key": ["x"] * 4,
            "game_seconds": [10 * 60.0, 11.0 * 60, 11.5 * 60, 12.2 * 60],
            "before_first_play": False,
            "after_last_play": False,
        }
    )
    near = t.near_checkpoint(cons)
    c12 = near[near["checkpoint"] == 12].iloc[0]
    assert abs(c12["clock_minutes"] - 11.5) < 1e-9  # 12.2 is after the mark and not used
    assert abs(c12["before"] - 0.5) < 1e-9
    assert (near["checkpoint"] == 6).sum() == 0  # nothing within 3 minutes before minute 6
