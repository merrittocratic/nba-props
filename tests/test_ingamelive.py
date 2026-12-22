"""nbaprops.ingamelive: the live row builder reads only what a snapshot holds, up to the feed
clock, and sorts its players into kinds. Small synthetic game; no data files."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from nbaprops import ingame, ingamelive  # noqa: E402
from nbaprops.livegame import box_frame, plays_frame  # noqa: E402
from nbaprops.tidy import parse_summary  # noqa: E402

HOME = [f"h{i}" for i in range(1, 8)]
AWAY = [f"a{i}" for i in range(1, 8)]
NOT_IN = {"h7", "a6"}  # dressed, never plays


def play(n, kind, text, period, clock, team, who, made=None, value=0, shooting=False):
    return {
        "id": f"p{n:03d}", "sequenceNumber": str(n), "type": {"text": kind}, "text": text,
        "period": {"number": period}, "clock": {"displayValue": clock}, "team": {"id": team},
        "participants": [{"athlete": {"id": w}} for w in who],
        "scoringPlay": bool(made), "shootingPlay": shooting, "scoreValue": value,
        "wallclock": f"2026-12-06T00:{(10 + n) % 60:02d}:00Z",
    }  # fmt: skip


def make(extra=()):
    seq = [
        ("Jump Shot", "h1 makes 10-foot jumper (h2 assists)", 1, "11:30", "1", ["h1", "h2"], 2),
        ("Jump Shot", "a1 misses 15-foot jumper", 1, "11:10", "2", ["a1"], 0),
        ("Defensive Rebound", "h3 defensive rebound", 1, "11:08", "1", ["h3"], 0),
        ("Substitution", "h6 enters the game for h1", 1, "10:00", "1", ["h6", "h1"], 0),
        ("Three Point Jump Shot", "a3 makes 25-foot three point jumper", 1, "9:40", "2", ["a3"], 3),
        ("Substitution", "a7 enters the game for a2", 1, "9:00", "2", ["a7", "a2"], 0),
        ("Jump Shot", "h2 misses 12-foot jumper", 1, "8:00", "1", ["h2"], 0),
        ("Defensive Rebound", "a4 defensive rebound", 1, "7:58", "2", ["a4"], 0),
        ("Jump Shot", "a5 makes 8-foot jumper", 1, "6:00", "2", ["a5"], 2),
        *extra,
    ]
    plays = []
    for n, (kind, text, period, clock, team, who, value) in enumerate(seq, 1):
        shot = "Shot" in kind
        plays.append(play(n, kind, text, period, clock, team, who, made=value > 0,
                          value=value, shooting=shot))  # fmt: skip
    return plays


def athletes(ids):
    return [
        {"athlete": {"id": p, "displayName": f"Player {p}"}, "starter": i < 5,
         "didNotPlay": p in NOT_IN, "stats": [] if p in NOT_IN else ["10", "0"]}
        for i, p in enumerate(ids)
    ]  # fmt: skip


def summary(plays):
    sides = [("1", "Boston Celtics", "home"), ("2", "Miami Heat", "away")]
    return {
        "header": {
            "id": "900", "season": {"year": 2027, "type": 2},
            "competitions": [{
                "date": "2026-12-06T00:00Z", "status": {"type": {"name": "STATUS_IN_PROGRESS"}},
                "competitors": [{"homeAway": s, "score": "0",
                                 "team": {"id": i, "displayName": name}}
                                for i, name, s in sides],
            }],
        },
        "boxscore": {"players": [
            {"team": {"displayName": name},
             "statistics": [{"labels": ["MIN", "PTS"], "athletes": athletes(ids)}]}
            for name, ids in (("Boston Celtics", HOME), ("Miami Heat", AWAY))
        ]},
        "plays": plays,
    }  # fmt: skip


def pregame(skip=()):
    ids = [p for p in HOME + AWAY if p not in skip]
    return pd.DataFrame({"espn_player_id": ids, "pred_minutes": 20.0, "pred_pts": 9.0,
                         "pred_reb": 3.0, "pred_ast": 2.0, "pred_fg3m": 1.0,
                         "pre_source": "test"})  # fmt: skip


def frames(plays):
    s = summary(plays)
    return plays_frame(s), box_frame(s), parse_summary(s)[0]


def read(plays, pre=None, **kw):
    p, b, g = frames(plays)
    return ingamelive.read_frames("900", p, b, g, pregame() if pre is None else pre, **kw)


def same(a, b):
    pd.testing.assert_frame_equal(a.rows, b.rows)
    assert np.array_equal(a.steps, b.steps) and np.array_equal(a.statics, b.statics)
    assert a.marks == b.marks


def test_nearest_checkpoint_table():
    f = ingamelive.nearest_checkpoint
    assert [f(c) for c in (0.6, 5, 6, 8.9, 9, 9.1, 12, 40, 42, 42.5, 48, 53)] == [
        6, 6, 6, 6, 6, 12, 12, 42, 42, 42, 42, 42,
    ]  # fmt: skip


def test_feed_minutes_times_sixty_is_never_below_the_second():
    assert (492.0 / 60.0) * 60.0 < 492.0  # the plain division drops that second's plays
    for tenths in range(1, 34801):
        secs = tenths / 10.0
        m = ingamelive.feed_minutes(secs)
        assert m * 60.0 >= secs and abs(m - secs / 60.0) < 1e-9
    assert ingamelive.feed_minutes(720.0) == 12.0


def test_cut_period_is_the_old_rule_in_regulation_and_counts_overtimes():
    for cut in (1.0, 360.0, 720.0, 721.0, 1440.0, 2160.0, 2880.0):
        assert ingame.cut_period(cut) == int(np.ceil(cut / 720))
    assert [ingame.cut_period(c) for c in (2881, 3180, 3181, 3480)] == [5, 5, 6, 6]


def test_too_few_plays_or_too_early_returns_nothing():
    assert read([]) is None
    assert read(make()[:1]) is None
    early = [
        play(1, "Jump Shot", "h1 misses jumper", 1, "11:50", "1", ["h1"], shooting=True),
        play(2, "Defensive Rebound", "a1 defensive rebound", 1, "11:48", "2", ["a1"]),
    ]
    assert read(early) is None  # 12 seconds of game clock: under MIN_CLOCK
    assert ingamelive.read_snapshot(summary(make()[:1])) is None


def test_rows_steps_and_statics_for_every_player_in_the_box():
    r = read(make())
    assert r is not None
    assert r.clock == 6.0 and r.period == 1 and r.n_plays == 9
    assert len(r.rows) == 14 and r.rows.espn_player_id.is_unique
    assert r.statics.shape == (14, 8) and r.steps.shape[0] == 14 and r.steps.shape[2] == 48
    assert r.marks == [3, 6.0]
    rows = r.rows.set_index("espn_player_id")
    assert rows.loc["h1", ["pts", "ast"]].tolist() == [2, 0]
    assert rows.loc["h2", "ast"] == 1 and rows.loc["h3", "reb"] == 1
    assert rows.loc["a3", "fg3m"] == 1 and rows.loc["a3", "pts"] == 3
    assert rows.loc["h1", "min"] == pytest.approx(2.0) and not rows.loc["h1", "on_floor"]
    assert rows.loc["h6", "on_floor"] and rows.loc["h6", "min"] == pytest.approx(4.0)
    assert rows.loc["h2", "min"] == pytest.approx(6.0)
    assert rows.margin.abs().max() == 3.0 or rows.margin.abs().max() == 1.0
    assert (rows.checkpoint == 6.0).all() and (rows.table_checkpoint == 6).all()
    assert not rows.past_42.any() and not rows.overtime.any()
    assert (rows.pre_source == "test").all()  # extra pre-game columns are kept
    # home side first, then by id (the order of the stored sequences)
    assert r.rows.home.tolist() == sorted(r.rows.home.tolist(), reverse=True)
    assert r.statics[:, 5].all() and r.statics[0, 0] == 20.0


def test_row_kinds():
    r = read(make())
    kind = r.rows.set_index("espn_player_id").kind
    assert kind["h1"] == kind["h6"] == kind["a7"] == "appeared"
    assert kind["h5"] == "appeared"  # a starter who has not done anything is on the floor
    assert kind["h7"] == "listed" and kind["a6"] == "listed"
    assert set(r.rows.kind) <= set(ingamelive.KINDS)
    # a player with no pre-game row: kept, kind no_pregame, statics zero, has_pregame False
    r2 = read(make(), pregame(skip={"h2", "h7"}))
    k2 = r2.rows.set_index("espn_player_id")
    assert k2.loc["h2", "kind"] == k2.loc["h7", "kind"] == "no_pregame"
    assert k2.loc["h2", "pts"] == 0 and k2.loc["h2", "ast"] == 1
    i = r2.rows.index[r2.rows.espn_player_id == "h2"][0]
    assert r2.statics[i, :5].sum() == 0 and r2.statics[i, 5] == 0
    # no pre-game table at all: every row is no_pregame, nothing else changes
    r3 = read(make(), pd.DataFrame(columns=["espn_player_id"]))
    assert (r3.rows.kind == "no_pregame").all()
    assert r3.rows.pts.tolist() == r.rows.pts.tolist()


def test_a_player_in_the_box_with_no_play_yet_is_a_row_with_zeros():
    r = read(make())
    row = r.rows.set_index("espn_player_id").loc["a6"]
    assert row["min"] == 0 and row.pts == 0 and not row.on_floor and not row.appeared
    from nbaprops import possseq

    x = r.steps[r.rows.espn_player_id.tolist().index("a6")].astype(np.float32)
    assert x.shape[0] == r.steps.shape[1] and x[:, possseq.COL["floor_min"]].max() == 0
    assert x[:, possseq.COL["on_floor_now"]].max() == 0 and x[:, possseq.COL["tot_pts"]].max() == 0


def test_nothing_after_the_feed_clock_is_read():
    plays = make()
    later = [
        ("Jump Shot", "h1 makes 5-foot jumper", 1, "5:00", "1", ["h1"], 2),
        ("Substitution", "h7 enters the game for h3", 1, "4:50", "1", ["h7", "h3"], 0),
        ("Jump Shot", "a1 makes 10-foot jumper (a2 assists)", 2, "11:00", "2", ["a1", "a2"], 2),
    ]
    longer = make(later)
    base = read(plays)
    p, b, g = frames(longer)
    cut = ingamelive.read_frames("900", p, b, g, pregame(), upto=(1, 360.0))
    same(base, cut)
    # and a log that holds the later plays in the box's stats cannot move it either
    p2 = p.copy()
    p2.loc[p2.game_seconds > 360, "player_id"] = "a5"
    assert ingamelive.read_frames("900", p2, b, g, pregame(), upto=(1, 360.0)).rows.equals(
        base.rows
    )
    # the same game read at its own end sees the later plays (so the check above can fail)
    full = read(longer)
    assert full.clock > base.clock and full.rows.set_index("espn_player_id").loc["h1", "pts"] == 4


def test_a_snapshot_that_ends_on_a_substitution_has_it_in_the_feed_flag_only():
    r = read(make()[:4])  # the newest play: h6 enters for h1, two minutes in
    assert r.clock == 2.0
    rows = r.rows.set_index("espn_player_id")
    # the models' flag is the checkpoint rule: the five who played up to this second
    assert rows.loc["h1", "on_floor"] and not rows.loc["h6", "on_floor"]
    # the feed flag is the lineup after every play in the snapshot
    assert rows.loc["h6", "on_floor_feed"] and not rows.loc["h1", "on_floor_feed"]
    assert rows.on_floor.sum() == 10 and rows.on_floor_feed.sum() == 10
    assert rows.loc["h6", "min"] == 0 and rows.loc["h6", "kind"] == "appeared"
    # away from a substitution the two flags agree
    later = read(make()).rows
    assert (later.on_floor == later.on_floor_feed).all()


def test_plays_out_of_order_give_the_same_read():
    plays = make()
    shuffled = [plays[i] for i in (4, 0, 8, 2, 1, 7, 3, 5, 6)]
    same(read(plays), read(shuffled))


def test_a_quarter_break_holds_the_period_and_leaves_the_next_periods_first_play_out():
    p1 = make([("End Period", "End of the 1st Quarter", 1, "0:00", "1", [], 0)])
    r = read(p1)
    assert r.clock == 12.0 and r.period == 1
    assert (r.rows.checkpoint == 12.0).all() and (r.rows.table_checkpoint == 12).all()
    assert r.marks == [3, 6, 9, 12.0]
    # a play stamped at the first instant of period 2 shares the clock; it is not so far
    p2 = make([("End Period", "End of the 1st Quarter", 1, "0:00", "1", [], 0),
               ("Jump Shot", "h1 makes 5-foot jumper", 2, "12:00", "1", ["h1"], 2)])  # fmt: skip
    r2 = read(p2)
    assert r2.clock == 12.0 and r2.period == 2
    rows = r2.rows.set_index("espn_player_id")
    assert rows.loc["h1", "pts"] == 2 and r.rows.set_index("espn_player_id").loc["h1", "pts"] == 2


def test_past_42_and_overtime_flags_and_the_left_columns_never_go_negative():
    over = make([
        ("End Period", "End of the 4th Quarter", 4, "0:00", "1", [], 0),
        ("Jump Shot", "h2 makes 5-foot jumper", 5, "2:30", "1", ["h2"], 2),
    ])  # fmt: skip
    r = read(over)
    assert r is not None
    assert r.period == 5 and r.clock == pytest.approx(50.5)
    assert r.rows.overtime.all() and r.rows.past_42.all() and (r.rows.table_checkpoint == 42).all()
    x = ingamelive.tree_features(r.rows)
    assert (x[[c for c in x.columns if c.startswith("left_")]] == 0).all().all()
    assert (x.checkpoint == np.float32(50.5)).all()
    late = read(make([("Jump Shot", "h2 makes 5-foot jumper", 4, "3:00", "1", ["h2"], 2)]))
    assert late.clock == 45.0 and late.rows.past_42.all() and not late.rows.overtime.any()


def test_tree_features_match_the_published_matrix_inside_a_regulation_game():
    from nbaprops import ingamemodel as im

    r = read(make())
    x = ingamelive.tree_features(r.rows)
    assert list(x.columns) == im.FEATURES
    assert x.loc[r.rows.espn_player_id == "h2", "left_pred_pts"].iloc[0] == pytest.approx(9 * 0.875)
    assert np.allclose(x.on_floor, r.rows.on_floor.astype(float))
