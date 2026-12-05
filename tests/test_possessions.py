"""Possessions table: the special cases on small hand-made play tables."""

import pandas as pd

from nbaprops import possessions

H, A = True, False


def table(rows, game="g1"):
    """rows: (period, clock_left, category, type, home, player, extras dict)."""
    out = []
    for i, (per, left, cat, typ, side, pid, extra) in enumerate(rows):
        gs = (per - 1) * 720 + (720 - left)
        out.append(
            {
                "espn_game_id": game, "sequence": i, "period": per, "clock_seconds": left,
                "game_seconds": float(gs), "category": cat, "type": typ,
                "team": {H: "Home", A: "Away", None: None}[side], "home": side,
                "player_id": pid, "assist_id": None, "block_id": None, "steal_id": None,
                "made": None, "points_attempted": None, "score_value": 0, "stint": 0,
            } | extra
        )  # fmt: skip
    df = pd.DataFrame(out)
    df["home"] = df.home.astype("boolean")
    df["made"] = df.made.astype("boolean")
    df["points_attempted"] = df.points_attempted.astype("Int16")
    return df


def shot(left, side, pid, made, three=False, **extra):
    pa = 3 if three else 2
    return (1, left, "shot", "Jump Shot", side, pid, {
        "made": made, "points_attempted": pa, "score_value": pa if made else 0, **extra,
    })  # fmt: skip


def ft(left, side, pid, n, m, made, typ=None):
    return (1, left, "free_throw", typ or f"Free Throw - {n} of {m}", side, pid,
            {"made": made, "points_attempted": 1, "score_value": 1 if made else 0})  # fmt: skip


def reb(left, side, pid, off):
    return (1, left, "rebound", "Offensive Rebound" if off else "Defensive Rebound", side, pid, {})


def tov(left, side, pid):
    return (1, left, "turnover", "Bad Pass Turnover", side, pid, {})


def run(rows):
    poss, ev, _ = possessions.build(table(rows))
    return poss, ev


def points_by_side(poss):
    h = poss.points.where(poss.offense_home, poss.points_defense).sum()
    a = poss.points.where(~poss.offense_home, poss.points_defense).sum()
    return h, a


def test_and_one_stays_in_the_scoring_possession():
    poss, ev = run([
        shot(700, H, "h1", True, assist_id="h2"),
        (1, 700, "foul", "Shooting Foul", A, "a1", {}),
        ft(700, H, "h1", 1, 1, True),
        shot(680, A, "a1", True),
    ])  # fmt: skip
    first = poss.iloc[0]
    assert first.ending == "made_two" and first.points == 3 and first.and_one
    assert first.fouled_id == "h1" and first.assister_id == "h2"
    assert len(poss) == 2 and poss.iloc[1].start_kind == "after_make"
    assert set(ev[ev.possession == 1].kind.astype(str)) >= {
        "shot_make",
        "ft_make",
        "foul_committed",
    }
    assert (ev[ev.kind == "foul_committed"].possession == 1).all()


def test_offensive_rebound_continues_the_possession_then_make():
    poss, ev = run([
        shot(700, H, "h1", False),
        reb(698, H, "h2", True),
        shot(696, H, "h2", True, three=True),
        tov(680, A, "a1"),
    ])  # fmt: skip
    first = poss.iloc[0]
    assert first.n_oreb == 1 and first.n_fga == 2 and first.ending == "made_three"
    assert first.points == 3 and first.shooter_id == "h2"
    assert poss.iloc[1].ending == "turnover" and not poss.iloc[1].offense_home


def test_defensive_rebound_ends_it_and_starts_the_other_team():
    poss, ev = run([shot(700, H, "h1", False), reb(698, A, "a1", False), tov(650, A, "a2")])
    assert poss.iloc[0].ending == "miss_def_rebound" and poss.iloc[0].rebounder_id == "a1"
    assert poss.iloc[1].start_kind == "after_def_rebound" and not poss.iloc[1].offense_home
    assert (ev[ev.kind == "dreb"].possession == 1).all()


def test_technical_free_throw_does_not_end_a_possession():
    poss, ev = run([
        shot(700, H, "h1", False),
        (1, 699, "foul", "Technical Foul", A, "a9", {}),
        ft(699, H, "h3", 0, 0, True, typ="Free Throw - Technical"),
        reb(697, H, "h2", True),
        shot(690, H, "h2", True),
    ])  # fmt: skip
    assert len(poss) == 1  # the empty possession after the last make is dropped
    first = poss.iloc[0]
    assert first.ending == "made_two" and first.points == 3 and first.n_oreb == 1
    assert "foul_committed" not in set(ev.kind.astype(str))


def test_technical_by_other_team_goes_to_points_defense():
    poss, _ = run([
        shot(700, H, "h1", False),
        ft(699, A, "a3", 0, 0, True, typ="Free Throw - Technical"),
        reb(697, A, "a1", False),
        tov(650, A, "a1"),
    ])  # fmt: skip
    assert poss.iloc[0].points == 0 and poss.iloc[0].points_defense == 1
    assert points_by_side(poss) == (0, 1)


def test_turnover_with_steal():
    poss, ev = run([(1, 700, "turnover", "Bad Pass Turnover", H, "h1", {"steal_id": "a1"}),
                    shot(690, A, "a2", True)])  # fmt: skip
    assert poss.iloc[0].ending == "turnover" and poss.iloc[0].turnover_id == "h1"
    steal = ev[ev.kind == "steal"].iloc[0]
    assert steal.espn_player_id == "a1" and not steal.home and steal.possession == 1


def test_end_of_period_closes_a_missed_shot_and_drops_the_empty_one():
    poss, _ = run([
        shot(700, H, "h1", True),
        shot(3, A, "a1", False),
        (1, 0, "period_end", "End Period", None, None, {}),
        (2, 700, "turnover", "Bad Pass Turnover", H, "h1", {}),
    ])  # fmt: skip
    assert list(poss.ending.astype(str)) == ["made_two", "end_period", "turnover"]
    assert list(poss.period) == [1, 1, 2]
    assert poss.iloc[2].start_kind == "period_start"


def test_two_free_throws_with_a_substitution_between():
    rows = [
        shot(700, H, "h1", False),
        (1, 690, "foul", "Shooting Foul", A, "a1", {}),
        ft(690, H, "h1", 1, 2, True),
        (1, 690, "substitution", "Substitution", H, "h9", {"stint": 0}),
        ft(
            690,
            H,
            "h1",
            2,
            2,
            True,
        ),
        tov(670, A, "a2"),
    ]
    plays = table(rows)
    plays.loc[plays.index >= 4, "stint"] = 1  # the substitution splits the stint
    poss, ev, _ = possessions.build(plays)
    first = poss.iloc[0]
    assert first.ending == "free_throws" and first.points == 2 and first.n_fta == 2
    assert first.start_stint == 0 and first.end_stint == 1
    assert list(ev[ev.kind == "ft_attempt"].stint) == [0, 1]
    assert (ev.kind == "foul_drawn").sum() == 1


def test_missed_last_free_throw_rebounded_by_defense():
    poss, _ = run([
        shot(700, H, "h1", False),
        ft(690, H, "h1", 1, 2, True),
        reb(690, A, None, False),  # dead-ball team rebound after a first free throw? no: made
        ft(690, H, "h1", 2, 2, False),
        reb(688, A, "a1", False),
        tov(650, A, "a1"),
    ])  # fmt: skip
    assert poss.iloc[0].ending == "free_throws" and poss.iloc[0].points == 1


def test_points_and_events_reconcile():
    rows = [
        shot(700, H, "h1", True, three=True, assist_id="h2"),
        shot(680, A, "a1", False),
        reb(678, H, "h3", True),
        shot(676, H, "h3", False),
        reb(674, A, "a2", False),
        (1, 660, "foul", "Shooting Foul", H, "h3", {}),
        ft(660, A, "a2", 1, 2, True),
        ft(660, A, "a2", 2, 2, True),
        shot(640, H, "h1", True),
    ]
    poss, ev = run(rows)
    assert points_by_side(poss) == (5, 2)
    assert ev[ev.kind.isin(["shot_make", "ft_make"])].points.sum() == 7
    assert len(ev) == poss.n_events.sum()
    got = possessions.reconstruct(ev).set_index("espn_player_id")
    assert got.loc["h1", "pts"] == 5 and got.loc["h1", "fg3m"] == 1
    assert got.loc["h2", "ast"] == 1 and got.loc["h3", "reb"] == 1 and got.loc["a2", "reb"] == 1


def test_made_shot_with_no_team_takes_the_offense_side():
    poss, _ = run([shot(700, None, "h1", True)])
    assert points_by_side(poss)[0] + points_by_side(poss)[1] == 2


def test_team_with_the_ball_wrong_is_closed_as_other():
    poss, _ = run([shot(700, H, "h1", False), shot(690, A, "a1", True)])
    assert poss.iloc[0].ending == "other" and poss.iloc[1].start_kind == "unrecorded"


def test_held_ball_then_other_team_acts():
    rows = [
        shot(700, H, "h1", False),
        (1, 690, "jump_ball", "Jumpball", H, "h2", {}),
        shot(680, A, "a1", True),
    ]
    poss, _ = run(rows)
    assert poss.iloc[0].ending == "other" and poss.iloc[1].start_kind == "jump_ball"


def test_take_foul_free_throw_keeps_the_possession_going():
    poss, _ = run([
        reb(700, H, "h1", False),
        (1, 698, "foul", "Transition Take Foul", A, "a1", {}),
        ft(698, H, "h2", 1, 1, True),
        shot(690, H, "h3", True),
        tov(670, A, "a1"),
    ])  # fmt: skip
    first = poss.iloc[0]
    assert len(poss) == 2 and first.offense_home
    assert first.ending == "made_two" and first.points == 3 and first.n_fta == 1
    assert not first.and_one


def test_away_from_play_free_throw_after_own_basket_is_an_and_one():
    poss, _ = run([
        shot(700, H, "h1", True),
        (1, 700, "foul", "Away from Play Foul", A, "a1", {}),
        ft(700, H, "h2", 1, 1, True),
        shot(680, A, "a1", True),
    ])  # fmt: skip
    first = poss.iloc[0]
    assert first.and_one and first.points == 3 and first.fouled_id == "h2"
    assert len(poss) == 2 and poss.iloc[1].start_kind == "after_make"


def test_missed_last_flagrant_free_throw_keeps_the_ball_and_its_rebound_is_dead():
    poss, ev = run([
        shot(700, H, "h1", False),
        reb(698, H, "h2", True),
        (1, 690, "foul", "Flagrant Foul Type 1", A, "a1", {}),
        ft(690, H, "h1", 1, 2, True, typ="Free Throw - Flagrant 1 of 2"),
        ft(690, H, "h1", 2, 2, False, typ="Free Throw - Flagrant 2 of 2"),
        reb(690, H, None, True),
        shot(680, H, "h2", True),
    ])  # fmt: skip
    first = poss.iloc[0]
    assert len(poss) == 1 and first.ending == "made_two" and first.points == 3
    assert first.n_oreb == 1  # the live one only
    assert (ev.kind == "oreb").sum() == 2  # the dead-ball row is still filed


def test_flagrant_by_the_team_with_the_ball_ends_its_possession():
    poss, _ = run([
        shot(700, H, "h1", False),
        reb(698, H, "h2", True),
        (1, 690, "foul", "Flagrant Foul Type 1", H, "h2", {}),
        ft(690, A, "a1", 1, 2, True, typ="Free Throw - Flagrant 1 of 2"),
        ft(690, A, "a1", 2, 2, False, typ="Free Throw - Flagrant 2 of 2"),
        reb(690, A, None, True),
        shot(680, A, "a2", True),
    ])  # fmt: skip
    assert list(poss.ending.astype(str)) == ["free_throws", "made_two"]
    assert poss.iloc[0].points == 0 and poss.iloc[0].points_defense == 1
    assert poss.iloc[1].start_kind == "after_free_throws" and not poss.iloc[1].offense_home
    assert poss.iloc[1].n_oreb == 0 and poss.iloc[1].points == 2


def test_other_team_acting_first_marks_the_start_unrecorded():
    poss, _ = run([shot(700, H, "h1", True), shot(690, H, "h2", True), tov(680, A, "a1")])
    assert list(poss.offense_home) == [True, True, False]
    assert list(poss.start_kind.astype(str)) == ["period_start", "unrecorded", "after_make"]


def test_rebound_after_a_trip_is_live_even_after_a_missed_technical():
    poss, _ = run([
        ft(700, H, "h3", 0, 0, False, typ="Free Throw - Technical"),
        ft(700, H, "h1", 1, 2, True),
        ft(700, H, "h1", 2, 2, False),
        reb(698, A, "a1", False),
        tov(680, A, "a1"),
    ])  # fmt: skip
    assert list(poss.ending.astype(str)) == ["free_throws", "turnover"]
    assert poss.iloc[0].rebounder_id == "a1" and poss.iloc[1].start_kind == "after_def_rebound"
