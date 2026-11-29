"""On-floor lineups: period starters are inferred, substitutions applied, seconds add up."""

import pandas as pd

from nbaprops import lineups

HOME = ["h1", "h2", "h3", "h4", "h5", "h6"]
AWAY = ["a1", "a2", "a3", "a4", "a5", "a6"]


def box():
    rows = [
        {
            "espn_game_id": "g",
            "espn_player_id": p,
            "home": p.startswith("h"),
            "starter": p[1] != "6",
            "did_not_play": False,
            "minutes": 10 if p[1] == "6" else 20,
        }
        for p in HOME + AWAY
    ]
    return pd.DataFrame(rows)


def play(period, left, category, who=None, *, out=None, kind="", home=True, value=0):
    played = (period - 1) * 720 + 720 - left
    return {
        "espn_game_id": "g",
        "period": period,
        "game_seconds": float(played),
        "category": category,
        "type": kind or category,
        "player_id": who,
        "assist_id": None,
        "block_id": None,
        "steal_id": None,
        "sub_out_id": out,
        "home": home,
        "score_value": value,
    }


def game():
    return pd.DataFrame(
        [
            play(1, 700, "shot", "h1", value=2),
            play(1, 360, "substitution", "h6", out="h1"),
            play(1, 300, "shot", "a1", home=False, value=3),
            # Period 2: nobody logged the change, but h1 shoots and h6 never appears.
            play(2, 700, "shot", "h1", value=2),
            play(2, 600, "foul", "a6", kind="Technical Foul", home=False),  # bench technical
            play(2, 500, "rebound", "h2"),
            play(2, 400, "substitution", "a6", out="a2", home=False),
            play(2, 300, "rebound", "a6", home=False),
        ]
    )


def test_stints_follow_substitutions_and_infer_period_starters():
    plays = game()
    numbers, stints = lineups.build(plays, box())

    assert numbers.tolist() == [0, 0, 1, 2, 2, 2, 2, 3]
    assert stints.home_players.tolist()[0] == ["h1", "h2", "h3", "h4", "h5"]
    assert stints.home_players.tolist()[1] == ["h2", "h3", "h4", "h5", "h6"]
    # Period 2: h1 is back (he shot); the fifth spot is a guess from the last lineup.
    assert "h1" in stints.home_players[2] and len(stints.home_players[2]) == 5
    assert bool(stints.guessed[2])
    # A bench technical does not put a6 on the floor; the substitution does.
    assert "a6" not in stints.away_players[2] and "a6" in stints.away_players[3]
    # Stints change at the substitution's clock time, not at the next play.
    assert stints.start_seconds.tolist() == [0.0, 360.0, 720.0, 1040.0]
    assert stints.end_seconds.tolist() == [360.0, 720.0, 1040.0, 1440.0]
    assert stints.home_points.tolist() == [2, 0, 2, 0] and stints.away_points.tolist() == [
        0,
        3,
        0,
        0,
    ]


def test_player_seconds_and_check():
    _, stints = lineups.build(game(), box())
    seconds = lineups.player_seconds(stints).set_index("espn_player_id").seconds

    assert seconds["h2"] == 1440 and seconds["a6"] == 400 and seconds["a2"] == 1040
    assert seconds.sum() == 10 * 1440
    assert any("five a side in 100.0%" in line for line in lineups.check(stints, box()))
