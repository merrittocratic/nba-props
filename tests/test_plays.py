"""Play-by-play table: categories, roles, clocks, order and the box-score check."""

import json

import pandas as pd
from conftest import fixture_json

from nbaprops import plays
from nbaprops.tidy import parse_summary

NO_SPOT = {"x": -214748340, "y": -214748365}


def play(seq, kind, text, clock, who=(), *, period=1, team="home", shot=False, made=False,
         value=0, attempted=0, xy=None, score=(0, 0)):  # fmt: skip
    return {
        "id": f"g{seq}",
        "sequenceNumber": str(seq),
        "type": {"text": kind},
        "text": text,
        "homeScore": score[0],
        "awayScore": score[1],
        "period": {"number": period},
        "clock": {"displayValue": clock},
        "scoringPlay": made,
        "scoreValue": value,
        "team": {"id": team},
        "participants": [{"athlete": {"id": w}} for w in who],
        "wallclock": "2025-01-16T00:10:00Z",
        "shootingPlay": shot,
        "coordinate": dict(zip("xy", xy, strict=True)) if xy else NO_SPOT,
        "pointsAttempted": attempted,
    }


def summary_with(plays_list):
    """The box-score fixture with its two team ids swapped for 'home' and 'away'."""
    summary = fixture_json("espn_summary.json")
    for side in summary["header"]["competitions"][0]["competitors"]:
        side["team"]["id"] = side["homeAway"]
    summary["plays"] = plays_list
    return summary


def table(plays_list):
    rows = plays.parse_plays(summary_with(plays_list))
    return pd.DataFrame(rows, columns=plays.COLUMNS).set_index("sequence")


def test_clock_and_game_seconds():
    assert plays.clock_seconds("11:45") == 705
    assert plays.clock_seconds("45.3") == 45.3
    assert plays.game_seconds(1, 705) == 15
    assert plays.game_seconds(4, 0) == 2880
    assert plays.game_seconds(5, 300) == 2880  # start of overtime
    assert plays.game_seconds(6, 0) == 2880 + 600


def test_roles_and_shot_fields():
    t = table(
        [
            play(1, "Jump Shot", "A makes 23-foot three point jumper (B assists)", "11:45",
                 ["a", "b"], shot=True, made=True, value=3, attempted=3, xy=(2, 0), score=(3, 0)),
            play(2, "Driving Layup Shot", "C blocks A's driving layup", "11:20", ["a", "c"],
                 shot=True, attempted=2, xy=(25, 3), score=(3, 0)),
            play(3, "Bad Pass\nTurnover", "A bad pass\nturnover (C steals)", "11:00", ["a", "c"]),
            play(4, "Substitution", "D enters the game for A", "10:30", ["d", "a"]),
            play(5, "Free Throw - 1 of 2", "D makes free throw 1 of 2", "10:00", ["d"],
                 shot=True, made=True, value=1, score=(4, 0)),
            play(6, "Traveling", "D traveling", "9:00", ["d"]),
            play(7, "Offensive Foul", "D offensive foul", "8:00", ["d"]),
            play(8, "Defensive Rebound", "Team rebound", "7:00", team="away"),
        ]
    )  # fmt: skip
    assert t.category.tolist() == [
        "shot", "shot", "turnover", "substitution", "free_throw", "turnover", "foul", "rebound",
    ]  # fmt: skip
    assert t.loc[1, ["player_id", "assist_id", "made", "points_attempted"]].tolist() == [
        "a", "b", True, 3,
    ]  # fmt: skip
    assert t.loc[1, "shot_distance"] == 23 and t.loc[1, "text_distance"] == 23
    assert t.loc[2, ["player_id", "block_id", "made"]].tolist() == ["a", "c", False]
    assert pd.isna(t.loc[2, "assist_id"])
    assert t.loc[3, ["player_id", "steal_id", "type"]].tolist() == ["a", "c", "Bad Pass Turnover"]
    assert t.loc[4, ["player_id", "sub_out_id"]].tolist() == ["d", "a"]
    assert t.loc[5, "points_attempted"] == 1 and pd.isna(t.loc[5, "x"])
    assert pd.isna(t.loc[8, "player_id"]) and not t.loc[8, "home"]


def test_load_orders_by_clock_and_check_matches_box(tmp_path):
    summary = summary_with([])
    game, box = parse_summary(summary)
    scorer = next(r for r in box if not r["did_not_play"] and r["pts"] and r["home"])
    pid, fgm = scorer["espn_player_id"], scorer["fgm"]
    made = [
        play(10 + i, "Jump Shot", "makes two point shot", f"{11 - i}:00", [pid], shot=True,
             made=True, value=2, attempted=2, xy=(20, 5), score=(2 * (i + 1), 0))
        for i in range(fgm)
    ]  # fmt: skip
    late = play(999, "Defensive Rebound", "late correction", "11:30", [pid])
    end = play(500, "End Game", "End of Game", "0.0", period=4, score=(2 * fgm, 0))
    summary["plays"] = [*made, end, late]
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    row = {"source": "espn", "status": "200", "request": "GET summary event=1", "path": str(path)}

    table_, games, box_df = plays.load([row])

    assert table_.sequence.tolist()[-1] == 500  # the late correction is not last
    assert table_.sequence.tolist()[0] == 999  # it sits at 11:30, before the first make at 11:00
    totals = plays.player_totals(table_).set_index("espn_player_id").loc[pid]
    assert totals.fgm == fgm and totals.pts == 2 * fgm and totals.reb == 1
    assert any("games with plays: 1 of 1" in line for line in plays.check(table_, games, box_df))


def test_shot_value_when_espn_leaves_it_off():
    """2021-22 summaries have no pointsAttempted on most shots."""
    value = plays.shot_value
    assert value({"pointsAttempted": 3}, "shot", False, "misses jumper", 25, 5) == 3
    assert value({}, "free_throw", True, "makes free throw 1 of 2", None, None) == 1
    assert value({"scoreValue": 3}, "shot", True, "makes 25-foot jumper", 25, 5) == 3
    assert value({}, "shot", False, "misses 26-foot three point jumper", None, None) == 3
    assert value({}, "shot", False, "misses 27-foot step back jumpshot", 25, 26) == 3
    assert value({}, "shot", False, "misses jumper", 2, 3) == 3  # corner three
    assert value({}, "shot", False, "misses 12-foot jumper", 25, 12) == 2
    assert value({}, "shot", False, "misses jumper", None, None) is None


def test_older_season_quirks():
    """A substitution split over two rows, and a made free throw scored as 0."""
    base = {
        "header": {
            "id": "1",
            "competitions": [
                {
                    "competitors": [
                        {"team": {"id": "10", "displayName": "Home Team"}, "homeAway": "home"},
                        {"team": {"id": "20", "displayName": "Away Team"}, "homeAway": "away"},
                    ]
                }
            ],
        },
        "plays": [],
    }

    def play(n, kind, text, ids, **extra):
        return {
            "id": str(n),
            "sequenceNumber": str(n),
            "type": {"text": kind},
            "text": text,
            "period": {"number": 1},
            "clock": {"displayValue": "10:00"},
            "team": {"id": "10"},
            "participants": [{"athlete": {"id": i}} for i in ids],
        } | extra

    base["plays"] = [
        play(1, "Substitution", "A enters the game for", ["a"]),
        play(2, "Substitution", "enters the game for B", ["b"]),
        play(3, "Free Throw - 1 of 1", "A makes free throw 1 of 1", ["a"], scoringPlay=True),
    ]
    rows = [dict(zip(plays.COLUMNS, r, strict=True)) for r in plays.parse_plays(base)]
    assert (rows[0]["player_id"], rows[0]["sub_out_id"]) == ("a", None)
    assert (rows[1]["player_id"], rows[1]["sub_out_id"]) == (None, "b")
    assert rows[2]["score_value"] == 1
