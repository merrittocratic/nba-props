"""Live game summaries: what is fetched and stored, and the lineup after the last play."""

import json
from datetime import UTC, datetime

from conftest import Clock, FakeHttp

from nbaprops import livegame
from nbaprops.http import Response

HOME = [f"h{i}" for i in range(1, 8)]
AWAY = [f"a{i}" for i in range(1, 8)]


def athletes(ids):
    return [
        {"athlete": {"id": p, "displayName": f"Player {p}"}, "starter": i < 5,
         "didNotPlay": False, "stats": ["10", "4"]}
        for i, p in enumerate(ids)
    ]  # fmt: skip


def play(n, kind, text, clock, team, who, period=1):
    return {
        "id": f"p{n}", "sequenceNumber": str(n), "type": {"text": kind}, "text": text,
        "period": {"number": period}, "clock": {"displayValue": clock}, "team": {"id": team},
        "participants": [{"athlete": {"id": w}} for w in who], "scoringPlay": False,
        "scoreValue": 0, "wallclock": f"2025-01-16T00:{10 + n:02d}:00Z",
    }  # fmt: skip


PLAYS = [
    play(1, "Jump Shot", "h1 misses 15-foot jumper", "11:30", "1", ["h1"]),
    play(2, "Defensive Rebound", "a2 defensive rebound", "11:28", "2", ["a2"]),
    play(3, "Substitution", "h6 enters the game for h1", "10:00", "1", ["h6", "h1"]),
    play(4, "Jump Shot", "a3 misses 20-foot jumper", "9:40", "2", ["a3"]),
    play(5, "Substitution", "a7 enters the game for a2", "9:00", "2", ["a7", "a2"]),
]


def summary(n):
    sides = [("1", "Boston Celtics", "home"), ("2", "Miami Heat", "away")]
    return {
        "header": {
            "id": "900", "season": {"year": 2025, "type": 2},
            "competitions": [{
                "date": "2025-01-16T00:00Z", "status": {"type": {"name": "STATUS_IN_PROGRESS"}},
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
        "plays": PLAYS[:n],
    }  # fmt: skip


def board(state):
    return Response(200, json.dumps(
        {"events": [{"id": "900", "shortName": "MIA @ BOS", "status": {"type": {"state": state}}}]}
    ).encode())  # fmt: skip


def body(n):
    return Response(200, json.dumps(summary(n)).encode())


def stored(tmp_path):
    return sorted((tmp_path / "raw" / livegame.SOURCE).glob("*/*.json"))


def test_a_summary_is_stored_only_when_it_has_more_plays(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", board("in")), ("/summary", [body(2), body(2), body(4)])])
    rec = make_recorder(http)
    state = {}
    assert livegame.one_pass(rec, tmp_path, state) == (1, 1)
    assert livegame.one_pass(rec, tmp_path, state) == (1, 0)  # same two plays: not stored
    assert livegame.one_pass(rec, tmp_path, state) == (1, 1)
    assert len(stored(tmp_path)) == 2
    assert livegame.read_state(tmp_path) == {"900": {"plays": 4, "final": False}}
    assert rec.failures == 0


def test_a_followed_game_gets_one_final_fetch(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", [board("in"), board("post")]), ("/summary", body(5))])
    rec = make_recorder(http)
    state = {}
    livegame.one_pass(rec, tmp_path, state)
    assert livegame.one_pass(rec, tmp_path, state) == (0, 1)
    assert livegame.one_pass(rec, tmp_path, state) == (0, 0)  # final already stored
    assert state["900"]["final"] is True
    shots = livegame.captured(tmp_path)["900"]
    assert [tag for _, tag, _ in shots] == ["live", "final"]


def test_a_finished_game_never_followed_is_left_alone(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", board("post"))])
    rec = make_recorder(http)
    assert livegame.run(rec, tmp_path, 285, 60)[0].startswith("espn_live: 1 passes, 0 games")
    assert stored(tmp_path) == [] and len(http.calls) == 1


def test_dry_run_reads_the_scoreboard_only(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", board("in"))])
    rec = make_recorder(http, dry_run=True)
    assert livegame.one_pass(rec, tmp_path, {}) == (1, 0)
    assert len(http.calls) == 1 and not (tmp_path / "raw").exists()


def test_before_six_eastern_yesterdays_board_is_read_too():
    late = Clock(datetime(2025, 1, 16, 6, 30, tzinfo=UTC))  # 1:30 am Eastern
    evening = Clock(datetime(2025, 1, 16, 1, 0, tzinfo=UTC))  # 8 pm Eastern, Jan 15
    assert livegame.board_days(late()) == ["20250116", "20250115"]
    assert livegame.board_days(evening()) == ["20250115"]


def test_floor_now_applies_a_substitution_at_the_end_of_the_log():
    box = livegame.box_frame(summary(5))
    before = livegame.floor_now(livegame.plays_frame(summary(4)), box)
    after = livegame.floor_now(livegame.plays_frame(summary(5)), box)
    assert before["home"] == ["h2", "h3", "h4", "h5", "h6"]  # h6 came in for h1
    assert before["away"] == ["a1", "a2", "a3", "a4", "a5"]
    assert after["away"] == ["a1", "a3", "a4", "a5", "a7"]  # the last row is the substitution
    assert after["period"] == 1 and after["game_seconds"] == 180.0
    assert livegame.right_of_ten(after, (before["home"], before["away"])) == 9


def test_cut_helpers():
    assert [livegame.period_of(s) for s in (60, 720, 721, 2880, 2881, 3180)] == [1, 1, 2, 4, 5, 5]
    assert [livegame.period_start(p) for p in (1, 2, 5, 6)] == [0.0, 720.0, 2880.0, 3180.0]
