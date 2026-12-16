"""The starting-five probe: what is fetched and stored before tip, and what the check reads."""

import json

from conftest import FakeHttp

from nbaprops import startfive
from nbaprops.http import Response

GAME = "900"
HOME = [f"h{i}" for i in range(1, 9)]
AWAY = [f"a{i}" for i in range(1, 9)]


def board(state, tip="2025-01-15T23:00Z"):
    event = {
        "id": GAME, "shortName": "MIA @ BOS", "date": tip, "status": {"type": {"state": state}},
        "competitions": [{"competitors": [
            {"team": {"id": "1", "abbreviation": "BOS"}},
            {"team": {"id": "2", "abbreviation": "MIA"}},
        ]}],
    }  # fmt: skip
    return Response(200, json.dumps({"events": [event]}).encode())


def roster(ids, five=None):
    """A full roster (no starter field) when five is None, else the game-night list."""
    entries = []
    for p in ids:
        e = {"playerId": p, "athlete": {"$ref": f"x/{p}"}}
        if five is not None:
            e.update({"displayName": f"Player {p}", "starter": p in five})
        entries.append(e)
    return Response(200, json.dumps({"entries": entries}).encode())


def summary(home_five, away_five):
    def side(abbr, ids, five):
        ath = [{"athlete": {"id": p}, "starter": p in five} for p in ids]
        return {"team": {"abbreviation": abbr}, "statistics": [{"athletes": ath}]}

    box = {"players": [side("BOS", HOME, home_five), side("MIA", AWAY, away_five)]}
    return Response(200, json.dumps({"boxscore": box}).encode())


def stored(tmp_path):
    return sorted((tmp_path / "raw" / startfive.SOURCE).glob("*/*.json"))


def test_a_game_far_from_its_tip_costs_one_scoreboard_request(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", board("pre", tip="2025-01-16T03:00Z"))])
    rec = make_recorder(http)
    assert startfive.run(rec, tmp_path, 285, 120)[0].startswith("espn_startfive: 1 passes, 0 ")
    assert len(http.calls) == 1 and stored(tmp_path) == []
    assert startfive.read_log(tmp_path) == []


def test_a_roster_is_stored_only_when_its_players_or_starters_change(tmp_path, make_recorder):
    first, late = HOME[:5], HOME[:4] + [HOME[5]]
    http = FakeHttp([
        ("/scoreboard", board("pre")),
        ("/competitors/1/roster", [roster(HOME), roster(HOME), roster(HOME[:7], []),
                                   roster(HOME[:7], first), roster(HOME[:7], late)]),
        ("/competitors/2/roster", roster(AWAY)),
    ])  # fmt: skip
    rec = make_recorder(http)
    state = {}
    assert startfive.one_pass(rec, tmp_path, state) == (1, 2)  # both teams, first look
    assert startfive.one_pass(rec, tmp_path, state) == (1, 0)  # nothing changed
    assert startfive.one_pass(rec, tmp_path, state) == (1, 1)  # the game-night list
    assert startfive.one_pass(rec, tmp_path, state) == (1, 1)  # the five
    assert startfive.one_pass(rec, tmp_path, state) == (1, 1)  # the five changed
    assert len(stored(tmp_path)) == 5
    lines = [x for x in startfive.read_log(tmp_path) if x["team"] == "BOS"]
    assert [x["game_list"] for x in lines] == [False, True, True, True]
    assert [len(x["starters"]) for x in lines] == [0, 0, 5, 5]
    assert lines[-1]["names"] == {p: f"Player {p}" for p in sorted(late)}
    assert startfive.read_state(tmp_path)[GAME]["truth"] is False
    assert rec.failures == 0


def test_a_followed_game_that_started_gets_its_box_score_starters_once(tmp_path, make_recorder):
    five_h, five_a = HOME[:5], AWAY[:5]
    http = FakeHttp([
        ("/scoreboard", [board("pre"), board("in")]),
        ("/competitors/1/roster", roster(HOME[:7], five_h)),
        ("/competitors/2/roster", roster(AWAY[:7], five_a)),
        ("/summary", [summary([], []), summary(five_h, five_a)]),
    ])  # fmt: skip
    rec = make_recorder(http)
    state = {}
    assert startfive.one_pass(rec, tmp_path, state) == (1, 2)
    assert startfive.one_pass(rec, tmp_path, state) == (1, 0)  # box score not filled in yet
    assert startfive.one_pass(rec, tmp_path, state) == (0, 0)  # starters read
    calls = len(http.calls)
    assert startfive.one_pass(rec, tmp_path, state) == (0, 0)  # done: scoreboard only
    assert len(http.calls) == calls + 1
    truth = [x for x in startfive.read_log(tmp_path) if x["kind"] == "truth"]
    assert truth[0]["starters"] == {"BOS": sorted(five_h), "MIA": sorted(five_a)}
    assert len(stored(tmp_path)) == 2  # the summary is not stored


def test_a_game_never_followed_is_left_alone_once_started(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", board("in"))])
    rec = make_recorder(http)
    assert startfive.one_pass(rec, tmp_path, {}) == (0, 0)
    assert len(http.calls) == 1


def test_a_dry_run_reads_the_scoreboard_only(tmp_path, make_recorder):
    http = FakeHttp([("/scoreboard", board("pre"))])
    rec = make_recorder(http, dry_run=True)
    assert startfive.one_pass(rec, tmp_path, {}) == (1, 0)
    assert len(http.calls) == 1 and startfive.read_log(tmp_path) == []


def line(at, team, starters, game_list=True):
    return {"kind": "roster", "at": f"2025-01-15T{at}:00+00:00", "game": GAME,
            "name": "MIA @ BOS", "tip": "2025-01-15T23:00:00+00:00", "team": team,
            "listed": [], "starters": sorted(starters), "game_list": game_list,
            "names": {}}  # fmt: skip


def test_the_check_reads_first_appearance_changes_and_the_box_score(tmp_path, capsys):
    first, late = HOME[:5], HOME[:4] + [HOME[5]]
    lines = [
        line("21:30", "BOS", [], game_list=False),
        line("22:00", "BOS", []),
        line("22:34", "BOS", first),
        line("22:48", "BOS", late),
        line("22:40", "MIA", AWAY[:5]),
        {"kind": "truth", "at": "2025-01-15T23:12:00+00:00", "game": GAME, "name": "MIA @ BOS",
         "tip": "2025-01-15T23:00:00+00:00",
         "starters": {"BOS": sorted(late), "MIA": sorted(AWAY[1:6])}},
    ]  # fmt: skip
    for x in lines:
        startfive.add_line(tmp_path, x)
    rows = {r["team"]: r for r in startfive.team_rows(startfive.read_log(tmp_path))}
    bos, mia = rows["BOS"], rows["MIA"]
    assert (bos["list_min"], bos["five_min"], bos["changes"], bos["last_change_min"]) == (
        60.0, 26.0, 1, 12.0,
    )  # fmt: skip
    assert bos["right"] is True and bos["first_right"] is False
    assert (mia["five_min"], mia["changes"], mia["right"]) == (20.0, 0, False)
    assert startfive.check(tmp_path) == 0
    out = capsys.readouterr().out
    assert "five changed after it first appeared: 1 of 2" in out
    assert "last five seen equals the box score: 1 of 2; first five seen: 0 of 2" in out
    assert "five up at least 20 minutes before tip: 2 of 2" in out


def test_the_check_says_so_when_there_is_no_log(tmp_path, capsys):
    assert startfive.check(tmp_path) == 0
    assert "no roster lines" in capsys.readouterr().out
