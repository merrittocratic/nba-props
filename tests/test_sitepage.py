"""nbaprops.sitepage: the public pages from the forecast and lines files."""

import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from nbaprops import sitepage

NOW = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)
TEMPLATES = Path(__file__).resolve().parents[1] / "site"
OPENED = "2026-12-10T19:00:00+00:00"
SEEN = "2026-12-11T20:00:00+00:00"
SERIES = list(sitepage.PAGE_STATS.values())


def forecast_row(pid, name, team, opp, venue, minutes, gid="g1", tip="2026-12-12T00:00:00+00:00"):
    row = {"as_of": "2026-12-11", "espn_game_id": gid, "espn_player_id": pid, "player_name": name,
           "team": team, "opponent": opp, "venue": venue, "game_date": "2026-12-11",
           "tip_utc": tip, "tip_et": "Fri 2026-12-11 19:00", "teammates_out": "",
           "injury_listed": False, "injury_status": "", "injury_type": "", "injury_return": "",
           "injury_comment": "", "injury_season_out": False, "injury_out": False,
           "missed_last": float("nan"), "role_change": False, "role_change_text": "",
           "role_in_question": False}  # fmt: skip
    for s in SERIES:
        for i, q in enumerate(sitepage.LEVELS):
            row[f"{s}_{q}"] = row[f"{s}_cur_{q}"] = minutes + i
    row["minutes_cur_q50"] = minutes
    row |= dict.fromkeys(sitepage.CHANCES.values(), 0.25)
    for side in ("starts", "sits"):
        row |= {f"if_{side}_pts_{q}": float("nan") for q in ("q10", "q50", "q90")}
    return row


def make_build(tmp_path, rows, lines=None):
    pd.DataFrame(rows).to_parquet(tmp_path / "forecast.parquet")
    info = {"as_of": "2026-12-11", "built_utc": "x", "data_through": "2026-12-10",
            "injury_list": {"used": True, "stale": False, "last_confirmed_utc": SEEN}}  # fmt: skip
    (tmp_path / "forecast_info.json").write_text(json.dumps(info))
    if lines is not None:
        (tmp_path / "lines.json").write_text(json.dumps(lines))


def line_row(pid, stat="pts"):
    return {"espn_game_id": "g1", "espn_player_id": pid, "stat": stat, "line_mean": 25.33,
            "books": 3, "line_low": 24.5, "line_high": 25.5, "over_line": 24.5, "over_price": -115,
            "under_line": 25.5, "under_price": 102, "snapshot_utc": "2026-12-11T21:00:00+00:00",
            "open_line": 24.5, "open_books": 2, "open_utc": OPENED}  # fmt: skip


def two_teams():
    return [
        forecast_row("1", "Jayson Tatum", "Boston Celtics", "San Antonio Spurs", "home", 36),
        forecast_row("2", "Sam Hauser", "Boston Celtics", "San Antonio Spurs", "home", 20),
        forecast_row("3", "Victor Wembanyama", "San Antonio Spurs", "Boston Celtics", "away", 33),
    ]


def test_lines_early_number_and_player_cut(tmp_path):
    rows = two_teams()
    rows[1] |= {"injury_listed": True, "injury_status": "Out", "injury_out": True,
                "missed_last": 3.0}  # fmt: skip
    rows[2] |= {"teammates_out": "Devin Vassell; Nene", "pts_shift": 0.84, "minutes_shift": -0.45}
    lines = {"now_utc": NOW.isoformat(), "rows": [line_row("1"), line_row("1", "ptsreb")],
             "games": [{"espn_game_id": "g1", "books": 3}]}  # fmt: skip
    make_build(tmp_path, rows, lines)
    (tmp_path / "archive").mkdir()
    for day, mid in (("2026-12-09", 27), ("2026-12-10", 26), ("2026-12-11", 25)):
        early = pd.DataFrame({"espn_game_id": ["g1"], "espn_player_id": ["1"], "pts_q50": [mid],
                              "game_date": ["2026-12-11"]})  # fmt: skip
        early.to_parquet(tmp_path / "archive" / f"forecast_{day}.parquet")
    data, warnings = sitepage.build(tmp_path, NOW, per_team=1)
    assert warnings == []
    assert [p["n"] for p in data["players"]] == ["Victor Wembanyama", "Jayson Tatum"]
    tatum = data["players"][1]
    assert tatum["m"] == {"pts": [25.3, 3, 24.5, 25.5], "pr": [25.3, 3, 24.5, 25.5]}
    assert tatum["b"]["pts"] == [24.5, -115, 25.5, 102]
    # the earliest archived day before the as-of day, never the as-of day itself
    assert tatum["e"] == {"v": 27, "d": 2, "o": 24.5, "n": 2, "t": "2026-12-10T19:00:00+00:00"}
    wemby = data["players"][0]
    assert wemby["wo"] == ["Vassell", "Nene"] and "u" in wemby and "m" not in wemby
    assert wemby["d"] == {"pts": 0.8, "min": -0.5}  # the unrounded move, where the forecast has it
    seen = line_row("1")["snapshot_utc"]
    assert data["games"][0]["lines"] == {"n": 3, "ts": {"pts": seen, "pr": seen}}
    data, _ = sitepage.build(tmp_path, NOW, per_team=10)
    hauser = next(p for p in data["players"] if p["n"] == "Sam Hauser")
    assert hauser["inj"]["out"] is True and hauser["miss"] == 3


def test_started_games_dropped_and_warnings(tmp_path):
    rows = two_teams() + [
        forecast_row("4", "A B", "Utah Jazz", "Miami Heat", "home", 30, "g0",
                     "2026-12-11T21:00:00+00:00"),
        forecast_row("5", "C D", "Miami Heat", "Utah Jazz", "away", 30, "g0",
                     "2026-12-11T21:00:00+00:00"),
    ]  # fmt: skip
    make_build(tmp_path, rows)
    data, warnings = sitepage.build(tmp_path, NOW, per_team=10)
    assert [g["id"] for g in data["games"]] == ["g1"] and data["games"][0]["lines"] is None
    assert warnings == ["no lines.json: the page is built without sportsbook lines"]
    _, warnings = sitepage.build(tmp_path, datetime(2026, 12, 13, 12, tzinfo=UTC), per_team=10)
    assert "is not today" in warnings[0]


def test_pages_written_ascii_with_data(tmp_path):
    rows = two_teams()
    rows[0]["player_name"] = "Nikola Joki" + chr(0x107)
    make_build(tmp_path, rows, {"now_utc": NOW.isoformat(), "rows": [], "games": []})
    args = ["--build-dir", str(tmp_path), "--templates", str(TEMPLATES), "--now", NOW.isoformat()]
    assert sitepage.main(args) == 0
    nba = (tmp_path / "public" / "nba" / "index.html").read_text(encoding="ascii")
    home = (tmp_path / "public" / "index.html").read_text(encoding="ascii")
    blob = re.search(r"var DATA = (\{.*\});\n", nba).group(1)
    data = json.loads(blob)
    assert data["players"][1]["n"] == "Nikola Joki" + chr(0x107) and len(data["games"]) == 1
    assert "1 games through 2026-12-11" in home and 'href="/nba/"' in home
    assert json.loads((tmp_path / "site_info.json").read_text())["player_rows"] == 3
    assert not list(tmp_path.rglob(".tmp_*"))


def test_missing_forecast_fails(tmp_path):
    assert sitepage.main(["--build-dir", str(tmp_path), "--templates", str(TEMPLATES)]) == 1


def test_templates_are_ascii_and_name_no_sportsbook():
    for name in ("nba.template.html", "index.template.html"):
        text = (TEMPLATES / name).read_text(encoding="ascii").lower()
        for book in ("fanduel", "draftkings", "betmgm", "caesars", "bovada", "betrivers"):
            assert book not in text


# ---- game-day rows (--gameday-dir) ----

GD_NOW = "2026-12-11T17:30:00+00:00"
REPORT = "2026-12-11T17:15:00+00:00"


def gd_row(base, *, state="", listed_out=False, submitted=True, kind="gameday", cut="six", shift=2):
    row = {"as_of": "2026-12-11", "espn_game_id": base["espn_game_id"],
           "espn_player_id": base["espn_player_id"], "player_name": base["player_name"],
           "team": base["team"], "opponent": base["opponent"], "venue": base["venue"],
           "game_date": base["game_date"], "tip_utc": base["tip_utc"], "tip_et": base["tip_et"],
           "forecast_kind": kind, "cut": cut, "report_stamp": "2026-12-11_01_15PM",
           "report_utc": REPORT, "team_submitted": submitted, "report_state": state,
           "listed_out": listed_out, "starters_chance": 0.5, "appear_chance": 0.9,
           "made_utc": GD_NOW}  # fmt: skip
    for s in SERIES:
        for q in sitepage.LEVELS:
            row[f"{s}_{q}"] = float("nan") if listed_out else base[f"{s}_{q}"] + shift
    row |= {c: (float("nan") if listed_out else 0.6) for c in sitepage.CHANCES.values()}
    return row


def make_gameday(tmp_path, rows, as_of="2026-12-11", now_utc=GD_NOW, stale=False):
    d = tmp_path / "gd"
    d.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(d / "gameday_forecast.parquet")
    info = {"as_of": as_of, "now_utc": now_utc, "stale": stale, "games": {}}
    (d / "gameday_info.json").write_text(json.dumps(info))
    return d


def gd_build(tmp_path, ahead, gd, now=datetime(2026, 12, 11, 17, 40, tzinfo=UTC)):
    make_build(tmp_path, ahead)
    d = make_gameday(tmp_path, gd)
    return sitepage.build(tmp_path, now, per_team=10, gameday_dir=d)


def test_without_the_option_nothing_changes(tmp_path):
    make_build(tmp_path, two_teams())
    plain, w0 = sitepage.build(tmp_path, NOW, per_team=10)
    none, w1 = sitepage.build(tmp_path, NOW, per_team=10, gameday_dir=None)
    assert plain == none and w0 == w1
    assert all("fc" not in g for g in plain["games"])
    assert all("rs" not in p.get("inj", {}) for p in plain["players"])
    args = ["--build-dir", str(tmp_path), "--templates", str(TEMPLATES), "--now", NOW.isoformat()]
    assert sitepage.main(args) == 0
    assert "games_with_gameday_rows" not in json.loads((tmp_path / "site_info.json").read_text())


def test_gameday_rows_replace_ahead_rows_and_the_rest_stay(tmp_path):
    ahead = two_teams()
    ahead[1] |= {"injury_listed": True, "injury_status": "Out", "injury_out": True}  # ESPN: Out
    ahead[2] |= {"teammates_out": "Devin Vassell"}
    gd = [gd_row(ahead[0]), gd_row(ahead[1], state="Available"),
          gd_row(ahead[2], state="Doubtful", listed_out=True)]  # fmt: skip
    data, warnings = gd_build(tmp_path, ahead, gd)
    assert warnings == ["no lines.json: the page is built without sportsbook lines"]
    by = {p["n"]: p for p in data["players"]}
    assert by["Jayson Tatum"]["s"]["pts"] == [38, 39, 40, 41, 42]  # 36 + 2 shift, then + i
    assert by["Jayson Tatum"]["c"]["c20"] == 0.6
    assert "inj" not in by["Sam Hauser"]  # the NBA report says Available: ESPN's entry is replaced
    wemby = by["Victor Wembanyama"]
    assert wemby["inj"]["rs"] == "Doubtful" and wemby["inj"]["out"] is True
    assert "wo" not in wemby and "u" not in wemby  # the ahead redo belongs to the ahead forecast
    assert data["games"][0]["fc"] == {"k": "gameday", "c": "six", "ru": REPORT, "ns": []}
    # a player absent from the file keeps the ahead row; so does a game absent from the file
    other = [
        forecast_row("9", "Z Z", "Utah Jazz", "Miami Heat", "home", 30, "g2"),
        forecast_row("8", "Y Y", "Miami Heat", "Utah Jazz", "away", 30, "g2"),
    ]
    data, _ = gd_build(tmp_path, ahead + other, gd[:2])
    by = {p["n"]: p for p in data["players"]}
    assert by["Victor Wembanyama"]["s"]["pts"] == [33, 34, 35, 36, 37]
    assert by["Z Z"]["s"]["pts"] == [30, 31, 32, 33, 34]
    fcs = {g["id"]: g["fc"]["k"] for g in data["games"]}
    assert fcs == {"g1": "gameday", "g2": "ahead"}


def test_not_submitted_team_keeps_espn_entry_and_is_named(tmp_path):
    ahead = two_teams()
    ahead[0] |= {"injury_listed": True, "injury_status": "Day-To-Day", "injury_out": False}
    gd = [gd_row(ahead[0], submitted=False), gd_row(ahead[2], state="Questionable")]
    data, _ = gd_build(tmp_path, ahead, gd)
    by = {p["n"]: p for p in data["players"]}
    assert by["Jayson Tatum"]["inj"]["st"] == "Day-To-Day" and "rs" not in by["Jayson Tatum"]["inj"]
    assert by["Victor Wembanyama"]["inj"] == {"st": "Questionable", "rs": "Questionable",
                                              "what": "", "back": "", "note": "",
                                              "season": False, "out": False}  # fmt: skip
    assert data["games"][0]["fc"]["ns"] == ["Boston Celtics"]


def test_teams_not_submitted_is_read_from_the_info_gamedaylive_writes(tmp_path):
    ahead = two_teams()
    make_build(tmp_path, ahead)
    d = make_gameday(tmp_path, [gd_row(ahead[0])])
    info = json.loads((d / "gameday_info.json").read_text())
    info["games"] = {"g1": {"kind": "gameday", "cut": "six",
                            "teams_not_submitted": ["San Antonio Spurs"]}}  # fmt: skip
    (d / "gameday_info.json").write_text(json.dumps(info))
    now = datetime(2026, 12, 11, 17, 40, tzinfo=UTC)
    data, _ = sitepage.build(tmp_path, now, per_team=10, gameday_dir=d)
    assert data["games"][0]["fc"]["ns"] == ["San Antonio Spurs"]


def test_gameday_file_not_used_when_stale_or_other_day(tmp_path):
    ahead = two_teams()
    make_build(tmp_path, ahead)
    gd = [gd_row(ahead[0])]
    now = datetime(2026, 12, 11, 17, 40, tzinfo=UTC)
    for kwargs, text in (
        ({"as_of": "2026-12-10"}, "as-of day"),
        ({"now_utc": "2026-12-10T17:30:00+00:00"}, "not made today"),
        ({"now_utc": "2026-12-11T18:30:00+00:00"}, "after this build"),
        ({"stale": True}, "stale"),
    ):
        d = make_gameday(tmp_path, gd, **kwargs)
        data, warnings = sitepage.build(tmp_path, now, per_team=10, gameday_dir=d)
        assert any(text in w for w in warnings), (kwargs, warnings)
        assert data["games"][0]["fc"] == {"k": "ahead"}
        assert data["players"][1]["s"]["pts"] == [36, 37, 38, 39, 40]
    data, warnings = sitepage.build(tmp_path, now, per_team=10, gameday_dir=tmp_path / "none")
    assert any("no game-day forecast" in w for w in warnings)


def test_game_past_its_tip_gets_no_game_day_row(tmp_path):
    ahead = two_teams()
    ahead[0]["tip_utc"] = ahead[1]["tip_utc"] = ahead[2]["tip_utc"] = "2026-12-11T17:50:00+00:00"
    gd = [gd_row(r) for r in ahead]
    for g in gd:
        g["tip_utc"] = "2026-12-11T17:20:00+00:00"  # the file says tipped; the page must not use it
    data, _ = gd_build(tmp_path, ahead, gd)
    assert data["games"][0]["fc"] == {"k": "ahead"}


def run_dom(page: Path) -> dict:
    out = subprocess.run(["node", str(Path(__file__).parent / "sitepage_dom.js"), str(page)],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_script_runs_for_ahead_gameday_and_mixed_days(tmp_path):
    ahead = two_teams() + [
        forecast_row("9", "Z Z", "Utah Jazz", "Miami Heat", "home", 30, "g2"),
        forecast_row("8", "Y Y", "Miami Heat", "Utah Jazz", "away", 30, "g2"),
    ]
    ahead[2] |= {"teammates_out": "Devin Vassell", "missed_last": 3.0}
    ahead[3] |= {"injury_listed": True, "injury_status": "Out", "injury_out": True}
    gd = [gd_row(ahead[0], state="Questionable"), gd_row(ahead[1], state="Out", listed_out=True),
          gd_row(ahead[2], state="Doubtful", listed_out=True, submitted=True)]  # fmt: skip
    gd[0]["cut"] = "eve"
    runs = {}
    for name, rows in (("ahead", None), ("gameday", ahead[:3]), ("mixed", ahead)):
        out = tmp_path / name
        out.mkdir()
        make_build(out, rows if rows is not None and name == "mixed" else ahead[:3])
        if name != "ahead":
            d = make_gameday(out, gd)
        args = ["--build-dir", str(out), "--templates", str(TEMPLATES),
                "--now", "2026-12-11T17:40:00+00:00"]  # fmt: skip
        if name != "ahead":
            args += ["--gameday-dir", str(d)]
        assert sitepage.main(args) == 0
        page = out / "public" / "nba" / "index.html"
        res = run_dom(page)
        assert res["errors"] == [], res["errors"]
        assert res["cards"] > 0 and res["details"] > 0
        runs[name] = res
    # a player the NBA report lists Out or Doubtful: his row is the name and the word, no range,
    # and his opened detail holds no table
    listed = ["Sam Hauser *Out", "Victor Wembanyama *Doubtful"]
    for name, more in (("gameday", []), ("mixed", ["Z Z *Out"])):  # Z Z: ESPN's, an ahead game
        assert runs[name]["out_with_range"] == 0
        assert sorted(runs[name]["out_rows"]) == sorted(listed + more)
    words = " ".join(" ".join([r["legend"], r["status"], *r["lines"]]) for r in runs.values())
    for banned in ("DraftKings", "FanDuel", "BetMGM", "Caesars", "bet365", "ESPN BET", "Fanatics",
                   "our pick", "best bet", "wager", "bet on", "take the over", "take the under",
                   "lean over", "lean under"):  # fmt: skip
        assert banned.lower() not in words.lower(), banned
    assert runs["ahead"]["lines"][0] == (
        "Our model (days-ahead forecast): made days ahead from earlier games."
    )
    assert "lowered slightly" in runs["ahead"]["legend"]
    assert runs["gameday"]["lines"][0].startswith(
        "Our model (game-day forecast): updated from the NBA injury report"
    )
    assert "lowered slightly" not in runs["gameday"]["legend"]
    assert "redone today from the NBA's injury report" in runs["gameday"]["legend"]
    assert "lowered slightly" in runs["mixed"]["legend"]
    assert "game-day forecast" in runs["mixed"]["legend"]
    assert "game-day forecast" in runs["mixed"]["status"]


# ---- the question box (--ask-url) and the data file its Worker reads ----


def test_the_data_file_is_the_pages_data_and_the_box_is_off_without_the_option(tmp_path):
    make_build(tmp_path, two_teams())
    args = ["--build-dir", str(tmp_path), "--templates", str(TEMPLATES), "--now", NOW.isoformat()]
    assert sitepage.main(args) == 0
    nba = (tmp_path / "public" / "nba" / "index.html").read_text(encoding="ascii")
    page = json.loads(re.search(r"var DATA = (\{.*\});\n", nba).group(1))
    filed = json.loads((tmp_path / "public" / "nba" / "data.json").read_text(encoding="ascii"))
    assert filed == page and "ask" not in page
    assert '<div class="ask" id="ask" hidden>' in nba  # in the page, not shown
    url = "https://merrittocracy-ask.example.workers.dev"
    assert sitepage.main([*args, "--ask-url", url]) == 0
    nba = (tmp_path / "public" / "nba" / "index.html").read_text(encoding="ascii")
    assert json.loads(re.search(r"var DATA = (\{.*\});\n", nba).group(1))["ask"] == url
    assert sitepage.main([*args, "--ask-url", "http://plain.example"]) == 1


def test_the_visit_counter_is_on_both_pages_only_with_a_token(tmp_path):
    make_build(tmp_path, two_teams())
    args = ["--build-dir", str(tmp_path), "--templates", str(TEMPLATES), "--now", NOW.isoformat()]
    pages = [tmp_path / "public" / "nba" / "index.html", tmp_path / "public" / "index.html"]
    assert sitepage.main(args) == 0
    assert all("cloudflareinsights" not in p.read_text(encoding="ascii") for p in pages)
    token = "0123456789abcdef0123456789abcdef"
    assert sitepage.main([*args, "--analytics-token", token]) == 0
    for p in pages:
        text = p.read_text(encoding="ascii")
        assert text.count("static.cloudflareinsights.com/beacon.min.js") == 1
        assert f'{{"token": "{token}"}}' in text
        assert text.index("cloudflareinsights") < text.rindex("</body>")
    data = (tmp_path / "public" / "nba" / "data.json").read_text(encoding="ascii")
    assert "cloudflareinsights" not in data
    assert sitepage.main([*args, "--analytics-token", "not-a-token"]) == 1


def test_the_question_box_shows_nothing_a_reply_holds_as_markup():
    """The box builds its answer from text nodes only: no innerHTML anywhere in the template, so
    a reply (or a player name) can never be read as markup."""
    text = (TEMPLATES / "nba.template.html").read_text(encoding="ascii")
    assert "innerHTML" not in text and "insertAdjacentHTML" not in text
    assert "document.write" not in text and "eval(" not in text
    assert "body: JSON.stringify({question: q})" in text  # the question and nothing else


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_question_box_worker_tests_pass():
    worker = TEMPLATES / "query-worker"
    done = subprocess.run(["node", "--test", "test/query.test.js"], cwd=worker,
                          capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]


def test_the_books_chance_and_ours_at_the_common_line(tmp_path):
    rows = two_teams()
    # the chance of 1, 2, ... or more points: 26 or more is 40%
    rows[0]["curve_pts"] = ",".join(["1000"] * 25 + ["400", "350"])
    rows[2] |= {"teammates_out": "Devin Vassell", "curve_pts": "1000,900"}
    fair = {"line_mode": 25.5, "fair_over": 0.5131, "fair_books": 2}
    lines = {"now_utc": NOW.isoformat(),
             "rows": [line_row("1") | fair, line_row("1", "reb") | fair, line_row("3") | fair,
                      line_row("2")],  # a lines file from before the chance was added
             "games": [{"espn_game_id": "g1", "books": 3}]}  # fmt: skip
    make_build(tmp_path, rows, lines)
    data, _ = sitepage.build(tmp_path, NOW, per_team=10)
    by = {p["n"]: p for p in data["players"]}
    # line, the books' chance, books at that line, our chance of more than 25.5
    assert by["Jayson Tatum"]["x"]["pts"] == [25.5, 0.513, 2, 0.4]
    # no curve for that stat (an old forecast file): the books' chance alone
    assert by["Jayson Tatum"]["x"]["reb"] == [25.5, 0.513, 2, None]
    # his range was moved for a teammate who is out and the chances were not: ours is left out
    assert by["Victor Wembanyama"]["x"]["pts"] == [25.5, 0.513, 2, None]
    assert "x" not in by["Sam Hauser"]
    assert sitepage.weeksheet_curve("1000,400", 1) == 0.4
    assert sitepage.weeksheet_curve("1000,400", 5.5) == 0.0
    assert sitepage.weeksheet_curve(None, 5.5) is None


def test_a_game_day_row_never_shows_the_ahead_models_curve(tmp_path):
    ahead = two_teams()
    for r in ahead:
        r["curve_pts"] = "1000,1000"
    gd = [gd_row(ahead[0]) | {"curve_pts": "1000,250"}, gd_row(ahead[2])]
    data, _ = gd_build(tmp_path, ahead, gd)
    frame = sitepage.overlay(
        pd.DataFrame(ahead), pd.DataFrame(gd), {}, datetime(2026, 12, 11, 17, 40, tzinfo=UTC)
    )[0].set_index("player_name")
    assert frame.loc["Jayson Tatum", "curve_pts"] == "1000,250"  # the game-day row's own
    assert not isinstance(frame.loc["Victor Wembanyama", "curve_pts"], str)  # game-day, none
    assert frame.loc["Sam Hauser", "curve_pts"] == "1000,1000"  # still an ahead row


def test_the_page_shows_the_two_chances_with_the_fixed_note(tmp_path):
    rows = two_teams()
    rows[0]["curve_pts"] = ",".join(["1000"] * 25 + ["400"])
    rows[2] |= {"teammates_out": "Devin Vassell", "curve_pts": "1000,900"}
    fair = {"line_mode": 25.5, "fair_over": 0.5131, "fair_books": 2}
    lines = {"now_utc": NOW.isoformat(), "rows": [line_row("1") | fair, line_row("3") | fair],
             "games": [{"espn_game_id": "g1", "books": 3}]}  # fmt: skip
    make_build(tmp_path, rows, lines)
    args = ["--build-dir", str(tmp_path), "--templates", str(TEMPLATES), "--now", NOW.isoformat()]
    assert sitepage.main(args) == 0
    res = run_dom(tmp_path / "public" / "nba" / "index.html")
    assert res["errors"] == []
    # both chances where ours exists; the books' alone where his range was moved for a teammate
    assert res["over_cells"] == ["Over 25.5: books 51%", "Over 25.5: books 51%, our model 40%"]
    # the fixed note goes wherever the column has a number, in these words
    assert len(res["over_notes"]) == 1
    note = res["over_notes"][0]
    for part in ("margin taken out", "never sees the line", "more often our model's miss",
                 "This is not a pick."):  # fmt: skip
        assert part in note, part
    # and a page with no line has neither
    (tmp_path / "lines.json").unlink()
    make_build(tmp_path, two_teams())
    assert sitepage.main(args) == 0
    res = run_dom(tmp_path / "public" / "nba" / "index.html")
    assert res["over_cells"] == [] and res["over_notes"] == []
