"""nbaprops.sitepage: the public pages from the forecast and lines files."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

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
    rows[2] |= {"teammates_out": "Devin Vassell; Nene"}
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
