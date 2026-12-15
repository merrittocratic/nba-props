"""nbaprops.sitelines: lines for games not yet played, from stored snapshots only."""

import json
from datetime import UTC, datetime

import pandas as pd

from nbaprops import sitelines
from nbaprops.storage import Manifest

NOW = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)
TIP = "2026-12-12T00:10:00Z"


def outcome(player, point, over, under):
    return [
        {"name": "Over", "description": player, "price": over, "point": point},
        {"name": "Under", "description": player, "price": under, "point": point},
    ]


def book(key, markets):
    return {"key": key, "markets": [{"key": k, "outcomes": o} for k, o in markets.items()]}


def store(root, event_id, kind, fetched_at, books, tip=TIP):
    body = {"id": event_id, "commence_time": tip, "home_team": "Boston Celtics",
            "away_team": "San Antonio Spurs", "bookmakers": books}  # fmt: skip
    day = root / "raw" / "odds_api" / fetched_at[:10]
    day.mkdir(parents=True, exist_ok=True)
    path = day / (fetched_at.replace(":", "").replace("-", "") + ".json")
    path.write_text(json.dumps(body))
    Manifest(root).append(
        {
            "source": "odds_api",
            "fetched_at": fetched_at,
            "status": "200",
            "row_count": 1,
            "request_cost": 0,
            "request": f"GET /events/{event_id}/odds [{kind}] (x)",
            "path": f"data/raw/odds_api/{fetched_at[:10]}/{path.name}",
        }  # fmt: skip
    )


def build(root, forecast=None, now=NOW):
    return sitelines.build(root, now, 3.0, forecast)


def test_latest_snapshot_per_market_and_friendliest(tmp_path):
    morning = [
        book("a", {"player_points": outcome("Jayson Tatum", 24.5, -110, -110),
                   "player_rebounds": outcome("Jayson Tatum", 8.5, -120, 100)}),
        book("prizepicks", {"player_points": outcome("Jayson Tatum", 20.5, -137, -137)}),
    ]  # fmt: skip
    later = [
        # book a lists an alternate too; the evenly priced 25.5 is its main line
        book("a", {"player_points": outcome("Jayson Tatum", 25.5, -112, -108)
                   + outcome("Jayson Tatum", 29.5, 250, -330)}),
        book("b", {"player_points": outcome("Jayson Tatum", 25.5, 100, -120)}),
        book("c", {"player_points": outcome("Tatum, Jayson", 26.5, -105, -115)}),
    ]  # fmt: skip
    store(tmp_path, "e1", "morning", "2026-12-11T16:00:00+00:00", morning)
    store(tmp_path, "e1", "pts_t02", "2026-12-11T21:00:00+00:00", later)
    table, games, info = build(tmp_path)
    assert list(table.stat) == ["pts", "reb"]
    pts, reb = table.iloc[0], table.iloc[1]
    # points come from the later points-only check, rebounds stay from the morning
    assert (pts.snapshot_kind, reb.snapshot_kind) == ("pts_t02", "morning")
    assert (pts.books, pts.line_mode, pts.line_low, pts.line_high) == (3, 25.5, 25.5, 26.5)
    assert pts.line_mean == round((25.5 + 25.5 + 26.5) / 3, 2)
    assert (pts.over_line, pts.over_price, pts.over_books, pts.over_book) == (25.5, 100, 2, "b")
    assert (pts.under_line, pts.under_price, pts.under_books) == (26.5, -115, 1)
    assert (reb.books, reb.over_price, reb.under_price) == (1, -120, 100)
    # the opening line is the first snapshot's: one sportsbook at 24.5 (the fantasy app left out)
    assert (pts.open_line, pts.open_books) == (24.5, 1)
    assert pts.open_utc.startswith("2026-12-11T16:00") and reb.open_line == 8.5
    assert info["fantasy_app_rows_dropped"] == 1
    assert games[0]["books"] == 3 and games[0]["stats"]["pts"] == 1


def test_fantasy_apps_and_started_games_left_out(tmp_path):
    books = [book("underdog", {"player_points": outcome("Jayson Tatum", 24.5, -137, -137)}),
             book("a", {"player_points": outcome("Jayson Tatum", 25.5, -110, -110)})]  # fmt: skip
    store(tmp_path, "e1", "open", "2026-12-11T15:00:00+00:00", books)
    store(tmp_path, "old", "close", "2026-12-11T20:00:00+00:00", books, "2026-12-11T21:00:00Z")
    table, games, info = build(tmp_path)
    assert list(table.event_id) == ["e1"] and table.books.iloc[0] == 1
    assert info["fantasy_app_rows_dropped"] == 1
    # after the tip nothing is left, and that is not an error
    table, games, _ = build(tmp_path, now=datetime(2026, 12, 12, 1, 0, tzinfo=UTC))
    assert table.empty and games == []


def test_ids_from_the_forecast_and_no_book_names_in_json(tmp_path):
    books = [book("a", {"player_points": outcome("Jayson Tatum", 25.5, -110, -110)
                        + outcome("Nobody Known", 5.5, -110, -110)})]  # fmt: skip
    store(tmp_path, "e1", "open", "2026-12-11T15:00:00+00:00", books)
    forecast = pd.DataFrame(
        {
            "espn_game_id": ["g1", "g1"],
            "espn_player_id": ["7", "8"],
            "player_name": ["Jayson Tatum", "Victor Wembanyama"],
            "team": ["Boston Celtics", "San Antonio Spurs"],
            "opponent": ["San Antonio Spurs", "Boston Celtics"],
            "venue": ["home", "away"],
            "tip_utc": ["2026-12-12T00:00:00+00:00"] * 2,
        }  # fmt: skip
    )
    forecast.to_parquet(tmp_path / "forecast.parquet")
    out = tmp_path / "out"
    args = ["--data-dir", str(tmp_path), "--out-dir", str(out), "--now", NOW.isoformat(),
            "--forecast", str(tmp_path / "forecast.parquet")]  # fmt: skip
    assert sitelines.main(args) == 0
    table = pd.read_parquet(out / "lines.parquet").set_index("player_name")
    assert table.loc["Jayson Tatum", ["espn_game_id", "espn_player_id"]].tolist() == ["g1", "7"]
    assert pd.isna(table.loc["Nobody Known", "espn_player_id"])
    info = json.loads((out / "lines_info.json").read_text())
    assert info["match"]["players_matched"] == 1
    assert info["match"]["unmatched_players"] == ["Nobody Known (Boston Celtics)"]
    payload = json.loads((out / "lines.json").read_text())
    assert len(payload["rows"]) == 2
    assert "over_book" not in payload["rows"][0] and "under_book" not in payload["rows"][0]
    assert not list(out.glob(".tmp_*"))


def test_missing_manifest_fails(tmp_path):
    assert sitelines.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]) == 1


def test_the_books_chance_is_the_price_at_the_common_line_without_the_margin(tmp_path):
    books = [
        book("a", {"player_points": outcome("Jayson Tatum", 25.5, -110, -110)}),
        book("b", {"player_points": outcome("Jayson Tatum", 25.5, -130, 100)}),
        book("c", {"player_points": outcome("Jayson Tatum", 26.5, 150, -200)}),  # another line
    ]
    store(tmp_path, "e1", "morning", "2026-12-11T16:00:00+00:00", books)
    table, _, _ = build(tmp_path)
    pts = table.iloc[0]
    a = 0.5  # -110 and -110: 52.4% each, scaled to add to 1
    b = (130 / 230) / (130 / 230 + 0.5)  # -130 and +100
    assert (pts.line_mode, pts.fair_books) == (25.5, 2)
    assert pts.fair_over == round((a + b) / 2, 4)
    # the public file carries the chance and still no sportsbook's name
    sitelines.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"),
                    "--now", NOW.isoformat()])  # fmt: skip
    row = json.loads((tmp_path / "out" / "lines.json").read_text())["rows"][0]
    assert row["fair_over"] == pts.fair_over and row["fair_books"] == 2
    assert not any(k.endswith("_book") for k in row)
