"""Upcoming rows: features come from games before the as-of day only."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import upcoming, wide  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
TEAMS = ["Alpha", "Beta", "Gamma", "Delta"]
STAT_COLS = ["minutes", "pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "oreb",
             "dreb", "stl", "blk", "tov", "pf", "plus_minus"]  # fmt: skip
START = pd.Timestamp("2025-01-01 20:00", tz="UTC")
AS_OF = date(2025, 2, 1)  # 31 days in: games on days 0..30 are history (one a day)
N_GAMES = 36


def tidy_dir(tmp_path, change_from: int | None = None):
    """Four teams, one game a day (Alpha-Beta on even days, Gamma-Delta on odd), eight players
    each. change_from=d adds 50 to every stat from day d on."""
    rng = np.random.default_rng(42)
    games, box = [], []
    gid = 0
    for day in range(N_GAMES):
        pairs = [("Alpha", "Beta")] if day % 2 == 0 else [("Gamma", "Delta")]
        for home, away in pairs:
            tip = START + pd.Timedelta(days=day)
            games.append(
                {
                    "espn_game_id": f"g{gid}", "tip_utc": tip, "season": 2025, "season_type": 2,
                    "status": "STATUS_FINAL", "home_team": home, "away_team": away,
                    "home_score": 100, "away_score": 98, "game_date_et": tip.date(),
                }
            )  # fmt: skip
            for team in (home, away):
                for k in range(8):
                    stats = rng.integers(1, 12, size=len(STAT_COLS)).astype(float)
                    if change_from is not None and day >= change_from:
                        stats = stats + 50
                    box.append(
                        {
                            "espn_game_id": f"g{gid}", "espn_player_id": f"{team}{k}",
                            "player_name": f"{team} {k}", "player_key": f"{team.lower()} {k}",
                            "team": team, "home": team == home, "starter": k < 5,
                            "did_not_play": k == 7 and gid % 3 == 0,
                            **dict(zip(STAT_COLS, stats, strict=True)),
                        }
                    )  # fmt: skip
            gid += 1
    out = tmp_path / ("changed" if change_from is not None else "base")
    out.mkdir()
    pd.DataFrame(games).to_parquet(out / "games.parquet")
    pd.DataFrame(box).to_parquet(out / "box_scores.parquet")
    return out


@pytest.fixture(autouse=True)
def small_league(monkeypatch):
    monkeypatch.setattr(wide, "REAL_TEAM_GAMES", 1)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """upcoming rows from the base data and from data whose games from the as-of day on are
    changed, plus the wide table of the full base data."""
    wide.REAL_TEAM_GAMES = 1
    tmp = tmp_path_factory.mktemp("upcoming")
    base_dir = tidy_dir(tmp)
    changed_dir = tidy_dir(tmp, change_from=(AS_OF - START.date()).days)
    base, left, schedule = upcoming.build(base_dir, AS_OF, days=4)
    changed, _, _ = upcoming.build(changed_dir, AS_OF, days=4)
    full, dictionary = wide.build(base_dir)
    wide.REAL_TEAM_GAMES = 100
    return base, left, schedule, changed, full, dictionary


def test_changing_the_predicted_game_or_later_games_changes_nothing(built):
    base, _, _, changed, _, _ = built
    assert len(base) > 20
    pd.testing.assert_frame_equal(base, changed)


def test_first_game_rows_equal_the_wide_rows(built):
    base, _, _, _, full, dictionary = built
    features = [c for c in base.columns if c not in upcoming.KEYS]
    late = set(dictionary[dictionary.group.isin(upcoming.LATE_GROUPS)].name)
    assert not late & set(features)
    assert set(features) == set(dictionary.name) - late
    figures = upcoming.compare_with_wide(base, full)
    assert figures["exact_rows"] >= 16
    assert figures["exact_features_differing"] == {}
    # a later day of the week: only league-wide figures can move (other teams played)
    assert figures["first_both_rows"] > 0
    league = {c for c in features if "league" in c or c.startswith("shot_quality")}
    assert set(figures["first_both_features_differing"]) <= league


def test_later_games_are_frozen_at_the_as_of_day(built):
    base, _, _, _, full, _ = built
    figures = upcoming.compare_with_wide(base, full)
    assert figures["later_rows"] > 0
    assert len(figures["later_features_differing"]) > 50  # wide has the week's games in history
    # a player's history-based features are the same in his first and later game of the week
    both = base[base.espn_player_id == "Beta0"].sort_values("tip_utc")
    assert both.team_game_of_week.tolist() == list(range(1, len(both) + 1)) and len(both) > 1
    for c in ("pts_avg10", "pts_season", "minutes_ewm", "team_pts_avg_10"):
        assert both[c].nunique() == 1, c
    # the schedule facts do move
    assert both.team_season_game_no.diff().dropna().tolist() == [1.0] * (len(both) - 1)
    assert (both.days_ahead.diff().dropna() > 0).all()


def test_schedule_features_use_the_schedule(built):
    base, _, schedule, _, _, _ = built
    mine = base[base.espn_player_id == "Beta0"].sort_values("tip_utc")
    tips = schedule[(schedule.home_team == "Beta") | (schedule.away_team == "Beta")]
    gaps = tips.sort_values("tip_utc").tip_utc.diff().dt.total_seconds().div(86400)
    assert mine.team_rest_days.iloc[1:].tolist() == pytest.approx(gaps.iloc[1:].tolist())
    assert mine.back_to_back.iloc[1:].tolist() == (gaps.iloc[1:] < 1.5).astype(float).tolist()


def test_rotation_rule_and_left_out(built):
    base, left, _, _, _, _ = built
    # a player who sits one game in three still plays at least 3 of the last 10
    assert "Alpha7" in set(base.espn_player_id)
    assert left.empty or {"reason", "played_last10"} <= set(left.columns)


def test_rule_leaves_out_a_player_who_moved_and_a_rare_player():
    games = pd.DataFrame(
        {
            "espn_game_id": [f"g{i}" for i in range(10)],
            "tip_utc": [START + pd.Timedelta(days=i) for i in range(10)],
        }
    )
    rows = []
    for i in range(10):
        for team in ("A", "B"):
            rows.append((f"g{i}", f"{team}-reg", team, False))
        rows.append((f"g{i}", "mover", "A" if i < 9 else "B", False))
        rows.append((f"g{i}", "rare", "A", i not in (2, 5, 7)))  # played 3 of 10
        rows.append((f"g{i}", "rarer", "A", i >= 3))  # played 3 of 10
        rows.append((f"g{i}", "twice", "A", i >= 2))  # played 2 of 10
    box = pd.DataFrame(rows, columns=["espn_game_id", "espn_player_id", "team", "did_not_play"])
    box["minutes"] = 20.0
    box["player_name"] = box["player_key"] = box.espn_player_id
    table = upcoming.rotation_table(games, box.drop_duplicates(["espn_game_id", "espn_player_id"]))
    table = table.set_index(["team", "espn_player_id"])
    assert table.loc[("A", "rare")].in_rotation
    assert table.loc[("A", "rarer")].in_rotation
    assert not table.loc[("A", "twice")].in_rotation
    assert "fewer than 3" in table.loc[("A", "twice")].reason
    assert not table.loc[("A", "mover")].in_rotation
    assert "most recent game was for B" in table.loc[("A", "mover")].reason
    # he played his new team's last game: in since 2026-12-23 (catalog F9, rule B)
    assert table.loc[("B", "mover")].in_rotation
    assert table.loc[("B", "mover")].rule == "played the team's last game"
    assert table.loc[("A", "rare")].rule == "3 of the last 10"


def test_rule_second_game_back_gets_a_row_first_game_back_does_not():
    """Team A, 25 games. "star" plays the first 14 and misses the last 11; "back" misses games
    10 to 23 and plays the last one."""
    games = pd.DataFrame(
        {
            "espn_game_id": [f"g{i}" for i in range(25)],
            "tip_utc": [START + pd.Timedelta(days=i) for i in range(25)],
        }
    )
    rows = []
    for i in range(25):
        rows.append((f"g{i}", "reg", "A", False))
        rows.append((f"g{i}", "star", "A", i >= 14))
        rows.append((f"g{i}", "back", "A", 10 <= i <= 23))
    box = pd.DataFrame(rows, columns=["espn_game_id", "espn_player_id", "team", "did_not_play"])
    box["minutes"] = 20.0
    box["player_name"] = box["player_key"] = box.espn_player_id
    table = upcoming.rotation_table(games, box).set_index(["team", "espn_player_id"])
    assert not table.loc[("A", "star")].in_rotation
    assert "not its last one" in table.loc[("A", "star")].reason
    assert table.loc[("A", "back")].played_last10 == 1
    assert table.loc[("A", "back")].in_rotation
    assert table.loc[("A", "back")].rule == "played the team's last game"
    assert not table.returning.any()  # no starter or season column: nobody is marked


def test_returning_marks_a_regular_who_is_left_out():
    """Team A, 25 games of one season. "star" starts the first 14 and misses the last 11;
    "bench" plays the same games off the bench; "reg" starts them all."""
    games = pd.DataFrame(
        {
            "espn_game_id": [f"g{i}" for i in range(25)],
            "tip_utc": [START + pd.Timedelta(days=i) for i in range(25)],
            "season": 2025,
        }
    )
    rows = []
    for i in range(25):
        rows.append((f"g{i}", "reg", "A", False, True))
        rows.append((f"g{i}", "star", "A", i >= 14, True))
        rows.append((f"g{i}", "bench", "A", i >= 14, False))
    cols = ["espn_game_id", "espn_player_id", "team", "did_not_play", "starter"]
    box = pd.DataFrame(rows, columns=cols)
    box["minutes"] = 20.0
    box["player_name"] = box["player_key"] = box.espn_player_id
    table = upcoming.rotation_table(games, box).set_index(["team", "espn_player_id"])
    assert table.loc[("A", "star")].starts_season == 14
    assert table.loc[("A", "star")].returning and not table.loc[("A", "star")].in_rotation
    assert not table.loc[("A", "bench")].returning  # no starts
    assert not table.loc[("A", "reg")].returning  # in the rotation already
    games.loc[games.index < 14, "season"] = 2024  # the starts were last season
    table = upcoming.rotation_table(games, box).set_index(["team", "espn_player_id"])
    assert table.loc[("A", "star")].starts_season == 0 and not table.loc[("A", "star")].returning


def test_schedule_from_games_keeps_no_results():
    games = pd.DataFrame(
        {
            "espn_game_id": ["a", "b", "c"],
            "tip_utc": [START, START + pd.Timedelta(days=2), START + pd.Timedelta(days=9)],
            "season": 2025, "season_type": 2, "home_team": "X", "away_team": "Y",
            "home_score": 100, "away_score": 90, "status": "STATUS_FINAL",
        }
    )  # fmt: skip
    out = upcoming.schedule_from_games(games, date(2025, 1, 2), 3)
    assert out.espn_game_id.tolist() == ["b"]
    assert list(out.columns) == upcoming.SCHEDULE_COLUMNS


def test_parse_scoreboard_on_a_saved_sample():
    body = json.loads((FIXTURES / "espn_scoreboard_scheduled.json").read_text())
    out = upcoming.parse_scoreboard(body)
    assert list(out.columns) == upcoming.SCHEDULE_COLUMNS
    assert len(out) == 1
    row = out.iloc[0]
    assert row.home_team == "Atlanta Hawks" and row.away_team == "Philadelphia 76ers"
    assert row.tip_utc == pd.Timestamp("2026-12-05T00:00Z") and row.season_type == 2
    assert row.season == 2027


def test_parse_scoreboard_drops_postponed():
    body = json.loads((FIXTURES / "espn_scoreboard_scheduled.json").read_text())
    body["events"][0]["status"]["type"]["name"] = "STATUS_POSTPONED"
    assert upcoming.parse_scoreboard(body).empty


def test_fetch_schedule_asks_one_day_at_a_time():
    body = (FIXTURES / "espn_scoreboard_scheduled.json").read_bytes()
    calls = []

    class Fake:
        def get(self, url, params=None):
            calls.append(dict(params)["dates"])
            from nbaprops.http import Response

            return Response(200, body)

    out = upcoming.fetch_schedule(date(2026, 12, 4), 2, Fake(), sleep=lambda _: None)
    assert calls == ["20261204", "20261205"]
    assert len(out) == 1  # the same game id twice is one game


def _fake_days(game_days):
    """A fake ESPN: the saved sample game on the listed dates, an empty scoreboard otherwise."""
    from nbaprops.http import Response

    body = (FIXTURES / "espn_scoreboard_scheduled.json").read_bytes()

    class Fake:
        def get(self, url, params=None):
            day = dict(params)["dates"]
            return Response(200, body if day in game_days else b'{"events": []}')

    return Fake()


@pytest.mark.parametrize("game_days", [{"20261204", "20261206"}, {"20261205"}, {"20261204"}, set()])
def test_fetch_schedule_survives_days_without_games(game_days):
    out = upcoming.fetch_schedule(date(2026, 12, 4), 3, _fake_days(game_days), sleep=lambda _: None)
    assert str(out.tip_utc.dtype).startswith("datetime64")
    assert list(out.columns) == upcoming.SCHEDULE_COLUMNS
    assert len(out) == (1 if game_days else 0)  # the sample game is one id, on any day asked


def test_games_counts_and_career_step_with_the_schedule(built):
    base = built[0]
    both = base[base.espn_player_id == "Beta0"].sort_values("tip_utc")
    assert len(both) > 1
    assert both.games_career.diff().dropna().tolist() == [1.0] * (len(both) - 1)
    assert both.games_season.diff().dropna().tolist() == [1.0] * (len(both) - 1)
    assert (both.games_last_14d.diff().dropna() >= 0).all()
    assert {"as_of", "season", "season_type"} <= set(base.columns)


def test_build_with_an_empty_schedule_stops_cleanly(tmp_path):
    rows, left, schedule = upcoming.build(
        tidy_dir(tmp_path), AS_OF, days=3, schedule=upcoming.empty_schedule()
    )
    assert rows.empty and left.empty and schedule.empty
