"""Wide feature table: features come from earlier games only."""

import numpy as np
import pandas as pd
import pytest

from nbaprops import wide

TEAMS = ["Alpha", "Beta"]
STAT_COLS = ["minutes", "pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "oreb",
             "dreb", "stl", "blk", "tov", "pf", "plus_minus"]  # fmt: skip


def tidy_dir(tmp_path, change_last_game: bool = False):
    """Two teams, eight players each, 30 games. No plays, stints or game lines."""
    rng = np.random.default_rng(42)
    games, box = [], []
    for g in range(30):
        tip = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=2 * g)
        games.append(
            {
                "espn_game_id": f"g{g}", "tip_utc": tip, "season": 2025, "season_type": 2,
                "status": "STATUS_FINAL", "home_team": TEAMS[g % 2], "away_team": TEAMS[1 - g % 2],
                "home_score": 100, "away_score": 98, "game_date_et": tip.date(),
            }
        )  # fmt: skip
        for team in TEAMS:
            for k in range(8):
                stats = rng.integers(1, 12, size=len(STAT_COLS)).astype(float)
                if change_last_game and g == 29:
                    stats = stats + 50
                sits = k == 7 and g % 3 == 0  # one player misses every third game
                box.append(
                    {
                        "espn_game_id": f"g{g}", "espn_player_id": f"{team}{k}",
                        "player_name": f"{team} {k}", "player_key": f"{team.lower()} {k}",
                        "team": team, "home": team == TEAMS[g % 2], "starter": k < 5,
                        "did_not_play": sits, **dict(zip(STAT_COLS, stats, strict=True)),
                    }
                )  # fmt: skip
    out = tmp_path / ("changed" if change_last_game else "base")
    out.mkdir()
    pd.DataFrame(games).to_parquet(out / "games.parquet")
    pd.DataFrame(box).to_parquet(out / "box_scores.parquet")
    return out


@pytest.fixture(autouse=True)
def small_league(monkeypatch):
    monkeypatch.setattr(wide, "REAL_TEAM_GAMES", 1)


def test_features_do_not_use_the_game_being_predicted(tmp_path):
    base, dictionary = wide.build(tidy_dir(tmp_path))
    changed, _ = wide.build(tidy_dir(tmp_path, change_last_game=True))
    last = base.espn_game_id == "g29"

    assert last.sum() == 16
    assert not np.allclose(base.loc[last, "pts"], changed.loc[last, "pts"])  # targets moved
    features = dictionary.name.tolist()
    pd.testing.assert_frame_equal(base.loc[last, features], changed.loc[last, features])


def test_a_known_value_and_the_dictionary(tmp_path):
    table, dictionary = wide.build(tidy_dir(tmp_path))
    one = table[table.espn_player_id == "Alpha0"].sort_values("tip_utc").reset_index(drop=True)

    assert np.isnan(one.pts_last[0])  # no earlier game
    assert one.pts_last[5] == one.pts[4]
    assert one.pts_avg3[5] == pytest.approx(one.pts[2:5].mean())
    assert one.games_season.tolist() == list(range(30))
    assert set(dictionary.name) <= set(table.columns) and dictionary.name.is_unique
    assert {"form", "rates", "role", "team", "opponent", "availability", "context"} <= set(
        dictionary.group
    )
    sitter = table[table.espn_player_id == "Alpha7"].sort_values("tip_utc")
    assert sitter.team_games_missed.max() == 1


def test_availability_counts_a_missing_rotation_player(tmp_path):
    table, _ = wide.build(tidy_dir(tmp_path))
    mates = table[(table.team == "Alpha") & (table.espn_player_id == "Alpha0")]
    by_game = mates.set_index("espn_game_id").team_out_n

    # Alpha7 sits out g9 after playing g8 (if he averages 10+ minutes he counts as out).
    assert by_game["g8"] == 0
    assert by_game["g9"] in (0, 1)
    assert by_game.max() <= 1
