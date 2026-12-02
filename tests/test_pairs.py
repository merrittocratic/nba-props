"""Pair features: a player's history without the teammates who are out tonight."""

import pandas as pd
import pytest

from nbaprops import pairs

MISSED = {4, 5, 8, 11}  # games player "b" sits out


def player_games() -> pd.DataFrame:
    """One team, 12 games. "a" scores 20 next to "b" and 30 in the games "b" misses."""
    rows = []
    for g in range(12):
        for who in ("a", "b", "c"):
            if who == "b" and g in MISSED:
                continue
            pts = 30.0 if who == "a" and g in MISSED else 20.0
            rows.append(
                {
                    "espn_game_id": f"g{g}", "espn_player_id": who, "team": "Alpha",
                    "team_game_no": g, "season": 2025, "minutes": 30.0, "pts": pts, "reb": 5.0,
                    "ast": 4.0, "fg3m": 2.0, "fga": 15.0,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def rotation_for(p: pd.DataFrame) -> pd.DataFrame:
    """Everyone is in the rotation every game; "b" is out in the games he misses."""
    games = p[["team", "team_game_no"]].drop_duplicates()
    r = games.merge(pd.DataFrame({"espn_player_id": ["a", "b", "c"], "pts": [20.0, 25.0, 10.0]}),
                    how="cross")  # fmt: skip
    played = set(zip(p.team_game_no, p.espn_player_id, strict=True))
    r["playing"] = [
        (g, who) in played for g, who in zip(r.team_game_no, r.espn_player_id, strict=True)
    ]
    r["attempts"] = r.pts
    return r


def test_without_him_difference_uses_earlier_games_only():
    p = player_games()
    feats = pairs.features(p, rotation_for(p), None, None, own_attempts=p.pts.to_numpy())
    table = pd.DataFrame({k: v for k, (v, _) in feats.items()})
    a = (p.espn_player_id == "a").to_numpy()

    def at(game: int, name: str) -> float:
        return float(table.loc[a & (p.team_game_no == game).to_numpy(), name].iloc[0])

    # Game 4 is the first "b" misses: no earlier game without him, so nothing to report.
    assert at(4, "mates_out_without_pts_all") == 0
    # Game 11: three earlier games without him (4, 5, 8), eight with. 10 more points,
    # shrunk by 3/(3+5) and 8/(8+5).
    expected = 10 * (3 / 8) * (8 / 13)
    assert at(11, "mates_out_without_pts_all") == pytest.approx(expected, rel=1e-5)
    assert at(11, "top_out_without_pts_season") == pytest.approx(expected, rel=1e-5)
    assert at(11, "mates_out_games_without_all") == 3
    assert at(11, "mates_out_without_minutes_all") == 0  # his minutes do not change
    # "b" plays in game 10, so nobody is out and every pair feature is zero.
    assert at(10, "mates_out_without_pts_all") == 0
    assert not any("onoff" in name for name in feats)  # no plays or stints given


def test_option_rank_moves_up_when_a_higher_option_is_out():
    p = player_games()
    own = p.espn_player_id.map({"a": 20.0, "b": 25.0, "c": 10.0}).to_numpy()
    feats = pairs.features(p, rotation_for(p), None, None, own_attempts=own)
    table = pd.DataFrame({k: v for k, (v, _) in feats.items()})

    def at(who: str, game: int, name: str) -> float:
        row = ((p.espn_player_id == who) & (p.team_game_no == game)).to_numpy()
        return float(table.loc[row, name].iloc[0])

    assert at("a", 10, "option_rank") == 2  # behind "b" (25 attempts to his 20)
    assert at("a", 10, "options_above_out") == 0
    assert at("c", 8, "option_rank") == 3  # "b" is out in game 8
    assert at("c", 8, "option_rank_tonight") == 2
    assert at("c", 8, "options_above_out") == 1
    assert at("c", 8, "attempts_above_out") == 25
