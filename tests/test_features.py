"""Feature table: prices convert correctly and box-score features never see the game itself."""

import numpy as np
import pandas as pd
import pytest

from nbaprops import features


def test_price_conversions():
    odds = pd.Series([-110, 100, 150])
    assert features.implied(odds) == pytest.approx([110 / 210, 0.5, 0.4])
    assert features.profit(odds) == pytest.approx([100 / 110, 1.0, 1.5])


def test_build_uses_only_earlier_games(tmp_path):
    n = 8
    ids = [str(i) for i in range(n)]
    tips = pd.date_range("2025-01-01", periods=n, freq="2D", tz="UTC")
    pts = np.arange(10.0, 10.0 + n)  # 10, 11, ..., 17
    pd.DataFrame(
        {"espn_game_id": ids, "tip_utc": tips, "season": 2025, "season_type": 2}
    ).to_parquet(tmp_path / "games.parquet")
    pd.DataFrame(
        {
            "espn_game_id": ids,
            "player_key": "a b",
            "team": "BOS",
            "home": True,
            "starter": True,
            "did_not_play": False,
            "minutes": 30.0,
            "fga": 10.0,
            "fg3a": 4.0,
            "pts": pts,
            "reb": 5.0,
            "ast": 5.0,
            "fg3m": 2.0,
        }
    ).to_parquet(tmp_path / "box_scores.parquet")
    pd.DataFrame(
        {"kind": "close", "espn_game_id": ids, "home_spread": -4.0, "total": 220.0}
    ).to_parquet(tmp_path / "game_lines.parquet")
    pd.DataFrame(
        {
            "event_id": ids,
            "espn_game_id": ids,
            "kind": "close",
            "book": "draftkings",
            "market": "player_points",
            "player_key": "a b",
            "point": 12.5,
            "over_price": -110.0,
            "under_price": -110.0,
            "actual": pts,
            "result": np.where(pts > 12.5, "over", "under"),
            "player_status": "played",
        }
    ).to_parquet(tmp_path / "prop_outcomes.parquet")

    f = features.build(tmp_path).set_index("espn_game_id")

    assert len(f) == n
    assert f.over.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert f.p_market.tolist() == pytest.approx([0.5] * n)
    # Fewer than 5 earlier games: no average. Game 6 (index 5) averages games 0-4 only.
    assert f.loc[["0", "4"], "line_vs_avg10"].isna().all()
    assert f.loc["5", "line_vs_avg10"] == pytest.approx(12.5 / pts[:5].mean() - 1)
    assert f.loc["7", "level"] == pytest.approx(30.0)
    assert f.loc["7", "team_spread"] == -4.0
