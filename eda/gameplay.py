"""Shared loaders and helpers for the Part D (play-by-play) EDA scripts.

Everything reads the nine-season tables in data/tidy_long (2018-19 onward), regular
season, play-in and postseason. Import from a script run as `python eda/<script>.py`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

TIDY = Path("data/tidy_long")
SEASON_PHASES = (2, 3, 5)  # regular season, postseason, play-in


def prior(df: pd.DataFrame, by, col: str, window: int, minimum: int, how: str = "mean"):
    """`col` over the previous `window` rows of each group (rows already in time order).

    Tonight's row is never included, so the result is known before tip-off.
    """
    return df.groupby(by)[col].transform(
        lambda s: getattr(s.shift(1).rolling(window, min_periods=minimum), how)()
    )


def fifths(values: pd.Series, parts: int = 5, digits: int = 1) -> pd.Series:
    """Equal-sized groups labelled with their real ranges."""
    groups = pd.qcut(values, parts, duplicates="drop")
    low = values.min()  # qcut's first edge sits just below the smallest value
    labels = {
        g: f"{max(g.left, low):.{digits}f} to {g.right:.{digits}f}" for g in groups.cat.categories
    }
    return groups.cat.rename_categories(labels)


def load_games() -> pd.DataFrame:
    games = pd.read_parquet(TIDY / "games.parquet")
    return games[games.season_type.isin(SEASON_PHASES)].sort_values("tip_utc")


def load_box(games: pd.DataFrame) -> pd.DataFrame:
    """Players who played, in time order, with season, tip-off and opponent."""
    box = pd.read_parquet(TIDY / "box_scores.parquet")
    box = box[~box.did_not_play & (box.minutes > 0)].rename(columns={"espn_player_id": "player"})
    keep = ["espn_game_id", "tip_utc", "season", "home_team", "away_team"]
    box = box.merge(games[keep], on="espn_game_id").sort_values(["tip_utc", "espn_game_id"])
    box["opponent"] = np.where(box.home, box.away_team, box.home_team)
    return box.drop(columns=["home_team", "away_team"]).reset_index(drop=True)


def load_plays(games: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    plays = pd.read_parquet(TIDY / "plays.parquet", columns=["espn_game_id", *columns])
    return plays[plays.espn_game_id.isin(games.espn_game_id)]


def floor_time(games: pd.DataFrame) -> pd.DataFrame:
    """One row per player per stint: game, stint, period, side, seconds on the floor."""
    stints = pd.read_parquet(TIDY / "stints.parquet")
    stints = stints[stints.espn_game_id.isin(games.espn_game_id)]
    parts = []
    for col, home in (("home_players", True), ("away_players", False)):
        long = stints[["espn_game_id", "stint", "period", "seconds", col]].explode(col)
        parts.append(long.rename(columns={col: "player"}).assign(home=home))
    return pd.concat(parts, ignore_index=True).dropna(subset=["player"])


def weighted_mean(values, weights) -> float:
    return float(np.average(np.asarray(values, float), weights=np.asarray(weights, float)))
