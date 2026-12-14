"""A small synthetic league for the starters and game-day tests: four teams, two seasons (2023 and
2024), nine players a team, injury reports for the 2024 season. No network, no real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TEAMS = ["Team A", "Team B", "Team C", "Team D"]
MATCHINGS = [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]]
DAYS_PER_SEASON = 60
TIP_HOUR, TIP_MIN = 23, 30  # UTC; 18:30 Eastern in the winter, the same calendar day


def tip_of(day: int) -> pd.Timestamp:
    season_start = pd.Timestamp("2023-11-01", tz="UTC")
    if day >= DAYS_PER_SEASON:
        season_start = pd.Timestamp("2024-11-01", tz="UTC")
        day -= DAYS_PER_SEASON
    return season_start + pd.Timedelta(days=day, hours=TIP_HOUR, minutes=TIP_MIN)


def make_league(
    absent: dict | None = None, extra_test_game: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(games, box). `absent`: {(team index, day): [player index, ...]} sit out that game."""
    absent = absent or {}
    rng = np.random.default_rng(7)
    games, rows = [], []
    gid = 1000
    for day in range(2 * DAYS_PER_SEASON):
        for home, away in MATCHINGS[day % 3]:
            gid += 1
            tip = tip_of(day)
            season = 2023 if day < DAYS_PER_SEASON else 2024
            games.append(
                {"espn_game_id": str(gid), "tip_utc": tip, "season": season, "season_type": 2,
                 "status": "final", "home_team": TEAMS[home], "away_team": TEAMS[away],
                 "home_score": 100, "away_score": 98, "game_date_et": tip.tz_convert(
                     "America/New_York").date()}
            )  # fmt: skip
            for t, is_home in ((home, True), (away, False)):
                out = set(absent.get((t, day), []))
                for i in range(9):
                    minutes = 32.0 if i < 5 else (18.0 if i < 8 else 4.0)
                    dnp = i in out
                    rows.append(
                        {"espn_game_id": str(gid), "espn_player_id": f"{t}{i}",
                         "player_name": f"P {t} {i}", "player_key": f"p{t}{i}",
                         "team": TEAMS[t], "home": is_home, "starter": i < 5 and not dnp,
                         "did_not_play": dnp, "dnp_reason": "INJURY" if dnp else None,
                         "ejected": False,
                         "minutes": np.nan if dnp else minutes + rng.integers(-3, 4),
                         "pts": 10.0 + rng.integers(0, 8), "reb": 4.0, "ast": 3.0, "fg3m": 1.0,
                         "fg3a": 3.0, "fgm": 4.0, "fga": 9.0, "ftm": 2.0, "fta": 3.0,
                         "oreb": 1.0, "dreb": 3.0, "stl": 1.0, "blk": 0.0, "tov": 2.0, "pf": 2.0,
                         "plus_minus": 0.0}
                    )  # fmt: skip
    games = pd.DataFrame(games)
    box = pd.DataFrame(rows)
    if extra_test_game:  # a game of a test season: must never be read
        extra = games.iloc[[-1]].copy()
        extra["espn_game_id"] = "9999"
        extra["season"] = 2026
        extra["tip_utc"] = pd.Timestamp("2025-11-01 23:30", tz="UTC")
        games = pd.concat([games, extra], ignore_index=True)
        more = box[box.espn_game_id == games.iloc[-2].espn_game_id].copy()
        more["espn_game_id"] = "9999"
        box = pd.concat([box, more], ignore_index=True)
    return games, box


def reports(extra: list[dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(index, matched) for every 2024-season game day: an eve report (22:00 ET the day before),
    a morning report (10:00 ET) and a late report (17:30 ET). Team A's player 0 is Out in the eve
    report, team B's player 3 Questionable. `extra` adds rows (dicts with the matched columns)."""
    idx, rows = [], []

    def add(stamp, ts_utc, day, team, status, pid, reason="injury or illness"):
        rows.append(
            {"report_stamp": stamp, "game_date": day, "team": team, "status": status, "pid": pid,
             "reason_cat": reason if pid is not None else "", "season": 2024}
        )  # fmt: skip

    for day in range(DAYS_PER_SEASON, 2 * DAYS_PER_SEASON):
        d0 = tip_of(day).normalize()
        d = d0.tz_localize(None)
        stamps = {
            f"{d.date()}_eve": d0 + pd.Timedelta(hours=3),  # 22:00 ET the day before
            f"{d.date()}_am": d0 + pd.Timedelta(hours=15),  # 10:00 ET
            f"{d.date()}_late": d0 + pd.Timedelta(hours=22, minutes=30),  # 17:30 ET
        }
        for stamp, ts in stamps.items():
            idx.append({"stamp": stamp, "report_ts_utc": ts, "rows": 1, "pages": 1})
            add(stamp, ts, d, TEAMS[0], "Out", "00", "injury or illness")
            add(stamp, ts, d, TEAMS[1], "Questionable", "13")
            if stamp.endswith("_late"):
                add(stamp, ts, d, TEAMS[2], "Doubtful", "22")
    for e in extra or []:
        rows.append(e)
    index = pd.DataFrame(idx)
    return index, pd.DataFrame(rows)


def write_tidy(tmp: Path, games: pd.DataFrame, box: pd.DataFrame, index, matched) -> tuple:
    tidy, view = tmp / "tidy", tmp / "view"
    tidy.mkdir(parents=True, exist_ok=True)
    view.mkdir(parents=True, exist_ok=True)
    games.to_parquet(tidy / "games.parquet")
    box.to_parquet(tidy / "box_scores.parquet")
    index.to_parquet(view / "injhist_report_index.parquet")
    matched.to_parquet(view / "injhist_matched.parquet")
    return tidy, view
