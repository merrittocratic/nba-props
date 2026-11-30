"""Entry point: python -m nbaprops.plays [--data-dir data] [--out-dir DIR]

Turns the play-by-play inside each raw ESPN game summary into one table,
<out-dir>/plays.parquet: one row per play, in game order. Also writes
<out-dir>/stints.parquet: one row per stretch of a game with the same ten players.

    when      period, clock_seconds (left in the period), game_seconds (played so far),
              wallclock (UTC time the play happened; this is what lines up with odds
              snapshots)
    what      category (shot, free_throw, rebound, turnover, foul, substitution, timeout,
              jump_ball, violation, review, period_end, other), type (ESPN's own label,
              e.g. "Driving Layup Shot"), text
    who       team, home, player_id (the shooter, rebounder, fouler, player who lost the
              ball, or player coming in), assist_id, block_id, steal_id, sub_out_id.
              Ids are ESPN athlete ids: join to box_scores.espn_player_id.
    shots     made, points_attempted (2 or 3; 1 for a free throw), x, y, shot_distance.
              x runs 0 to 50 feet across the court, y is feet out from the basket
              toward half court; the basket is at (25, 0).
    score     home_score, away_score after the play, score_value
    lineup    stint: joins to stints.parquet, which has the five players on the floor
              for each team (see nbaprops.lineups)

Rows are in game order: period, then clock running down, then ESPN's sequence number.

Known quirks in ESPN's feed, left as they are:
- home_score and away_score on a row that is not a scoring play can be one basket stale
  (about 0.1% of rows). For a running score, add up score_value by team.
- wallclock is when ESPN logged the play. About 0.2% of plays are logged more than 30
  seconds out of step with the game clock (late corrections).
- A few plays are duplicated or missing against the official box score; see the check.

Rebuilt from scratch on every run, like nbaprops.tidy. Separate from tidy so it can be
rebuilt without re-reading 43 million prop lines. Prints a check of each player's totals
rebuilt from the plays against his box score.

    uv run python -m nbaprops.plays --data-dir data/mini --data-dir data --out-dir data/tidy_mini
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

from nbaprops import lineups, outcomes
from nbaprops.storage import Manifest
from nbaprops.tidy import local_path, parse_summary, team_name

REGULATION_PERIODS, PERIOD_SECONDS, OVERTIME_SECONDS = 4, 720, 300
HOOP_X = 25  # feet from the sideline; y is already measured from the basket
HEAVE_RULE_SEASON = 2026  # ESPN season label for 2025-26
# The three-point line: 23.75 feet from the basket, 22 feet in the corners.
THREE_ARC_FEET, THREE_CORNER_FEET, CORNER_DEPTH_FEET = 23.75, 22, 14
NO_COORDINATE = 1000  # ESPN marks "no location" with a huge negative number
_FEET = re.compile(r"(\d+)-foot")

COLUMNS = [
    "espn_game_id", "play_id", "sequence", "period", "clock_seconds", "game_seconds",
    "wallclock", "category", "type", "text", "team", "home", "player_id", "assist_id",
    "block_id", "steal_id", "sub_out_id", "made", "points_attempted", "score_value", "x", "y",
    "shot_distance", "text_distance", "home_score", "away_score",
]  # fmt: skip
CATEGORIES = ["category", "type", "team"]
# Player totals rebuilt from plays, checked against the same column in box_scores.
CHECKED = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "reb", "ast", "stl", "blk", "tov"]


def clock_seconds(display: str) -> float:
    """'11:45' -> 705.0; '45.3' (under a minute) -> 45.3.

    The 2026 All-Star game runs an untimed format and shows '1:39:00'; read as h:m:s.
    """
    seconds = 0.0
    for part in display.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def shot_value(play: dict, cat: str, made: bool, text: str, x, y) -> int | None:
    """Points a shot or free throw was worth if made.

    ESPN gives pointsAttempted in most seasons but leaves it off nearly every shot in
    2021-22. Then: a made shot is worth what it scored; a miss is a three if the text
    says so or the shot location is behind the line (99.9% agreement with ESPN's own
    value in the seasons that have it).
    """
    if play.get("pointsAttempted"):
        return play["pointsAttempted"]
    if cat == "free_throw":
        return 1
    if made and play.get("scoreValue") in (2, 3):
        return play["scoreValue"]
    if "three point" in text.lower():
        return 3
    if x is None:
        return None
    behind_arc = math.hypot(x - HOOP_X, y) >= THREE_ARC_FEET
    in_corner = abs(x - HOOP_X) >= THREE_CORNER_FEET and y <= CORNER_DEPTH_FEET
    return 3 if behind_arc or in_corner else 2


def game_seconds(period: int, left: float) -> float:
    """Seconds of game time played when the play happened."""
    if period <= REGULATION_PERIODS:
        return (period - 1) * PERIOD_SECONDS + (PERIOD_SECONDS - left)
    played = REGULATION_PERIODS * PERIOD_SECONDS
    return played + (period - REGULATION_PERIODS - 1) * OVERTIME_SECONDS + OVERTIME_SECONDS - left


def category(kind: str, text: str, shooting: bool) -> str:
    k, t = kind.lower(), text.lower()
    if k.startswith("free throw"):
        return "free_throw"
    if shooting:
        return "shot"
    if "rebound" in k:
        return "rebound"
    if k == "no turnover":
        return "other"
    if "turnover" in k or "turnover" in t or k == "traveling":
        return "turnover"
    if "foul" in k or "charge" in k or "technical" in k:
        return "foul"
    if k == "substitution":
        return "substitution"
    if "timeout" in k:
        return "timeout"
    if k == "jumpball":
        return "jump_ball"
    if "challenge" in k or "review" in k:
        return "review"
    if k in ("end period", "end game"):
        return "period_end"
    if "violation" in t or "goaltending" in k or k in ("kicked ball", "delay of game"):
        return "violation"
    return "other"


def parse_plays(summary: dict) -> list[tuple]:
    """One ESPN summary -> play rows, in COLUMNS order."""
    game_id = summary["header"]["id"]
    sides = summary["header"]["competitions"][0]["competitors"]
    teams = {c["team"]["id"]: (team_name(c["team"]["displayName"]), c["homeAway"]) for c in sides}
    rows = []
    for p in summary.get("plays") or []:
        kind = p["type"]["text"].replace("\n", " ")
        text = (p.get("text") or "").replace("\n", " ").strip()
        cat = category(kind, text, bool(p.get("shootingPlay")))
        who = [a["athlete"]["id"] for a in p.get("participants") or [] if a.get("athlete")]
        first = who[0] if who else None
        second = who[1] if len(who) > 1 else None
        # Before 2020-21 ESPN sometimes splits a substitution into two rows, "X enters
        # the game for" and "enters the game for Y"; in the second the one player
        # named is the player going out.
        if cat == "substitution" and second is None and text.lower().startswith("enters"):
            first, second = None, first
        attempt = cat in ("shot", "free_throw")
        made = bool(p.get("scoringPlay")) if attempt else None
        team, side = teams.get((p.get("team") or {}).get("id"), (None, None))
        period = p["period"]["number"]
        left = clock_seconds(p["clock"]["displayValue"])
        xy = p.get("coordinate") or {}
        x, y = xy.get("x"), xy.get("y")
        located = cat == "shot" and x is not None and abs(x) < NO_COORDINATE
        feet = _FEET.search(text)
        rows.append(
            (
                game_id,
                p["id"],
                int(p["sequenceNumber"]),
                period,
                left,
                game_seconds(period, left),
                p.get("wallclock"),
                cat,
                kind,
                text,
                team,
                side == "home" if side else None,
                first,
                second if cat == "shot" and made else None,
                second if cat == "shot" and not made else None,
                second if cat == "turnover" else None,
                second if cat == "substitution" else None,
                made,
                shot_value(p, cat, made, text, x if located else None, y) if attempt else None,
                # 2018-19 and part of 2019-20 give made free throws a scoreValue of 0.
                p.get("scoreValue") or (1 if cat == "free_throw" and made else 0),
                x if located else None,
                y if located else None,
                math.hypot(x - HOOP_X, y) if located else None,
                int(feet.group(1)) if feet and cat == "shot" else None,
                p.get("homeScore"),
                p.get("awayScore"),
            )
        )
    return rows


def load(manifest_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every summary in the manifest -> (plays, games, box scores)."""
    by_game = {}
    for row in manifest_rows:
        if row["source"] != outcomes.SOURCE or row["status"] != "200":
            continue
        if not row["request"].startswith("GET summary") or not row.get("path"):
            continue
        summary = json.loads(Path(row["path"]).read_bytes())
        game, box = parse_summary(summary)
        # A refetch replaces the earlier copy of the same game.
        by_game[game["espn_game_id"]] = (parse_plays(summary), game, box)
    plays = pd.DataFrame([r for p, _, _ in by_game.values() for r in p], columns=COLUMNS)
    plays["wallclock"] = pd.to_datetime(plays.wallclock, utc=True)
    # Game order is period, then clock running down. ESPN's sequence number alone is not
    # enough: a late correction gets a number after "End of Game".
    plays["_down"] = -plays.clock_seconds
    plays = plays.sort_values(["espn_game_id", "period", "_down", "sequence"], kind="stable")
    plays = plays.drop(columns="_down").reset_index(drop=True)
    for c in CATEGORIES:
        plays[c] = plays[c].astype("category")
    for c in ("home", "made"):
        plays[c] = plays[c].astype("boolean")
    for c in ("points_attempted", "x", "y", "text_distance"):
        plays[c] = plays[c].astype("Int16")
    games = pd.DataFrame([g for _, g, _ in by_game.values()])
    box = pd.DataFrame([r for _, _, b in by_game.values() for r in b])
    return plays, games, box.drop_duplicates(["espn_game_id", "espn_player_id"], keep="last")


def player_totals(plays: pd.DataFrame) -> pd.DataFrame:
    """Each player's box-score line rebuilt from the plays (CHECKED columns)."""
    shot = plays.category == "shot"
    made = plays.made.fillna(False).astype(bool)
    three = (plays.points_attempted == 3).fillna(False).astype(bool)
    ft = plays.category == "free_throw"
    counts = {
        "pts": (plays.player_id, plays.score_value.where(shot | ft, 0)),
        "fgm": (plays.player_id, shot & made),
        "fga": (plays.player_id, shot),
        "fg3m": (plays.player_id, shot & made & three),
        "fg3a": (plays.player_id, shot & three),
        "ftm": (plays.player_id, ft & made),
        "fta": (plays.player_id, ft),
        "reb": (plays.player_id, plays.category == "rebound"),
        "tov": (plays.player_id, plays.category == "turnover"),
        "ast": (plays.assist_id, plays.assist_id.notna()),
        "blk": (plays.block_id, plays.block_id.notna()),
        "stl": (plays.steal_id, plays.steal_id.notna()),
    }
    parts = [
        value.astype(int).groupby([plays.espn_game_id, who]).sum().rename(name)
        for name, (who, value) in counts.items()
    ]
    out = pd.concat(parts, axis=1).fillna(0).astype(int)
    return out.rename_axis(["espn_game_id", "espn_player_id"]).reset_index()


def check(plays: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> list[str]:
    """How well the plays reproduce final scores and each player's box-score line."""
    with_plays = set(plays.espn_game_id.unique())
    lines = [f"games with plays: {len(with_plays):,} of {len(games):,}"]
    last = plays.groupby("espn_game_id", observed=True)[["home_score", "away_score"]].last()
    # From 2025-26 a missed end-of-period heave is a team attempt, not the shooter's.
    new_rule = plays.espn_game_id.map(games.set_index("espn_game_id").season) >= HEAVE_RULE_SEASON
    heave = plays.type.astype(str).str.contains("Heave") & ~plays.made.fillna(False) & new_rule
    lines.append(f"missed heaves left out of the player check (2025-26 rule): {heave.sum():,}")
    plays = plays[~heave]
    final = games.set_index("espn_game_id")[["home_score", "away_score"]].reindex(last.index)
    same = (last.to_numpy() == final.to_numpy()).all(axis=1)
    lines.append(f"final score matches the last play: {same.mean():.1%} of games")
    played = box[~box.did_not_play & box.espn_game_id.isin(with_plays)]
    both = played.merge(
        player_totals(plays), on=["espn_game_id", "espn_player_id"], how="left",
        suffixes=("", "_plays"),
    )  # fmt: skip
    lines.append(f"player-games checked against the box score: {len(both):,}")
    for stat in CHECKED:
        rebuilt = both[f"{stat}_plays"].fillna(0)
        exact = (rebuilt == both[stat]).mean()
        off = (rebuilt - both[stat]).abs().mean()
        lines.append(f"  {stat:5s} exact in {exact:6.1%} of player-games, average miss {off:.3f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nbaprops.plays", description=__doc__)
    p.add_argument("--data-dir", action="append", type=Path, help="repeat to combine data dirs")
    p.add_argument("--out-dir", type=Path, help="default: <first data-dir>/tidy")
    args = p.parse_args(argv)
    data_dirs = args.data_dir or [Path("data")]
    rows = [
        r | {"path": local_path(d, r["path"])} if r.get("path") else r
        for d in data_dirs
        for r in Manifest(d).rows()
    ]
    plays, games, box = load(rows)
    if plays.empty:
        print(f"no plays found in {len(games)} game summaries")
        return 1
    out_dir = args.out_dir or data_dirs[0] / "tidy"
    out_dir.mkdir(parents=True, exist_ok=True)
    plays["stint"], stints = lineups.build(plays, box)
    plays.to_parquet(out_dir / "plays.parquet", index=False)
    stints.to_parquet(out_dir / "stints.parquet", index=False)
    print(f"\n=== {len(plays):,} plays in {out_dir / 'plays.parquet'} ===")
    print(plays.category.value_counts().to_string())
    for line in [*check(plays, games, box), *lineups.check(stints, box)]:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
