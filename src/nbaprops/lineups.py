"""Who is on the floor: the five players for each team at every play.

ESPN logs substitutions made during play but not the changes made between periods, so
the five who start each period have to be worked out:

1. The first period starts with the box score's starters.
2. In any period, a player started it if his first appearance in that period is
   anything other than checking in (a shot, rebound, foul, being subbed out, ...).
3. If that finds fewer than five, the gaps are filled from the lineup that ended the
   previous period, then from the rest of the roster, most box-score minutes first.
   This is the guess: a player who plays a whole period without a stat is invisible.
4. If it finds more than five, players from the previous lineup are kept first.

Substitutions then update the five, play by play. A stint is a stretch of one game with
the same ten players; a new stint starts at every substitution and every period.

Called by nbaprops.plays, which writes stints.parquet and adds a `stint` column to
plays.parquet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TEAM_SIZE = 5
# Rows that do not show a player is on the floor: bench players get technicals and
# ejections, and reviews and timeouts name nobody useful.
NOT_EVIDENCE = ("technical", "ejection")
REGULATION_PERIODS, PERIOD_SECONDS, OVERTIME_SECONDS = 4, 720, 300
STINT_COLUMNS = [
    "espn_game_id", "stint", "period", "start_seconds", "end_seconds", "seconds",
    "home_players", "away_players", "home_points", "away_points", "guessed",
]  # fmt: skip


def period_end(period: int) -> float:
    """Game seconds played when the period ends (period 0 = before tip-off)."""
    if period <= REGULATION_PERIODS:
        return float(period * PERIOD_SECONDS)
    regulation = REGULATION_PERIODS * PERIOD_SECONDS
    return float(regulation + (period - REGULATION_PERIODS) * OVERTIME_SECONDS)


def period_starters(rows: list[tuple], side_of: dict[str, bool]):
    """(players by side whose first appearance in the period is not checking in, in
    order; the set of players who checked in during the period)."""
    seen: dict[str, bool] = {}  # player -> True if he was on the floor at the start
    for cat, kind, who, assist, block, steal, out in rows:
        if cat == "substitution":
            if out is not None:
                seen.setdefault(out, True)
            if who is not None:
                seen.setdefault(who, False)
        elif not any(word in kind for word in NOT_EVIDENCE):
            for player in (who, assist, block, steal):
                if player is not None:
                    seen.setdefault(player, True)
    found: dict[bool, list[str]] = {True: [], False: []}
    for player, started in seen.items():
        if started and player in side_of:
            found[side_of[player]].append(player)
    checked_in = {p for p, started in seen.items() if not started}
    return found, checked_in


def choose_five(found, previous, checked_in, roster, minutes) -> tuple[list[str], bool]:
    """Settle one side's five for the start of a period. Returns (players, guessed)."""

    def rank(players):
        return sorted(players, key=lambda p: -minutes.get(p, 0))

    if len(found) > TEAM_SIZE:
        kept = [p for p in found if p in previous] + [p for p in found if p not in previous]
        return kept[:TEAM_SIZE], True
    five = list(found)
    for pool in (previous, roster):
        for player in rank(p for p in pool if p not in five and p not in checked_in):
            if len(five) == TEAM_SIZE:
                break
            five.append(player)
    return five, len(found) < TEAM_SIZE


def game_stints(game_id: str, plays: pd.DataFrame, box: pd.DataFrame):
    """One game's plays (in order) and box score -> (stint number per play, stint rows)."""
    played = box[~box.did_not_play]
    side_of = dict(zip(played.espn_player_id, played.home.astype(bool), strict=True))
    minutes = dict(zip(played.espn_player_id, played.minutes.fillna(0), strict=True))
    roster = {side: [p for p, s in side_of.items() if s == side] for side in (True, False)}
    box_starters = {
        side: played[played.starter & (played.home == side)].espn_player_id.tolist()
        for side in (True, False)
    }
    cols = ["category", "type", "player_id", "assist_id", "block_id", "steal_id", "sub_out_id"]
    values = [
        (cat, kind.lower(), *(None if pd.isna(v) else v for v in ids))
        for cat, kind, *ids in plays[cols].astype(object).itertuples(index=False, name=None)
    ]
    periods = plays.period.to_numpy()
    seconds = plays.game_seconds.to_numpy()
    points = plays.score_value.to_numpy()
    home = plays.home.to_numpy(dtype=object)

    stint_of = np.zeros(len(plays), dtype=np.int32)
    stints: list[list] = []
    on = {True: [], False: []}

    def open_stint(period, at, guessed):
        if stints:
            stints[-1][4] = max(at, stints[-1][3])
        stints.append(
            [game_id, len(stints), period, at, np.nan, 0.0,
             sorted(on[True]), sorted(on[False]), 0, 0, guessed]
        )  # fmt: skip

    for period in sorted({int(p) for p in periods}):
        idx = np.flatnonzero(periods == period)
        found, checked_in = period_starters([values[i] for i in idx], side_of)
        guessed = False
        for side in (True, False):
            if period == periods.min() and len(box_starters[side]) == TEAM_SIZE:
                on[side] = list(box_starters[side])
            else:
                on[side], g = choose_five(found[side], on[side], checked_in, roster[side], minutes)
                guessed |= g
        # A stint starts when the period does, or at the clock time of a substitution,
        # not at the next logged play: the new five are already playing by then.
        pending = period_end(period - 1)
        for i in idx:
            cat, _, who, _, _, _, out = values[i]
            if cat == "substitution":
                if pending is None:
                    pending = float(seconds[i])
                side = side_of.get(who, side_of.get(out))
                if side is not None:
                    if out in on[side]:
                        on[side].remove(out)
                    if who is not None and who not in on[side]:
                        on[side].append(who)
                stint_of[i] = max(len(stints) - 1, 0)
                continue
            if pending is not None:
                open_stint(period, pending, guessed)
                pending, guessed = None, False
            stint_of[i] = len(stints) - 1
            if points[i] and not pd.isna(home[i]):
                stints[-1][8 if home[i] else 9] += int(points[i])
        if stints:
            # The All-Star game's clock is not a real clock, hence the max.
            stints[-1][4] = max(period_end(period), stints[-1][3])
    for s in stints:
        s[5] = s[4] - s[3]
    return stint_of, stints


def build(plays: pd.DataFrame, box: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """All games -> (stint number for every play, the stints table)."""
    box_by_game = dict(tuple(box.groupby("espn_game_id")))
    numbers = pd.Series(0, index=plays.index, dtype="int32")
    rows = []
    for game_id, game in plays.groupby("espn_game_id", observed=True, sort=False):
        if game_id not in box_by_game:
            continue
        stint_of, stints = game_stints(game_id, game, box_by_game[game_id])
        numbers.loc[game.index] = stint_of
        rows += stints
    return numbers, pd.DataFrame(rows, columns=STINT_COLUMNS)


def player_seconds(stints: pd.DataFrame) -> pd.DataFrame:
    """Seconds on the floor for every player in every game."""
    parts = []
    for col in ("home_players", "away_players"):
        long = stints[["espn_game_id", "seconds", col]].explode(col)
        parts.append(long.rename(columns={col: "espn_player_id"}))
    both = pd.concat(parts).dropna(subset=["espn_player_id"])
    return both.groupby(["espn_game_id", "espn_player_id"], as_index=False).seconds.sum()


def check(stints: pd.DataFrame, box: pd.DataFrame) -> list[str]:
    """How well the stints reproduce five-a-side and each player's box-score minutes."""
    five = (stints.home_players.str.len() == TEAM_SIZE) & (
        stints.away_players.str.len() == TEAM_SIZE
    )
    time = stints.seconds.sum()
    lines = [
        f"stints: {len(stints):,} in {stints.espn_game_id.nunique():,} games",
        f"  five a side in {five.mean():.1%} of stints ({stints.seconds[five].sum() / time:.1%}"
        " of game time)",
        f"  a period start needed a guess in {stints.guessed.sum():,} stints",
    ]
    played = box[~box.did_not_play & box.espn_game_id.isin(stints.espn_game_id.unique())]
    both = played.merge(player_seconds(stints), on=["espn_game_id", "espn_player_id"], how="left")
    miss = (both.seconds.fillna(0) / 60 - both.minutes).abs()
    lines.append(f"player-games checked against box-score minutes: {len(both):,}")
    lines.append(
        f"  within 1 minute {(miss <= 1).mean():.1%}, within 2 {(miss <= 2).mean():.1%},"
        f" off by 5 or more {(miss >= 5).mean():.2%}; average miss {miss.mean():.2f} minutes"
    )
    return lines
