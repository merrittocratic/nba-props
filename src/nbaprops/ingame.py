"""Entry point: python -m nbaprops.ingame [--tidy-dir data/tidy_long]

The in-game dataset a sequence model will learn from: one row per player per game per
checkpoint, for every player with box-score minutes. Writes <tidy-dir>/ingame_checkpoints.parquet
and prints a reconciliation check. Built on plays.parquet and stints.parquet (nbaprops.plays
already handles the ESPN quirks); no model is fitted here.

Expectation (written 2026-12-02, before the first real build): so-far plus rest-of-game
reconciles to the box score for 99%+ of player-games per season for points, rebounds,
assists and threes, and for minutes within 0.5; minutes a little lower in 2018-19 and
2019-20, where about 1.5% of stints are not five a side. This is data reconciliation, not
model scoring, so it runs on every season.

Observed (first real build): counting stats reconcile at 99%+ in every season except
rebounds, 98.41% in 2018-19 and 99.09-99.30% after, and minutes within 0.5, 98.28-99.25%.
Both are inherited from plays.parquet and stints.parquet, not from this module: the totals
here equal nbaprops.plays.player_totals exactly, team rebounds (no player) are excluded, and
stints are clipped correctly. Team minutes so far add to 5 x checkpoint in 95.7% of
team-checkpoints in 2018-19, 96.6% in 2019-20 and 98.6-99.2% after (stints not five a side).
Personal fouls leave out technical fouls (the box score does too). From 2025-26 missed
end-of-period heaves are dropped from the shooter's fga/fg3a, as plays.check does.

Rows to know about: (a) player-games with box minutes 0 but did_not_play False (about 887,
played under 30 seconds) are left out by the minutes > 0 filter; (b) game 401838140 has
period-2 clocks above 12:00 (game_seconds negative), so its rows are junk; (c) preseason
and season_type 5 games are in the table, filter on season_type; (d) team_score is summed
score_value, which differs from the feed's running score by 1-2 points in 1.0-1.5% of games at
a checkpoint, and by 4 to 57 points in about 10 games, mostly preseason; (e) 66 player-games
have box minutes but no stint time, and 74 team-checkpoints have nobody on_floor and 643
have four.

Baseline the dataset is judged against later (catalog D8: straight-line model of points in
the rest of the game on usual, points so far, minutes so far): average miss of final points
5.41 before the game, 4.60 after one quarter, 3.68 at half-time, 2.63 after three quarters.

Checkpoints: CHECKPOINT_MINUTES of game time, every 6 minutes through 42 (ends of quarters
1-3 are 12, 24, 36; the others are mid-quarter). None inside overtime; overtime is in the
rest-of-game columns.

Boundary rule: a play counts as "so far" when its period is <= ceil(checkpoint / 720) AND
its game_seconds is <= the checkpoint. For a quarter-end checkpoint every play of that period
(free throws at 0.0, end-of-period events, late-logged corrections) is so far. A play
stamped at the first instant of the next period shares the horn's game_seconds (period 2 at
12:00 is 720), so the clock alone would pull it in; the period condition keeps it out
(technical free throws, fouls, a few rebounds, turnovers and shots, 419 plays in the data).
For mid-quarter checkpoints the period condition changes nothing. A play exactly at the
checkpoint clock in the checkpoint period counts as so far.
Stint time is cut the same way: seconds of each stint inside [0, checkpoint].
on_floor means the stint covering the checkpoint has him in it (start < checkpoint <= end).

Columns: keys; checkpoint (game minutes) and checkpoint_seconds; started; on_floor;
team_score, opp_score, margin (his team's side); features so far (min, pts, reb, oreb,
dreb, ast, fg3m, fg3a, fgm, fga, ftm, fta, tov, pf, stl, blk), since the previous checkpoint
(last_*); targets rest_* (same stats after the checkpoint, overtime included) and final_*
(box-score totals, final_margin). Only the so-far, last_ and team columns are features.
Team fouls are not included.

    uv run --group model python -m nbaprops.ingame --tidy-dir data/tidy_long
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CHECKPOINT_MINUTES = [6, 12, 18, 24, 30, 36, 42]
STATS = ["pts", "reb", "oreb", "dreb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta",
         "tov", "pf", "stl", "blk"]  # fmt: skip
RECENT = ["min", "pts", "reb", "ast", "fg3m", "fga", "fta", "tov", "pf"]
KEYS = ["espn_game_id", "espn_player_id"]
PERIOD_SECONDS = 720
HEAVE_RULE_SEASON = 2026  # as nbaprops.plays: ESPN season label for 2025-26
CHECKED = STATS


def player_events(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per (play, player credited): game, player, period, game_seconds, STATS columns."""
    gid = plays.espn_game_id.astype(str)
    cat = plays.category.astype(str)
    typ = plays.type.astype(str)
    made = plays.made.fillna(False).astype(bool)
    shot, ft = cat == "shot", cat == "free_throw"
    three = (plays.points_attempted == 3).fillna(False).astype(bool)
    own = pd.DataFrame(
        {
            "espn_game_id": gid,
            "espn_player_id": plays.player_id.astype("string"),
            "period": plays.period.astype(int),
            "gs": plays.game_seconds.astype(float),
            "pts": plays.score_value.where(shot | ft, 0).fillna(0).astype(int),
            "reb": (cat == "rebound").astype(int),
            "oreb": ((cat == "rebound") & (typ == "Offensive Rebound")).astype(int),
            "dreb": ((cat == "rebound") & (typ == "Defensive Rebound")).astype(int),
            "fg3m": (shot & made & three).astype(int),
            "fg3a": (shot & three).astype(int),
            "fgm": (shot & made).astype(int),
            "fga": shot.astype(int),
            "ftm": (ft & made).astype(int),
            "fta": ft.astype(int),
            "tov": (cat == "turnover").astype(int),
            "pf": ((cat == "foul") & ~typ.str.contains("Technical")).astype(int),
        }
    ).dropna(subset=["espn_player_id"])
    parts = [own]
    for col, stat in (("assist_id", "ast"), ("steal_id", "stl"), ("block_id", "blk")):
        mask = plays[col].notna()
        part = pd.DataFrame(
            {
                "espn_game_id": gid[mask],
                "espn_player_id": plays.loc[mask, col].astype("string"),
                "period": plays.loc[mask, "period"].astype(int),
                "gs": plays.loc[mask, "game_seconds"].astype(float),
                stat: 1,
            }
        )
        parts.append(part)
    ev = pd.concat(parts, ignore_index=True)
    ev[STATS] = ev[STATS].fillna(0).astype(np.int32)
    return ev


def score_events(plays: pd.DataFrame) -> pd.DataFrame:
    """Points scored per play by home side: game, period, gs, home_pts, away_pts."""
    scoring = plays.category.astype(str).isin(["shot", "free_throw"]) & plays.home.notna()
    p = plays[scoring]
    pts = p.score_value.fillna(0).astype(int)
    home = p.home.astype(bool)
    return pd.DataFrame(
        {
            "espn_game_id": p.espn_game_id.astype(str),
            "period": p.period.astype(int),
            "gs": p.game_seconds.astype(float),
            "home_pts": pts.where(home, 0),
            "away_pts": pts.where(~home, 0),
        }
    )


def stint_players(stints: pd.DataFrame) -> pd.DataFrame:
    """One row per player per stint: game, player, start_seconds, end_seconds."""
    parts = []
    for col in ("home_players", "away_players"):
        long = stints[["espn_game_id", "start_seconds", "end_seconds", col]].explode(col)
        parts.append(long.rename(columns={col: "espn_player_id"}))
    out = pd.concat(parts, ignore_index=True).dropna(subset=["espn_player_id"])
    out["espn_game_id"] = out.espn_game_id.astype(str)
    out["espn_player_id"] = out.espn_player_id.astype(str)
    return out


def cut_period(cut: float) -> int:
    """The period a cut (game seconds) falls in: a period's last second is its own. Regulation
    periods are 720 s, overtimes 300 s (the same as ceil(cut / 720) for every cut up to 2880,
    which is all the checkpoints and the stored builds use)."""
    if cut <= 4 * PERIOD_SECONDS:
        return int(np.ceil(cut / PERIOD_SECONDS))
    return 4 + int(np.ceil((cut - 4 * PERIOD_SECONDS) / 300.0))


def upto(frame: pd.DataFrame, cut: float) -> pd.DataFrame:
    """Events at or before the checkpoint: period <= its period and gs <= cut."""
    return frame[(frame.period <= cut_period(cut)) & (frame.gs <= cut)]


def so_far(frame: pd.DataFrame, cols: list[str], cut: float) -> pd.DataFrame:
    """Sum of cols over events up to the checkpoint, by game and player (the boundary rule)."""
    return upto(frame, cut).groupby(KEYS)[cols].sum()


def minutes_so_far(sp: pd.DataFrame, cut: float) -> pd.Series:
    """Minutes on the floor inside [0, cut], from stints."""
    inside = (np.minimum(sp.end_seconds, cut) - sp.start_seconds).clip(lower=0)
    return (inside / 60).groupby([sp.espn_game_id, sp.espn_player_id]).sum()


def on_floor_at(sp: pd.DataFrame, cut: float) -> pd.Series:
    """True for players whose stint covers the checkpoint (start < cut <= end)."""
    cover = sp[(sp.start_seconds < cut) & (sp.end_seconds >= cut)]
    return pd.Series(True, index=pd.MultiIndex.from_frame(cover[KEYS])).groupby(level=[0, 1]).any()


def build(
    plays: pd.DataFrame,
    stints: pd.DataFrame,
    box: pd.DataFrame,
    games: pd.DataFrame,
    checkpoints: list[int] = CHECKPOINT_MINUTES,
) -> pd.DataFrame:
    """The checkpoint table (see the module docstring)."""
    box = box.assign(
        espn_game_id=box.espn_game_id.astype(str), espn_player_id=box.espn_player_id.astype(str)
    )
    games = games.assign(espn_game_id=games.espn_game_id.astype(str))
    ids = set(plays.espn_game_id.astype(str))
    base = box[(~box.did_not_play) & (box.minutes > 0) & box.espn_game_id.isin(ids)].copy()
    g = games.set_index("espn_game_id")
    base["opponent"] = np.where(
        base.home, base.espn_game_id.map(g.away_team), base.espn_game_id.map(g.home_team)
    )
    for c in ("season", "season_type", "tip_utc"):
        base[c] = base.espn_game_id.map(g[c])
    final_home = base.espn_game_id.map(g.home_score)
    final_away = base.espn_game_id.map(g.away_score)
    base["final_margin"] = np.where(base.home, final_home - final_away, final_away - final_home)
    base = base.set_index(KEYS, drop=False)

    season = plays.espn_game_id.astype(str).map(g.season)
    heave = (
        plays.type.astype(str).str.contains("Heave")
        & ~plays.made.fillna(False).astype(bool)
        & (season >= HEAVE_RULE_SEASON)
    )
    ev = player_events(plays[~heave])
    total = ev.groupby(KEYS)[STATS].sum()
    se = score_events(plays)
    sp = stint_players(stints)
    stint_total = sp.assign(m=(sp.end_seconds - sp.start_seconds) / 60)
    stint_total = stint_total.groupby(["espn_game_id", "espn_player_id"]).m.sum()
    stint_total.index.names = KEYS

    frames, prev = [], None
    for minutes in checkpoints:
        cut = minutes * 60.0
        cur = so_far(ev, STATS, cut).reindex(base.index).fillna(0)
        cur["min"] = minutes_so_far(sp, cut).rename_axis(KEYS).reindex(base.index).fillna(0)
        f = base[["espn_game_id", "espn_player_id", "player_key", "player_name", "team",
                  "opponent", "home", "season", "season_type", "tip_utc"]].copy()  # fmt: skip
        f["checkpoint"] = minutes
        f["checkpoint_seconds"] = cut
        f["started"] = base.starter.astype(bool)
        f["on_floor"] = on_floor_at(sp, cut).reindex(base.index).fillna(False).astype(bool)
        sc = upto(se, cut).groupby("espn_game_id")[["home_pts", "away_pts"]].sum()
        h = base.espn_game_id.map(sc.home_pts).fillna(0)
        a = base.espn_game_id.map(sc.away_pts).fillna(0)
        f["team_score"] = np.where(base.home, h, a).astype(int)
        f["opp_score"] = np.where(base.home, a, h).astype(int)
        f["margin"] = f.team_score - f.opp_score
        for s in ["min", *STATS]:
            f[s] = cur[s]
        for s in RECENT:
            f[f"last_{s}"] = cur[s] - (prev[s] if prev is not None else 0)
        for s in STATS:
            f[f"rest_{s}"] = (total[s].reindex(base.index).fillna(0) - cur[s]).astype(int)
            f[s] = f[s].astype(int)
        f["rest_min"] = stint_total.reindex(base.index).fillna(0) - cur["min"]
        for s in STATS:
            f[f"final_{s}"] = base[s].astype(int)
        f["final_min"] = base.minutes
        f["final_margin"] = base.final_margin
        frames.append(f)
        prev = cur
    out = pd.concat(frames, ignore_index=True)
    out["min"] = out["min"].astype("float32")
    return out.sort_values([*KEYS, "checkpoint"]).reset_index(drop=True)


def check(table: pd.DataFrame) -> list[str]:
    """Share of player-games where so far plus rest equals the box score, by season."""
    half = table[table.checkpoint == 24]
    rows = {}
    for stat in CHECKED:
        rows[stat] = (
            (half[stat] + half[f"rest_{stat}"] == half[f"final_{stat}"]).groupby(half.season).mean()
        )
    rows["min(0.5)"] = (
        (((half["min"] + half.rest_min) - half.final_min).abs() <= 0.5).groupby(half.season).mean()
    )
    res = pd.DataFrame(rows)
    res.insert(0, "player_games", half.groupby("season").size())
    lines = ["reconciliation: so far + rest = box score, share of player-games (checkpoint 24)"]
    lines += res.to_string(float_format=lambda v: f"{v:.2%}").splitlines()
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nbaprops.ingame", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    args = p.parse_args(argv)
    d = args.tidy_dir
    plays = pd.read_parquet(d / "plays.parquet")
    stints = pd.read_parquet(d / "stints.parquet")
    box = pd.read_parquet(d / "box_scores.parquet")
    games = pd.read_parquet(d / "games.parquet")
    table = build(plays, stints, box, games)
    out = d / "ingame_checkpoints.parquet"
    table.to_parquet(out, index=False)
    print(f"{len(table):,} rows, {table.espn_game_id.nunique():,} games, written to {out}")
    for line in check(table):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
