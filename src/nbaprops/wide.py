"""Wide feature table for the stat model: one row per player per game he played.

    uv run --group model python -m nbaprops.wide            # default --tidy-dir data/tidy_mini

Writes <tidy-dir>/features_wide.parquet, <tidy-dir>/features_wide_dictionary.parquet
(name, group, meaning for every feature) and docs/feature_dictionary.md.

The targets are what the player did: minutes, pts, reb, ast, fg3m. Nothing here uses a
player-prop line. Preseason and exhibition games are left out altogether, both as rows
and as history.

Every feature is built from games BEFORE the one in the row ("prior" below), with three
groups that are known shortly before tip-off and are kept apart so a model can be run
with or without them:

    availability   who is out tonight and whether the player starts. Announced on the
                   inactive list and with the starting lineups; read here from
                   tonight's box score.
    teammates out  what the player has done before without the teammates who are out
                   tonight (nbaprops.pairs). Same source for who is out.
    game market    the closing game total and point spread (not a player prop).

Feature groups: form, rates, role, shots, on floor, team, opponent, availability,
teammates out, context, game market, game flow (nbaprops.gamefeatures: lineup stability,
garbage time, pace, fouls, scoring by quarter; its late features sit in availability).
Windows are counted in the player's (or team's) own games played.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gamefeatures, pairs
from nbaprops.rolling import prior, ratio

TARGETS = ["minutes", "pts", "reb", "ast", "fg3m"]
BOX = ["minutes", "pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "oreb", "dreb",
       "stl", "blk", "tov", "pf", "plus_minus"]  # fmt: skip
PER36 = ["pts", "reb", "ast", "fg3m", "fg3a", "fga", "fta", "oreb", "dreb", "stl", "blk", "tov",
         "pf"]  # fmt: skip
WINDOWS = [3, 5, 10, 20]
RATE_WINDOWS = [5, 10, 20]
TEAM_WINDOWS = [5, 10, 20]
PLAYER, TEAM = ["espn_player_id"], ["team"]
REAL_TEAM_GAMES = 100  # a club with fewer games in the data is an exhibition side
SEASON_PHASES = (2, 3, 5)  # regular season, playoffs, play-in
EXTRA_HALF_LIVES = [2, 10, 20]  # next to the original 5; EDA catalog B11
RATE_HALF_LIVES = [5, 15]
STAR_MINUTES, STAR_POINTS, REGULAR_MINUTES, MID_MINUTES = 30, 18, 24, 14  # tiers, B11
ELEVATED_JUMP = 6  # minutes
ROTATION_MINUTES = 10  # a teammate averaging at least this is "in the rotation"
LOOKBACK_GAMES = pairs.LOOKBACK_GAMES  # a teammate who played in one of the last 5 is expected
RIM, SHORT = 4, 14  # feet
ZONES = ["rim", "short", "mid", "corner3", "above3"]
ONFLOOR = ["fga", "fgm", "fta", "tov", "oreb", "dreb", "pts"]


class Dictionary:
    """Collects one line per feature: its name, group and plain-English meaning."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, frame, name: str, values, group: str, meaning: str) -> None:
        frame[name] = values
        self.rows.append({"name": name, "group": group, "meaning": meaning})

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def window_name(window) -> str:
    return "season" if window == "season" else f"{window}"


def window_words(window, unit: str = "his") -> str:
    if window == "season":
        return f"{unit} earlier games this season"
    return f"{unit} previous {window} games"


# --------------------------------------------------------------------------- inputs


def load(tidy: Path):
    games = pd.read_parquet(tidy / "games.parquet")
    box = pd.read_parquet(tidy / "box_scores.parquet")
    plays = pd.read_parquet(tidy / "plays.parquet") if (tidy / "plays.parquet").exists() else None
    stints = (
        pd.read_parquet(tidy / "stints.parquet") if (tidy / "stints.parquet").exists() else None
    )
    lines = None
    if (tidy / "game_lines.parquet").exists():
        cols = ["kind", "espn_game_id", "snapshot_ts", "home_spread", "total"]
        lines = pd.read_parquet(tidy / "game_lines.parquet", columns=cols)
    return prepare(games, box, plays, stints, lines)


def prepare(games, box, plays, stints, lines):
    """The tables as build() takes them: regular season, play-in and playoffs between real
    clubs only. Shared by load() and nbaprops.refresh (which holds the tables in memory)."""
    counts = pd.concat([games.home_team, games.away_team]).value_counts()
    real = set(counts[counts >= REAL_TEAM_GAMES].index)
    games = games[
        games.season_type.isin(SEASON_PHASES)
        & games.home_team.isin(real)
        & games.away_team.isin(real)
    ].copy()
    games["post"] = (games.season_type != 2).astype(int)
    box = box[box.espn_game_id.isin(games.espn_game_id)]
    return games, box, plays, stints, lines


def team_games(
    games: pd.DataFrame, box: pd.DataFrame, future: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per team per game: its own totals, the opponent's, and possessions.

    `future` (nbaprops.upcoming) is a games table of scheduled games, which must also be in
    `games`. Each gets two placeholder rows with blank totals, so the rolling team figures
    can be read off at them (they only ever see earlier rows).
    """
    played = box[~box.did_not_play]
    sums = ["pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "oreb", "dreb",
            "stl", "blk", "tov", "pf"]  # fmt: skip
    tg = played.groupby(["espn_game_id", "team"], as_index=False)[sums].sum()
    # ESPN has no box-score numbers for the six 2021 play-in games (every stat blank).
    # Left in, they count as games with zero possessions and drag the pace averages down.
    tg = tg[tg.fga > 0]
    tg["poss"] = tg.fga + 0.44 * tg.fta - tg.oreb + tg.tov
    if future is not None:
        rows = [
            {"espn_game_id": g.espn_game_id, "team": t}
            for g in future.itertuples()
            for t in (g.home_team, g.away_team)
        ]
        tg = pd.concat([tg, pd.DataFrame(rows)], ignore_index=True)
    other = tg.rename(columns={c: f"opp_{c}" for c in [*sums, "poss"]})
    other = other.rename(columns={"team": "opponent"})
    tg = tg.merge(other, on="espn_game_id")
    tg = tg[tg.team != tg.opponent]
    info = games[["espn_game_id", "tip_utc", "season", "season_type", "post", "home_team"]]
    tg = tg.merge(info, on="espn_game_id")
    tg["home"] = (tg.team == tg.home_team).astype(int)
    tg["pace"] = (tg.poss + tg.opp_poss) / 2
    tg = tg.sort_values(["team", "tip_utc"], kind="stable").reset_index(drop=True)
    tg["team_game_no"] = tg.groupby("team").cumcount()
    tg["team_season_game_no"] = tg.groupby(["team", "season"]).cumcount()
    days = tg.groupby("team").tip_utc.diff().dt.total_seconds() / 86400
    tg["team_rest_days"] = days.clip(upper=10)
    return tg.drop(columns="home_team")


def shot_counts(plays: pd.DataFrame) -> pd.DataFrame:
    """Per shot: which zone it came from, as indicator columns."""
    s = plays[plays.category == "shot"].copy()
    three = s.points_attempted == 3
    dist = s.shot_distance.astype(float)
    corner = three & (s.y.astype(float) <= 8)
    s["rim"] = (~three & (dist < RIM)).astype(int)
    s["short"] = (~three & (dist >= RIM) & (dist < SHORT)).astype(int)
    s["mid"] = (~three & (dist >= SHORT)).astype(int)
    s["corner3"] = corner.astype(int)
    s["above3"] = (three & ~corner).astype(int)
    made = s.made.fillna(False).astype(bool)
    s["made_fg"] = made.astype(int)
    s["rim_made"] = (made & (s.rim == 1)).astype(int)
    s["assisted"] = (made & s.assist_id.notna()).astype(int)
    s["dist_sum"] = dist.fillna(0)
    s["shots"] = 1
    return s


SHOT_COLS = [*ZONES, "made_fg", "rim_made", "assisted", "dist_sum", "shots"]


def on_floor_games(plays: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Per player per game: what his team and the opponent did while he was on the floor."""
    p = plays[plays.home.notna()]
    made = p.made.fillna(False).astype(bool)
    events = pd.DataFrame(
        {
            "espn_game_id": p.espn_game_id.astype(str),
            "stint": p.stint,
            "home": p.home.astype(bool),
            "fga": (p.category == "shot").astype(int),
            "fgm": ((p.category == "shot") & made).astype(int),
            "fta": (p.category == "free_throw").astype(int),
            "tov": (p.category == "turnover").astype(int),
            "oreb": (p.type.astype(str) == "Offensive Rebound").astype(int),
            "dreb": (p.type.astype(str) == "Defensive Rebound").astype(int),
            "pts": p.score_value.where(p.category.isin(["shot", "free_throw"]), 0),
        }
    )
    by = events.groupby(["espn_game_id", "stint", "home"])[ONFLOOR].sum().unstack("home")
    by = by.reindex(columns=pd.MultiIndex.from_product([ONFLOOR, [True, False]]), fill_value=0)
    by = by.fillna(0)
    by.columns = [f"{'h' if side else 'a'}_{c}" for c, side in by.columns]
    st = stints.merge(by.reset_index(), on=["espn_game_id", "stint"], how="left").fillna(
        {c: 0 for c in by.columns}
    )
    parts = []
    for col, own, other in (("home_players", "h", "a"), ("away_players", "a", "h")):
        keep = ["espn_game_id", "seconds", col]
        side = st[[*keep, *[f"{own}_{c}" for c in ONFLOOR], *[f"{other}_{c}" for c in ONFLOOR]]]
        side = side.rename(
            columns={f"{own}_{c}": f"on_team_{c}" for c in ONFLOOR}
            | {f"{other}_{c}": f"on_opp_{c}" for c in ONFLOOR}
            | {col: "espn_player_id", "seconds": "on_seconds"}
        )
        side["on_stints"] = (side.on_seconds > 0).astype(int)
        parts.append(side.explode("espn_player_id"))
    long = pd.concat(parts).dropna(subset=["espn_player_id"])
    num = [c for c in long.columns if c.startswith("on_")]
    long[num] = long[num].astype(float)
    return long.groupby(["espn_game_id", "espn_player_id"], as_index=False)[num].sum()


# --------------------------------------------------------------------------- features


def form_features(p: pd.DataFrame, f: dict, doc: Dictionary) -> None:
    """Averages of the player's own box-score stats over earlier games."""
    for w in WINDOWS:
        avg = prior(p, PLAYER, BOX, w, min_periods=min(w, 2))
        for c in BOX:
            doc.add(f, f"{c}_avg{w}", avg[c], "form", f"Average {c} over {window_words(w)}")
    season = prior(p, ["espn_player_id", "season"], BOX)
    career = prior(p, PLAYER, BOX)
    ewm = prior(p, PLAYER, BOX, halflife=5)
    last = prior(p, PLAYER, BOX, 1)
    sd = prior(p, PLAYER, BOX, 10, "std", min_periods=4)
    hi = prior(p, PLAYER, BOX, 10, "max", min_periods=4)
    for c in BOX:
        doc.add(f, f"{c}_season", season[c], "form", f"Average {c} over {window_words('season')}")
        doc.add(f, f"{c}_career", career[c], "form", f"Average {c} over all his earlier games")
        doc.add(f, f"{c}_ewm", ewm[c], "form",
                f"Average {c} over earlier games, recent ones weighted more")  # fmt: skip
        doc.add(f, f"{c}_last", last[c], "form", f"{c} in his previous game")
        doc.add(f, f"{c}_sd10", sd[c], "form", f"Standard deviation of {c}, {window_words(10)}")
        doc.add(f, f"{c}_max10", hi[c], "form", f"Highest {c} in {window_words(10)}")
    for h in EXTRA_HALF_LIVES:
        faded = prior(p, PLAYER, BOX, halflife=h)
        for c in BOX:
            doc.add(f, f"{c}_ewm{h}", faded[c], "form",
                    f"Average {c} over earlier games, a game {h} back counting half as much as"
                    " the latest")  # fmt: skip
    for c in ("pts", "minutes", "fga", "reb", "ast", "fg3a"):
        doc.add(f, f"{c}_trend_3v10", f[f"{c}_avg3"] - f[f"{c}_avg10"], "form",
                f"Average {c} over his previous 3 games minus his previous 10")  # fmt: skip
        doc.add(f, f"{c}_trend_5v20", f[f"{c}_avg5"] - f[f"{c}_avg20"], "form",
                f"Average {c} over his previous 5 games minus his previous 20")  # fmt: skip
        doc.add(f, f"{c}_vs_season", f[f"{c}_avg10"] - f[f"{c}_season"], "form",
                f"Average {c} over his previous 10 games minus his season average")  # fmt: skip
    prev_season = (
        p.groupby(["espn_player_id", "season"])[["minutes", "pts", "reb", "ast", "fg3m"]]
        .mean()
        .reset_index()
    )
    prev_season["season"] += 1
    merged = p[["espn_player_id", "season"]].merge(
        prev_season, on=["espn_player_id", "season"], how="left"
    )
    for c in ("minutes", "pts", "reb", "ast", "fg3m"):
        doc.add(f, f"{c}_prev_season", merged[c].to_numpy(), "form",
                f"His average {c} last season (blank if he has none in the data)")  # fmt: skip


def rate_features(p: pd.DataFrame, f: dict, doc: Dictionary) -> None:
    """Per-36-minute rates and shooting efficiency from sums over earlier games."""
    cols = [*PER36, "minutes", "fgm", "ftm"]
    spans = [(w, prior(p, PLAYER, cols, w, "sum", min_periods=2)) for w in RATE_WINDOWS]
    spans.append(("season", prior(p, ["espn_player_id", "season"], cols, how="sum")))
    spans.append(("career", prior(p, PLAYER, cols, how="sum")))
    for w, s in spans:
        tag = w if isinstance(w, str) else f"{w}"
        words = "all his earlier games" if w == "career" else window_words(w)
        for c in PER36:
            doc.add(f, f"{c}_per36_{tag}", ratio(s[c], s.minutes, 10) * 36, "rates",
                    f"{c} per 36 minutes over {words}")  # fmt: skip
        shots = s.fga + 0.44 * s.fta
        doc.add(f, f"ts_{tag}", ratio(s.pts, 2 * shots, 5), "rates",
                f"True shooting (points per 2 scoring attempts) over {words}")  # fmt: skip
        doc.add(f, f"efg_{tag}", ratio(s.fgm + 0.5 * s.fg3m, s.fga, 5), "rates",
                f"Effective field-goal percentage over {words}")  # fmt: skip
        doc.add(f, f"fg3_pct_{tag}", ratio(s.fg3m, s.fg3a, 5), "rates",
                f"Three-point percentage over {words}")  # fmt: skip
        doc.add(f, f"ft_pct_{tag}", ratio(s.ftm, s.fta, 5), "rates",
                f"Free-throw percentage over {words}")  # fmt: skip
        doc.add(f, f"three_share_{tag}", ratio(s.fg3a, s.fga, 5), "rates",
                f"Share of his shots that were threes over {words}")  # fmt: skip
        doc.add(f, f"ft_rate_{tag}", ratio(s.fta, s.fga, 5), "rates",
                f"Free-throw attempts per shot over {words}")  # fmt: skip
        doc.add(f, f"ast_per_tov_{tag}", ratio(s.ast, s.tov, 2), "rates",
                f"Assists per turnover over {words}")  # fmt: skip


def faded_rate_features(p: pd.DataFrame, f: dict, doc: Dictionary) -> None:
    """Per-36 rates from recency-weighted sums (EDA catalog B11: rates fade slowly)."""
    for h in RATE_HALF_LIVES:
        s = prior(p, PLAYER, [*PER36, "minutes"], halflife=h, min_periods=2)
        for c in PER36:
            doc.add(f, f"{c}_per36_ewm{h}", ratio(s[c], s.minutes, 2) * 36, "rates",
                    f"{c} per 36 minutes over earlier games, a game {h} back counting half as"
                    " much as the latest")  # fmt: skip


def role_features(p: pd.DataFrame, f: dict, doc: Dictionary) -> None:
    """Starting, availability, rest and experience."""
    recent = prior(p, PLAYER, ["minutes", "pts"], 20, min_periods=10)
    star = (recent.minutes >= STAR_MINUTES) & (recent.pts >= STAR_POINTS)
    tier = np.select(
        [star, recent.minutes >= REGULAR_MINUTES, recent.minutes >= MID_MINUTES,
         recent.minutes.notna()],
        [3.0, 2.0, 1.0, 0.0],
        default=np.nan,
    )  # fmt: skip
    doc.add(f, "tier", tier, "role",
            f"Tier from his previous 20 games: 3 = star ({STAR_MINUTES}+ minutes and"
            f" {STAR_POINTS}+ points a game), 2 = regular ({REGULAR_MINUTES}+ minutes), 1 ="
            f" mid-level ({MID_MINUTES}+ minutes), 0 = bench")  # fmt: skip
    last3 = prior(p, PLAYER, ["minutes"], 3, min_periods=3).minutes
    before = p.groupby("espn_player_id", sort=False).minutes.transform(
        lambda m: m.shift(4).rolling(20, min_periods=10).mean()
    )
    doc.add(f, "minutes_jump_3v20", last3 - before, "role",
            "Average minutes, his previous 3 games minus the 20 games before those")  # fmt: skip
    elevated = ((last3 - before >= ELEVATED_JUMP) & (before < REGULAR_MINUTES)).astype(float)
    doc.add(f, "elevated", elevated.where((last3 - before).notna()), "role",
            f"Elevated role player (1 or 0): that jump is {ELEVATED_JUMP}+ minutes and the"
            f" earlier 20-game average is under {REGULAR_MINUTES}")  # fmt: skip
    start = p.assign(started=p.starter.astype(float))
    doc.add(f, "started_last", prior(start, PLAYER, ["started"], 1).started, "role",
            "Started his previous game (1 or 0)")  # fmt: skip
    for w in (5, 10, 20):
        doc.add(f, f"start_share_{w}", prior(start, PLAYER, ["started"], w).started, "role",
                f"Share of {window_words(w)} he started")  # fmt: skip
    days = p.groupby("espn_player_id").tip_utc.diff().dt.total_seconds() / 86400
    doc.add(f, "rest_days", days.clip(upper=30), "role",
            "Days since his previous game (capped at 30)")  # fmt: skip
    doc.add(f, "back_to_back", (days < 1.5).astype(float), "role",
            "Played yesterday (under 1.5 days since his previous game)")  # fmt: skip
    doc.add(f, "long_layoff", (days > 10).astype(float), "role",
            "More than 10 days since his previous game")  # fmt: skip
    stamp = (p.tip_utc - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds() / 86400
    for span in (7, 14):
        count = np.zeros(len(p))
        for _, idx in p.groupby("espn_player_id", sort=False).indices.items():
            t = stamp.to_numpy()[idx]
            count[idx] = np.arange(len(t)) - np.searchsorted(t, t - span, side="left")
        doc.add(f, f"games_last_{span}d", count, "role",
                f"Games he played in the {span} days before this one")  # fmt: skip
    doc.add(f, "games_career", p.groupby("espn_player_id").cumcount(), "role",
            "His earlier games in the data")  # fmt: skip
    doc.add(f, "games_season", p.groupby(["espn_player_id", "season"]).cumcount(), "role",
            "His earlier games this season")  # fmt: skip
    doc.add(f, "games_with_team", p.groupby(["espn_player_id", "team"]).cumcount(), "role",
            "His earlier games for this team")  # fmt: skip
    prev_no = p.groupby(["espn_player_id", "team"]).team_game_no.shift(1)
    missed = (p.team_game_no - prev_no - 1).clip(upper=20)
    doc.add(f, "team_games_missed", missed, "role",
            "Team games he sat out since he last played for it (capped at 20)")  # fmt: skip
    lo = prior(p, PLAYER, ["minutes"], 10, "min", min_periods=4).minutes
    doc.add(f, "minutes_min10", lo, "role", f"Fewest minutes in {window_words(10)}")
    share = p.assign(share=p.minutes / 240.0)
    for w in (5, 20):
        doc.add(f, f"minutes_share_{w}", prior(share, PLAYER, ["share"], w).share, "role",
                f"Share of the team's 240 minutes he played, {window_words(w)}")  # fmt: skip
    fouls = p.assign(trouble=(p.pf >= 5).astype(float))
    doc.add(f, "foul_trouble_20", prior(fouls, PLAYER, ["trouble"], 20).trouble, "role",
            f"Share of {window_words(20)} with 5 or more fouls")  # fmt: skip


def shot_features(p: pd.DataFrame, f: dict, doc: Dictionary) -> None:
    """Where his shots come from (needs the plays table)."""
    for w in (10, 20, "season"):
        keys = ["espn_player_id", "season"] if w == "season" else PLAYER
        s = prior(p, keys, SHOT_COLS, None if w == "season" else w, "sum", min_periods=1)
        tag, words = window_name(w), window_words(w)
        for z in ZONES:
            doc.add(f, f"shot_{z}_share_{tag}", ratio(s[z], s.shots, 5), "shots",
                    f"Share of his shots from the {z} zone over {words}")  # fmt: skip
        doc.add(f, f"shot_distance_{tag}", ratio(s.dist_sum, s.shots, 5), "shots",
                f"Average shot distance in feet over {words}")  # fmt: skip
        doc.add(f, f"assisted_share_{tag}", ratio(s.assisted, s.made_fg, 5), "shots",
                f"Share of his made shots that were assisted over {words}")  # fmt: skip
        doc.add(f, f"rim_pct_{tag}", ratio(s.rim_made, s.rim, 5), "shots",
                f"Field-goal percentage at the rim over {words}")  # fmt: skip
        mins = prior(p, keys, ["minutes"], None if w == "season" else w, "sum").minutes
        doc.add(f, f"rim_per36_{tag}", ratio(s.rim, mins, 10) * 36, "shots",
                f"Shots at the rim per 36 minutes over {words}")  # fmt: skip


def on_floor_features(p: pd.DataFrame, f: dict, doc: Dictionary) -> None:
    """His share of what the team did while he was on the floor (needs the stints table)."""
    own = ["fga", "fgm", "fta", "tov", "ast", "oreb", "dreb", "pts"]
    on = [c for c in p.columns if c.startswith("on_")]
    for w in (5, 10, 20, "season"):
        keys = ["espn_player_id", "season"] if w == "season" else PLAYER
        s = prior(p, keys, [*own, *on], None if w == "season" else w, "sum", min_periods=1)
        tag, words = window_name(w), window_words(w)
        team_plays = s.on_team_fga + 0.44 * s.on_team_fta + s.on_team_tov
        team_poss = team_plays - s.on_team_oreb
        opp_poss = s.on_opp_fga + 0.44 * s.on_opp_fta + s.on_opp_tov - s.on_opp_oreb
        minutes = s.on_seconds / 60

        def add(name, values, meaning, tag=tag, words=words):
            doc.add(f, f"{name}_{tag}", values, "on floor", f"{meaning} over {words}")

        add("usage", ratio(s.fga + 0.44 * s.fta + s.tov, team_plays, 20),
            "Share of his team's plays (shots, free-throw trips, turnovers) he used while on"
            " the floor")  # fmt: skip
        add("shot_usage", ratio(s.fga, s.on_team_fga, 20),
            "Share of his team's shots he took while on the floor")  # fmt: skip
        add("scoring_share", ratio(s.pts, s.on_team_pts, 20),
            "Share of his team's points he scored while on the floor")  # fmt: skip
        add("assist_rate", ratio(s.ast, s.on_team_fgm - s.fgm, 10),
            "Share of teammates' made shots he assisted while on the floor")  # fmt: skip
        add("dreb_rate", ratio(s.dreb, s.on_team_dreb + s.on_opp_oreb, 10),
            "Share of available defensive rebounds he took while on the floor")  # fmt: skip
        add("oreb_rate", ratio(s.oreb, s.on_team_oreb + s.on_opp_dreb, 10),
            "Share of available offensive rebounds he took while on the floor")  # fmt: skip
        add("tov_rate", ratio(s.tov, s.fga + 0.44 * s.fta + s.tov, 5),
            "Turnovers per play he used")  # fmt: skip
        add("on_pace", ratio(team_poss + opp_poss, minutes, 20) * 24,
            "Possessions per 48 minutes (both teams) while he was on the floor")  # fmt: skip
        add("on_off_rating", ratio(s.on_team_pts, team_poss, 20) * 100,
            "His team's points per 100 possessions while he was on the floor")  # fmt: skip
        add("on_def_rating", ratio(s.on_opp_pts, opp_poss, 20) * 100,
            "Opponents' points per 100 possessions while he was on the floor")  # fmt: skip
        add("stint_minutes", ratio(minutes, s.on_stints, 0),
            "Average length in minutes of his stretches on the floor")  # fmt: skip


TEAM_STATS = ["pts", "reb", "ast", "fg3m", "fg3a", "fga", "fta", "tov", "oreb", "stl", "blk",
              "pf", "pace"]  # fmt: skip
ALLOWED = ["pts", "reb", "ast", "fg3m", "fg3a", "fga", "fta", "tov", "oreb", "dreb"]
TEAM_ZONES = ["rim", "above3", "corner3", "mid"]


def team_table(tg: pd.DataFrame, doc: Dictionary | None) -> pd.DataFrame:
    """Rolling team form, one row per team-game. The same table serves a player's own team
    (prefix team_) and tonight's opponent (prefix opp_)."""
    out: dict = {}
    note = Dictionary() if doc is None else doc
    allowed = [f"opp_{c}" for c in ALLOWED]
    zone_for = [f"z_{z}" for z in TEAM_ZONES if f"z_{z}" in tg]
    zone_against = [f"za_{z}" for z in TEAM_ZONES if f"za_{z}" in tg]
    extra = [c for c in ("z_shots", "za_shots", "za_rim_made") if c in tg]
    cols = [*TEAM_STATS, *allowed, "poss", "opp_poss", "dreb", *zone_for, *zone_against, *extra]
    for w in [*TEAM_WINDOWS, "season"]:
        keys = ["team", "season"] if w == "season" else TEAM
        win = None if w == "season" else w
        avg = prior(tg, keys, cols, win, min_periods=2)
        tot = prior(tg, keys, cols, win, "sum", min_periods=2)
        tag, words = window_name(w), window_words(w, "the team's")
        for c in TEAM_STATS:
            note.add(out, f"{c}_avg_{tag}", avg[c], "team", f"Team {c} per game over {words}")
        for c in ALLOWED:
            note.add(out, f"allowed_{c}_avg_{tag}", avg[f"opp_{c}"], "team",
                     f"{c} per game the team allowed over {words}")  # fmt: skip
        note.add(out, f"off_rating_{tag}", ratio(tot.pts, tot.poss, 50) * 100, "team",
                 f"Team points per 100 possessions over {words}")  # fmt: skip
        note.add(out, f"def_rating_{tag}", ratio(tot.opp_pts, tot.opp_poss, 50) * 100, "team",
                 f"Points the team allowed per 100 possessions over {words}")  # fmt: skip
        note.add(out, f"oreb_pct_{tag}", ratio(tot.oreb, tot.oreb + tot.opp_dreb, 20), "team",
                 f"Share of its own misses the team rebounded over {words}")  # fmt: skip
        note.add(out, f"dreb_pct_{tag}", ratio(tot.dreb, tot.dreb + tot.opp_oreb, 20), "team",
                 f"Share of opponents' misses the team rebounded over {words}")  # fmt: skip
        note.add(out, f"ast_share_{tag}", ratio(tot.ast, tot.fga, 50), "team",
                 f"Team assists per shot over {words}")  # fmt: skip
        if zone_for:
            for z in TEAM_ZONES:
                note.add(out, f"{z}_share_{tag}", ratio(tot[f"z_{z}"], tot.z_shots, 50), "team",
                         f"Share of the team's shots from the {z} zone over {words}")  # fmt: skip
                note.add(out, f"allowed_{z}_share_{tag}",
                         ratio(tot[f"za_{z}"], tot.za_shots, 50), "team",
                         f"Share of opponents' shots from the {z} zone over {words}")  # fmt: skip
            note.add(out, f"allowed_rim_pct_{tag}", ratio(tot.za_rim_made, tot.za_rim, 20),
                     "team", f"Opponents' field-goal percentage at the rim, {words}")  # fmt: skip
    return pd.concat([tg[["espn_game_id", "team"]], pd.DataFrame(out, index=tg.index)], axis=1)


def dressed_tonight(box: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Who is available tonight, per team-game: team, team_game_no, espn_player_id.

    Available = on the box score and either played or sat for the whole game by coach's
    decision. A healthy player the coach never used was not on the inactive list, and
    whether he got in was decided during the game, so counting him as out would tell the
    model something about tonight's game (found by the leak audit, 2026-12-02). Players
    with a stated reason (injury, rest, suspension, not with team) or no box-score line are
    out.
    """
    dressed = ~box.did_not_play
    if "dnp_reason" in box:
        dressed |= box.dnp_reason.fillna("").str.upper().str.contains("COACH")
    keys = ["espn_game_id", "team"]
    out = box.loc[dressed, [*keys, "espn_player_id"]].merge(tg[[*keys, "team_game_no"]], on=keys)
    return out[["team", "team_game_no", "espn_player_id"]].drop_duplicates()


def expected_rotation(p: pd.DataFrame, dressed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per team-game: the rotation players expected tonight, and whether each is available.

    A teammate is expected tonight if he played in one of the team's previous 5 games and
    averaged 10+ minutes over his last 10. `playing` means available tonight (see
    dressed_tonight; without `dressed`, anyone who played). It is read from tonight's box
    score, so it is information from the inactive list, not from earlier games. The stat
    columns are his averages over his last 10 games; `gap` is how many team games ago he
    last played.
    """
    stats = ["minutes", "pts", "fga", "fta", "reb", "ast", "fg3a"]
    recent = (
        p.groupby("espn_player_id", sort=False)[stats]
        .rolling(10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .reindex(p.index)
    )
    app = p[["team", "team_game_no", "espn_player_id"]].join(recent)
    app["attempts"] = app.fga + 0.44 * app.fta
    app["starts"] = (
        p.assign(s=p.starter.astype(float))
        .groupby("espn_player_id", sort=False)
        .s.rolling(10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .reindex(p.index)
    )
    cands = pd.concat(
        [app.assign(team_game_no=app.team_game_no + k, gap=k) for k in range(1, LOOKBACK_GAMES + 1)]
    )
    # A full, stable sort: the row order feeds float sums in pairs, so it must not depend
    # on how much data is in the build.
    order = ["gap", "team", "team_game_no", "espn_player_id"]
    cands = cands.sort_values(order, kind="stable").drop_duplicates(order[1:])
    if dressed is None:
        dressed = p[["team", "team_game_no", "espn_player_id"]]
    tonight = dressed.assign(playing=True)
    cands = cands.merge(tonight, on=["team", "team_game_no", "espn_player_id"], how="left")
    cands["playing"] = cands.playing.fillna(False).astype(bool)
    return cands[cands.minutes >= ROTATION_MINUTES].reset_index(drop=True)


def availability(rotation: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: rotation players who are out tonight, and who is back."""
    out = rotation[~rotation.playing]
    back = rotation[rotation.playing & (rotation.gap >= 2)]
    keys = ["team", "team_game_no"]
    table = tg[["espn_game_id", *keys]].copy()
    agg = out.groupby(keys).agg(
        out_n=("minutes", "size"),
        out_minutes=("minutes", "sum"),
        out_pts=("pts", "sum"),
        out_fga=("fga", "sum"),
        out_reb=("reb", "sum"),
        out_ast=("ast", "sum"),
        out_fg3a=("fg3a", "sum"),
        out_starters=("starts", lambda s: (s >= 0.5).sum()),
        out_top_pts=("pts", "max"),
    )
    back_agg = back.groupby(keys).agg(back_n=("minutes", "size"), back_minutes=("minutes", "sum"))
    table = table.merge(agg, on=keys, how="left").merge(back_agg, on=keys, how="left")
    return table.fillna(0).drop(columns="team_game_no")


AVAILABILITY_WORDS = {
    "out_n": "rotation players out tonight (not counting healthy players the coach did not use)",
    "out_minutes": "minutes per game of the rotation players out tonight",
    "out_pts": "points per game of the rotation players out tonight",
    "out_fga": "shots per game of the rotation players out tonight",
    "out_reb": "rebounds per game of the rotation players out tonight",
    "out_ast": "assists per game of the rotation players out tonight",
    "out_fg3a": "three-point attempts per game of the rotation players out tonight",
    "out_starters": "regular starters out tonight",
    "out_top_pts": "points per game of the highest-scoring player out tonight",
    "back_n": "rotation players available tonight who missed the team's previous game",
    "back_minutes": "minutes per game of rotation players back tonight after missing the"
    " previous game",
}


def build(
    tidy: Path,
    inputs: tuple | None = None,
    future: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The wide feature table and its dictionary.

    inputs: (games, box, plays, stints, lines) already loaded (and, for nbaprops.upcoming,
    cut off at a date); default load(tidy).
    future: (scheduled games, scheduled player rows) for nbaprops.upcoming. Each scheduled
    player gets one extra row at the end of his history with blank results, so every
    feature on it comes from earlier games only. The groups read from tonight's box score
    (availability, teammates out, game market) are not built then.
    """
    games, box, plays, stints, lines = load(tidy) if inputs is None else inputs
    doc = Dictionary()
    if future is not None:
        games = pd.concat([games, future[0]], ignore_index=True)
    tg = team_games(games, box, None if future is None else future[0])

    p = box[~box.did_not_play & box.minutes.notna()].merge(
        tg[["espn_game_id", "team", "opponent", "tip_utc", "season", "season_type", "post",
            "team_game_no", "team_season_game_no"]],
        on=["espn_game_id", "team"],
    )  # fmt: skip
    if plays is not None:
        shots = shot_counts(plays)
        per_player = shots.groupby(["espn_game_id", "player_id"], as_index=False)[SHOT_COLS].sum()
        per_player = per_player.rename(columns={"player_id": "espn_player_id"})
        p = p.merge(per_player, on=["espn_game_id", "espn_player_id"], how="left")
        p[SHOT_COLS] = p[SHOT_COLS].fillna(0)
        team_shots = shots.groupby(["espn_game_id", "team"], observed=True)[SHOT_COLS].sum()
        team_shots = team_shots.reset_index()
        team_shots["team"] = team_shots.team.astype(str)
        own = team_shots.rename(columns={c: f"z_{c}" for c in SHOT_COLS})
        against = team_shots.rename(
            columns={c: f"za_{c}" for c in SHOT_COLS} | {"team": "opponent"}
        )
        tg = tg.merge(own, on=["espn_game_id", "team"], how="left")
        tg = tg.merge(against, on=["espn_game_id", "opponent"], how="left")
        tg = tg.sort_values(["team", "tip_utc"], kind="stable").reset_index(drop=True)
    if plays is not None and stints is not None:
        p = p.merge(
            on_floor_games(plays, stints), on=["espn_game_id", "espn_player_id"], how="left"
        )
    if future is not None:
        scheduled = future[1].merge(
            tg[["espn_game_id", "team", "opponent", "tip_utc", "season", "season_type", "post",
                "team_game_no", "team_season_game_no"]],
            on=["espn_game_id", "team"],
        )  # fmt: skip
        scheduled["starter"], scheduled["did_not_play"] = False, False
        p = pd.concat([p, scheduled], ignore_index=True)
    p = p.sort_values(["espn_player_id", "tip_utc"], kind="stable").reset_index(drop=True)

    f: dict = {}  # feature name -> values, in p's row order
    form_features(p, f, doc)
    rate_features(p, f, doc)
    faded_rate_features(p, f, doc)
    role_features(p, f, doc)
    if plays is not None:
        shot_features(p, f, doc)
    if "on_seconds" in p:
        on_floor_features(p, f, doc)

    team_note = Dictionary()
    team = team_table(tg, team_note)
    names = [c for c in team.columns if c not in ("espn_game_id", "team")]
    meaning = {r["name"]: r["meaning"] for r in team_note.rows}
    own = p[["espn_game_id", "team"]].merge(team, on=["espn_game_id", "team"], how="left")
    opp = p[["espn_game_id", "opponent"]].merge(
        team.rename(columns={"team": "opponent"}), on=["espn_game_id", "opponent"], how="left"
    )
    for c in names:
        doc.add(f, f"team_{c}", own[c].to_numpy(), "team", f"His team: {meaning[c]}")
    for c in names:
        doc.add(f, f"opp_{c}", opp[c].to_numpy(), "opponent",
                f"Tonight's opponent: {meaning[c]}")  # fmt: skip

    dressed = dressed_tonight(box, tg)
    if future is None:  # read from tonight's box score: not known ahead
        rotation = expected_rotation(p, dressed)
        avail = availability(rotation, tg)
        mine = p[["espn_game_id", "team"]].merge(avail, on=["espn_game_id", "team"], how="left")
        theirs = p[["espn_game_id", "opponent"]].merge(
            avail.rename(columns={"team": "opponent"}), on=["espn_game_id", "opponent"], how="left"
        )
        for c, words in AVAILABILITY_WORDS.items():
            doc.add(f, f"team_{c}", mine[c].to_numpy(), "availability", f"His team: {words}")
        for c in ("out_n", "out_minutes", "out_pts", "out_starters", "out_top_pts"):
            doc.add(f, f"opp_{c}", theirs[c].to_numpy(), "availability",
                    f"Tonight's opponent: {AVAILABILITY_WORDS[c]}")  # fmt: skip
        doc.add(f, "starting", p.starter.astype(float), "availability",
                "He is in tonight's starting lineup (1 or 0)")  # fmt: skip

        attempts = f["fga_avg10"] + 0.44 * f["fta_avg10"]
        for name, (values, meaning) in pairs.features(p, rotation, plays, stints, attempts).items():
            doc.add(f, name, values, pairs.GROUP, meaning)

    ctx = p[["espn_game_id", "team", "opponent"]].merge(
        tg[["espn_game_id", "team", "team_rest_days"]], on=["espn_game_id", "team"], how="left"
    )
    opp_rest = tg[["espn_game_id", "team", "team_rest_days"]].rename(
        columns={"team": "opponent", "team_rest_days": "opp_rest_days"}
    )
    ctx = ctx.merge(opp_rest, on=["espn_game_id", "opponent"], how="left")
    doc.add(f, "home", p.home.astype(float), "context", "Home game (1 or 0)")
    doc.add(f, "post", p.post.astype(float), "context", "Play-in or playoff game (1 or 0)")
    doc.add(f, "team_season_game_no", p.team_season_game_no.astype(float), "context",
            "How many games his team has played this season")  # fmt: skip
    doc.add(f, "team_rest_days", ctx.team_rest_days.to_numpy(), "context",
            "Days since his team's previous game (capped at 10)")  # fmt: skip
    doc.add(f, "opp_rest_days", ctx.opp_rest_days.to_numpy(), "context",
            "Days since the opponent's previous game (capped at 10)")  # fmt: skip
    doc.add(f, "rest_edge", (ctx.team_rest_days - ctx.opp_rest_days).to_numpy(), "context",
            "His team's rest days minus the opponent's")  # fmt: skip
    doc.add(f, "month", p.tip_utc.dt.month.astype(float), "context", "Calendar month of the game")

    if lines is not None:
        # The last snapshot taken before tip-off, median across sportsbooks. The "close"
        # rows of a game span several snapshots, some taken after tip-off: those are
        # in-game prices that follow the score (found by the leak audit, 2026-12-02).
        close = lines[lines.kind == "close"].merge(
            games[["espn_game_id", "tip_utc"]], on="espn_game_id"
        )
        close = close[close.snapshot_ts < close.tip_utc]
        latest = close.groupby("espn_game_id").snapshot_ts.transform("max")
        close = close[close.snapshot_ts == latest]
        close = close.groupby("espn_game_id")[["home_spread", "total"]]
        m = p[["espn_game_id", "home"]].merge(close.median(), on="espn_game_id", how="left")
        spread = np.where(m.home, m.home_spread, -m.home_spread)
        doc.add(f, "game_total", m.total.to_numpy(), "game market",
                "Closing over/under for the game's total points")  # fmt: skip
        doc.add(f, "team_spread", spread, "game market",
                "His team's closing point spread (negative = favoured)")  # fmt: skip
        doc.add(f, "team_implied", (m.total.to_numpy() - spread) / 2, "game market",
                "Points the game market implies for his team")  # fmt: skip
        doc.add(f, "opp_implied", (m.total.to_numpy() + spread) / 2, "game market",
                "Points the game market implies for the opponent")  # fmt: skip
        doc.add(f, "abs_spread", np.abs(spread), "game market",
                "Size of the point spread (how lopsided the game is expected to be)")  # fmt: skip
        doc.add(f, "implied_vs_avg", (m.total.to_numpy() - spread) / 2 - f["team_pts_avg_season"],
                "game market", "Market-implied team points minus its season average")  # fmt: skip

    for name, (values, meaning, group) in gamefeatures.features(
        p, tg, plays, stints, f, dressed
    ).items():
        doc.add(f, name, values, group, meaning)

    keys = ["espn_game_id", "espn_player_id", "player_name", "player_key", "team", "opponent",
            "tip_utc", "season", "season_type"]  # fmt: skip
    # One feature at a time to float32, each float64 array let go as soon as it is converted
    # (2026-12-11, memory on the 16 GB Mac Mini): the same values as building the whole float64
    # frame and casting it, without holding both at once.
    cast = {}
    for name in list(f):
        cast[name] = pd.Series(f.pop(name), index=p.index).astype("float32")
    features = pd.DataFrame(cast, index=p.index)
    del cast
    table = pd.concat([p[[*keys, *TARGETS]], features], axis=1)
    return table, doc.table()


def write_dictionary(dictionary: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Feature dictionary: wide stat model",
        "",
        "Generated by `python -m nbaprops.wide`; do not edit by hand. One line per feature in",
        '`features_wide.parquet`. "Previous N games" always means games before the one being',
        "predicted. The availability, teammates out and game market groups are known shortly",
        "before tip-off; every other group uses earlier games only.",
        "",
        f"{len(dictionary)} features in {dictionary.group.nunique()} groups.",
    ]
    for group, rows in dictionary.groupby("group", sort=False):
        lines += ["", f"## {group} ({len(rows)})", "", "| Feature | Meaning |", "|---|---|"]
        lines += [f"| `{r.name}` | {r.meaning} |" for r in rows.itertuples(index=False)]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_mini"))
    ap.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = ap.parse_args()
    table, dictionary = build(args.tidy_dir)
    table.to_parquet(args.tidy_dir / "features_wide.parquet", index=False)
    dictionary.to_parquet(args.tidy_dir / "features_wide_dictionary.parquet", index=False)
    write_dictionary(dictionary, args.docs_dir / "feature_dictionary.md")
    print(f"{len(table):,} player-games, {len(dictionary)} features")
    print(dictionary.group.value_counts(sort=False).to_string())
    blank = table[dictionary.name].isna().mean().sort_values(ascending=False)
    print("\nmost often blank:")
    print(blank.head(8).round(3).to_string())


if __name__ == "__main__":
    main()
