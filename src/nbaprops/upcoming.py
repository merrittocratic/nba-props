"""Feature rows for games not yet played: one row per rotation player per scheduled game.

    uv run --group model python -m nbaprops.upcoming --tidy-dir data/tidy_long [--as-of DATE]
        [--days 7] [--out-dir DIR] [--schedule auto|games|espn] [--check-against PARQUET]

Writes <out-dir>/upcoming.parquet (keys, names, game date, opponent, home, days_ahead, then
every feature of the ahead model's table) and <out-dir>/upcoming_left_out.parquet (who was
not given a row, and why). Nothing here predicts anything; nbaprops.forecast does that.

What "as of DATE" means. The data is cut at the start of DATE (Eastern time): only games on
earlier days are history. The schedule is the games on DATE and the days.. after it
(days_ahead = 0 for a game today). The default is today.

Schedule. For a DATE inside the data (a past date, used for testing) the schedule is read from
games.parquet: only a game's id, tip-off, season, phase and the two teams; no score, no box
score. For a live DATE it is fetched from ESPN's public scoreboard (the source nbaprops.outcomes
uses), one request per day, through nbaprops.http, and nothing is stored.

Rotation rule (changed 2026-12-23, Steve's choice after catalog F9; before that only the first
of the two). A player gets a row for each of his team's scheduled games if his most recent game
was for that team and he either played (not a DNP) in at least ROTATION_GAMES (3) of the team's
last ROTATION_WINDOW (10) games before DATE, or played the team's last game. On 2024-25 the
first part alone left 8.5% of played player-games without a row; the two together leave 4.9%
(F9). Everyone else who played for the team in its last 20 games is in the left-out table with
the reason. A regular coming back from a long absence still has no row for his first game back:
nothing known days ahead says he will play. build(with_returning=True) adds a flagged row for
him (10+ starts for the team this season); only the game-day forecast asks for it, and shows the
row when the NBA injury report clears him (nbaprops.gamedaylive; catalog F9).

Features. (league_pace_prior is not strictly frozen: its 365-day window slides with the
game date, so it moves a little between a player's rows; it adds no game on or after DATE.)
They are built by wide.build itself, not a copy of it, so the definitions cannot
drift: the history cut at DATE gets, for the scheduled games of ONE day, a placeholder row
per rotation player (and per team) with blank results at the end of his history. Every feature
is a statistic over earlier rows (nbaprops.rolling.prior), so a placeholder row sees only games
before DATE. Games on later days are built in separate runs of the same history, never with
the earlier scheduled games as history, so a second or third game of the week cannot see the
first: its features are frozen at DATE. Every feature outside LATE_GROUPS is written (836 of
the table's 922; the ahead model's kept lists are subsets). No betting line.

What the schedule is allowed to change (SCHEDULE_FEATURES): `team_rest_days`,
`opp_rest_days`, `rest_edge` (days since each team's previous game, scheduled or played),
`team_season_game_no` (plus the scheduled games before it), and for a team's second and later
scheduled game the player's own `rest_days`, `back_to_back`, `long_layoff` (the gap to the
team's previous scheduled game, assuming he plays it). `home`, `post`, `month` and the
opponent's figures come from the schedule directly. `games_last_7d`, `games_last_14d`,
`games_career`, `games_season` and `games_with_team` add the team's earlier scheduled games
(inside 7 and 14 days for the first two), assuming he plays them, so a late-week row looks
like wide's and not like a player back from an absence.
Rows can be missing or on the wrong team around trades (rosters come from box scores only);
a missing row does not mean the player will not play.

Expected (written before the first run, 2026-12-03): for each team's first scheduled game the
rows equal features_wide.parquet's rows for those player-games on every feature, to float
tolerance (they are the same code on the same earlier games). For later games almost every
player feature differs from wide's value, because wide has the week's earlier games in its
history and the upcoming row does not; the differences are small next to a feature's spread
(a 10-game average moves by about a tenth of one game's change). Some rotation players do not
play (rest, injury): rows with no match in wide, a few percent. Accuracy of a model on these
rows falls with days_ahead, by less than the 9% the late groups cost on minutes (not scored
in this step).

Observed (2026-12-03, as of 2025-01-06, 7 days, data cut at that day): 51 scheduled games,
1,370 rows, 404 players, 836 features, 91 players left out. Against features_wide.parquet,
1,013 rows matched. Both teams' first game on the as-of day (176 matched rows): all 836
features equal. Both teams' first game on a later day (78 rows): only the league-wide figures
differ (13 features: league pace, expected pace against the league, league shot quality), by
a median 0.002 sd. His team's first game but the opponent's later (38 rows): 174 features
differ (the opponent's own figures, pace and rebound-chance blends), median 0.23 sd. A team's
later games (721 rows): 824 of 836 features differ in some row, in 85% of cells, median 0.14 sd.
Against expectation: 357 of the 1,370 rows (26%) have no wide row, not "a few percent": the
rule counts a bench player who played 3 of 10, and even players averaging 25+ minutes
played in 82% of the games. The expectation that first-game rows equal wide's held only for
games on the as-of day (or whose neighbours had nothing in between): the league-wide and
the opponent's figures are frozen too, so the exact match is a narrower set than "each
team's first game".
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import wide
from nbaprops.gamefeatures import eastern_date
from nbaprops.http import Http, UrllibHttp
from nbaprops.outcomes import BASE
from nbaprops.recorder import utcnow
from nbaprops.refresh import UNUSED_PLAY_COLUMNS
from nbaprops.snapshots import ET
from nbaprops.statmodel import LATE_GROUPS
from nbaprops.tidy import team_name

ROTATION_WINDOW, ROTATION_GAMES, LEFT_OUT_WINDOW = 10, 3, 20
RETURN_STARTS = 10  # starts for the team this season that make a left-out player a regular
PAUSE = 0.3  # seconds between ESPN requests
SCHEDULE_COLUMNS = ["espn_game_id", "tip_utc", "season", "season_type", "home_team", "away_team"]
SCHEDULE_FEATURES = [
    "team_rest_days", "opp_rest_days", "rest_edge", "team_season_game_no",
    "rest_days", "back_to_back", "long_layoff", "games_last_7d", "games_last_14d",
    "games_career", "games_season", "games_with_team",
]  # fmt: skip
EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
SKIPPED_STATUS = {"STATUS_POSTPONED", "STATUS_CANCELED"}
KEYS = [
    "as_of", "season", "season_type", "espn_game_id", "espn_player_id", "player_name",
    "player_key", "team", "opponent", "tip_utc", "game_date", "days_ahead",
    "team_game_of_week", "opp_game_of_week",
]  # fmt: skip


# --------------------------------------------------------------------------- schedule


def parse_scoreboard(body: dict) -> pd.DataFrame:
    """One ESPN scoreboard response -> the scheduled games (id, tip-off, season, phase, teams).

    Scores and status are not kept. Postponed and cancelled games are dropped.
    """
    rows = []
    for e in body.get("events", []):
        if e["status"]["type"]["name"] in SKIPPED_STATUS:
            continue
        sides = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
        rows.append(
            {
                "espn_game_id": str(e["id"]),
                "tip_utc": pd.Timestamp(e["date"]),
                "season": e["season"]["year"],
                "season_type": e["season"]["type"],
                "home_team": team_name(sides["home"]["team"]["displayName"]),
                "away_team": team_name(sides["away"]["team"]["displayName"]),
            }
        )
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def fetch_schedule(
    as_of: date, days: int, http: Http | None = None, sleep=time.sleep
) -> pd.DataFrame:
    """The scheduled games on as_of and the days - 1 days after it, from ESPN's scoreboard."""
    http = http or UrllibHttp()
    parts = []
    for k in range(days):
        key = (as_of + timedelta(days=k)).strftime("%Y%m%d")
        resp = http.get(f"{BASE}/scoreboard", [("dates", key), ("limit", "50")])
        if not resp.ok:
            raise RuntimeError(f"ESPN scoreboard {key}: HTTP {resp.status}")
        parts.append(parse_scoreboard(resp.json()))
        sleep(PAUSE)
    parts = [p for p in parts if not p.empty]  # a day with no games has object columns
    if not parts:
        return empty_schedule()
    out = pd.concat(parts, ignore_index=True).drop_duplicates("espn_game_id")
    return out[(eastern_date(out.tip_utc).dt.date >= as_of)].reset_index(drop=True)


def empty_schedule() -> pd.DataFrame:
    """No scheduled games, with typed columns (tip_utc is a UTC datetime)."""
    out = pd.DataFrame({c: pd.Series(dtype=object) for c in SCHEDULE_COLUMNS})
    out["tip_utc"] = pd.Series(dtype="datetime64[ns, UTC]")
    out["season"] = pd.Series(dtype="int64")
    out["season_type"] = pd.Series(dtype="int64")
    return out


def schedule_from_games(games: pd.DataFrame, as_of: date, days: int) -> pd.DataFrame:
    """Games on as_of and the days - 1 after it, from games.parquet: ids, tip, teams only."""
    day = eastern_date(games.tip_utc).dt.date
    inside = (day >= as_of) & (day < as_of + timedelta(days=days))
    return games.loc[inside, SCHEDULE_COLUMNS].sort_values("tip_utc").reset_index(drop=True)


# --------------------------------------------------------------------------- history


def cut_history(inputs: tuple, as_of: date) -> tuple:
    """(games, box, plays, stints, lines) with every game on or after as_of removed."""
    games, box, plays, stints, _ = inputs
    keep = games[eastern_date(games.tip_utc).dt.date < as_of]
    ids = set(keep.espn_game_id.astype(str))
    box = box[box.espn_game_id.astype(str).isin(ids)]
    if plays is not None:
        plays = plays[plays.espn_game_id.astype(str).isin(ids)]
    if stints is not None:
        stints = stints[stints.espn_game_id.astype(str).isin(ids)]
    return keep.copy(), box, plays, stints, None


def rotation_table(games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Per (team, player) with an appearance in the team's last LEFT_OUT_WINDOW games: how
    many of the last ROTATION_WINDOW and LEFT_OUT_WINDOW games he played, where his latest
    game was, and whether he is in the rotation.

    In the rotation (Steve's choice of 2026-12-23, catalog F9, rules A and B): his latest game
    was for this team, and he played ROTATION_GAMES of the team's last ROTATION_WINDOW games or
    he played the team's last game (second and third games back, a new arrival). `rule` names
    the first of the two that let him in.

    `returning` marks a regular who is not in the rotation: his latest game was for this team
    and he has started RETURN_STARTS or more of its games this season (the season of the latest
    game in `games`; needs box.starter and games.season, else nobody is marked). He gets no row
    by default. build(with_returning=True) gives him one, flagged, for the game-day forecast,
    which shows it only when the injury report clears him (gamedaylive; catalog F9)."""
    tg = (
        box[["espn_game_id", "team"]]
        .drop_duplicates()
        .merge(games[["espn_game_id", "tip_utc"]], on="espn_game_id")
    )
    tg["recency"] = tg.groupby("team").tip_utc.rank(ascending=False, method="first")
    played = box[~box.did_not_play & box.minutes.notna()].merge(
        games[["espn_game_id", "tip_utc"]], on="espn_game_id"
    )
    played = played.sort_values(["espn_player_id", "tip_utc"], kind="stable")
    last = played.groupby("espn_player_id").tail(1).set_index("espn_player_id")
    recent = played.merge(tg[["espn_game_id", "team", "recency"]], on=["espn_game_id", "team"])
    recent = recent[recent.recency <= LEFT_OUT_WINDOW]
    out = recent.groupby(["team", "espn_player_id"], as_index=False).agg(
        player_name=("player_name", "last"),
        player_key=("player_key", "last"),
        played_last20=("espn_game_id", "size"),
        played_last10=("recency", lambda r: int((r <= ROTATION_WINDOW).sum())),
        played_last_game=("recency", lambda r: bool((r == 1).any())),
    )
    out["starts_season"] = 0
    if "starter" in played and "season" in games and len(games):
        season = games.sort_values("tip_utc", kind="stable").season.iloc[-1]
        now = set(games.espn_game_id[games.season == season])
        started = played[played.starter.fillna(False).astype(bool) & played.espn_game_id.isin(now)]
        starts = started.groupby(["team", "espn_player_id"]).size()
        keys = pd.MultiIndex.from_frame(out[["team", "espn_player_id"]])
        out["starts_season"] = starts.reindex(keys).fillna(0).astype(int).to_numpy()
    out["last_team"] = out.espn_player_id.map(last.team)
    out["last_game"] = out.espn_player_id.map(eastern_date(last.tip_utc).dt.date)
    mine = out.last_team == out.team
    often = out.played_last10 >= ROTATION_GAMES
    out["in_rotation"] = mine & (often | out.played_last_game)
    out["returning"] = mine & ~out.in_rotation & (out.starts_season >= RETURN_STARTS)
    out["rule"] = np.select(
        [~out.in_rotation, often],
        ["", f"{ROTATION_GAMES} of the last {ROTATION_WINDOW}"],
        default="played the team's last game",
    )
    out["reason"] = np.select(
        [out.in_rotation, ~mine],
        ["", "his most recent game was for " + out.last_team.astype(str)],
        default=(
            f"played fewer than {ROTATION_GAMES} of the team's last {ROTATION_WINDOW} games"
            " and not its last one"
        ),
    )
    return out


# --------------------------------------------------------------------------- features


def schedule_gaps(schedule: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Per (game, team): its order among the team's scheduled games and the days since the
    team's previous game (played, or scheduled before it), capped at 10 like wide's."""
    last = (
        box[["espn_game_id", "team"]].drop_duplicates()
        .merge(games[["espn_game_id", "tip_utc"]], on="espn_game_id")
        .groupby("team").tip_utc.max()
    )  # fmt: skip
    rows = pd.concat(
        [
            schedule.assign(team=schedule.home_team)[["espn_game_id", "team", "tip_utc"]],
            schedule.assign(team=schedule.away_team)[["espn_game_id", "team", "tip_utc"]],
        ]
    ).sort_values(["team", "tip_utc"], kind="stable")
    rows["order"] = rows.groupby("team").cumcount()
    for span in (7, 14):  # earlier scheduled games of the team inside the span before this one
        count = np.zeros(len(rows))
        for _, idx in rows.groupby("team", sort=False).indices.items():
            t = (rows.tip_utc.iloc[idx] - EPOCH).dt.total_seconds().to_numpy() / 86400
            count[idx] = np.arange(len(t)) - np.searchsorted(t, t - span, side="left")
        rows[f"scheduled_last_{span}d"] = count
    before = rows.groupby("team").tip_utc.shift(1)
    rows["previous_scheduled"] = before.notna()
    before = before.fillna(rows.team.map(last))
    rows["gap_days"] = ((rows.tip_utc - before).dt.total_seconds() / 86400).clip(upper=10)
    return rows[
        ["espn_game_id", "team", "order", "gap_days", "previous_scheduled",
         "scheduled_last_7d", "scheduled_last_14d"]
    ]  # fmt: skip


def build_rows(
    tidy: Path, history: tuple, schedule: pd.DataFrame, rotation: pd.DataFrame, as_of: date
) -> pd.DataFrame:
    """The upcoming feature rows: wide.build once per scheduled day, then the schedule facts."""
    games, box = history[0], history[1]
    schedule = schedule.assign(post=(schedule.season_type != 2).astype(int))
    schedule["day"] = eastern_date(schedule.tip_utc).dt.date
    sides = pd.concat(
        [
            schedule.assign(team=schedule.home_team, home=True),
            schedule.assign(team=schedule.away_team, home=False),
        ]
    )
    roster = rotation[rotation.in_rotation][["team", "espn_player_id", "player_name", "player_key"]]
    players = sides[["espn_game_id", "team", "home", "day"]].merge(roster, on="team")
    parts, dictionary = [], None
    for day, today in schedule.groupby("day", sort=True):
        fut_players = players[players.day == day].drop(columns="day")
        table, dictionary = wide.build(
            tidy, inputs=history, future=(today.drop(columns="day"), fut_players)
        )
        parts.append(table[table.espn_game_id.isin(today.espn_game_id)])
        del table  # memory: do not hold one day's full table while the next day's is built
    rows = pd.concat(parts, ignore_index=True)
    features = [c for c in dictionary.name if c in rows]
    late = set(dictionary[dictionary.group.isin(LATE_GROUPS)].name)
    features = [c for c in features if c not in late]

    gaps = schedule_gaps(schedule, games, box)
    mine = rows[["espn_game_id", "team"]].merge(gaps, on=["espn_game_id", "team"], how="left")
    theirs = rows[["espn_game_id", "opponent"]].merge(
        gaps.rename(columns={"team": "opponent"}), on=["espn_game_id", "opponent"], how="left"
    )
    own_gap, opp_gap = mine.gap_days.to_numpy(), theirs.gap_days.to_numpy()
    rows["team_rest_days"] = own_gap.astype("float32")
    rows["opp_rest_days"] = opp_gap.astype("float32")
    rows["rest_edge"] = (own_gap - opp_gap).astype("float32")
    order = mine.order.to_numpy()
    rows["team_season_game_no"] = (rows.team_season_game_no + order).astype("float32")
    later = mine.previous_scheduled.to_numpy().astype(bool)
    gap = np.minimum(own_gap, 30)
    rows["rest_days"] = np.where(later, gap, rows.rest_days).astype("float32")
    rows["back_to_back"] = np.where(later, (own_gap < 1.5).astype(float), rows.back_to_back)
    rows["back_to_back"] = rows.back_to_back.astype("float32")
    rows["long_layoff"] = np.where(later, 0.0, rows.long_layoff).astype("float32")
    # counts of games played: add the team's earlier scheduled games (assuming he plays them)
    for span in (7, 14):
        extra = mine[f"scheduled_last_{span}d"].to_numpy()
        rows[f"games_last_{span}d"] = (rows[f"games_last_{span}d"] + extra).astype("float32")
    for c in ("games_career", "games_season", "games_with_team"):
        rows[c] = (rows[c] + order).astype("float32")

    info = schedule.drop_duplicates("espn_game_id").set_index("espn_game_id")
    rows["season"] = rows.espn_game_id.map(info.season).astype(int)
    rows["season_type"] = rows.espn_game_id.map(info.season_type).astype(int)
    rows["as_of"] = as_of

    rows["game_date"] = eastern_date(rows.tip_utc).dt.date
    rows["days_ahead"] = rows.game_date.map(lambda d: (d - as_of).days)
    rows["team_game_of_week"] = order + 1
    rows["opp_game_of_week"] = theirs.order.to_numpy() + 1
    return rows[[*KEYS, *features]].sort_values(
        ["tip_utc", "espn_game_id", "team", "espn_player_id"], kind="stable"
    ).reset_index(drop=True)  # fmt: skip


def build(
    tidy: Path,
    as_of: date,
    days: int = 7,
    schedule: pd.DataFrame | None = None,
    inputs: tuple | None = None,
    schedule_source: str = "auto",
    with_returning: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(upcoming rows, left-out table, the schedule used). with_returning: also a row for each
    returning regular (rotation_table), and a bool column `returning` on the rows; the caller
    decides which of those rows to use. Off, the rows are the rotation's only, as before."""
    full = wide.load(tidy) if inputs is None else inputs
    if schedule is None:
        last_day = eastern_date(full[0].tip_utc).dt.date.max()
        covers = last_day >= as_of + timedelta(days=days - 1)  # games.parquet holds played games
        source = schedule_source if schedule_source != "auto" else ("games" if covers else "espn")
        print(f"schedule source: {source} (games.parquet's last game day is {last_day})")
        schedule = (
            schedule_from_games(full[0], as_of, days)
            if source == "games"
            else fetch_schedule(as_of, days)
        )
    history = cut_history(full, as_of)
    # Memory (2026-12-11, for the 16 GB Mac Mini): let go of the uncut tables (a caller that
    # passed `inputs` still holds its own copy) and drop the plays columns no feature reads
    # (refresh.UNUSED_PLAY_COLUMNS; a column that were read would raise, not change a number).
    del full
    if history[2] is not None:
        unused = [c for c in UNUSED_PLAY_COLUMNS if c in history[2]]
        history = (history[0], history[1], history[2].drop(columns=unused), *history[3:])
    newest = eastern_date(history[0].tip_utc).dt.date.max()
    print(
        f"history: games before {as_of}, the latest on {newest} ({(as_of - newest).days} days back)"
    )
    if (as_of - newest).days > 2 and not schedule.empty:
        print(
            "WARNING: the history is more than 2 days old; refresh the box scores first (README,"
            " 'Stat model'). Rest, form and rotations are frozen at the old date."
        )
    real = set(history[0].home_team) | set(history[0].away_team)
    schedule = schedule[
        schedule.season_type.isin(wide.SEASON_PHASES)
        & schedule.home_team.isin(real)
        & schedule.away_team.isin(real)
    ].reset_index(drop=True)
    if schedule.empty:
        return pd.DataFrame(columns=[*KEYS]), pd.DataFrame(), schedule
    print(
        f"schedule: {len(schedule)} games, {eastern_date(schedule.tip_utc).dt.date.min()} to"
        f" {eastern_date(schedule.tip_utc).dt.date.max()}"
    )
    table = rotation_table(history[0], history[1])
    teams = set(schedule.home_team) | set(schedule.away_team)
    table = table[table.team.isin(teams)]
    listed = (
        table.assign(in_rotation=table.in_rotation | table.returning) if with_returning else table
    )
    rows = build_rows(tidy, history, schedule, listed, as_of)
    if with_returning:
        back = table[table.returning]
        back = pd.MultiIndex.from_frame(back[["team", "espn_player_id"]])
        rows["returning"] = pd.MultiIndex.from_frame(rows[["team", "espn_player_id"]]).isin(back)
    left = table[~table.in_rotation].assign(as_of=as_of)
    left = left[
        ["as_of", "team", "espn_player_id", "player_name", "played_last10", "played_last20",
         "last_team", "last_game", "reason"]
    ].sort_values(["team", "played_last10"], ascending=[True, False])  # fmt: skip
    return rows, left.reset_index(drop=True), schedule


# --------------------------------------------------------------------------- the leak check


def compare_with_wide(
    rows: pd.DataFrame, wide_rows: pd.DataFrame, rtol: float = 1e-5, atol: float = 1e-5
) -> dict:
    """Upcoming rows against wide's rows for the same player-games, in four groups:

    exact       both teams' first scheduled game, played on the as-of day itself (days_ahead
                0). Nothing happened in between, so every feature should equal wide's.
    first_both  both teams' first scheduled game, but on a later day: only the league-wide
                figures (league pace, league points per shot by zone) can differ, since
                other teams played in between.
    first_own   his team's first game, the opponent's second or later: the opponent's
                figures differ too (the opponent played in between).
    later       his team's second or later game: nearly everything can differ.

    Returns, per group, the matched rows and, per feature, in how many rows it differs.
    """
    features = [c for c in rows.columns if c not in KEYS]
    m = rows.merge(
        wide_rows[["espn_game_id", "espn_player_id", *features]],
        on=["espn_game_id", "espn_player_id"],
        how="left",
        suffixes=("", "_wide"),
        indicator=True,
    )
    matched = m[m._merge == "both"]
    out = {"rows": len(rows), "matched": len(matched), "unmatched": int((m._merge != "both").sum())}
    mine, theirs = matched.team_game_of_week, matched.opp_game_of_week
    groups = {
        "exact": (mine == 1) & (theirs == 1) & (matched.days_ahead == 0),
        "first_both": (mine == 1) & (theirs == 1) & (matched.days_ahead > 0),
        "first_own": (mine == 1) & (theirs > 1),
        "later": mine > 1,
    }
    for label, pick in groups.items():
        part = matched[pick]
        out[f"{label}_rows"] = len(part)
        if part.empty:
            continue
        a = part[features].to_numpy(dtype=float)
        b = part[[f"{c}_wide" for c in features]].to_numpy(dtype=float)
        close = np.isclose(a, b, rtol=rtol, atol=atol) | (np.isnan(a) & np.isnan(b))
        out[f"{label}_features_differing"] = {
            f: int(n) for f, n in zip(features, (~close).sum(axis=0), strict=True) if n
        }
        out[f"{label}_share_cells_differing"] = float((~close).mean())
        scale = np.nanstd(b, axis=0)
        gap = np.abs(a - b) / np.where(scale > 0, scale, np.nan)
        out[f"{label}_median_gap_in_sd"] = float(np.nanmedian(gap[~close]) if (~close).any() else 0)
    return out


def print_check(figures: dict) -> None:
    print("\n=== leak check against features_wide.parquet ===")
    print(
        f"upcoming rows {figures['rows']}, matched to a wide row {figures['matched']}, no match"
        f" (did not play) {figures['unmatched']}"
    )
    for label in ("exact", "first_both", "first_own", "later"):
        if f"{label}_features_differing" not in figures:
            print(f"{label}: no matched rows")
            continue
        diff = figures[f"{label}_features_differing"]
        print(
            f"{label}: {figures[f'{label}_rows']} matched rows, {len(diff)} features differ in"
            f" at least one row, {figures[f'{label}_share_cells_differing']:.2%} of cells,"
            f" median gap where they differ {figures[f'{label}_median_gap_in_sd']:.3f} sd"
        )
        if label != "later":
            print("    differing:", ", ".join(f"{k} ({v})" for k, v in sorted(diff.items())))


# --------------------------------------------------------------------------- command line


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    today = utcnow().astimezone(ET).date()
    p = argparse.ArgumentParser(prog="python -m nbaprops.upcoming", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: the tidy dir")
    p.add_argument("--as-of", type=date.fromisoformat, default=today)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--schedule", choices=["auto", "games", "espn"], default="auto")
    p.add_argument("--check-against", type=Path, help="features_wide.parquet, for a past --as-of")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or args.tidy_dir
    rows, left, schedule = build(
        args.tidy_dir, args.as_of, args.days, schedule_source=args.schedule
    )
    if rows.empty:
        print(f"as of {args.as_of}: no scheduled games in the {args.days} days; nothing written")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out_dir / "upcoming.parquet", index=False)
    left.to_parquet(out_dir / "upcoming_left_out.parquet", index=False)
    print(f"as of {args.as_of}: {len(schedule)} scheduled games over {args.days} days")
    print(
        f"{len(rows)} player rows, {rows.espn_player_id.nunique()} players, "
        f"{len(rows.columns) - len(KEYS)} features"
    )
    print(
        rows.groupby("days_ahead")
        .agg(games=("espn_game_id", "nunique"), rows=("team", "size"))
        .to_string()
    )
    print(f"left out: {len(left)} players (see upcoming_left_out.parquet)")
    if args.check_against is not None:
        ids = sorted(rows.espn_game_id.unique())
        wide_rows = pd.read_parquet(args.check_against, filters=[("espn_game_id", "in", ids)])
        print_check(compare_with_wide(rows, wide_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
