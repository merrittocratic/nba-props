"""Game-flow features for the wide table: the remaining Part D entries of the EDA catalog
(D1 shot creation, D2 shot mix, D3 garbage time, D4 foul trouble, D6 lineup stability,
D7 pace, D8 scoring by quarter, D9 rebound chances).

Expected (written before building, 2026-12-02): about 100 new features. Most are blank
only early in a player's history (the first 3 to 10 games) or where a ratio has too little
behind it. Shares sit in 0 to 1, pace ratios near 1.0 (within about 0.95 to 1.05), shot
quality near 1.0 points per shot, expected rebound chances near 17 per 36 minutes. No
claim is made about how much any of them helps a model; EDA D3 and D9 said exclude and
they are in anyway (start wide).

Observed (2026-12-02, seasons through 2024-25): the guesses held except one number. 77
features. Blank shares run from 0.3% to 33% (shot quality, 5 shots a game over 10 or 20
games needed). Expected rebound chances come out near 78 per 36 minutes, not 17: a chance
is every rebound by either team, and a game has about 95 of them.

Every figure is built from games BEFORE the one in the row, except the two late features
(group "availability", like the starting lineup itself):

    team_five_same_as_last      tonight's starting five equals the team's previous five
    team_playmaker_out*         the top playmaker (judged from earlier games) sits tonight

The league-wide tables (league pace, points per shot by zone) use only games on EARLIER
calendar days (Eastern time), so games played the same day are never in them. Player and
team windows count the player's (or team's) own previous games.

Definitions follow the EDA scripts: eda/12_foul_trouble.py (personal fouls, trouble =
2+ in the first quarter or 3+ by half-time), eda/13_garbage_time.py (fourth-quarter game
time while the margin before the play is 20+), eda/14_rebound_chances.py (every rebound,
either team, in his stints), eda/15_shot_creation.py (playmaker out), eda/16_shot_mix.py
(five zones), eda/17_lineup_stability.py, eda/18_pace.py, eda/19_scoring_by_quarter.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nbaprops.rolling import prior, ratio

PLAYER, TEAM = ["espn_player_id"], ["team"]
WINDOWS = (5, 10, 20)
GAME_FLOW, SHOTS, ON_FLOOR, ROLE, LATE = "game flow", "shots", "on floor", "role", "availability"

# D3 garbage time
MARGIN, FOURTH, FOURTH_START = 20, 4, 3 * 720
GARBAGE_GAME_MINUTES = 3  # a game "has garbage time" at this many minutes
# D4 foul trouble
NOT_PERSONAL = "technical|no foul"
# D2 shot mix: the EDA's court geometry
HOOP_X, CORNER_SIDE, CORNER_DEPTH = 25, 21, 14
SZONES = ["rim", "short", "mid", "corner", "above"]
ZONE_WORDS = {
    "rim": "rim", "short": "short", "mid": "mid-range", "corner": "corner three",
    "above": "above-the-break three",
}  # fmt: skip
MIN_LEAGUE_SHOTS = 200  # shots in a zone before the league figure is trusted
# D7 pace: league figure over this many days before tonight
LEAGUE_DAYS, MIN_LEAGUE_GAMES = 365, 50
# D1 playmaker out (as eda/15_shot_creation.py)
OUT_LOOKBACK, OUT_GAMES, OUT_MINUTES, PLAYMAKER_WINDOW = 5, 3, 15, 20


def games_needed(w: int) -> int:
    """Earlier games a rolling figure needs before it is shown."""
    return max(3, w // 2)


class Out:
    """feature name -> (values, group, meaning), values as arrays in the table's row order."""

    def __init__(self) -> None:
        self.items: dict[str, tuple[np.ndarray, str, str]] = {}

    def add(self, name: str, values, group: str, meaning: str) -> None:
        self.items[name] = (np.asarray(values, dtype=float), group, meaning)


# --------------------------------------------------------------------------- raw tables


def shot_zone(shots: pd.DataFrame) -> pd.Series:
    """The EDA's five zones (rim, short, mid, corner, above) for rows of shots."""
    x, y = shots.x.astype(float), shots.y.astype(float)
    three = shots.points_attempted.astype(float) == 3
    corner = three & ((x - HOOP_X).abs() >= CORNER_SIDE) & (y <= CORNER_DEPTH)
    dist = shots.shot_distance.astype(float)
    choices = [corner, three, dist <= 4, dist <= 14]
    return pd.Series(
        np.select(choices, ["corner", "above", "rim", "short"], default="mid"), index=shots.index
    )


def player_game_plays(plays: pd.DataFrame) -> pd.DataFrame:
    """Per player per game, counted from the plays table: personal fouls by period, points
    by period, points off assisted makes, shots and field-goal points by zone."""
    ev = plays[plays.player_id.notna()]
    cat = ev.category.astype(str)
    kind = ev.type.astype(str).str.lower()
    foul = (cat == "foul") & ~kind.str.contains(NOT_PERSONAL)
    shot = cat == "shot"
    pts = ev.score_value.where(cat.isin(["shot", "free_throw"]), 0)
    first, second, fourth = ev.period == 1, ev.period <= 2, ev.period == FOURTH
    out = pd.DataFrame(
        {
            "espn_game_id": ev.espn_game_id.astype(str),
            "espn_player_id": ev.player_id.astype(str),
            "fouls_q1": (foul & first).astype(int),
            "fouls_half": (foul & second).astype(int),
            "pts_q1": pts.where(first, 0),
            "pts_q4": pts.where(fourth, 0),
            "pts_all": pts,
            "pts_assisted": ev.score_value.where(shot & ev.assist_id.notna(), 0),
            "fg_points": ev.score_value.where(shot, 0),
            "shots": shot.astype(int),
        }
    )
    zone = shot_zone(ev[shot]).reindex(ev.index)
    for z in SZONES:
        here = zone == z
        out[f"n_{z}"] = here.astype(int)
        out[f"p_{z}"] = ev.score_value.where(here, 0)
    return out.groupby(["espn_game_id", "espn_player_id"], as_index=False).sum()


def garbage_plays(plays: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(plays with the game id as text, the fourth-quarter plays that are garbage time, with
    the seconds of game time each one covers).

    Garbage time is fourth-quarter game time while the score margin BEFORE the play is
    MARGIN or more (eda/13_garbage_time.py). Overtime is not counted.
    """
    cols = ["espn_game_id", "period", "game_seconds", "category", "home_score", "away_score",
            "stint"]  # fmt: skip
    p = plays[cols]
    p = p.assign(espn_game_id=p.espn_game_id.astype(str))
    margin = (p.home_score - p.away_score).abs()
    p = p.assign(margin_before=margin.groupby(p.espn_game_id).shift(1).fillna(0))
    q4 = p[p.period == FOURTH].copy()
    before = q4.groupby("espn_game_id").game_seconds.shift(1).fillna(FOURTH_START)
    q4["seconds"] = (q4.game_seconds - before).clip(lower=0)
    return p, q4[q4.margin_before >= MARGIN]


def floor_table(plays: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Per player per game, from stints: seconds on the floor, rebound chances (every
    rebound by either team while he was on it) and seconds of garbage time."""
    p, q4 = garbage_plays(plays)
    per_stint = q4.groupby(["espn_game_id", "stint"], as_index=False).seconds.sum()
    per_stint = per_stint.rename(columns={"seconds": "g_seconds"})
    rebounds = p[p.category.astype(str) == "rebound"]
    chances = rebounds.groupby(["espn_game_id", "stint"]).size().rename("chances").reset_index()
    parts = []
    for col in ("home_players", "away_players"):
        long = stints[["espn_game_id", "stint", "seconds", col]].explode(col)
        parts.append(long.rename(columns={col: "espn_player_id"}))
    floor = pd.concat(parts, ignore_index=True).dropna(subset=["espn_player_id"])
    floor["espn_game_id"] = floor.espn_game_id.astype(str)
    floor["espn_player_id"] = floor.espn_player_id.astype(str)
    floor = floor.merge(per_stint, on=["espn_game_id", "stint"], how="left")
    floor = floor.merge(chances, on=["espn_game_id", "stint"], how="left")
    floor[["g_seconds", "chances"]] = floor[["g_seconds", "chances"]].fillna(0)
    return floor.groupby(["espn_game_id", "espn_player_id"], as_index=False)[
        ["seconds", "g_seconds", "chances"]
    ].sum()


def game_table(plays: pd.DataFrame) -> pd.DataFrame:
    """Per game: garbage-time minutes (both teams share them) and rebound chances."""
    p, q4 = garbage_plays(plays)
    out = pd.DataFrame({"espn_game_id": p.espn_game_id.unique()}).set_index("espn_game_id")
    out["game_garbage"] = (q4.groupby("espn_game_id").seconds.sum() / 60).reindex(out.index)
    out["game_garbage"] = out.game_garbage.fillna(0)
    rebounds = p[p.category.astype(str) == "rebound"]
    out["game_chances"] = rebounds.groupby("espn_game_id").size().reindex(out.index).fillna(0)
    return out.reset_index()


def eastern_date(tip: pd.Series) -> pd.Series:
    """Calendar day of tip-off in US Eastern time, as a naive timestamp."""
    return tip.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)


def league_before(day: pd.DataFrame, days: int | None = None) -> pd.DataFrame:
    """For each calendar day, the column totals over games on EARLIER days only.

    `day` has one row per calendar day (index: the day) with additive columns. The result
    is indexed the same way: row d holds the sum over days strictly before d (and, when
    `days` is given, no more than `days` days before d). Games played on day d itself are
    never in row d.
    """
    full = day.sort_index()
    daily = full.reindex(pd.date_range(full.index.min(), full.index.max(), freq="D"), fill_value=0)
    running = daily.cumsum()
    through_yesterday = running.shift(1, fill_value=0)
    if days is not None:
        through_yesterday = through_yesterday - running.shift(days + 1, fill_value=0)
    return through_yesterday.reindex(full.index)


# --------------------------------------------------------------------------- helpers


def side(p: pd.DataFrame, table: pd.DataFrame, names: list[str]):
    """Team-game figures (table has espn_game_id and team) for the player's team and for
    tonight's opponent, as arrays in p's row order."""
    own = p[["espn_game_id", "team"]].merge(table, on=["espn_game_id", "team"], how="left")
    other = table.rename(columns={"team": "opponent"})
    opp = p[["espn_game_id", "opponent"]].merge(other, on=["espn_game_id", "opponent"], how="left")
    return {c: own[c].to_numpy() for c in names}, {c: opp[c].to_numpy() for c in names}


def rolling_team(tg: pd.DataFrame, cols: list[str], w: int) -> pd.DataFrame:
    """Each team's average of `cols` over its previous w games (tg is in team, time order)."""
    return prior(tg, TEAM, cols, w, min_periods=games_needed(w))


# --------------------------------------------------------------------------- D6, D7


def lineup_features(p: pd.DataFrame, tg: pd.DataFrame, out: Out) -> None:
    """D6: how settled the team's starting five is (starters come from the box score)."""
    five = (
        p[p.starter]
        .groupby(["espn_game_id", "team"])
        .espn_player_id.agg(lambda s: " ".join(sorted(s)))
    )
    t = tg[["espn_game_id", "team"]].merge(five.rename("five").reset_index(), how="left")
    code = pd.Series(pd.factorize(t.five)[0], index=t.index).where(t.five.notna())
    by_team = code.groupby(t.team, sort=False)
    last, last2 = by_team.shift(1), by_team.shift(2)
    table = t[["espn_game_id", "team"]].copy()
    for w in WINDOWS:
        counts = np.full(len(t), np.nan)
        for idx in t.groupby("team", sort=False).indices.values():
            c = code.to_numpy()[idx]
            for i in range(w, len(c)):
                window = c[i - w : i]
                if not np.isnan(window).any():
                    counts[idx[i]] = len(set(window))
        table[f"lineups_{w}"] = counts
    table["two_same"] = (last == last2).where(last.notna() & last2.notna()).astype(float)
    table["same_as_last"] = (code == last).where(code.notna() & last.notna()).astype(float)
    names = [f"lineups_{w}" for w in WINDOWS] + ["two_same", "same_as_last"]
    own, _ = side(p, table, names)
    for w in WINDOWS:
        out.add(f"team_lineups_{w}", own[f"lineups_{w}"], GAME_FLOW,
                f"Different starting fives his team used in its previous {w} games"
                " (1 = the same five every night)")  # fmt: skip
    out.add("team_last_two_fives_same", own["two_same"], GAME_FLOW,
            "His team's last two starting fives were the same (1 or 0)")  # fmt: skip
    out.add("team_five_same_as_last", own["same_as_last"], LATE,
            "Tonight's starting five is the same as the team's previous game's (1 or 0); read"
            " from tonight's lineup")  # fmt: skip
    starts = prior(p.assign(s=p.starter.astype(float)), PLAYER, ["s"], 10, "sum", 10).s
    part = ((starts >= 1) & (starts <= 9)).astype(float).where(starts.notna())
    out.add("part_time_starter", part, ROLE,
            "Started 1 to 9 of his previous 10 games (1 or 0)")  # fmt: skip


def league_pace(tg: pd.DataFrame) -> pd.DataFrame:
    """League pace (possessions per team per game, both teams averaged) on each game day,
    from games in the LEAGUE_DAYS days before that day. Returns espn_game_id, league_pace."""
    games = tg.drop_duplicates("espn_game_id")[["espn_game_id", "tip_utc", "pace"]]
    games = games.assign(day=eastern_date(games.tip_utc), n=1.0)
    day = games.groupby("day")[["pace", "n"]].sum()
    before = league_before(day, LEAGUE_DAYS)
    mean = (before.pace / before.n.where(before.n >= MIN_LEAGUE_GAMES)).rename("league_pace")
    return games[["espn_game_id", "day"]].merge(mean, left_on="day", right_index=True, how="left")[
        ["espn_game_id", "league_pace"]
    ]


def pace_features(p: pd.DataFrame, tg: pd.DataFrame, out: Out) -> None:
    """D7: expected game pace against his own team's usual pace."""
    lg = league_pace(tg)
    t = tg[["espn_game_id", "team"]].merge(lg, on="espn_game_id", how="left")
    table = t.copy()
    for w in WINDOWS:
        table[f"pace_{w}"] = rolling_team(tg, ["pace"], w).pace.to_numpy()
    names = ["league_pace"] + [f"pace_{w}" for w in WINDOWS]
    own, opp = side(p, table, names)
    out.add("league_pace_prior", own["league_pace"], GAME_FLOW,
            f"League pace (possessions per team per game) over games in the previous {LEAGUE_DAYS}"
            " days, not counting games played today")  # fmt: skip
    for w in WINDOWS:
        mine, theirs, league = own[f"pace_{w}"], opp[f"pace_{w}"], own["league_pace"]
        words = f"over the two teams' previous {w} games"
        out.add(f"exp_pace_{w}", (mine + theirs) / 2, GAME_FLOW,
                f"Expected pace tonight: the average of the two teams' pace {words}")  # fmt: skip
        out.add(f"exp_pace_ratio_{w}", (mine + theirs) / 2 / mine, GAME_FLOW,
                f"Expected pace tonight divided by his own team's usual pace {words}")  # fmt: skip
        adjusted = mine + theirs - league
        out.add(f"exp_pace_vs_league_{w}", adjusted, GAME_FLOW,
                f"Expected pace tonight: league pace plus each team's gap {words}")  # fmt: skip
        out.add(f"exp_pace_vs_league_ratio_{w}", adjusted / mine, GAME_FLOW,
                "League-adjusted expected pace tonight divided by his own team's usual pace "
                + words)  # fmt: skip


# --------------------------------------------------------------------------- D3, D9


def garbage_features(p, tg, h, game, out: Out) -> None:
    """D3: how much of his time, and his team's and opponent's games, is garbage time."""
    for w in WINDOWS:
        mp = games_needed(w)
        s = prior(h, PLAYER, ["g_min", "g_total"], w, "sum", mp)
        clean = prior(h, PLAYER, ["clean"], w, "mean", mp).clean
        out.add(f"clean_minutes_avg{w}", clean, GAME_FLOW,
                f"Average minutes outside garbage time over his previous {w} games")  # fmt: skip
        out.add(f"garbage_share_{w}", ratio(s.g_min, s.g_total, 20), GAME_FLOW,
                f"Share of his minutes that came in garbage time over his previous {w} games"
                " (fourth quarter, margin 20+)")  # fmt: skip
    t = tg[["espn_game_id", "team"]].merge(game, on="espn_game_id", how="left")
    t["flag"] = (t.game_garbage >= GARBAGE_GAME_MINUTES).astype(float).where(t.game_garbage.notna())
    table = t[["espn_game_id", "team"]].copy()
    for w in WINDOWS:
        r = rolling_team(t, ["flag", "game_garbage"], w)
        table[f"flag_{w}"], table[f"minutes_{w}"] = r.flag.to_numpy(), r.game_garbage.to_numpy()
    names = [f"{k}_{w}" for k in ("flag", "minutes") for w in WINDOWS]
    own, opp = side(p, table, names)
    for who, prefix, words in ((own, "team", "His team's"), (opp, "opp", "Tonight's opponent's")):
        for w in WINDOWS:
            out.add(f"{prefix}_garbage_games_{w}", who[f"flag_{w}"], GAME_FLOW,
                    f"{words} share of its previous {w} games with {GARBAGE_GAME_MINUTES}+"
                    " minutes of garbage time")  # fmt: skip
            out.add(f"{prefix}_garbage_minutes_{w}", who[f"minutes_{w}"], GAME_FLOW,
                    f"{words} average garbage-time minutes per game over its previous {w}"
                    " games")  # fmt: skip


def rebound_features(p, tg, h, game, out: Out) -> None:
    """D9: rebound chances (every rebound while he is on the floor) and his share of them."""
    length = p.groupby("espn_game_id").minutes.sum().div(10).rename("game_minutes")
    t = tg[["espn_game_id", "team"]].merge(game[["espn_game_id", "game_chances"]], how="left")
    t = t.merge(length.reset_index(), on="espn_game_id", how="left")
    t["per48"] = t.game_chances / t.game_minutes.where(t.game_minutes > 0) * 48
    table = t[["espn_game_id", "team"]].copy()
    for w in WINDOWS:
        table[f"per48_{w}"] = rolling_team(t, ["per48"], w).per48
    own, opp = side(p, table, [f"per48_{w}" for w in WINDOWS])
    for w in WINDOWS:
        expected = (own[f"per48_{w}"] + opp[f"per48_{w}"]) / 2 * 36 / 48
        s = prior(h, PLAYER, ["reb_c", "chances", "floor_minutes"], w, "sum", games_needed(w))
        share = ratio(s.reb_c, s.chances, 3 * w)
        out.add(f"exp_reb_chances_{w}", expected, ON_FLOOR,
                "Expected rebound chances per 36 minutes tonight (any rebound by either team"
                f" while he is on the floor): the two teams' average over their previous {w}"
                " games")  # fmt: skip
        out.add(f"reb_chance_share_{w}", share, ON_FLOOR,
                f"His rebounds divided by the rebound chances while he was on the floor, over"
                f" his previous {w} games")  # fmt: skip
        out.add(f"reb_chances_per36_{w}", ratio(s.chances, s.floor_minutes, 10) * 36, ON_FLOOR,
                f"Rebound chances per 36 minutes on the floor, his previous {w} games")  # fmt: skip
        out.add(f"reb_share_x_exp_chances_{w}", share.to_numpy() * expected, ON_FLOOR,
                f"His rebound share over his previous {w} games times tonight's expected"
                " rebound chances per 36 minutes")  # fmt: skip


# --------------------------------------------------------------------------- D4, D8, D1, D2


def foul_features(h, out: Out) -> None:
    """D4: how often he gets into early foul trouble."""
    for w in WINDOWS:
        mp = games_needed(w)
        s = prior(h, PLAYER, ["trouble", "fouls_half"], w, "mean", mp)
        out.add(f"early_foul_trouble_{w}", s.trouble, GAME_FLOW,
                f"Share of his previous {w} games with foul trouble (2+ personal fouls in the"
                " first quarter or 3+ by half-time)")  # fmt: skip
        out.add(f"first_half_fouls_avg{w}", s.fouls_half, GAME_FLOW,
                f"First-half personal fouls per game over his previous {w} games")  # fmt: skip


def quarter_features(h, out: Out) -> None:
    """D8: how much of his scoring comes in the first and fourth quarters."""
    for w in WINDOWS:
        s = prior(h, PLAYER, ["pts_q1", "pts_q4", "pts_all"], w, "sum", games_needed(w))
        out.add(f"q1_points_share_{w}", ratio(s.pts_q1, s.pts_all, 2 * w), GAME_FLOW,
                f"Share of his points scored in the first quarter over his previous {w}"
                " games")  # fmt: skip
        out.add(f"q4_points_share_{w}", ratio(s.pts_q4, s.pts_all, 2 * w), GAME_FLOW,
                f"Share of his points scored in the fourth quarter over his previous {w}"
                " games")  # fmt: skip


def creation_features(h, out: Out) -> None:
    """D1 (early part): the share of his points that did not come off an assist."""
    for w in WINDOWS:
        s = prior(h, PLAYER, ["pts_assisted", "pts_all"], w, "sum", games_needed(w))
        out.add(f"self_created_share_{w}", 1 - ratio(s.pts_assisted, s.pts_all, 2 * w), SHOTS,
                f"Share of his points not scored off a teammate's assist (free throws count as"
                f" self-created) over his previous {w} games")  # fmt: skip


def playmaker_out(p: pd.DataFrame, dressed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per team-game: who the team's top playmaker was going in, and whether he is out.

    The playmaker is the rotation player with the most assists per game over the team's
    previous PLAYMAKER_WINDOW games this season (10+ needed); rotation = played in at least
    OUT_GAMES of the previous OUT_LOOKBACK team games, averaging OUT_MINUTES+. Who he is
    comes from earlier games; whether he is out is read from tonight's box score.
    """
    # Out tonight = not available (wide.dressed_tonight), never "logged no minutes": his
    # minutes tonight are tonight's result (found by the leak audit, 2026-12-02).
    if dressed is None:
        dressed = p[["team", "team_game_no", "espn_player_id"]]
    available = set(zip(dressed.team, dressed.team_game_no, dressed.espn_player_id, strict=True))
    rows = []
    for (_, team), g in p.groupby(["season", "team"], sort=False):
        minutes = g.pivot_table(index="team_game_no", columns="espn_player_id", values="minutes")
        minutes = minutes.fillna(0)
        assists = g.pivot_table(index="team_game_no", columns="espn_player_id", values="ast")
        assists = assists.fillna(0)
        played = minutes > 0
        before = played.shift(1).rolling(OUT_LOOKBACK, min_periods=OUT_LOOKBACK).sum()
        average = minutes.shift(1).rolling(OUT_LOOKBACK).sum() / before.replace(0, np.nan)
        rotation = (before >= OUT_GAMES) & (average >= OUT_MINUTES)
        games_played = played.shift(1).rolling(PLAYMAKER_WINDOW, min_periods=10).sum()
        per_game = assists.shift(1).rolling(PLAYMAKER_WINDOW, min_periods=10).sum()
        per_game = (per_game / games_played.replace(0, np.nan)).where(rotation)
        ok = per_game.notna().any(axis=1)
        if not ok.any():
            continue
        top = per_game[ok].idxmax(axis=1)
        best = per_game[ok].max(axis=1)
        gone = [(team, no, who) not in available for no, who in top.items()]
        rows.append(
            pd.DataFrame(
                {
                    "team": team,
                    "team_game_no": top.index,
                    "playmaker": top.to_numpy(),
                    "playmaker_out": np.asarray(gone, dtype=float),
                    "playmaker_ast": best.to_numpy(),
                }
            )  # fmt: skip
        )
    cols = ["team", "team_game_no", "playmaker", "playmaker_out", "playmaker_ast"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def playmaker_features(p: pd.DataFrame, f: dict, out: Out, dressed=None) -> None:
    """D1 (late part): the top playmaker is out tonight."""
    pm = p[["team", "team_game_no"]].merge(
        playmaker_out(p, dressed), on=["team", "team_game_no"], how="left"
    )
    gone = pm.playmaker_out.to_numpy()
    out.add("team_playmaker_out", gone, LATE,
            "His team's top playmaker (most assists per game over the team's previous 20"
            " games) is out tonight (1 or 0); read from tonight's box score")  # fmt: skip
    out.add("team_playmaker_out_ast", gone * pm.playmaker_ast.to_numpy(), LATE,
            "Assists per game of the top playmaker if he is out tonight, else 0")  # fmt: skip
    for w in (10, 20):
        name = f"assisted_share_{w}"
        if name in f:
            out.add(f"playmaker_out_x_assisted_share_{w}", gone * np.asarray(f[name]), LATE,
                    "Top playmaker out tonight (1 or 0) times the share of his made shots that"
                    f" were assisted over his previous {w} games")  # fmt: skip


def shot_quality_features(p, h, out: Out) -> None:
    """D2: points per shot his zone mix would earn at league-average accuracy by zone.

    The league table is a running table: points per shot by zone over every game played on
    an EARLIER calendar day (Eastern time), all seasons in the data. A zone with fewer than
    MIN_LEAGUE_SHOTS shots so far leaves the figure blank.
    """
    day = h.pop("day")
    n_cols, p_cols = [f"n_{z}" for z in SZONES], [f"p_{z}" for z in SZONES]
    league = h.groupby(day)[[*n_cols, *p_cols]].sum()
    before = league_before(league)
    ppz = pd.DataFrame(
        {z: before[f"p_{z}"] / before[f"n_{z}"].where(before[f"n_{z}"] >= MIN_LEAGUE_SHOTS)
         for z in SZONES}
    )  # fmt: skip
    tonight = ppz.reindex(day.to_numpy()).set_axis(p.index)
    for w in WINDOWS:
        s = prior(h, PLAYER, [*n_cols, "shots", "fg_points"], w, "sum", games_needed(w))
        enough = s.shots >= 5 * w
        # a zone he never shot from adds nothing, even where the league has no figure yet
        terms = [(s[f"n_{z}"] / s.shots * tonight[z]).where(s[f"n_{z}"] > 0, 0.0) for z in SZONES]
        quality = sum(terms).where(enough)
        own = (s.fg_points / s.shots).where(enough)
        out.add(f"shot_quality_{w}", quality, SHOTS,
                "Points per shot his shot mix would earn at league-average accuracy from each"
                f" zone, mix over his previous {w} games (league figures from earlier days'"
                " games only)")  # fmt: skip
        out.add(f"points_per_shot_{w}", own, SHOTS,
                f"His own field-goal points per shot over his previous {w} games")  # fmt: skip
        out.add(f"shot_quality_gap_{w}", own - quality, SHOTS,
                f"His own points per shot minus the points per shot his mix earns at league"
                f" accuracy, over his previous {w} games")  # fmt: skip


# --------------------------------------------------------------------------- entry point


def features(p: pd.DataFrame, tg: pd.DataFrame, plays, stints, f: dict, dressed=None) -> dict:
    """Feature name -> (values in p's row order, group, plain-English meaning).

    p: one row per player-game with a 0..n-1 index, sorted by player and time (wide.build);
    tg: one row per team-game, sorted by team and time; f: the features built so far.
    """
    out = Out()
    lineup_features(p, tg, out)
    pace_features(p, tg, out)
    playmaker_features(p, f, out, dressed)
    if plays is not None:
        in_plays = set(plays.espn_game_id.astype(str))
        pgp = player_game_plays(plays)
        m = p[["espn_game_id", "espn_player_id"]].merge(
            pgp, on=["espn_game_id", "espn_player_id"], how="left"
        )
        have = p.espn_game_id.isin(in_plays).to_numpy()
        data = [c for c in pgp.columns if c not in ("espn_game_id", "espn_player_id")]
        m[data] = m[data].fillna(0).where(pd.Series(have, index=m.index), axis=0)
        m.index = p.index
        h = pd.concat([p[["espn_player_id", "season", "minutes", "reb"]], m[data]], axis=1)
        h["trouble"] = ((h.fouls_q1 >= 2) | (h.fouls_half >= 3)).astype(float).where(have)
        h["day"] = eastern_date(p.tip_utc)
        foul_features(h, out)
        quarter_features(h, out)
        creation_features(h, out)
        shot_quality_features(p, h, out)
        if stints is not None:
            fl = floor_table(plays, stints)
            fm = p[["espn_game_id", "espn_player_id"]].merge(
                fl, on=["espn_game_id", "espn_player_id"], how="left"
            )
            fm.index = p.index
            h["g_min"] = np.minimum(fm.g_seconds / 60, p.minutes)
            h["clean"] = p.minutes - h.g_min
            h["g_total"] = p.minutes.where(h.g_min.notna())
            h["reb_c"] = p.reb.where(fm.chances.notna())
            h["chances"] = fm.chances
            h["floor_minutes"] = fm.seconds / 60
            game = game_table(plays)
            garbage_features(p, tg, h, game, out)
            rebound_features(p, tg, h, game, out)
    return {name: (v, meaning, group) for name, (v, group, meaning) in out.items.items()}
