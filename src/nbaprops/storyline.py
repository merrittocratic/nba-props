"""Entry point: python -m nbaprops.storyline [--tidy-dir data/mini/tidy_long] [--season 2027]
    [--team "Golden State Warriors"] [--player "Stephen Curry"] [--build-dir data/mini/site_build]

Season-to-date team and player tables for a storyline data packet (the skill in
.claude/skills/storyline-data-packet): one set of definitions, so two packets never disagree
about what a rating or a rank is. It reads the tidy tables only (games, box_scores, and for two
functions stints and plays), makes no request and writes nothing. Descriptive only: no model is
fitted or scored here, and no forecast is compared with an outcome.

Regular-season games only (season_type 2) unless asked. `season` is the year a season ends in
(2027 is 2026-27); the default is the latest season in games.parquet.

Definitions (the usual box-score estimates; say so when a number is quoted).
  possessions   0.5 * (own + opponent) of FGA + 0.44 * FTA - OREB + TOV, so both teams of a game
                have the same count
  off_rtg       points per 100 possessions; def_rtg the opponent's; net_rtg the difference
  pace          possessions per 48 minutes (team minutes / 5 is the game's length)
  efg           (FGM + 0.5 * 3PM) / FGA
  ts            points / (2 * (FGA + 0.44 * FTA))
  tov_pct       TOV / (FGA + 0.44 * FTA + TOV)
  oreb_pct      OREB / (OREB + opponent DREB); dreb_pct is 1 - the opponent's oreb_pct
  ft_rate       FTA / FGA;  fg3a_rate  3PA / FGA;  ast_rate  AST / FGM
  usage         100 * (FGA + 0.44 * FTA + TOV) * (team minutes / 5)
                / (minutes * team (FGA + 0.44 * FTA + TOV)), over the games he played
Season figures are made from summed totals, never from an average of per-game ratios.

Ranks. rank 1 is best: highest for most columns, lowest for LOWER_IS_BETTER (what a team
allows, and turnovers). Pace has no better end; rank 1 is the fastest. Team ranks are among the
teams in the table (30 in a regular season). Player ranks are among qualifiers only, and
`player_season` returns the pool's size and rule: quote both with every player rank.

On and off the floor (`on_off`) is from the stints table: the team's points for and against per
48 minutes with the player on the floor and with him off it, in the games he played. It is per
48 minutes, not per 100 possessions, and it says who he played with as much as how he played.

Shot zones (`shot_zones`) are from the plays table's shot rows: rim (two-point shots within 4
feet), short mid-range (4 to 14 feet), long mid-range (two-point shots past 14 feet), three.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REGULAR = 2
COUNTS = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
          "stl", "blk", "tov", "pf"]  # fmt: skip
# rank 1 = lowest
LOWER_IS_BETTER = {
    "opp_ppg", "def_rtg", "opp_efg", "opp_ts", "tov_pct", "opp_oreb_pct", "opp_ft_rate",
    "opp_fg3_pct", "opp_fg3a_rate", "opp_ast_rate", "tov", "losses", "pf",
}  # fmt: skip
TEAM_RANKED = [
    "win_pct", "ppg", "opp_ppg", "margin", "off_rtg", "def_rtg", "net_rtg", "pace", "efg",
    "opp_efg", "ts", "tov_pct", "opp_tov_pct", "oreb_pct", "dreb_pct", "ft_rate", "opp_ft_rate",
    "fg3a_rate", "fg3_pct", "opp_fg3a_rate", "opp_fg3_pct", "ast_rate", "stl", "blk",
]  # fmt: skip
PLAYER_RANKED = ["mpg", "ppg", "rpg", "apg", "fg3m_pg", "stl_pg", "blk_pg", "ts", "usage",
                 "pts_per36", "reb_per36", "ast_per36", "plus_minus_pg"]  # fmt: skip
ZONES = ["rim", "short_mid", "long_mid", "three"]
CLOSE_MARGIN = 5  # a close game: decided by this many points or fewer
MIN_TEAM_GAMES = 5  # fewer games than this in a season: an All-Star side, not a team


# --------------------------------------------------------------------------- loading


def load(tidy_dir: Path, season: int | None = None, season_type: int | None = REGULAR):
    """(games, box) of one season: finished games only, box rows of those games."""
    tidy_dir = Path(tidy_dir)
    games = pd.read_parquet(tidy_dir / "games.parquet")
    season = int(games.season.max()) if season is None else season
    games = games[(games.season == season) & (games.status == "STATUS_FINAL")]
    if season_type is not None:
        games = games[games.season_type == season_type]
    # ESPN files the All-Star games under the regular season: a team with a handful of games
    # (Team Stars, Team World) is not a team, and its games are left out
    counts = pd.concat([games.home_team, games.away_team]).value_counts()
    real = set(counts[counts >= min(MIN_TEAM_GAMES, counts.max())].index)
    games = games[games.home_team.isin(real) & games.away_team.isin(real)]
    games = games.sort_values("tip_utc", kind="stable").reset_index(drop=True)
    box = pd.read_parquet(tidy_dir / "box_scores.parquet")
    box = box[box.espn_game_id.isin(set(games.espn_game_id))].reset_index(drop=True)
    return games, box


def freshness(games: pd.DataFrame) -> dict:
    """What the tables hold: say this at the top of every packet."""
    return {
        "season": int(games.season.max()) if len(games) else None,
        "games": int(len(games)),
        "first_day": str(games.game_date_et.min()) if len(games) else None,
        "latest_day": str(games.game_date_et.max()) if len(games) else None,
    }


# --------------------------------------------------------------------------- teams


def _safe(num, den):
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def add_rates(t: pd.DataFrame) -> pd.DataFrame:
    """The rate columns from a table of totals with own and opp_ counts, `minutes` and
    `games`. Used for one game and for sums over games alike."""
    t = t.copy()
    own = t.fga + 0.44 * t.fta - t.oreb + t.tov
    opp = t.opp_fga + 0.44 * t.opp_fta - t.opp_oreb + t.opp_tov
    t["poss"] = 0.5 * (own + opp)
    t["off_rtg"] = _safe(100 * t.pts, t.poss)
    t["def_rtg"] = _safe(100 * t.opp_pts, t.poss)
    t["net_rtg"] = t.off_rtg - t.def_rtg
    t["pace"] = _safe(48 * t.poss, t.minutes / 5)
    for pre in ("", "opp_"):
        g = lambda c, pre=pre: t[pre + c]  # noqa: E731
        t[pre + "efg"] = _safe(g("fgm") + 0.5 * g("fg3m"), g("fga"))
        t[pre + "ts"] = _safe(g("pts"), 2 * (g("fga") + 0.44 * g("fta")))
        t[pre + "tov_pct"] = _safe(g("tov"), g("fga") + 0.44 * g("fta") + g("tov"))
        t[pre + "ft_rate"] = _safe(g("fta"), g("fga"))
        t[pre + "fg3a_rate"] = _safe(g("fg3a"), g("fga"))
        t[pre + "fg3_pct"] = _safe(g("fg3m"), g("fg3a"))
        t[pre + "ast_rate"] = _safe(g("ast"), g("fgm"))
    t["oreb_pct"] = _safe(t.oreb, t.oreb + t.opp_dreb)
    t["opp_oreb_pct"] = _safe(t.opp_oreb, t.opp_oreb + t.dreb)
    t["dreb_pct"] = 1 - t.opp_oreb_pct
    return t


def team_games(games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game, in date order: opponent, result, own and opponent box
    totals, the rates of that game, days of rest."""
    played = box[~box.did_not_play.fillna(False)]
    sums = played.groupby(["espn_game_id", "team"], as_index=False)[[*COUNTS, "minutes"]].sum()
    g = games[["espn_game_id", "tip_utc", "game_date_et", "home_team", "away_team",
               "home_score", "away_score"]]  # fmt: skip
    rows = sums.merge(g, on="espn_game_id")
    rows["home"] = rows.team == rows.home_team
    rows["opponent"] = np.where(rows.home, rows.away_team, rows.home_team)
    other = sums.rename(columns={c: "opp_" + c for c in [*COUNTS, "minutes"]}).rename(
        columns={"team": "opponent"}
    )
    rows = rows.merge(other.drop(columns="opp_minutes"), on=["espn_game_id", "opponent"])
    rows["margin"] = rows.pts - rows.opp_pts
    rows["win"] = rows.margin > 0
    rows["close"] = rows.margin.abs() <= CLOSE_MARGIN
    rows["games"] = 1
    rows = add_rates(rows).sort_values(["team", "tip_utc"], kind="stable")
    gap = rows.groupby("team").tip_utc.diff().dt.total_seconds() / 86400
    rows["rest_days"] = gap.round().astype("Int64")
    rows["back_to_back"] = (gap < 1.5).fillna(False)
    rows["game_no"] = rows.groupby("team").cumcount() + 1
    return rows.drop(columns=["home_team", "away_team", "home_score", "away_score"]).reset_index(
        drop=True
    )


def team_season(tg: pd.DataFrame) -> pd.DataFrame:
    """One row per team from any subset of team_games rows (a whole season, the last ten
    games, home games only...), with a rank for every column in TEAM_RANKED."""
    totals = [*COUNTS, *("opp_" + c for c in COUNTS), "minutes", "games"]
    t = tg.groupby("team")[totals].sum()
    t["wins"] = tg.groupby("team").win.sum()
    t["losses"] = t.games - t.wins
    t["win_pct"] = t.wins / t.games
    close = tg[tg.close].groupby("team").win.agg(["sum", "size"])
    t["close_wins"] = close["sum"].reindex(t.index).fillna(0).astype(int)
    t["close_losses"] = (close["size"] - close["sum"]).reindex(t.index).fillna(0).astype(int)
    for side, mask in (("home", tg.home), ("away", ~tg.home)):
        part = tg[mask].groupby("team").win.agg(["sum", "size"]).reindex(t.index).fillna(0)
        t[side + "_wins"] = part["sum"].astype(int)
        t[side + "_losses"] = (part["size"] - part["sum"]).astype(int)
    t = add_rates(t)
    t["ppg"], t["opp_ppg"] = t.pts / t.games, t.opp_pts / t.games
    t["margin"] = t.ppg - t.opp_ppg
    for c in ("stl", "blk", "tov", "pf"):
        t[c] = t[c] / t.games
    return add_ranks(t.reset_index(), TEAM_RANKED)


def add_ranks(table: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """<col>_rank for each column: 1 is best (lowest for LOWER_IS_BETTER), ties share the
    better rank, a missing value has no rank."""
    table = table.copy()
    for c in cols:
        table[c + "_rank"] = (
            table[c].rank(ascending=c in LOWER_IS_BETTER, method="min").astype("Int64")
        )
    return table


def schedule(tg: pd.DataFrame, season: pd.DataFrame) -> pd.DataFrame:
    """Who each team has played: the mean season net rating and win share of its opponents
    (each opponent counted once per meeting), and its record against teams at .500 or better.
    `season` is team_season of the same rows."""
    look = season.set_index("team")
    rows = tg.assign(
        opp_net=tg.opponent.map(look.net_rtg), opp_win_pct=tg.opponent.map(look.win_pct)
    )
    out = rows.groupby("team").agg(
        opp_net_rtg=("opp_net", "mean"), opp_win_pct=("opp_win_pct", "mean")
    )
    good = rows[rows.opp_win_pct >= 0.5].groupby("team").win.agg(["sum", "size"])
    good = good.reindex(out.index).fillna(0)
    out["wins_vs_500"] = good["sum"].astype(int)
    out["losses_vs_500"] = (good["size"] - good["sum"]).astype(int)
    out["schedule_rank"] = out.opp_net_rtg.rank(ascending=False, method="min").astype(int)
    return out.reset_index()


# --------------------------------------------------------------------------- players


def player_games(games: pd.DataFrame, box: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """One row per player and game he played in, in date order, with the team's totals that
    usage needs and the game's result."""
    played = box[~box.did_not_play.fillna(False) & box.minutes.notna() & (box.minutes > 0)]
    team = tg[["espn_game_id", "team", "opponent", "home", "game_date_et", "tip_utc", "win",
               "margin", "minutes", "fga", "fta", "tov"]]  # fmt: skip
    team = team.rename(columns={c: "team_" + c for c in ("minutes", "fga", "fta", "tov")})
    rows = played.drop(columns=["home"]).merge(team, on=["espn_game_id", "team"])
    return rows.sort_values(["espn_player_id", "tip_utc"], kind="stable").reset_index(drop=True)


def player_season(
    pg: pd.DataFrame, tg: pd.DataFrame, min_game_share: float = 0.5, min_mpg: float = 15.0
) -> tuple[pd.DataFrame, dict]:
    """(one row per player, the qualifier pool). A player's team is his latest. He qualifies
    with at least min_game_share of that team's games and min_mpg minutes a game; ranks are
    among qualifiers only and are missing for everyone else."""
    by = pg.groupby("espn_player_id")
    t = by[[*COUNTS, "minutes", "plus_minus"]].sum()
    t["player_name"], t["team"] = by.player_name.last(), by.team.last()
    t["gp"], t["starts"] = by.size(), by.starter.sum()
    t["team_games"] = t.team.map(tg.groupby("team").size())
    load_ = pg.fga + 0.44 * pg.fta + pg.tov
    team_load = pg.team_fga + 0.44 * pg.team_fta + pg.team_tov
    parts = pd.DataFrame({
        "pid": pg.espn_player_id, "a": load_ * pg.team_minutes / 5, "b": pg.minutes * team_load
    }).groupby("pid").sum()  # fmt: skip
    t["usage"] = 100 * _safe(parts.a, parts.b)
    per_game = {"minutes": "mpg", "pts": "ppg", "reb": "rpg", "ast": "apg", "fg3m": "fg3m_pg",
                "fg3a": "fg3a_pg", "stl": "stl_pg", "blk": "blk_pg", "tov": "tov_pg",
                "plus_minus": "plus_minus_pg"}  # fmt: skip
    for c, name in per_game.items():
        t[name] = t[c] / t.gp
    for c in ("pts", "reb", "ast"):
        t[c + "_per36"] = _safe(36 * t[c], t.minutes)
    t["ts"] = _safe(t.pts, 2 * (t.fga + 0.44 * t.fta))
    t["efg"] = _safe(t.fgm + 0.5 * t.fg3m, t.fga)
    t["fg_pct"], t["fg3_pct"] = _safe(t.fgm, t.fga), _safe(t.fg3m, t.fg3a)
    t["ft_pct"] = _safe(t.ftm, t.fta)
    t["qualified"] = (t.gp >= min_game_share * t.team_games) & (t.mpg >= min_mpg)
    ranked = add_ranks(t[t.qualified], PLAYER_RANKED)
    rank_cols = [c + "_rank" for c in PLAYER_RANKED]
    t = t.join(ranked[rank_cols])
    pool = {
        "qualifiers": int(t.qualified.sum()),
        "rule": f"at least {min_game_share:.0%} of his team's games and {min_mpg:g} minutes a game",
    }
    return t.reset_index(), pool


def with_without(tg: pd.DataFrame, pg: pd.DataFrame, player_id: str, team: str) -> pd.DataFrame:
    """The team's record and rates in the games the player played and the games he did not."""
    mine = tg[tg.team == team]
    his = set(pg[(pg.espn_player_id == player_id) & (pg.team == team)].espn_game_id)
    out = []
    for label, part in (
        ("with", mine[mine.espn_game_id.isin(his)]),
        ("without", mine[~mine.espn_game_id.isin(his)]),
    ):
        if part.empty:
            continue
        out.append(team_season(part.assign(team=label)).drop(
            columns=[c for c in team_season(part).columns if c.endswith("_rank")]))  # fmt: skip
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def on_off(stints: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame, team: str) -> pd.DataFrame:
    """Per player of `team`: minutes on the floor, and the team's points for and against per
    48 minutes with him on and with him off, over the games he played in."""
    g = games[(games.home_team == team) | (games.away_team == team)]
    home = dict(zip(g.espn_game_id, g.home_team == team, strict=True))
    s = stints[stints.espn_game_id.isin(home)]
    is_home = s.espn_game_id.map(home).to_numpy()
    five = np.where(is_home, s.home_players, s.away_players)
    pf = np.where(is_home, s.home_points, s.away_points).astype(float)
    pa = np.where(is_home, s.away_points, s.home_points).astype(float)
    base = pd.DataFrame({"gid": s.espn_game_id.to_numpy(), "sec": s.seconds.to_numpy(),
                         "pf": pf, "pa": pa, "five": list(five)})  # fmt: skip
    team_game = base.groupby("gid")[["sec", "pf", "pa"]].sum()
    on = base.explode("five").rename(columns={"five": "pid"})
    on["pid"] = on.pid.astype(str)
    on = on.groupby(["pid", "gid"], as_index=False)[["sec", "pf", "pa"]].sum()
    whole = team_game.loc[on.gid].to_numpy()
    on[["off_sec", "off_pf", "off_pa"]] = whole - on[["sec", "pf", "pa"]].to_numpy()
    t = on.groupby("pid")[["sec", "pf", "pa", "off_sec", "off_pf", "off_pa"]].sum()
    t["games"] = on.groupby("pid").size()
    out = pd.DataFrame({
        "games": t.games,
        "minutes_on": t.sec / 60,
        "minutes_off": t.off_sec / 60,
        "for_on": _safe(2880 * t.pf, t.sec),
        "against_on": _safe(2880 * t.pa, t.sec),
        "for_off": _safe(2880 * t.off_pf, t.off_sec),
        "against_off": _safe(2880 * t.off_pa, t.off_sec),
    })  # fmt: skip
    out["net_on"], out["net_off"] = out.for_on - out.against_on, out.for_off - out.against_off
    out["on_off"] = out.net_on - out.net_off
    names = box[box.team == team].groupby("espn_player_id").player_name.last()
    out.insert(0, "player_name", out.index.map(names))
    out = out[out.player_name.notna()]
    return out.sort_values("minutes_on", ascending=False).reset_index(names="espn_player_id")


def shot_zones(plays: pd.DataFrame, by: str = "team") -> pd.DataFrame:
    """Shots, share of shots and accuracy by zone, per team (by="team"), per player
    (by="player_id") or per defending team (by="defense": the shots a team allowed; `plays`
    then needs an `opponent` column, as `with_opponent` adds)."""
    sh = plays[plays.category == "shot"].copy()
    three = sh.points_attempted == 3
    sh["zone"] = np.select(
        [three, sh.shot_distance <= 4, sh.shot_distance <= 14],
        ["three", "rim", "short_mid"],
        default="long_mid",
    )
    key = "opponent" if by == "defense" else by
    made = sh.made.fillna(False).astype(float)
    t = sh.assign(made=made).groupby([key, "zone"]).made.agg(["size", "sum"])
    att = t["size"].unstack(fill_value=0).reindex(columns=ZONES, fill_value=0)
    hit = t["sum"].unstack(fill_value=0).reindex(columns=ZONES, fill_value=0)
    out = pd.DataFrame(index=att.index)
    out["shots"] = att.sum(axis=1)
    for z in ZONES:
        out[z + "_share"] = att[z] / out.shots
        out[z + "_pct"] = _safe(hit[z], att[z])
    return out.reset_index()


def with_opponent(plays: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """plays with the other team of the game as `opponent`."""
    g = games.set_index("espn_game_id")
    home, away = plays.espn_game_id.map(g.home_team), plays.espn_game_id.map(g.away_team)
    return plays.assign(opponent=np.where(plays.team == home, away, home))


def read_plays(tidy_dir: Path, games: pd.DataFrame) -> pd.DataFrame:
    """The shot rows of these games (the plays file is large; only these columns are read)."""
    cols = ["espn_game_id", "category", "team", "player_id", "made", "points_attempted",
            "shot_distance"]  # fmt: skip
    return pd.read_parquet(
        Path(tidy_dir) / "plays.parquet",
        columns=cols,
        filters=[("espn_game_id", "in", list(games.espn_game_id)), ("category", "==", "shot")],
    )


# --------------------------------------------------------------------------- our forecast


FORECAST_COLS = [
    "as_of", "player_name", "team", "opponent", "venue", "game_date", "days_ahead",
    "minutes_q10", "minutes_q50", "minutes_q90", "pts_q10", "pts_q50", "pts_q90",
    "reb_q10", "reb_q50", "reb_q90", "ast_q10", "ast_q50", "ast_q90",
    "fg3m_q10", "fg3m_q50", "fg3m_q90", "ptsrebast_q10", "ptsrebast_q50", "ptsrebast_q90",
    "chance_pts_20plus", "chance_pts_30plus", "chance_reb_10plus", "chance_ast_10plus",
    "chance_fg3m_3plus", "chance_double_double", "chance_triple_double",
    "injury_status", "injury_out", "teammates_out",
]  # fmt: skip


def forecast_rows(build_dir: Path, team: str | None = None, player: str | None = None):
    """The ahead model's published rows (nbaprops.daily's forecast.parquet) for a team's or a
    player's coming games: 10-50-90 ranges, chances, injury state. Not graded against
    anything; a game-day row on the page may differ (the page says which forecast it shows)."""
    f = pd.read_parquet(Path(build_dir) / "forecast.parquet")
    f = f[[c for c in FORECAST_COLS if c in f.columns]]
    if team:
        f = f[f.team == team]
    if player:
        f = f[f.player_name == player]
    return f.sort_values(["game_date", "pts_q50"], ascending=[True, False]).reset_index(drop=True)


def line_rows(build_dir: Path, player: str | None = None, team: str | None = None):
    """The books' numbers the page shows (nbaprops.sitelines' lines.parquet): the average
    line, the most common line, the lowest and highest posted, how many books. The market's
    number, quoted as the market's; never a pick."""
    path = Path(build_dir) / "lines.parquet"
    if not path.exists():
        return pd.DataFrame()
    x = pd.read_parquet(path)
    if player:
        x = x[x.player_name == player]
    if team:
        x = x[(x.home_team == team) | (x.away_team == team)]
    keep = ["game_date", "home_team", "away_team", "player_name", "stat", "books", "line_mean",
            "line_mode", "line_low", "line_high", "snapshot_utc"]  # fmt: skip
    return x[[c for c in keep if c in x.columns]].reset_index(drop=True)


# --------------------------------------------------------------------------- command line


def _show(title: str, frame: pd.DataFrame) -> None:
    print(f"\n== {title}")
    with pd.option_context("display.width", 250, "display.max_columns", 60,
                           "display.float_format", "{:.3f}".format):  # fmt: skip
        print(frame.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/mini/tidy_long"))
    ap.add_argument("--season", type=int)
    ap.add_argument("--team", help="full name, as in games.parquet")
    ap.add_argument("--player", help="full name, as in box_scores.parquet")
    ap.add_argument("--build-dir", type=Path, help="with --team or --player: our coming ranges")
    args = ap.parse_args(argv)
    games, box = load(args.tidy_dir, args.season)
    info = freshness(games)
    print(f"season {info['season']}: {info['games']} regular-season games, "
          f"{info['first_day']} to {info['latest_day']}")  # fmt: skip
    if games.empty:
        return 1
    tg = team_games(games, box)
    season = team_season(tg)
    sched = schedule(tg, season)
    if args.team:
        if args.team not in set(season.team):
            print(f"no team named {args.team!r}; names: {', '.join(sorted(season.team))}")
            return 1
        log = tg[tg.team == args.team]
        _show(f"{args.team}: game log", log[[
            "game_date_et", "opponent", "home", "win", "pts", "opp_pts", "off_rtg", "def_rtg",
            "pace", "efg", "opp_efg", "tov_pct", "oreb_pct", "fg3a_rate", "fg3_pct",
            "rest_days"]])  # fmt: skip
        row = season[season.team == args.team].iloc[0]
        ranks = pd.DataFrame({"stat": TEAM_RANKED, "value": [row[c] for c in TEAM_RANKED],
                              "rank": [row[c + "_rank"] for c in TEAM_RANKED]})  # fmt: skip
        print(f"\nrecord {row.wins}-{row.losses} (home {row.home_wins}-{row.home_losses}, away "
              f"{row.away_wins}-{row.away_losses}; decided by {CLOSE_MARGIN} or fewer "
              f"{row.close_wins}-{row.close_losses})")  # fmt: skip
        _show(f"season to date, rank among {len(season)} teams (1 is best)", ranks)
        _show("last 10 games, same ranks",
              team_season(tg.groupby("team").tail(10))[lambda t: t.team == args.team][
                  ["wins", "losses", "off_rtg", "off_rtg_rank", "def_rtg", "def_rtg_rank",
                   "net_rtg", "net_rtg_rank"]])  # fmt: skip
        _show("schedule so far", sched[sched.team == args.team])
        stints = pd.read_parquet(args.tidy_dir / "stints.parquet")
        _show("on and off the floor, per 48 minutes",
              on_off(stints, games, box, args.team).head(12))  # fmt: skip
    if args.player:
        pg = player_games(games, box, tg)
        table, pool = player_season(pg, tg)
        mine = table[table.player_name == args.player]
        if mine.empty:
            print(f"no player named {args.player!r} has played this season")
            return 1
        row = mine.iloc[0]
        log = pg[pg.espn_player_id == row.espn_player_id]
        _show(f"{args.player}: game log", log[[
            "game_date_et", "team", "opponent", "win", "starter", "minutes", "pts", "reb", "ast",
            "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov", "plus_minus"]])  # fmt: skip
        print(
            f"\n{row.gp} of {row.team_games} team games, {row.starts} starts; "
            f"qualifier: {bool(row.qualified)} (pool {pool['qualifiers']}: {pool['rule']})"
        )
        _show("season to date, rank among qualifiers", pd.DataFrame({
            "stat": PLAYER_RANKED, "value": [row[c] for c in PLAYER_RANKED],
            "rank": [row[c + "_rank"] for c in PLAYER_RANKED]}))  # fmt: skip
        split = with_without(tg, pg, row.espn_player_id, row.team)
        keep = ["team", "games", "wins", "losses", "off_rtg", "def_rtg", "net_rtg"]
        _show(f"{row.team} with and without him", split[keep])
    if args.build_dir and (args.team or args.player):
        _show("our coming ranges (ahead model, not graded)",
              forecast_rows(args.build_dir, args.team, args.player))  # fmt: skip
        if args.player:
            _show("the books' numbers", line_rows(args.build_dir, player=args.player))
    if not args.team and not args.player:
        _show("teams by net rating", season.sort_values("net_rtg", ascending=False)[
            ["team", "wins", "losses", "off_rtg", "off_rtg_rank", "def_rtg", "def_rtg_rank",
             "net_rtg", "pace"]])  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
