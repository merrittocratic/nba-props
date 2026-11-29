"""Model feature table: one row per player-game-market at the close snapshot.

Built from the tidy tables (prop_outcomes, box_scores, games, game_lines). Every feature
is known before tip-off: box-score features use only the player's earlier games, and the
market features are the closing line and price. The features are the ones the EDA
catalog (docs/eda_catalog.md) marked "include"; each column below names its entry.

    uv run python -m nbaprops.features --tidy-dir data/tidy_mini

Simplifications against the catalog, to keep the first baseline small:
  - the raw open-to-close line move stands in for the price-adjusted move (A8);
  - the minutes inputs go in directly instead of through the B9 projection.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MARKETS = {
    "player_points": ("Points", ["pts"]),
    "player_rebounds": ("Rebounds", ["reb"]),
    "player_assists": ("Assists", ["ast"]),
    "player_threes": ("Threes", ["fg3m"]),
    "player_points_rebounds": ("Pts+Reb", ["pts", "reb"]),
    "player_points_rebounds_assists": ("Pts+Reb+Ast", ["pts", "reb", "ast"]),
}
# DFS sites: lines are real, prices are placeholders.
DFS = {"prizepicks", "underdog", "pick6", "betr_us_dfs", "dabble_us_dfs"}
PG = ["event_id", "espn_game_id", "market", "player_key"]
WINDOW, MIN_GAMES = 10, 5
LONG, LONG_MIN = 30, 15
SHOT_WINDOW, SHOT_MIN_GAMES, SHOT_MIN_FGA = 20, 10, 50
SEASON_MIN_GAMES = 10
OFFSEASON_DAYS = 30

# Model inputs, with the catalog entry each one comes from.
FEATURES = [
    "logit_p",  # the market's own no-vig over probability (benchmark)
    "line",  # A2 line level
    "line_move",  # A4/A8 open-to-close move, in stat units
    "n_books",
    "post",  # A6, B10 postseason indicator
    "level",  # B3 minutes level
    "trend",  # B3 last 3 minus last 10
    "volatility",  # B3 sd of minutes
    "last1",  # B9
    "start_share",  # B9
    "started_last",  # B9
    "line_vs_avg10",  # B8 line against the 10-game average
    "streak",  # B8 10-game average against the 30-game average
    "line_vs_season",  # B6 line against the season-to-date average
    "team_vs_season",  # B6 team's implied points against its season average
    "shortfall",  # B6 line change minus team change
    "team_spread",  # B5 (kept for the tree model to use with role)
    "total",  # B6, B10 closing game total
    "back_to_back",  # B7
    "rest_days",  # B7
    "three_share",  # B1
    "home",
]


def implied(american: pd.Series) -> np.ndarray:
    """American odds -> implied probability (with vig)."""
    a = american.astype(float)
    return np.where(a < 0, -a / (-a + 100), 100 / (a + 100))


def profit(american: pd.Series) -> np.ndarray:
    """American odds -> profit per 1 staked on a win."""
    a = american.astype(float)
    return np.where(a < 0, 100 / -a, a / 100)


def main_lines(po: pd.DataFrame) -> pd.DataFrame:
    """Each book's main line: the one priced nearest 50/50 (ladder books post several)."""
    po = po.assign(dist=(po.p_over - 0.5).abs())
    idx = po.groupby(["book", "kind", *PG], observed=True).dist.idxmin()
    return po.loc[idx].drop(columns="dist")


def market_rows(tidy: Path) -> pd.DataFrame:
    """One row per player-game-market: the sportsbooks' most common closing line and its price."""
    cols = [
        "event_id", "espn_game_id", "kind", "book", "market", "player_key", "point",
        "over_price", "under_price", "actual", "result", "player_status",
    ]  # fmt: skip
    po = pd.read_parquet(
        tidy / "prop_outcomes.parquet",
        columns=cols,
        filters=[("kind", "in", ["open", "close"]), ("market", "in", list(MARKETS))],
    )
    for c in ("kind", "book", "market", "result", "player_status"):
        po[c] = po[c].astype(str)
    po = po[
        (po.player_status == "played")
        & po.result.isin(["over", "under", "push"])
        & (po.point > 0)
        & ~po.book.isin(DFS)
        & po.over_price.notna()
        & po.under_price.notna()
    ]
    io, iu = implied(po.over_price), implied(po.under_price)
    po["p_over"] = io / (io + iu)  # no-vig over probability
    main = main_lines(po)

    close = main[main.kind == "close"].copy()
    close["over_profit"] = profit(close.over_price)
    close["under_profit"] = profit(close.under_price)
    # The line most sportsbooks hang; ties go to the line nearest the median.
    close["median_line"] = close.groupby(PG).point.transform("median")
    counts = close.groupby([*PG, "point"]).agg(n=("book", "size"), med=("median_line", "first"))
    counts = counts.reset_index()
    counts["off"] = (counts.point - counts.med).abs()
    best = counts.sort_values(["n", "off"], ascending=[False, True]).drop_duplicates(PG)
    close = close.merge(best[[*PG, "point"]], on=[*PG, "point"])
    rows = (
        close.groupby(PG)
        .agg(
            line=("point", "first"),
            p_market=("p_over", "mean"),
            over_profit=("over_profit", "mean"),
            under_profit=("under_profit", "mean"),
            n_books=("book", "size"),
            actual=("actual", "first"),
        )
        .reset_index()
    )
    rows = rows[rows.actual != rows.line]  # pushes are neither over nor under
    rows["over"] = (rows.actual > rows.line).astype(int)

    opened = main[main.kind == "open"].groupby(PG).point.median().rename("open_line")
    rows = rows.merge(opened, on=PG, how="left")
    rows["line_move"] = rows.line - rows.open_line
    return rows.drop(columns="open_line")


def player_features(tidy: Path) -> pd.DataFrame:
    """One row per player-game played; everything from the player's earlier games."""
    stats = sorted({c for _, cs in MARKETS.values() for c in cs})
    bx = pd.read_parquet(
        tidy / "box_scores.parquet",
        columns=[
            "espn_game_id", "player_key", "team", "home", "starter", "did_not_play",
            "minutes", "fga", "fg3a", *stats,
        ],
    )  # fmt: skip
    gm = pd.read_parquet(
        tidy / "games.parquet", columns=["espn_game_id", "tip_utc", "season", "season_type"]
    )
    bx = bx[~bx.did_not_play & (bx.minutes > 0)].merge(gm, on="espn_game_id")
    bx = bx[bx.season_type.isin([2, 3, 5])]  # regular season, playoffs, play-in
    bx = bx.sort_values(["player_key", "tip_utc"]).reset_index(drop=True)
    bx["starter"] = bx.starter.astype(float)
    g = bx.groupby("player_key")

    def rolled(values: pd.Series, n: int, min_periods: int, how: str) -> pd.Series:
        prev = values.groupby(bx.player_key).shift()  # never the game itself
        r = prev.groupby(bx.player_key).rolling(n, min_periods=min_periods)
        return getattr(r, how)().reset_index(level=0, drop=True)

    out = bx[["espn_game_id", "player_key", "team", "tip_utc", "season", "season_type"]].copy()
    out["home"] = bx.home.astype(float)
    out["post"] = bx.season_type.isin([3, 5]).astype(float)
    out["level"] = rolled(bx.minutes, WINDOW, MIN_GAMES, "mean")
    out["volatility"] = rolled(bx.minutes, WINDOW, MIN_GAMES, "std")
    out["trend"] = rolled(bx.minutes, 3, 3, "mean") - out.level
    out["last1"] = g.minutes.shift()
    out["start_share"] = rolled(bx.starter, WINDOW, MIN_GAMES, "mean")
    out["started_last"] = g.starter.shift()
    rest = (bx.tip_utc - g.tip_utc.shift()).dt.total_seconds() / 86400
    out["rest_days"] = rest.where(rest <= OFFSEASON_DAYS)
    out["back_to_back"] = (rest < 1.5).astype(float)
    fga = rolled(bx.fga, SHOT_WINDOW, SHOT_MIN_GAMES, "sum")
    share = rolled(bx.fg3a, SHOT_WINDOW, SHOT_MIN_GAMES, "sum") / fga
    out["three_share"] = share.where(fga >= SHOT_MIN_FGA)

    # Per market: 10-game and 30-game averages, and the regular-season average so far
    # this season (the whole regular season once the postseason starts).
    regular = (bx.season_type == 2).astype(float)
    season_key = [bx.player_key, bx.season]
    games_before = regular.groupby(season_key).cumsum() - regular
    long = []
    for market, (_, cols) in MARKETS.items():
        value = bx[cols].sum(axis=1)
        total_before = (value * regular).groupby(season_key).cumsum() - value * regular
        long.append(
            pd.DataFrame(
                {
                    "espn_game_id": bx.espn_game_id,
                    "player_key": bx.player_key,
                    "market": market,
                    "avg10": rolled(value, WINDOW, MIN_GAMES, "mean"),
                    "avg30": rolled(value, LONG, LONG_MIN, "mean"),
                    "season_avg": (total_before / games_before).where(
                        games_before >= SEASON_MIN_GAMES
                    ),
                }
            )
        )
    return out.merge(pd.concat(long), on=["espn_game_id", "player_key"])


def team_context(tidy: Path) -> pd.DataFrame:
    """Per team-game: closing spread and total, implied points, season average so far."""
    bx = pd.read_parquet(
        tidy / "box_scores.parquet", columns=["espn_game_id", "team", "home", "pts"]
    )
    gm = pd.read_parquet(
        tidy / "games.parquet", columns=["espn_game_id", "tip_utc", "season", "season_type"]
    )
    tg = bx.groupby(["espn_game_id", "team"]).agg(pts=("pts", "sum"), home=("home", "first"))
    tg = tg.reset_index().merge(gm, on="espn_game_id").sort_values(["team", "tip_utc"])
    regular = (tg.season_type == 2).astype(float)
    key = [tg.team, tg.season]
    n = regular.groupby(key).cumsum() - regular
    total = (tg.pts * regular).groupby(key).cumsum() - tg.pts * regular
    tg["team_season_avg"] = (total / n).where(n >= SEASON_MIN_GAMES)

    gl = pd.read_parquet(
        tidy / "game_lines.parquet", columns=["kind", "espn_game_id", "home_spread", "total"]
    )
    close = gl[gl.kind == "close"].groupby("espn_game_id")[["home_spread", "total"]].median()
    tg = tg.merge(close, on="espn_game_id", how="left")
    tg["team_spread"] = np.where(tg.home, tg.home_spread, -tg.home_spread)  # negative = favoured
    tg["team_implied"] = (tg.total - tg.team_spread) / 2
    return tg[["espn_game_id", "team", "team_spread", "total", "team_implied", "team_season_avg"]]


def build(tidy: Path) -> pd.DataFrame:
    rows = market_rows(tidy)
    f = rows.merge(player_features(tidy), on=["espn_game_id", "player_key", "market"])
    f = f.merge(team_context(tidy), on=["espn_game_id", "team"], how="left")
    p = f.p_market.clip(0.01, 0.99)
    f["logit_p"] = np.log(p / (1 - p))
    f["line_vs_avg10"] = (f.line / f.avg10 - 1).where(f.avg10 >= 0.5)
    f["streak"] = (f.avg10 / f.avg30 - 1).where(f.avg30 >= 0.5)
    line_change = np.log(f.line / f.season_avg.where(f.season_avg >= 1))
    team_change = np.log(f.team_implied / f.team_season_avg)
    f["line_vs_season"] = line_change
    f["team_vs_season"] = team_change
    f["shortfall"] = line_change - team_change
    f["market_name"] = f.market.map({k: v[0] for k, v in MARKETS.items()})
    keys = ["espn_game_id", "event_id", "player_key", "team", "tip_utc", "season"]
    outcome = ["market", "market_name", "actual", "over", "p_market", "over_profit", "under_profit"]
    # Levels behind the ratio features, for models that do not see the line (negbin).
    levels = ["avg10", "season_avg", "team_implied"]
    return f[[*keys, *outcome, *FEATURES, *levels]].sort_values("tip_utc").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_mini"))
    args = ap.parse_args()
    f = build(args.tidy_dir)
    out = args.tidy_dir / "features_close.parquet"
    f.to_parquet(out, index=False)
    print(f"wrote {out}: {len(f):,} rows, {f.espn_game_id.nunique():,} games")
    print(f.groupby(["season", "post"]).size().to_string())
    print(f[FEATURES].isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
