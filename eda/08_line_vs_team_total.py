"""EDA B6: does a prop line come down as much as the team's expected scoring does?

Catalog entry B6 in docs/eda_catalog.md (follow-up to B10). For each player-game and
market at the close:

    line change = log(line / player's regular-season average of that stat, this season)
    team change = log(team's implied points tonight / team's regular-season average)
    shortfall   = line change - team change

Averages use only regular-season games before the game being priced. Shortfall above 0 =
the line came down less than the team's expected scoring did. Tested against the price
in the postseason, with the regular season as a control.

    uv run --group eda python eda/08_line_vs_team_total.py
"""

import importlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import DFS, MAIN_NOTE, MUTED, SERIES, TIDY, save, style, titled
from plotly.subplots import make_subplots

b3 = importlib.import_module("04_minutes_features")  # player_games, base

MIN_GAMES = 20  # regular-season games behind each average
MIN_AVG = 1.0  # player average below this: the ratio is not meaningful
MIN_BAND = 300
HEAVY_MINUTES = 30  # regular-season minutes per game: role changes least
STATS = {
    "Points": ["pts"],
    "Rebounds": ["reb"],
    "Assists": ["ast"],
    "Threes": ["fg3m"],
    "Pts+Reb": ["pts", "reb"],
    "Pts+Reb+Ast": ["pts", "reb", "ast"],
}
EDGES = [-0.15, -0.05, 0.05, 0.15]  # log points; each band is [lo, hi)
LABELS = ["15%+ more", "5-15% more", "within 5%", "5-15% less", "15%+ less"]
PHASES = ["regular season", "postseason"]
LEAD_BAND = "15%+ less"  # the group flagged as a lead in the first pass
SCORING = ["Points", "Pts+Reb", "Pts+Reb+Ast"]


def season_baseline(df: pd.DataFrame, entity: str, value: pd.Series) -> pd.DataFrame:
    """Mean of `value` over the entity's regular-season games this season before each game.

    For a postseason game that is the whole regular season; for a regular-season game it
    is the season to date. df must be sorted by tip_utc and have season and post columns.
    """
    keys = [df[entity], df.season]
    reg = value.where(~df.post)
    total = reg.fillna(0).groupby(keys).cumsum() - reg.fillna(0)
    count = reg.notna().groupby(keys).cumsum() - reg.notna()
    return pd.DataFrame({"avg": total / count.where(count > 0), "games": count})


def player_baselines() -> pd.DataFrame:
    cols = sorted({c for stat in STATS.values() for c in stat})
    bx = pd.read_parquet(
        TIDY / "box_scores.parquet",
        columns=["espn_game_id", "player_key", "team", "home", "did_not_play", "minutes", *cols],
    )
    gm = pd.read_parquet(
        TIDY / "games.parquet", columns=["espn_game_id", "tip_utc", "season", "season_type"]
    )
    bx = bx[~bx.did_not_play & (bx.minutes > 0)].merge(gm, on="espn_game_id")
    bx = bx[bx.season_type.isin([2, 3, 5])].sort_values("tip_utc").reset_index(drop=True)
    bx["post"] = bx.season_type.isin([3, 5])
    bx["minutes_avg"] = season_baseline(bx, "player_key", bx.minutes).avg
    out = []
    for market, stat_cols in STATS.items():
        b = season_baseline(bx, "player_key", bx[stat_cols].sum(axis=1))
        out.append(
            bx[["espn_game_id", "player_key", "team", "home", "season", "minutes_avg"]].assign(
                market=market, player_avg=b.avg, player_games=b.games
            )
        )
    return pd.concat(out)


def team_baselines() -> pd.DataFrame:
    """Per team-game: implied points tonight and regular-season scoring average before it."""
    gm = pd.read_parquet(TIDY / "games.parquet")
    gm = gm[gm.season_type.isin([2, 3, 5]) & (gm.status == "STATUS_FINAL")]
    gl = pd.read_parquet(
        TIDY / "game_lines.parquet", columns=["kind", "espn_game_id", "total", "home_spread"]
    )
    close = gl[gl.kind == "close"].groupby("espn_game_id")[["total", "home_spread"]].median()
    gm = gm.merge(close, on="espn_game_id", how="left")
    # home_spread is negative when the home team is favoured.
    home = gm.assign(
        team=gm.home_team, home=True, scored=gm.home_score, implied=(gm.total - gm.home_spread) / 2
    )
    away = gm.assign(
        team=gm.away_team, home=False, scored=gm.away_score, implied=(gm.total + gm.home_spread) / 2
    )
    tg = pd.concat([home, away]).sort_values("tip_utc").reset_index(drop=True)
    tg["post"] = tg.season_type.isin([3, 5])
    b = season_baseline(tg, "team", tg.scored.astype(float))
    tg["team_avg"], tg["team_games"] = b.avg, b.games
    return tg[["espn_game_id", "home", "implied", "team_avg", "team_games", "scored"]]


def build() -> pd.DataFrame:
    pg = pd.concat([b3.player_games(p).assign(phase=p) for p in PHASES])
    d = pg.merge(player_baselines(), on=["espn_game_id", "player_key", "market"])
    d = d.merge(team_baselines(), on=["espn_game_id", "home"])
    d = d[
        (d.player_games >= MIN_GAMES)
        & (d.team_games >= MIN_GAMES)
        & (d.player_avg >= MIN_AVG)
        & d.implied.notna()
        & d.gap.notna()
    ].copy()
    d["line_change"] = np.log(d.line / d.player_avg)
    d["team_change"] = np.log(d.implied / d.team_avg)
    d["shortfall"] = d.line_change - d.team_change
    d["band"] = pd.cut(d.shortfall, [-np.inf, *EDGES, np.inf], labels=LABELS, right=False)
    return d


def averages(d: pd.DataFrame, label: str) -> None:
    """Does the line come down as much as the team's expected scoring, on average?

    Every change is log(sum tonight / sum of regular-season averages) over the same
    player-games, so the four columns are directly comparable.
    """
    t = d.groupby(["market", "phase"], observed=True).agg(
        line=("line", "sum"),
        avg=("player_avg", "sum"),
        actual=("actual", "sum"),
        implied=("implied", "sum"),
        scored=("scored", "sum"),
        team_avg=("team_avg", "sum"),
        gap=("gap", "mean"),
        n=("gap", "size"),
    )
    out = pd.DataFrame(
        {
            "line_change": np.log(t.line / t.avg),
            "actual_change": np.log(t.actual / t.avg),
            "team_implied_change": np.log(t.implied / t.team_avg),
            "team_actual_change": np.log(t.scored / t.team_avg),
            "gap": t.gap,
            "n": t.n,
        }
    )
    print(f"\nB6 average changes vs regular-season average, {label} (log; -0.05 = about -5%)")
    print(out.round(3).to_string())


def gap_chart(d: pd.DataFrame) -> None:
    t = d.groupby(["market", "phase", "band"], observed=True).agg(
        gap=("gap", "mean"), sd=("gap", "std"), n=("gap", "size"), margin=("margin", "mean")
    )
    t["se"] = t.sd / np.sqrt(t.n)
    print("\nB6 gap vs price by shortfall band")
    print(t.drop(columns="sd").round(3).to_string())
    markets = list(STATS)
    fig = make_subplots(
        rows=2, cols=3, subplot_titles=markets, shared_yaxes=True, vertical_spacing=0.16
    )
    for i, market in enumerate(markets):
        for j, phase in enumerate(PHASES):
            s = t.loc[(market, phase)]
            s = s[s.n >= MIN_BAND]
            fig.add_trace(
                go.Scatter(
                    x=s.index.astype(str),
                    y=s.gap,
                    error_y=dict(type="data", array=1.96 * s.se, color=SERIES[j]),
                    customdata=s[["n", "margin"]],
                    mode="markers",
                    name=phase,
                    legendgroup=phase,
                    showlegend=i == 0,
                    marker=dict(color=SERIES[j], size=9),
                    hovertemplate=(
                        f"{market}, {phase}<br>line fell %{{x}} than team scoring<br>over"
                        " rate minus price: %{y:+.1%}<br>average margin:"
                        " %{customdata[1]:+.2f}<br>player-games: %{customdata[0]:,}"
                        "<extra></extra>"
                    ),
                ),
                row=i // 3 + 1,
                col=i % 3 + 1,
            )
    fig.add_hline(y=0, line_color=MUTED, line_dash="dot")
    fig.update_xaxes(categoryorder="array", categoryarray=LABELS, tickangle=0, tickfont_size=11)
    fig.update_xaxes(title_text="line fell ... than the team's expected scoring", row=2)
    fig.update_yaxes(tickformat="+.0%")
    fig.update_layout(height=880, scattermode="group")
    title = titled(
        "When a prop line comes down less than the team's expected scoring, is it too high?",
        "x = (line vs the player's regular-season average of that stat) minus (team's implied"
        " points tonight vs the team's regular-season scoring average), both as % changes."
        " '15%+ less' = the line fell at least 15 points less than the team's expected"
        " scoring did (or rose more). Each group includes its lower edge.",
        "y = over rate minus mean no-vig over probability; below 0 = overs hit less often"
        f" than priced. Bars = 95% CI; groups under {MIN_BAND} player-games left out. Unit ="
        " one player-game in one market at the close. Averages use this season's"
        f" regular-season games before the game ({MIN_GAMES}+ games; player average at"
        f" least {MIN_AVG:g}). Team's implied points = (closing total -/+ closing spread)"
        " / 2. " + MAIN_NOTE,
    )
    save(style(fig, title), "b6_line_vs_team_total_gap.html")


def under_returns() -> pd.DataFrame:
    """Profit per 1 staked on the under at each sportsbook's closing price, averaged over
    the sportsbooks pricing that player-game-market (push = 0; DFS sites left out)."""
    main = b3.base.main_lines(b3.base.load())
    d = main[(main.kind == "close") & main.phase.notna() & main.p_over.notna()]
    d = d[~d.book.isin(DFS)]
    u = d.under_price.astype(float)
    win = np.where(u < 0, 100 / -u, u / 100)
    d = d.assign(
        under_return=np.select([d.result == "under", d.result == "push"], [win, 0.0], -1.0),
        under_hit=np.where(d.result == "push", np.nan, (d.result == "under").astype(float)),
    )
    return (
        d.groupby([*b3.base.PG, "espn_game_id"], observed=True)
        .agg(
            under_return=("under_return", "mean"),
            under_hit=("under_hit", "mean"),
            books=("book", "nunique"),
        )
        .reset_index()
    )


def lead_check(d: pd.DataFrame) -> None:
    """Settle the lead: under returns for the flagged group, by postseason year."""
    r = d.merge(under_returns(), on=[*b3.base.PG, "espn_game_id"])
    heavy = r[r.minutes_avg >= HEAVY_MINUTES]

    def table(x: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        t = x.groupby(keys, observed=True).agg(
            under_return=("under_return", "mean"),
            sd=("under_return", "std"),
            under_hit=("under_hit", "mean"),
            n=("under_return", "size"),
        )
        t["se"] = t.sd / np.sqrt(t.n)
        return t.drop(columns="sd")

    print(f"\nB6 under returns by band and phase, players averaging {HEAVY_MINUTES}+ minutes")
    print(table(heavy, ["market", "phase", "band"]).round(3).to_string())
    lead = heavy[(heavy.phase == "postseason") & (heavy.band == LEAD_BAND)]
    by_year = table(lead, ["market", "season"])
    pooled = table(lead, ["market"]).assign(season="all").set_index("season", append=True)
    t = pd.concat([by_year, pooled]).sort_index()
    print(f"\nB6 lead group ({LEAD_BAND}, postseason, {HEAVY_MINUTES}+ minutes) by year")
    print(t.round(3).to_string())
    rest = heavy[(heavy.phase == "postseason") & (heavy.band != LEAD_BAND)]
    print("\nsame players, every other band, by year (comparison)")
    print(table(rest, ["market", "season"]).round(3).to_string())
    # One row per player-game: mean over the three scoring markets, which share games.
    pg = lead[lead.market.isin(SCORING)].groupby(["espn_game_id", "player_key", "season"])
    pg = pg[["under_return", "under_hit"]].mean().reset_index()
    print("\nscoring markets combined, one row per player-game")
    print(pd.concat([table(pg, ["season"]), table(pg.assign(season="all"), ["season"])]).round(3))
    print(f"players in the lead group: {pg.player_key.nunique()}")
    print(pg.player_key.value_counts().head(8).to_string())

    fig = make_subplots(rows=1, cols=3, subplot_titles=SCORING, shared_yaxes=True)
    for i, market in enumerate(SCORING):
        s = t.loc[market].reset_index()
        x = s.season.astype(str).replace({"all": "all three"})
        colors = [MUTED if v == "all three" else SERIES[0] for v in x]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=s.under_return,
                error_y=dict(type="data", array=1.96 * s.se, color=MUTED, thickness=1),
                customdata=s[["n", "under_hit"]],
                mode="markers",
                marker=dict(color=colors, size=10),
                showlegend=False,
                hovertemplate=(
                    f"{market}, %{{x}}<br>under return: %{{y:+.1%}}<br>unders won:"
                    " %{customdata[1]:.1%}<br>player-games: %{customdata[0]:,}<extra></extra>"
                ),
            ),
            row=1,
            col=i + 1,
        )
    fig.add_hline(y=0, line_color=MUTED, line_dash="dot")
    fig.update_xaxes(type="category", title_text="postseason year")
    fig.update_yaxes(tickformat="+.0%")
    fig.update_yaxes(title_text="profit per 1 staked on the under", col=1)
    fig.update_layout(height=520)
    title = titled(
        "Does the under pay when a starter's playoff line ignores the lower team total?",
        f"Group = postseason player-games of players averaging {HEAVY_MINUTES}+ regular-season"
        " minutes whose line fell at least 15% less than the team's expected scoring (line"
        " vs his regular-season average, minus team's implied points vs the team's"
        " regular-season average).",
        "y = average profit per 1 staked on the under at each sportsbook's closing price"
        " (averaged over the sportsbooks pricing that player-game; push = 0; DFS sites left"
        " out). Above 0 = profit after the vig. Bars = 95% CI. Grey = the three postseasons"
        " together (2024 to 2026; 2023 has no regular season in the data to compare with)."
        " The three markets share the same player-games.",
    )
    save(style(fig, title), "b6_lead_under_return_by_year.html")


def main() -> None:
    d = build()
    print(f"player-game-markets: {len(d):,}")
    print(d.groupby("phase").shortfall.describe().round(3).to_string())
    averages(d, "all players")
    averages(d[d.minutes_avg >= HEAVY_MINUTES], f"players averaging {HEAVY_MINUTES}+ minutes")
    gap_chart(d)
    heavy = d[d.minutes_avg >= HEAVY_MINUTES]
    print(f"\nB6 gap vs price by shortfall band, players averaging {HEAVY_MINUTES}+ minutes")
    t = heavy.groupby(["market", "phase", "band"], observed=True).gap.agg(["mean", "sem", "size"])
    print(t.round(3).to_string())

    lead_check(d)


if __name__ == "__main__":
    main()
