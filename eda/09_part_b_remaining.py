"""EDA B1, B2, B4, B5, B7: the remaining Part B candidates, each against the price.

Catalog entries B1, B2, B4, B5 and B7 in docs/eda_catalog.md. Regular season, close
snapshot, all six markets. Every feature uses only games before the one being priced,
except B4's "teammate out tonight", which is read from tonight's box score (see below).

    B1  three_share  = 3-point attempts / field-goal attempts, previous 20 games played
    B2  ft_rate      = free-throw attempts / field-goal attempts, previous 20 games played
    B4  top-usage teammate playing or out tonight
    B5  team point spread at the close (favourite or underdog, and by how much)
    B7  days since the player's own last game

Expected results (written before running):
    B1  gap vs price flat (within 1 point) across 3-point share; spread of the points
        margin 5-10% wider for the most three-heavy scorers at the same line level.
    B2  gap flat; spread of the points margin about 5% narrower at high free-throw rates.
    B4  lines adjust: with the top-usage teammate out, the line sits 5-10% above the
        player's 10-game average and overs do 1-2 points worse than usual on the first
        game he misses (the "market overshoots a step up" pattern from B3, B8, B9).
    B5  30+ minute players on teams favoured by 9.5+ lean under 1-2 points more than in
        close games; nothing for lighter-minute players.
    B7  back-to-backs within 1 point of one day off: no usable effect.

    uv run --group eda python eda/09_part_b_remaining.py
"""

import importlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MAIN_NOTE, MUTED, SERIES, TIDY, save, style, titled
from plotly.subplots import make_subplots

rf = importlib.import_module("06_recent_form")  # player_games, recent_averages, STATS

SHOT_WINDOW, SHOT_MIN_GAMES, SHOT_MIN_FGA = 20, 10, 50
LEVEL_WINDOW, LEVEL_MIN_GAMES = 10, 5
USAGE_LOOKBACK, USAGE_MIN_GAMES = 10, 3  # team games used to name the top-usage player
OFFSEASON_DAYS = 30  # a longer gap than this is the off-season, not rest
MIN_BAND = 300
MARKETS = list(rf.STATS)

THREE = ([0.2, 0.35, 0.5, 0.65], ["under 20%", "20 to <35%", "35 to <50%", "50 to <65%", "65%+"])
FT = (
    [0.15, 0.25, 0.35, 0.5],
    ["under 0.15", "0.15 to <0.25", "0.25 to <0.35", "0.35 to <0.50", "0.50+"],
)
SPREAD = (
    [-9.25, -3.25, 3.25, 9.25],
    ["favoured by 9.5+", "favoured by 3.5 to 9", "within 3", "underdog by 3.5 to 9",
     "underdog by 9.5+"],
)  # fmt: skip
REST = (
    [1.5, 2.5, 3.5, 7.5],
    ["back-to-back", "1 day off", "2 days off", "3 to 6 days off", "7+ days off"],
)
TEAMMATE = ["playing", "out, played the game before", "out, also missed the game before"]
ROLES = ["under 30 minutes", "30+ minutes"]
POINTS_LINES = ([15, 20, 25], ["10 to <15", "15 to <20", "20 to <25", "25+"])
UNIT_NOTE = (
    "Unit = one player-game in one market, regular season, close snapshot; over rate and"
    " price are averaged over the books pricing it (pushes excluded). y = over rate minus"
    " mean no-vig over probability; below 0 = overs hit less often than priced."
)
ROLE_NOTE = "Colour = the player's average minutes over his previous 10 games played (at least 5)."


def box_features() -> pd.DataFrame:
    """One row per player-game played, with shot mix, role, rest and team spread."""
    bx = pd.read_parquet(
        TIDY / "box_scores.parquet",
        columns=[
            "espn_game_id", "player_key", "team", "home", "did_not_play", "minutes",
            "fga", "fg3a", "fta", "tov",
        ],
    )  # fmt: skip
    gm = pd.read_parquet(
        TIDY / "games.parquet", columns=["espn_game_id", "tip_utc", "season", "season_type"]
    )
    bx = bx[~bx.did_not_play & (bx.minutes > 0)].merge(gm, on="espn_game_id")
    bx = bx[bx.season_type.isin([2, 3, 5])]  # history may include postseason games
    bx = bx.sort_values(["player_key", "tip_utc"]).reset_index(drop=True)
    g = bx.groupby("player_key")

    def rolled(col: str, n: int, min_periods: int, how: str) -> pd.Series:
        prev = g[col].shift()  # never the game itself
        r = prev.groupby(bx.player_key).rolling(n, min_periods=min_periods)
        return getattr(r, how)().reset_index(level=0, drop=True)

    fga = rolled("fga", SHOT_WINDOW, SHOT_MIN_GAMES, "sum")
    enough = fga >= SHOT_MIN_FGA
    bx["three_share"] = (rolled("fg3a", SHOT_WINDOW, SHOT_MIN_GAMES, "sum") / fga).where(enough)
    bx["ft_rate"] = (rolled("fta", SHOT_WINDOW, SHOT_MIN_GAMES, "sum") / fga).where(enough)
    bx["level"] = rolled("minutes", LEVEL_WINDOW, LEVEL_MIN_GAMES, "mean")
    rest = (bx.tip_utc - g.tip_utc.shift()).dt.total_seconds() / 86400
    bx["rest_days"] = rest.where(rest <= OFFSEASON_DAYS)

    gl = pd.read_parquet(
        TIDY / "game_lines.parquet", columns=["kind", "espn_game_id", "home_spread"]
    )
    spread = gl[gl.kind == "close"].groupby("espn_game_id").home_spread.median()
    bx = bx.merge(spread.rename("home_spread"), on="espn_game_id", how="left")
    # Negative = this player's team is favoured.
    bx["team_spread"] = np.where(bx.home, bx.home_spread, -bx.home_spread)
    return bx.merge(top_usage(bx), on=["team", "espn_game_id"], how="left")


def top_usage(bx: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: the team's top-usage player and whether he played.

    Top-usage player = highest average possessions used (FGA + 0.44 x FTA + turnovers)
    per game over the team's previous USAGE_LOOKBACK games this season, among players
    who played at least USAGE_MIN_GAMES of them. "Out" is read from tonight's box score.
    """
    tg = bx[["team", "season", "espn_game_id", "tip_utc"]].drop_duplicates()
    tg = tg.sort_values(["team", "tip_utc"])
    tg["team_game"] = tg.groupby(["team", "season"]).cumcount()
    keys = ["team", "season", "team_game"]
    p = bx.merge(tg[["team", "espn_game_id", "team_game"]], on=["team", "espn_game_id"])
    p["used"] = p.fga + 0.44 * p.fta + p.tov
    recent = pd.concat(
        [
            p[["team", "season", "player_key", "used"]].assign(team_game=p.team_game + k)
            for k in range(1, USAGE_LOOKBACK + 1)
        ]
    )
    rot = recent.groupby([*keys, "player_key"]).used.agg(["mean", "size"])
    rot = rot[rot["size"] >= USAGE_MIN_GAMES].reset_index()
    top = rot.loc[rot.groupby(keys)["mean"].idxmax(), [*keys, "player_key"]]
    top = top.rename(columns={"player_key": "top_player"})
    played = p[[*keys, "player_key"]].rename(columns={"player_key": "top_player"})
    top = top.merge(played.assign(top_played=True), on=[*keys, "top_player"], how="left")
    before = played.assign(team_game=played.team_game + 1, top_played_before=True)
    top = top.merge(before, on=[*keys, "top_player"], how="left")
    top["teammate"] = np.select(
        [top.top_played.notna(), top.top_played_before.notna()], TEAMMATE[:2], TEAMMATE[2]
    )
    out = tg.merge(top[[*keys, "top_player", "teammate"]], on=keys, how="inner")
    return out[["team", "espn_game_id", "top_player", "teammate"]]


def banded(d: pd.DataFrame, col: str, bands: tuple) -> pd.DataFrame:
    edges, labels = bands
    d = d.dropna(subset=[col])
    return d.assign(
        band=pd.cut(d[col], [-np.inf, *edges, np.inf], labels=labels, right=False).astype(str)
    )


def summarize(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    t = d.groupby(keys, observed=True).agg(
        gap=("gap", "mean"),
        sd=("gap", "std"),
        n=("gap", "size"),
        margin=("margin", "mean"),
        margin_sd=("margin", "std"),
        line_vs_avg=("line_vs_avg", "mean"),
        under_return=("under_return", "mean"),
    )
    t["se"] = t.pop("sd") / np.sqrt(t.n)
    return t


def panels(
    d: pd.DataFrame,
    labels: list[str],
    name: str,
    x_title: str,
    title: str,
    *notes: str,
    color: str | None = None,
    levels: list[str] | None = None,
) -> None:
    """Gap vs price by band, one panel per market, optionally one colour per `color` level."""
    levels = levels or [""]
    keys = ["market", *([color] if color else []), "band"]
    t = summarize(d, keys)
    print(f"\n{name}")
    print(t.round(3).to_string())
    fig = make_subplots(
        rows=2, cols=3, subplot_titles=MARKETS, shared_yaxes=True, vertical_spacing=0.3
    )
    for i, market in enumerate(MARKETS):
        for j, level in enumerate(levels):
            key = (market, level) if color else market
            if key not in t.index.droplevel("band"):
                continue
            s = t.loc[key]
            s = s[s.n >= MIN_BAND]
            fig.add_trace(
                go.Scatter(
                    x=s.index.astype(str),
                    y=s.gap,
                    error_y=dict(type="data", array=1.96 * s.se, color=SERIES[j]),
                    customdata=s[["n", "margin", "line_vs_avg", "under_return"]],
                    name=level,
                    legendgroup=level,
                    showlegend=bool(color) and i == 0,
                    mode="markers",
                    marker=dict(color=SERIES[j], size=9),
                    hovertemplate=(
                        f"{market} {level}<br>%{{x}}<br>over rate minus price: %{{y:+.1%}}"
                        "<br>average margin: %{customdata[1]:+.2f}<br>line vs his 10-game"
                        " average: %{customdata[2]:+.1%}<br>return on unders at sportsbooks:"
                        " %{customdata[3]:+.1%}<br>player-games: %{customdata[0]:,}"
                        "<extra></extra>"
                    ),
                ),
                row=i // 3 + 1,
                col=i % 3 + 1,
            )
    fig.add_hline(y=0, line_color=MUTED, line_dash="dot")
    fig.update_xaxes(categoryorder="array", categoryarray=labels, tickangle=-25)
    fig.update_xaxes(title_text=x_title, row=2)
    fig.update_yaxes(tickformat="+.0%")
    fig.update_layout(height=860, scattermode="group")
    notes = (*notes, UNIT_NOTE + f" Bars = 95% CI; groups under {MIN_BAND} left out.", MAIN_NOTE)
    save(style(fig, titled(title, *notes)), name)


def spread_chart(pg: pd.DataFrame) -> None:
    """B1 and B2: is the points margin wider or narrower at the same line level?"""
    pts = pg[(pg.market == "Points") & (pg.line >= 10)]
    edges, line_labels = POINTS_LINES
    pts = pts.assign(
        line_band=pd.cut(pts.line, [10, *edges, np.inf], labels=line_labels, right=False)
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=["3-point share of shot attempts", "free-throw rate (FTA / FGA)"],
    )
    for c, (col, bands) in enumerate((("three_share", THREE), ("ft_rate", FT))):
        d = banded(pts, col, bands)
        t = d.groupby(["line_band", "band"], observed=True).margin.agg(["std", "size"])
        print(f"\nB1/B2 sd of points margin by points line and {col}")
        print(t.round(2).unstack(0).to_string())
        for j, line_band in enumerate(line_labels):
            s = t.loc[line_band].reindex(bands[1]).dropna()
            s = s[s["size"] >= MIN_BAND]
            fig.add_trace(
                go.Scatter(
                    x=s.index,
                    y=s["std"],
                    customdata=s[["size"]],
                    name=f"points line {line_band}",
                    legendgroup=line_band,
                    showlegend=c == 0,
                    mode="lines+markers",
                    line=dict(color=SERIES[j], width=2),
                    marker=dict(size=8),
                    hovertemplate=(
                        f"points line {line_band}<br>%{{x}}<br>sd of margin: %{{y:.2f}} points"
                        "<br>player-games: %{customdata[0]:,}<extra></extra>"
                    ),
                ),
                row=1,
                col=c + 1,
            )
    fig.update_yaxes(title_text="standard deviation of (points - line)", col=1)
    fig.update_layout(height=520)
    title = titled(
        "Does shot mix change how spread out a scorer's results are? (points)",
        "y = standard deviation of actual points minus the consensus close line. Each"
        " coloured line holds the points line in one range, so a slope shows the effect of"
        " shot mix at the same scoring level.",
        f"Shot mix = the player's previous {SHOT_WINDOW} games played (at least"
        f" {SHOT_MIN_GAMES} games and {SHOT_MIN_FGA} attempts; never the game itself). Each"
        f" group includes its lower edge; groups under {MIN_BAND} player-games left out."
        " Regular season, close snapshot.",
    )
    save(style(fig, title), "b1_b2_points_spread.html")


def main() -> None:
    pg = rf.player_games().merge(
        rf.recent_averages(), on=["espn_game_id", "player_key", "market"], how="left"
    )
    pg["margin"] = pg.actual - pg.line
    pg["line_vs_avg"] = (pg.line / pg.avg10 - 1).where(pg.avg10 >= rf.MIN_AVG)
    f = box_features()
    cols = ["three_share", "ft_rate", "level", "rest_days", "team_spread", "top_player", "teammate"]
    pg = pg.merge(f[["espn_game_id", "player_key", *cols]], on=["espn_game_id", "player_key"])
    pg["role"] = np.where(pg.level >= 30, ROLES[1], ROLES[0])
    pg.loc[pg.level.isna(), "role"] = np.nan
    print(f"player-game-markets: {len(pg):,}; baseline gap {pg.gap.mean():+.4f}")
    shot_note = (
        f"Shot mix is measured over the player's previous {SHOT_WINDOW} games played (at"
        f" least {SHOT_MIN_GAMES} games and {SHOT_MIN_FGA} field-goal attempts; never the"
        " game itself). Each group includes its lower edge."
    )

    panels(
        banded(pg, "three_share", THREE), THREE[1], "b1_three_share_gap.html",
        "3-point attempts as a share of field-goal attempts",
        "Three-heavy scorers: is the price off?", shot_note,
    )  # fmt: skip
    panels(
        banded(pg, "ft_rate", FT), FT[1], "b2_ft_rate_gap.html",
        "free-throw attempts per field-goal attempt",
        "Players who live at the free-throw line: is the price off?", shot_note,
    )  # fmt: skip
    spread_chart(pg)

    mates = pg[pg.teammate.notna() & (pg.player_key != pg.top_player)]
    mates = mates.assign(band=mates.teammate)
    print("\nB4 share of player-game-markets by teammate status")
    print(mates.band.value_counts(normalize=True).round(3).to_string())
    print("\nB4 all markets pooled")
    print(summarize(mates, ["band"]).round(3).to_string())
    print(summarize(mates.dropna(subset=["role"]), ["role", "band"]).round(3).to_string())
    panels(
        mates, TEAMMATE, "b4_top_usage_teammate_gap.html",
        "the team's top-usage player tonight",
        "When the team's top-usage player sits, are his teammates' lines right?",
        "Top-usage player = highest average possessions used (field-goal attempts + 0.44 x"
        f" free-throw attempts + turnovers) over the team's previous {USAGE_LOOKBACK} games"
        f" this season, among players in at least {USAGE_MIN_GAMES} of them. His own lines"
        " are left out. 'Out' is read from tonight's box score, so this is hindsight: it"
        " shows what knowing the absence would be worth.",
    )  # fmt: skip

    roled = pg.dropna(subset=["role"])
    panels(
        banded(roled, "team_spread", SPREAD), SPREAD[1], "b5_spread_gap.html",
        "closing point spread for the player's team",
        "Blowout risk: do starters on big favourites fall short of the price?",
        "x = the player's team's closing point spread (median across books; groups run from"
        " 3.5 to 9 and from 9.5 up on each side). " + ROLE_NOTE,
        color="role", levels=ROLES,
    )  # fmt: skip
    panels(
        banded(roled, "rest_days", REST), REST[1], "b7_rest_gap.html",
        "days since the player's own last game",
        "Rest: do back-to-backs or long layoffs move results against the price?",
        "x = time since the player's own previous game: back-to-back = under 1.5 days,"
        " 1 day off = 1.5 to <2.5 days, and so on; 7+ days off is mostly players returning"
        f" from injury. Gaps over {OFFSEASON_DAYS} days (the off-season) are left out. "
        + ROLE_NOTE,
        color="role", levels=ROLES,
    )  # fmt: skip


if __name__ == "__main__":
    main()
