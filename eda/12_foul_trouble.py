"""EDA D4: early foul trouble, what it costs that night, and whether it is predictable.

Catalog entry D4 in docs/eda_catalog.md. Fouls by period come from the plays table
(personal fouls only; technicals do not count toward fouling out). Nine seasons
(2018-19 onward), regular season and postseason.

    Regular           a player whose previous 10 games average REGULAR_MINUTES+ minutes
    Foul trouble      2 or more personal fouls in the first quarter, or 3 or more by
                      half-time
    Against his usual tonight's minutes (or points) minus his average over his previous
                      10 games
    Earlier foul rate personal fouls per 36 minutes over his previous 20 games (10+
                      needed)
    Opponent draws    the opponent's free throw attempts per game over its previous 20
                      games

Expected (written before running, 2026-11-30): foul trouble happens in 8-12% of regulars'
games. That night he plays 3-4 fewer minutes than usual and scores 1.5-2.5 fewer points;
his points per 36 are unchanged. The fifth of regulars with the highest earlier foul rate
get into foul trouble 2-3 times as often as the lowest fifth. A high foul rate does not
lower minutes against his usual (the average already includes it) but widens the spread
of his minutes by 10-15%. Opponents that draw more free throws raise the rate a little
(1.2 times, top fifth against bottom fifth).

    uv run --group eda python eda/12_foul_trouble.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from plotly.subplots import make_subplots

TIDY = Path("data/tidy_long")
SEASON_PHASES = (2, 3, 5)
REGULAR_MINUTES = 24
NOT_PERSONAL = "technical|no foul"
FORM, FOUL_WINDOW = 10, 20


def prior(df: pd.DataFrame, by: str, col: str, window: int, minimum: int) -> pd.Series:
    """Average of `col` over the previous `window` rows of each group (rows in time order)."""
    return df.groupby(by)[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=minimum).mean()
    )


def fifths(values: pd.Series) -> pd.Series:
    """Five equal-sized groups labelled with their real ranges."""
    groups = pd.qcut(values, 5, duplicates="drop")
    labels = {g: f"{g.left:.1f} to {g.right:.1f}" for g in groups.cat.categories}
    return groups.cat.rename_categories(labels)


def load() -> pd.DataFrame:
    games = pd.read_parquet(TIDY / "games.parquet")
    games = games[games.season_type.isin(SEASON_PHASES)]
    box = pd.read_parquet(TIDY / "box_scores.parquet")
    box = box[~box.did_not_play & (box.minutes > 0)].rename(columns={"espn_player_id": "player"})
    keep = ["espn_game_id", "tip_utc", "season", "home_team", "away_team"]
    box = box.merge(games[keep], on="espn_game_id").sort_values("tip_utc")
    box["opponent"] = np.where(box.home, box.away_team, box.home_team)

    plays = pd.read_parquet(
        TIDY / "plays.parquet", columns=["espn_game_id", "period", "category", "type", "player_id"]
    )
    fouls = plays[(plays.category == "foul") & plays.player_id.notna()]
    fouls = fouls[~fouls.type.astype(str).str.lower().str.contains(NOT_PERSONAL)]
    by_game = fouls.groupby(["espn_game_id", "player_id"]).period
    early = pd.DataFrame(
        {
            "fouls_q1": by_game.apply(lambda p: int((p == 1).sum())),
            "fouls_half": by_game.apply(lambda p: int((p <= 2).sum())),
        }
    ).reset_index()
    box = box.merge(
        early.rename(columns={"player_id": "player"}), on=["espn_game_id", "player"], how="left"
    ).fillna({"fouls_q1": 0, "fouls_half": 0})
    box["trouble"] = (box.fouls_q1 >= 2) | (box.fouls_half >= 3)

    box["usual_minutes"] = prior(box, "player", "minutes", FORM, 5)
    box["usual_pts"] = prior(box, "player", "pts", FORM, 5)
    fouls20 = prior(box, "player", "pf", FOUL_WINDOW, 10)
    minutes20 = prior(box, "player", "minutes", FOUL_WINDOW, 10)
    box["foul_rate"] = fouls20 / minutes20 * 36
    pts20 = prior(box, "player", "pts", FOUL_WINDOW, 10)
    box["usual_pts36"] = pts20 / minutes20 * 36

    team = box.groupby(["team", "espn_game_id", "tip_utc"], as_index=False).fta.sum()
    team = team.sort_values("tip_utc")
    team["opp_draws"] = prior(team, "team", "fta", FOUL_WINDOW, 10)
    draws = team.rename(columns={"team": "opponent"})[["opponent", "espn_game_id", "opp_draws"]]
    return box.merge(draws, on=["opponent", "espn_game_id"], how="left")


def chart_cost(table: pd.DataFrame) -> None:
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Minutes against his usual", "Points against his usual"]
    )
    for i, col in enumerate(["minutes_change", "pts_change"], start=1):
        fig.add_trace(
            go.Bar(
                x=table.index.astype(str),
                y=table[col],
                marker_color=SERIES[0],
                text=table[col].map("{:+.1f}".format),
                textposition="outside",
                customdata=table.games,
                hovertemplate="%{x} fouls by half-time<br>%{y:+.2f}<br>%{customdata:,.0f} games"
                "<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=i,
        )
    fig.update_xaxes(title_text="Personal fouls by half-time")
    title = titled(
        "What first-half fouls cost that night",
        "Each bar: tonight's minutes (left) or points (right) minus the player's average"
        " over his previous 10 games, averaged over games with that many first-half fouls.",
        f"Regulars only (previous 10 games average {REGULAR_MINUTES}+ minutes); 2018-19 onward.",
    )
    save(style(fig, title), "d4_cost_of_first_half_fouls.html")


def chart_predictable(by_rate: pd.DataFrame, by_opp: pd.DataFrame) -> None:
    titles = [
        "By his earlier foul rate (fouls per 36 minutes)",
        "By what the opponent draws (free throws per game)",
    ]
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles, shared_yaxes=True)
    for i, table in enumerate([by_rate, by_opp], start=1):
        fig.add_trace(
            go.Bar(
                x=table.index.astype(str),
                y=table.trouble * 100,
                marker_color=SERIES[0],
                text=(table.trouble * 100).map("{:.1f}%".format),
                textposition="outside",
                hovertemplate="%{x}<br>foul trouble in %{y:.1f}% of games<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=i,
        )
    fig.update_yaxes(title_text="Games with foul trouble (%)", row=1, col=1)
    title = titled(
        "Can foul trouble be seen coming?",
        "Each bar: the share of games with foul trouble (2+ fouls in the first quarter or"
        " 3+ by half-time) for one fifth of regulars' games.",
        "Left: fifths of the player's fouls per 36 minutes over his previous 20 games."
        " Right: fifths of the opponent's free throw attempts per game over its previous 20.",
    )
    save(style(fig, title), "d4_foul_trouble_predictable.html")


def main() -> None:
    box = load()
    reg = box[(box.usual_minutes >= REGULAR_MINUTES) & box.foul_rate.notna()].copy()
    reg["minutes_change"] = reg.minutes - reg.usual_minutes
    reg["pts_change"] = reg.pts - reg.usual_pts
    reg["pts36_change"] = reg.pts / reg.minutes * 36 - reg.usual_pts36
    print(f"regulars' games: {len(reg):,}; foul trouble in {reg.trouble.mean():.1%}")
    print(f"  2+ in the first quarter {(reg.fouls_q1 >= 2).mean():.1%},"
          f" 3+ by half-time {(reg.fouls_half >= 3).mean():.1%}")  # fmt: skip

    changes = ["minutes_change", "pts_change", "pts36_change"]
    print("\nTonight against his usual, with and without foul trouble")
    print(reg.groupby("trouble")[changes].mean().round(2).to_string())
    half = reg.assign(half=reg.fouls_half.clip(upper=4).astype(int).astype(str))
    half["half"] = half.half.replace({"4": "4 or more"})
    cost = half.groupby("half")[changes].mean().assign(games=half.groupby("half").size())
    print("\nBy personal fouls at half-time")
    print(cost.round(2).to_string())
    chart_cost(cost)

    reg["rate_group"] = fifths(reg.foul_rate)
    by_rate = reg.groupby("rate_group", observed=True).agg(
        trouble=("trouble", "mean"),
        minutes_change=("minutes_change", "mean"),
        minutes_spread=("minutes_change", "std"),
        fouled_out=("pf", lambda s: (s >= 6).mean()),
        games=("trouble", "size"),
    )
    print("\nBy the player's earlier foul rate (fouls per 36, previous 20 games)")
    print(by_rate.round(3).to_string())
    has_opp = reg[reg.opp_draws.notna()].copy()
    has_opp["opp_group"] = fifths(has_opp.opp_draws)
    by_opp = has_opp.groupby("opp_group", observed=True).agg(
        trouble=("trouble", "mean"), games=("trouble", "size")
    )
    print("\nBy the opponent's free throw attempts per game (previous 20 games)")
    print(by_opp.round(3).to_string())
    chart_predictable(by_rate, by_opp)

    # How much of the night-to-night miss in minutes does foul trouble account for?
    miss = reg.minutes_change.abs()
    print(f"\naverage miss of the 10-game average for minutes: {miss.mean():.2f};"
          f" with foul trouble {miss[reg.trouble].mean():.2f},"
          f" without {miss[~reg.trouble].mean():.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
