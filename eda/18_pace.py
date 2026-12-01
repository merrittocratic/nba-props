"""EDA D7: does pace, by game and by lineup, move a player's per-minute output?

Catalog entry D7 in docs/eda_catalog.md. Possessions are counted from the plays table,
nine seasons (2018-19 onward).

    Possessions       shots + turnovers + 0.44 x free throws - offensive rebounds, for one
                      team; pace is the two teams' average per 48 minutes
    Team pace         a team's average game pace over its previous 20 games
    Expected pace     the average of the two teams' team pace tonight
    Pace against usual   expected pace tonight divided by the player's own team pace,
                      minus 1 (so it is the opponent's doing)
    On-floor pace     pace in the stints a player is on the floor, over his previous 20
                      games, minus his team's pace over the same games (300+ minutes)
    Against his usual tonight's per-36 rate against his rate over his previous 20 games,
                      player-games of 10+ minutes, weighted by minutes

Expected (written before running, 2026-11-30): the fifth of games with the fastest pace
against usual gives about 3% more points, rebounds and assists per 36 than the player's
usual, the slowest fifth about 3% fewer; a 1% rise in expected pace is worth about 0.8%
in points per 36. Rotation players' on-floor pace differs from their team's by 1.0-1.5
possessions per 48 (standard deviation), and the difference carries over from one
20-game block to the next with a correlation of 0.3-0.4.

    uv run --group eda python eda/18_pace.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from gameplay import fifths, floor_time, load_box, load_games, load_plays, prior, weighted_mean

WINDOW, MIN_TONIGHT, MIN_FLOOR = 20, 10, 300
STATS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists"}


def stint_possessions(plays: pd.DataFrame) -> pd.DataFrame:
    """Possessions (both teams added together) in each stint."""
    kind = plays.type.astype(str)
    weight = np.select(
        [
            plays.category.isin(["shot", "turnover"]),
            plays.category == "free_throw",
            (plays.category == "rebound") & kind.str.startswith("Offensive"),
        ],
        [1.0, 0.44, -1.0],
        default=0.0,
    )
    both = pd.Series(weight, index=plays.index).groupby([plays.espn_game_id, plays.stint]).sum()
    return both.rename("possessions").reset_index()


def load() -> pd.DataFrame:
    games = load_games()
    box = load_box(games)
    poss = stint_possessions(load_plays(games, ["stint", "category", "type"]))
    floor = floor_time(games).merge(poss, on=["espn_game_id", "stint"], how="left")
    floor = floor.fillna({"possessions": 0})
    mine = floor.groupby(["espn_game_id", "player"], as_index=False)[["possessions", "seconds"]]
    mine = mine.sum().rename(columns={"possessions": "floor_poss", "seconds": "floor_seconds"})
    box = box.merge(mine, on=["espn_game_id", "player"], how="left")

    game = poss.groupby("espn_game_id").possessions.sum().rename("game_poss").reset_index()
    length = box.groupby("espn_game_id").minutes.sum().div(10).rename("game_minutes")
    game = game.merge(length.reset_index(), on="espn_game_id")
    game["pace"] = game.game_poss / 2 / game.game_minutes * 48
    box = box.merge(game[["espn_game_id", "pace", "game_poss", "game_minutes"]], on="espn_game_id")
    team = box[["espn_game_id", "team", "tip_utc", "pace"]].drop_duplicates().sort_values("tip_utc")
    team["team_pace"] = prior(team, "team", "pace", WINDOW, 10)
    own = team[["espn_game_id", "team", "team_pace"]]
    other = own.rename(columns={"team": "opponent", "team_pace": "opp_pace"})
    box = box.merge(own, on=["espn_game_id", "team"]).merge(other, on=["espn_game_id", "opponent"])
    box["expected_pace"] = (box.team_pace + box.opp_pace) / 2
    box["pace_vs_usual"] = (box.expected_pace / box.team_pace - 1) * 100

    for col in ("minutes", *STATS, "floor_poss", "floor_seconds", "game_poss", "game_minutes"):
        box[f"{col}_20"] = prior(box, "player", col, WINDOW, 10, "sum")
    floor_pace = box.floor_poss_20 / 2 / (box.floor_seconds_20 / 60) * 48
    games_pace = box.game_poss_20 / 2 / box.game_minutes_20 * 48
    box["floor_gap"] = (floor_pace - games_pace).where(box.floor_seconds_20 >= MIN_FLOOR * 60)
    return box


def main() -> None:
    box = load()
    print(f"game pace: average {box.drop_duplicates('espn_game_id').pace.mean():.1f}"
          " possessions per 48 minutes")  # fmt: skip
    d = box[(box.minutes >= MIN_TONIGHT) & box.pace_vs_usual.notna() & (box.minutes_20 > 0)].copy()
    d["group"] = fifths(d.pace_vs_usual)
    rows = {}
    for s, name in STATS.items():
        d[f"{s}_usual"] = d[f"{s}_20"] / d.minutes_20 * 36
        d[f"{s}_36"] = d[s] / d.minutes * 36
        rows[name] = d.groupby("group", observed=True).apply(
            lambda g, s=s: (
                (
                    weighted_mean(g[f"{s}_36"], g.minutes)
                    / weighted_mean(g[f"{s}_usual"], g.minutes)
                    - 1
                )
                * 100
            ),
            include_groups=False,
        )
    by = pd.DataFrame(rows)
    by["actual pace against usual (%)"] = d.groupby("group", observed=True).apply(
        lambda g: (
            (weighted_mean(g.pace, g.minutes) / weighted_mean(g.team_pace, g.minutes) - 1) * 100
        ),
        include_groups=False,
    )
    print(f"\nplayer-games: {len(d):,}. Per-36 output against his usual (%), by expected pace"
          " tonight against his team's usual pace (%)")  # fmt: skip
    print(by.round(2).to_string())
    for s, name in STATS.items():
        ok = d[f"{s}_usual"] > 0
        y = (d[f"{s}_36"] - d[f"{s}_usual"])[ok] / d[f"{s}_usual"][ok].mean() * 100
        x = d.pace_vs_usual[ok]
        slope = np.cov(x, y, aweights=d.minutes[ok])[0, 1] / np.cov(x, aweights=d.minutes[ok])
        print(f"  1% more expected pace is worth {slope:+.2f}% in {name.lower()} per 36")

    r = d[d.floor_gap.notna() & (d.minutes_20 >= MIN_FLOOR)]
    ahead = box.assign(block=box.groupby("player").cumcount() // WINDOW)
    sums = ahead.groupby(["player", "block"])[
        ["floor_poss", "floor_seconds", "game_poss", "game_minutes"]
    ].sum()
    sums = sums[sums.floor_seconds >= MIN_FLOOR * 60]
    gap = sums.floor_poss / 2 / (sums.floor_seconds / 60) * 48 - (
        sums.game_poss / 2 / sums.game_minutes * 48
    )
    pair = pd.DataFrame({"now": gap, "next": gap.groupby(level=0).shift(-1)}).dropna()
    print(f"\non-floor pace against the team's: standard deviation {r.floor_gap.std():.2f}"
          f" possessions per 48; one 20-game block to the next, correlation"
          f" {pair.now.corr(pair.next):.2f} ({len(pair):,} pairs of blocks)")  # fmt: skip

    fig = go.Figure()
    for i, name in enumerate(STATS.values()):
        fig.add_trace(
            go.Bar(
                x=by.index.astype(str), y=by[name], name=name, marker_color=SERIES[i],
                hovertemplate="Expected pace %{x}% against usual<br>" + name
                + " per 36: %{y:+.1f}%<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title_text="Expected pace tonight against his team's usual pace (%)")
    fig.update_yaxes(title_text="Per-36 output against his usual (%)")
    title = titled(
        "A faster opponent lifts everyone's per-minute numbers a little",
        "Each group: one fifth of player-games, by tonight's expected pace (the two teams'"
        " average over their previous 20 games) against the player's own team's pace.",
        "Height: per-36 output tonight against the player's previous 20 games. Pace ="
        " possessions per 48 minutes. Players with 10+ minutes; 2018-19 onward.",
    )
    save(style(fig, title), "d7_output_by_expected_pace.html")


if __name__ == "__main__":
    main()
