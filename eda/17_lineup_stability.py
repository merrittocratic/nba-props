"""EDA D6: does a stable starting lineup make minutes more predictable?

Catalog entry D6 in docs/eda_catalog.md. Starters come from the box score, nine seasons
(2018-19 onward).

    Starting lineups  the number of different starting fives a team used in its previous
                      10 games (1 = the same five every night)
    Rotation player   previous 10 games average ROTATION_MINUTES+ minutes
    Miss (minutes)    the absolute difference between tonight's minutes and his average
                      over his previous 10 games
    Miss (points per 36)  the same for points per 36 minutes, against his previous 20
                      games, on nights he plays 10+ minutes
    Starting role     of his previous 10 games, how many he started: all 10, 1 to 9, none

Expected (written before running, 2026-11-30): the minutes miss rises from about 4.0 for
teams with 1-2 starting lineups to about 5.5 for teams with 7 or more. The points-per-36
miss is the same across groups (within 3%). Players who started all 10 miss by about 4.2
minutes, part-time starters by about 6.0, bench players by about 4.8.

    uv run --group eda python eda/17_lineup_stability.py
"""

import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from gameplay import load_box, load_games, prior
from plotly.subplots import make_subplots

ROTATION_MINUTES, FORM, WINDOW = 15, 10, 20
GROUPS = [0, 2, 4, 6, 10]
GROUP_NAMES = ["1 or 2", "3 or 4", "5 or 6", "7 to 10"]
ROLES = ["Started all 10", "Started 1 to 9", "Started none"]


def load() -> pd.DataFrame:
    box = load_box(load_games())
    starters = box[box.starter].groupby(["espn_game_id", "team", "tip_utc"]).player
    lineup = starters.apply(lambda s: " ".join(sorted(s))).rename("lineup").reset_index()
    lineup = lineup.sort_values("tip_utc")
    code = lineup.groupby("team").lineup.transform(lambda s: pd.factorize(s)[0]).astype(float)
    lineup["lineups"] = code.groupby(lineup.team).transform(
        lambda s: s.shift(1).rolling(FORM, min_periods=FORM).apply(lambda w: len(set(w)), raw=True)
    )
    lineup["same_as_last"] = lineup.lineup == lineup.groupby("team").lineup.shift(1)
    box = box.merge(lineup[["espn_game_id", "team", "lineups", "same_as_last"]],
                    on=["espn_game_id", "team"])  # fmt: skip
    box["usual_minutes"] = prior(box, "player", "minutes", FORM, FORM)
    box["starts"] = prior(box, "player", "starter", FORM, FORM, "sum")
    pts, mins = (prior(box, "player", c, WINDOW, 10, "sum") for c in ("pts", "minutes"))
    box["usual_pts36"] = pts / mins * 36
    return box


def main() -> None:
    box = load()
    d = box[(box.usual_minutes >= ROTATION_MINUTES) & box.lineups.notna()].copy()
    d["group"] = pd.cut(d.lineups, GROUPS, labels=GROUP_NAMES)
    d["minutes_miss"] = (d.minutes - d.usual_minutes).abs()
    d["pts36_miss"] = (d.pts / d.minutes * 36 - d.usual_pts36).abs().where(d.minutes >= 10)
    d["role"] = pd.cut(d.starts, [-1, 0, 9, 10], labels=ROLES[::-1])
    print(f"rotation players' games: {len(d):,}")
    team_games = d.drop_duplicates(["espn_game_id", "team"])
    print("share of team-games by starting lineups in the previous 10:")
    print(team_games.group.value_counts(normalize=True).sort_index().round(3).to_string())
    print(f"same starting five as the last game: {team_games.same_as_last.mean():.1%}")

    by = d.groupby("group", observed=True).agg(
        minutes_miss=("minutes_miss", "mean"),
        pts36_miss=("pts36_miss", "mean"),
        games=("minutes_miss", "size"),
    )
    print("\nBy the team's number of starting lineups in its previous 10 games")
    print(by.round(3).to_string())
    by_role = d.groupby("role", observed=True).agg(
        minutes_miss=("minutes_miss", "mean"), games=("minutes_miss", "size")
    )
    print("\nBy the player's own starting role in his previous 10 games")
    print(by_role.reindex(ROLES).round(3).to_string())
    both = d.groupby(["role", "group"], observed=True).minutes_miss.mean().unstack()
    print("\nMinutes miss by role and team lineups")
    print(both.reindex(ROLES).round(2).to_string())
    same = d.groupby("same_as_last").minutes_miss.mean()
    print(f"\nminutes miss when tonight's five is the same as last game {same[True]:.2f},"
          f" different {same[False]:.2f} (known only when lineups are announced)")  # fmt: skip

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Minutes", "Points per 36 minutes"])
    for i, col in enumerate(["minutes_miss", "pts36_miss"], start=1):
        fig.add_trace(
            go.Bar(
                x=by.index.astype(str), y=by[col], marker_color=SERIES[0], showlegend=False,
                text=by[col].map("{:.2f}".format), textposition="outside",
                hovertemplate="%{x} starting lineups<br>Average miss %{y:.2f}<extra></extra>",
            ),
            row=1, col=i,
        )  # fmt: skip
    fig.update_xaxes(title_text="Starting lineups the team used in its previous 10 games")
    fig.update_yaxes(title_text="Average miss", row=1, col=1)
    title = titled(
        "Unsettled starting lineups make minutes harder to call, not scoring rates",
        "Each bar: the average absolute difference between tonight's figure and the"
        " player's earlier average (minutes: previous 10 games; points per 36: previous 20).",
        f"Rotation players only ({ROTATION_MINUTES}+ minutes over the previous 10 games);"
        " 2018-19 onward.",
    )
    save(style(fig, title), "d6_miss_by_lineup_stability.html")


if __name__ == "__main__":
    main()
