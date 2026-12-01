"""EDA D1: do players who rely on assists score less steadily than self-creators?

Catalog entry D1 in docs/eda_catalog.md. Nine seasons (2018-19 onward).

    Assisted share    the share of a player's made field goals that were assisted, over
                      his previous 20 games (30+ makes needed). Thirds: low = mostly
                      self-created, high = mostly assisted.
    Regular           previous 10 games average REGULAR_MINUTES+ minutes
    Usual             his points average over his previous 10 games
    Miss              the absolute difference between tonight's points and his usual
    Top playmaker     the rotation player with the most assists per game over the team's
                      previous 20 games. Out: did not play tonight but played in at least
                      3 of the team's previous 5 games, averaging 15+ minutes.
    Against his usual (per 36): tonight's rate minus his rate over his previous 20 games

Expected (written before running, 2026-11-30): at the same scoring level, the
mostly-assisted third misses by 3-6% more than the mostly-self-created third. With the
top playmaker out, self-creators gain about 1.5 points per 36 and mostly-assisted players
about 0.3, and the mostly-assisted players' field goal percentage drops 1-2 points.

    uv run --group eda python eda/15_shot_creation.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from gameplay import fifths, load_box, load_games, load_plays, prior

REGULAR_MINUTES, FORM, WINDOW, MIN_MAKES = 20, 10, 20, 30
OUT_LOOKBACK, OUT_GAMES, OUT_MINUTES = 5, 3, 15
BANDS = [5, 10, 15, 20, 60]
BAND_NAMES = ["5 to 10", "10 to 15", "15 to 20", "20 or more"]


def playmaker_out(box: pd.DataFrame) -> pd.DataFrame:
    """(game, team) -> whether the team's top playmaker is out tonight."""
    rows = []
    for (_, team), g in box.groupby(["season", "team"]):
        minutes = g.pivot_table(index="tip_utc", columns="player", values="minutes").fillna(0)
        assists = g.pivot_table(index="tip_utc", columns="player", values="ast").fillna(0)
        played = minutes > 0
        before = played.shift(1).rolling(OUT_LOOKBACK, min_periods=OUT_LOOKBACK).sum()
        average = minutes.shift(1).rolling(OUT_LOOKBACK).sum() / before.replace(0, np.nan)
        rotation = (before >= OUT_GAMES) & (average >= OUT_MINUTES)
        earlier = assists.shift(1).rolling(WINDOW, min_periods=10).sum() / played.shift(1).rolling(
            WINDOW, min_periods=10
        ).sum().replace(0, np.nan)
        earlier = earlier.where(rotation)
        ok = earlier.notna().any(axis=1)
        if not ok.any():
            continue
        top = earlier[ok].idxmax(axis=1)
        out = pd.Series(
            [not played.at[when, who] for when, who in top.items()], index=top.index, dtype=bool
        )
        rows.append(pd.DataFrame({"tip_utc": top.index, "team": team, "playmaker": top.to_numpy(),
                                  "playmaker_out": out.to_numpy()}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def load() -> pd.DataFrame:
    games = load_games()
    box = load_box(games)
    plays = load_plays(games, ["category", "player_id", "assist_id", "made"])
    makes = plays[(plays.category == "shot") & plays.made.fillna(False)]
    counts = makes.groupby(["espn_game_id", "player_id"]).agg(
        makes=("made", "size"), assisted=("assist_id", lambda s: s.notna().sum())
    )
    counts = counts.reset_index().rename(columns={"player_id": "player"})
    box = box.merge(counts, on=["espn_game_id", "player"], how="left")
    box[["makes", "assisted"]] = box[["makes", "assisted"]].fillna(0)
    for col in ("makes", "assisted", "pts", "minutes", "fgm", "fga"):
        box[f"{col}_20"] = prior(box, "player", col, WINDOW, 10, "sum")
    box["assisted_share"] = (box.assisted_20 / box.makes_20).where(box.makes_20 >= MIN_MAKES)
    box["usual"] = prior(box, "player", "pts", FORM, 5)
    box["usual_minutes"] = prior(box, "player", "minutes", FORM, 5)
    return box.merge(playmaker_out(box), on=["tip_utc", "team"], how="left")


def main() -> None:
    box = load()
    d = box[(box.usual_minutes >= REGULAR_MINUTES) & box.assisted_share.notna()].copy()
    d["third"] = fifths(d.assisted_share * 100, parts=3, digits=0)
    d["band"] = pd.cut(d.usual, BANDS, labels=BAND_NAMES, right=False)
    d["miss"] = (d.pts - d.usual).abs()
    print(f"regulars' games: {len(d):,}")
    print("assisted share of made field goals, thirds (%):", list(d.third.cat.categories))

    steady = d.groupby(["band", "third"], observed=True).miss.mean().unstack()
    print("\nAverage miss of the 10-game points average, by usual points and assisted share")
    print(steady.round(2).to_string())
    print((steady.iloc[:, -1] / steady.iloc[:, 0] - 1).mul(100).round(1).rename(
        "mostly assisted vs mostly self-created (%)").to_string())  # fmt: skip
    print(d.groupby(["band", "third"], observed=True).size().unstack().to_string())

    fig = go.Figure()
    for i, third in enumerate(steady.columns):
        fig.add_trace(
            go.Bar(
                x=steady.index.astype(str), y=steady[third], name=f"Assisted on {third}% of makes",
                marker_color=SERIES[i],
                hovertemplate="Usual points %{x}<br>Average miss %{y:.2f}<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title_text="Usual points (average of his previous 10 games)")
    fig.update_yaxes(title_text="Average miss (points)")
    title = titled(
        "Scoring steadiness by how a player gets his baskets",
        "Each bar: the average absolute difference between tonight's points and the"
        " player's average over his previous 10 games.",
        "Groups: thirds of the share of his made field goals that were assisted, over his"
        f" previous 20 games. Regulars only ({REGULAR_MINUTES}+ minutes); 2018-19 onward.",
    )
    save(style(fig, title), "d1_steadiness_by_assisted_share.html")

    d = d[d.playmaker_out.notna() & (d.player != d.playmaker) & (d.minutes >= 10)].copy()
    d["playmaker_out"] = d.playmaker_out.astype(bool)
    d["pts36"] = d.pts / d.minutes * 36 - d.pts_20 / d.minutes_20 * 36
    d["shots36"] = d.fga / d.minutes * 36 - d.fga_20 / d.minutes_20 * 36
    table = d.groupby(["third", "playmaker_out"], observed=True).apply(
        lambda g: pd.Series(
            {
                "points per 36 against usual": np.average(g.pts36, weights=g.minutes),
                "shots per 36 against usual": np.average(g.shots36, weights=g.minutes),
                "FG% against usual (points)": (g.fgm.sum() / g.fga.sum() - g.fgm_20.sum()
                                               / g.fga_20.sum()) * 100,
                "player-games": len(g),
            }
        ),
        include_groups=False,
    )  # fmt: skip
    print("\nWith the team's top playmaker playing (False) or out (True)")
    print(table.round(2).to_string())

    out = table.xs(True, level="playmaker_out")
    fig = go.Figure(
        go.Bar(
            x=[f"Assisted on {t}% of makes" for t in out.index],
            y=out["points per 36 against usual"],
            marker_color=SERIES[0],
            text=out["points per 36 against usual"].map("{:+.2f}".format),
            textposition="outside",
            hovertemplate="%{x}<br>%{y:+.2f} points per 36 against his usual<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Points per 36 against his usual")
    title = titled(
        "Who scores more when the top playmaker is out",
        "Each bar: points per 36 minutes tonight minus the player's rate over his previous"
        " 20 games, in games his team's top playmaker missed.",
        "Top playmaker = the rotation player with the most assists per game over the"
        " team's previous 20 games. Groups: thirds of assisted share of made field goals.",
    )
    save(style(fig, title), "d1_playmaker_out.html")


if __name__ == "__main__":
    main()
