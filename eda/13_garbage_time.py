"""EDA D3: garbage time, who plays it, and what it does to the numbers.

Catalog entry D3 in docs/eda_catalog.md. Built from the plays and stints tables, nine
seasons (2018-19 onward), regular season and postseason.

    Garbage time      fourth-quarter game time while the margin is MARGIN or more points
    Minutes rank      a player's rank on his team that season by minutes per game
                      (players with MIN_GAMES games): top 5, 6th to 9th, 10th or lower.
                      Uses the whole season, so it describes; it is not a pre-game feature.
    Against his usual tonight's minutes minus his average over his previous 10 games
    Strength gap      the absolute difference between the two teams' average point margin
                      over their previous 20 games

Expected (written before running, 2026-11-30): garbage time is 3-4% of all minutes, and
15-20% of games have 3 or more minutes of it. The top 5 in minutes get about 1% of their
points in it; players ranked 10th or lower get 15-25%. In games with 6 or more garbage
minutes the top 5 play 3-5 fewer minutes than usual. Games in the top fifth of strength
gap have garbage time about three times as often as the bottom fifth. Points scored in
garbage time say much less about the next game than other points (a weight of about 0.3
against 0.9 in a regression of next-game points on the two 10-game averages).

    uv run --group eda python eda/13_garbage_time.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled

TIDY = Path("data/tidy_long")
SEASON_PHASES = (2, 3, 5)
MARGIN, FOURTH, FOURTH_START = 20, 4, 3 * 720
MIN_GAMES, FORM, STRENGTH_WINDOW = 20, 10, 20
RANKS = ["Top 5 in minutes", "6th to 9th", "10th or lower"]
BANDS = [-0.01, 0.0, 3, 6, 9, 12.01]
BAND_NAMES = ["None", "Up to 3", "3 to 6", "6 to 9", "9 to 12"]
STATS = ["pts", "reb", "ast"]


def prior(df: pd.DataFrame, by: str, col: str, window: int, minimum: int) -> pd.Series:
    """Average of `col` over the previous `window` rows of each group (rows in time order)."""
    return df.groupby(by)[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=minimum).mean()
    )


def garbage(plays: pd.DataFrame, stints: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(garbage seconds and stats per player-game, garbage seconds per game)."""
    p = plays.copy()
    margin = (p.home_score - p.away_score).abs()
    p["margin_before"] = margin.groupby(p.espn_game_id).shift(1).fillna(0)
    q4 = p[p.period == FOURTH].copy()
    before = q4.groupby("espn_game_id").game_seconds.shift(1).fillna(FOURTH_START)
    q4["seconds"] = (q4.game_seconds - before).clip(lower=0)
    q4 = q4[q4.margin_before >= MARGIN]

    per_stint = q4.groupby(["espn_game_id", "stint"], as_index=False).seconds.sum()
    parts = []
    for col in ("home_players", "away_players"):
        long = stints[["espn_game_id", "stint", col]].explode(col)
        parts.append(long.rename(columns={col: "player"}))
    floor = pd.concat(parts, ignore_index=True).dropna(subset=["player"])
    floor = floor.merge(per_stint, on=["espn_game_id", "stint"])
    seconds = floor.groupby(["espn_game_id", "player"], as_index=False).seconds.sum()

    scoring = q4.category.isin(["shot", "free_throw"])
    own = pd.DataFrame(
        {
            "espn_game_id": q4.espn_game_id,
            "player": q4.player_id,
            "g_pts": q4.score_value.where(scoring, 0),
            "g_reb": (q4.category == "rebound").astype(int),
        }
    ).dropna(subset=["player"])
    own = own.groupby(["espn_game_id", "player"], as_index=False).sum()
    ast = q4[q4.assist_id.notna()].groupby(["espn_game_id", "assist_id"]).size().rename("g_ast")
    ast = ast.reset_index().rename(columns={"assist_id": "player"})
    out = seconds.merge(own, on=["espn_game_id", "player"], how="outer")
    out = out.merge(ast, on=["espn_game_id", "player"], how="outer").fillna(0)
    out["g_minutes"] = out.pop("seconds") / 60
    game = (q4.groupby("espn_game_id").seconds.sum() / 60).rename("game_garbage")
    return out, game.reset_index()


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.read_parquet(TIDY / "games.parquet")
    games = games[games.season_type.isin(SEASON_PHASES)]
    box = pd.read_parquet(TIDY / "box_scores.parquet")
    box = box[~box.did_not_play & (box.minutes > 0)].rename(columns={"espn_player_id": "player"})
    keep = ["espn_game_id", "tip_utc", "season"]
    box = box.merge(games[keep], on="espn_game_id").sort_values("tip_utc")
    cols = ["espn_game_id", "period", "game_seconds", "category", "player_id", "assist_id",
            "score_value", "home_score", "away_score", "stint"]  # fmt: skip
    plays = pd.read_parquet(TIDY / "plays.parquet", columns=cols)
    plays = plays[plays.espn_game_id.isin(games.espn_game_id)]
    stints = pd.read_parquet(TIDY / "stints.parquet")
    per_player, per_game = garbage(plays, stints)
    box = box.merge(per_player, on=["espn_game_id", "player"], how="left")
    box = box.merge(per_game, on="espn_game_id", how="left")
    fill = ["g_minutes", "g_pts", "g_reb", "g_ast", "game_garbage"]
    box[fill] = box[fill].fillna(0)
    box["g_minutes"] = np.minimum(box.g_minutes, box.minutes)

    season = box.groupby(["season", "team", "player"]).minutes.agg(["size", "mean"])
    season = season[season["size"] >= MIN_GAMES].reset_index()
    rank = season.groupby(["season", "team"])["mean"].rank(ascending=False, method="first")
    season["rank"] = pd.cut(rank, [0, 5, 9, 99], labels=RANKS)
    box = box.merge(season[["season", "team", "player", "rank"]], on=["season", "team", "player"])
    box["usual_minutes"] = prior(box, "player", "minutes", FORM, 5)
    games = games.merge(per_game, on="espn_game_id", how="left").fillna({"game_garbage": 0})
    return box, games


def strength_gap(games: pd.DataFrame) -> pd.DataFrame:
    """Each game with the two teams' earlier average margins and the gap between them."""
    home = games[["espn_game_id", "tip_utc", "home_team"]].rename(columns={"home_team": "team"})
    home["margin"] = games.home_score - games.away_score
    away = games[["espn_game_id", "tip_utc", "away_team"]].rename(columns={"away_team": "team"})
    away["margin"] = games.away_score - games.home_score
    both = pd.concat([home, away]).sort_values("tip_utc")
    both["strength"] = prior(both, "team", "margin", STRENGTH_WINDOW, 10)
    wide = both.pivot_table(index="espn_game_id", columns=both.groupby("espn_game_id").cumcount(),
                            values="strength")  # fmt: skip
    gap = (wide[0] - wide[1]).abs().rename("gap").reset_index()
    return games.merge(gap, on="espn_game_id").dropna(subset=["gap"])


def weights(df: pd.DataFrame, target: str, clean: str, junk: str) -> dict:
    """Regress next-game `target` on the 10-game averages of its two parts."""
    d = df.dropna(subset=[target, clean, junk])
    x = np.column_stack([np.ones(len(d)), d[clean], d[junk]])
    coef, *_ = np.linalg.lstsq(x, d[target].to_numpy(float), rcond=None)
    return {"outside garbage time": coef[1], "in garbage time": coef[2], "games": len(d)}


def chart_share(share: pd.DataFrame) -> None:
    fig = go.Figure()
    names = {"minutes": "Minutes", "pts": "Points", "reb": "Rebounds", "ast": "Assists"}
    for i, (col, name) in enumerate(names.items()):
        fig.add_trace(
            go.Bar(
                x=share.index.astype(str),
                y=share[col] * 100,
                name=name,
                marker_color=SERIES[i],
                text=(share[col] * 100).map("{:.1f}%".format),
                textposition="outside",
                hovertemplate="%{x}<br>" + name + ": %{y:.1f}% in garbage time<extra></extra>",
            )
        )
    fig.update_yaxes(title_text="Share that comes in garbage time (%)")
    fig.update_xaxes(title_text="Player's rank on his team by minutes per game")
    title = titled(
        "How much of a player's line comes in garbage time",
        f"Garbage time = fourth-quarter game time while the margin is {MARGIN} or more"
        " points. Each bar: garbage-time total divided by the full total for that group.",
        f"Minutes rank is within the team-season, players with {MIN_GAMES}+ games; 2018-19 onward.",
    )
    save(style(fig, title), "d3_share_in_garbage_time.html")


def chart_minutes(cost: pd.DataFrame) -> None:
    fig = go.Figure()
    for i, rank in enumerate(RANKS):
        row = cost.loc[rank]
        fig.add_trace(
            go.Scatter(
                x=row.index.astype(str),
                y=row.to_numpy(),
                mode="lines+markers",
                name=rank,
                line=dict(color=SERIES[i]),
                hovertemplate=rank + "<br>Garbage minutes in the game: %{x}<br>%{y:+.1f} minutes"
                " against his usual<extra></extra>",
            )
        )
    fig.update_yaxes(title_text="Minutes against his usual")
    fig.update_xaxes(title_text="Garbage-time minutes in the game")
    title = titled(
        "Blowouts move minutes from the top of the rotation to the bottom",
        "Each point: tonight's minutes minus the player's average over his previous 10"
        " games, averaged over games with that much garbage time.",
        f"Garbage time = fourth-quarter game time while the margin is {MARGIN} or more"
        " points. Minutes rank is within the team-season; 2018-19 onward.",
    )
    save(style(fig, title), "d3_minutes_in_blowouts.html")


def chart_gap(by_gap: pd.DataFrame) -> None:
    fig = go.Figure(
        go.Bar(
            x=by_gap.index.astype(str),
            y=by_gap.any_3 * 100,
            marker_color=SERIES[0],
            text=(by_gap.any_3 * 100).map("{:.0f}%".format),
            textposition="outside",
            hovertemplate="Strength gap %{x} points<br>%{y:.1f}% of games<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Games with 3+ minutes of garbage time (%)")
    fig.update_xaxes(title_text="Strength gap between the two teams (points per game)")
    title = titled(
        "Mismatches produce garbage time",
        "Each bar: one fifth of games, grouped by the absolute difference between the two"
        f" teams' average point margin over their previous {STRENGTH_WINDOW} games.",
        f"Garbage time = fourth-quarter game time while the margin is {MARGIN} or more"
        " points; 2018-19 onward.",
    )
    save(style(fig, title), "d3_garbage_time_by_strength_gap.html")


def main() -> None:
    box, games = load()
    total = games.game_garbage.sum() / (len(games) * 48)
    print(f"games: {len(games):,}; garbage time is {total:.1%} of game time")
    for cut in (0.01, 3, 6):
        print(f"  games with {cut:g}+ garbage minutes: {(games.game_garbage >= cut).mean():.1%}")

    by_rank = box.groupby("rank", observed=True)
    share = pd.DataFrame({"minutes": by_rank.g_minutes.sum() / by_rank.minutes.sum()})
    for s in STATS:
        share[s] = by_rank[f"g_{s}"].sum() / by_rank[s].sum()
    print("\nShare of each group's totals that comes in garbage time")
    print(share.round(3).to_string())
    chart_share(share)

    usual = box[box.usual_minutes.notna()].copy()
    usual["change"] = usual.minutes - usual.usual_minutes
    usual["band"] = pd.cut(usual.game_garbage, BANDS, labels=BAND_NAMES)
    cost = usual.groupby(["rank", "band"], observed=True).change.mean().unstack()
    print("\nMinutes against his usual, by garbage minutes in the game")
    print(cost.round(2).to_string())
    print(usual.groupby("band", observed=True).espn_game_id.nunique().to_string())
    chart_minutes(cost)

    gap = strength_gap(games)
    groups = pd.qcut(gap.gap, 5)
    labels = {g: f"{g.left:.1f} to {g.right:.1f}" for g in groups.cat.categories}
    gap["group"] = groups.cat.rename_categories(labels)
    by_gap = gap.groupby("group", observed=True).agg(
        garbage_minutes=("game_garbage", "mean"),
        any_3=("game_garbage", lambda s: (s >= 3).mean()),
        games=("game_garbage", "size"),
    )
    print("\nGarbage time by the strength gap between the teams")
    print(by_gap.round(3).to_string())
    chart_gap(by_gap)

    # Do garbage-time numbers tell us as much about the next game as the rest?
    box = box.sort_values("tip_utc")
    rows = {}
    for s in ["minutes", *STATS]:
        box[f"clean_{s}"] = box[s] - box[f"g_{s}"]
        box[f"clean10_{s}"] = prior(box, "player", f"clean_{s}", FORM, FORM)
        box[f"junk10_{s}"] = prior(box, "player", f"g_{s}", FORM, FORM)
        for rank in RANKS:
            rows[(s, rank)] = weights(box[box["rank"] == rank], s, f"clean10_{s}", f"junk10_{s}")
    print("\nWeight on each 10-game average when predicting the next game")
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()
