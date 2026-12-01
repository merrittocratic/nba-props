"""EDA D5: how a player's output changes when a given teammate is off the floor.

Catalog entry D5 in docs/eda_catalog.md. Built from the stints table (the five on the
floor for each team) and the plays table, nine seasons (2018-19 onward), regular season
and postseason.

    Per 36            a player's count while on the floor, scaled to 36 minutes
    Together / apart  within games both players appeared in: the player's time on the
                      floor with the teammate also on it, and with the teammate sitting
    Change            per-36 rate apart minus per-36 rate together, for one pair in one
                      team-season; pairs need MIN_TOGETHER minutes together and MIN_APART
                      apart. Averages over pairs are weighted by minutes apart.
    Scoring option    rank within the team-season by scoring attempts per game (shots +
                      0.44 x free throws), players with MIN_GAMES games. Uses the whole
                      season, so it describes; it is not a pre-game feature.
    Out               a teammate who did not play tonight but played in at least 3 of the
                      team's previous 5 games, averaging 15+ minutes in them

The carry-over test asks whether the change measured in earlier games shows up in games
the teammate misses entirely. To keep one noisy number from sitting on both sides, each
pair's earlier games are split in two by alternating games: the change comes from one
half, the baseline (rate together) from the other. Each half needs HALF_TOGETHER minutes
together and HALF_APART apart.

Expected (written before running, 2026-11-30): with the first scoring option off the
floor, teammates score 1.5-2.5 more points per 36 and take 1.5-2 more shots; with a
sixth-or-lower option off, about zero. The second option gains most (2.5-3.5 points per
36); low-usage players 0.5-1. Assists rise 0.2-0.5 per 36; rebounds barely move. The
change measured in earlier games carries over to games the teammate misses at 30-50% of
its size.

    uv run --group eda python eda/11_teammate_on_off.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MUTED, SERIES, save, style, titled
from plotly.subplots import make_subplots

TIDY = Path("data/tidy_long")
STATS = {"pts": "Points", "shots": "Shot attempts", "ast": "Assists", "reb": "Rebounds"}
SEASON_PHASES = (2, 3, 5)  # regular season, postseason, play-in
MIN_TOGETHER, MIN_APART, MIN_GAMES = 300, 100, 20
HALF_TOGETHER, HALF_APART = 250, 75
OUT_LOOKBACK, OUT_GAMES, OUT_MINUTES, MIN_TONIGHT = 5, 3, 15, 10
OPTIONS = ["1st option", "2nd option", "3rd option", "4th or 5th", "6th or lower"]
KEYS = ["espn_game_id", "home", "player"]


def on_floor(stints: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """One row per player per stint: seconds on the floor and what he did in it."""
    parts = []
    for col, home in (("home_players", True), ("away_players", False)):
        long = stints[["espn_game_id", "stint", "seconds", col]].explode(col)
        parts.append(long.rename(columns={col: "player"}).assign(home=home))
    on = pd.concat(parts, ignore_index=True).dropna(subset=["player"])
    acted = plays[plays.player_id.notna()]
    scoring = acted.category.isin(["shot", "free_throw"])
    own = pd.DataFrame(
        {
            "espn_game_id": acted.espn_game_id,
            "stint": acted.stint,
            "player": acted.player_id,
            "pts": acted.score_value.where(scoring, 0),
            "shots": (acted.category == "shot").astype(int),
            "reb": (acted.category == "rebound").astype(int),
        }
    )
    own = own.groupby(["espn_game_id", "stint", "player"], as_index=False).sum()
    passed = plays[plays.assist_id.notna()]
    ast = passed.groupby(["espn_game_id", "stint", "assist_id"]).size().rename("ast")
    ast = ast.reset_index().rename(columns={"assist_id": "player"})
    on = on.merge(own, on=["espn_game_id", "stint", "player"], how="left")
    on = on.merge(ast, on=["espn_game_id", "stint", "player"], how="left")
    return on.fillna({s: 0 for s in STATS})


def pair_games(on: pd.DataFrame) -> pd.DataFrame:
    """One row per player, teammate and game both appeared in: totals together and apart."""
    cols = ["seconds", *STATS]
    shared = []
    for chunk in np.array_split(on.espn_game_id.unique(), 40):  # in chunks, for memory
        part = on[on.espn_game_id.isin(chunk)]
        mates = part[["espn_game_id", "stint", "home", "player"]].rename(columns={"player": "mate"})
        both = part.merge(mates, on=["espn_game_id", "stint", "home"])
        both = both[both.player != both.mate]
        shared.append(both.groupby([*KEYS, "mate"], as_index=False)[cols].sum())
    shared = pd.concat(shared, ignore_index=True)
    total = on.groupby(KEYS, as_index=False)[cols].sum()
    roster = total[KEYS].rename(columns={"player": "mate"})
    pairs = total.merge(roster, on=["espn_game_id", "home"])
    pairs = pairs[pairs.player != pairs.mate]
    pairs = pairs.merge(shared, on=[*KEYS, "mate"], how="left", suffixes=("", "_with"))
    for c in cols:
        pairs[f"{c}_with"] = pairs[f"{c}_with"].fillna(0)
        pairs[f"{c}_apart"] = pairs[c] - pairs[f"{c}_with"]
    return pairs.drop(columns=cols)


def per36(count, seconds):
    return count / seconds * 36 * 60


def options(box: pd.DataFrame) -> pd.DataFrame:
    """Scoring-option group of every player in every team-season."""
    b = box.assign(attempts=box.fga + 0.44 * box.fta)
    by = b.groupby(["season", "team", "player"]).agg(
        games=("attempts", "size"), attempts=("attempts", "mean"), reb=("reb", "mean")
    )
    by = by[by.games >= MIN_GAMES].reset_index()
    rank = by.groupby(["season", "team"]).attempts.rank(ascending=False, method="first")
    by["option"] = pd.cut(rank, [0, 1, 2, 3, 5, 99], labels=OPTIONS)
    by["top_rebounder"] = by.groupby(["season", "team"]).reb.rank(ascending=False) == 1
    return by[["season", "team", "player", "option", "top_rebounder"]]


def season_pairs(pairs: pd.DataFrame, opts: pd.DataFrame) -> pd.DataFrame:
    """One row per pair per team-season, with the change in each per-36 rate."""
    sums = [c for c in pairs.columns if c.endswith(("_with", "_apart"))]
    sp = pairs.groupby(["season", "team", "player", "mate"], as_index=False)[sums].sum()
    sp["min_with"], sp["min_apart"] = sp.seconds_with / 60, sp.seconds_apart / 60
    sp = sp[(sp.min_with >= MIN_TOGETHER) & (sp.min_apart >= MIN_APART)].copy()
    for s in STATS:
        sp[f"{s}_change"] = per36(sp[f"{s}_apart"], sp.seconds_apart) - per36(
            sp[f"{s}_with"], sp.seconds_with
        )
    sp = sp.merge(opts.drop(columns="top_rebounder"), on=["season", "team", "player"])
    mate = opts.rename(
        columns={"player": "mate", "option": "mate_option", "top_rebounder": "mate_top_reb"}
    )
    return sp.merge(mate, on=["season", "team", "mate"])


def weighted(df: pd.DataFrame, by, cols) -> pd.DataFrame:
    """Average of `cols` weighted by minutes apart, plus the number of pairs."""
    out = df.groupby(by, observed=True).apply(
        lambda g: pd.Series(
            {c: np.average(g[c], weights=g.min_apart) for c in cols} | {"pairs": len(g)}
        ),
        include_groups=False,
    )
    return out


def teammates_out(box: pd.DataFrame) -> pd.DataFrame:
    """(game, team, mate) for every rotation player who did not play that game."""
    rows = []
    for (_, team), g in box.groupby(["season", "team"]):
        minutes = g.pivot_table(index="tip_utc", columns="player", values="minutes").fillna(0)
        played = minutes > 0
        before = played.shift(1).rolling(OUT_LOOKBACK, min_periods=OUT_LOOKBACK).sum()
        average = minutes.shift(1).rolling(OUT_LOOKBACK).sum() / before.replace(0, np.nan)
        out = ~played & (before >= OUT_GAMES) & (average >= OUT_MINUTES)
        long = out.stack()
        long = long[long].reset_index()[["tip_utc", "player"]].rename(columns={"player": "mate"})
        rows.append(long.assign(team=team))
    return pd.concat(rows, ignore_index=True)


def carry_over(pairs: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Games a teammate missed, with the pair's earlier change and baseline (split halves)."""
    p = pairs.sort_values("tip_utc").copy()
    half = p.groupby(["player", "mate"]).cumcount() % 2
    sums = [c for c in p.columns if c.endswith(("_with", "_apart"))]
    history = p[["player", "mate", "tip_utc"]].copy()
    for k in (0, 1):
        running = p[sums].mul((half == k).to_numpy(), axis=0)
        running = running.groupby([p.player, p.mate]).cumsum()
        history[[f"{c}_{k}" for c in sums]] = running.to_numpy()
    tonight = box[box.minutes >= MIN_TONIGHT]
    tonight = tonight[["tip_utc", "team", "player", "minutes", "pts", "fga", "ast", "reb"]]
    out = teammates_out(box).merge(tonight, on=["tip_utc", "team"])
    out = out[out.player != out.mate].sort_values("tip_utc")
    out = pd.merge_asof(
        out, history, on="tip_utc", by=["player", "mate"], allow_exact_matches=False
    ).dropna(subset=["seconds_with_0"])
    enough = np.ones(len(out), dtype=bool)
    for k in (0, 1):
        enough &= (out[f"seconds_with_{k}"] >= HALF_TOGETHER * 60).to_numpy()
        enough &= (out[f"seconds_apart_{k}"] >= HALF_APART * 60).to_numpy()
    out = out[enough].rename(columns={"fga": "shots"}).copy()
    for s in STATS:
        earlier = per36(out[f"{s}_apart_0"], out.seconds_apart_0) - per36(
            out[f"{s}_with_0"], out.seconds_with_0
        )
        baseline = per36(out[f"{s}_with_1"], out.seconds_with_1)
        out[f"{s}_earlier"] = earlier
        out[f"{s}_actual"] = out[s] / out.minutes * 36 - baseline
    return out


def slope(x, y, w) -> tuple[float, float]:
    """Weighted least-squares slope of y on x and its standard error."""
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - xm) ** 2)
    b = np.sum(w * (x - xm) * (y - ym)) / sxx
    resid = y - ym - b * (x - xm)
    se = np.sqrt(np.sum(w**2 * resid**2 * (x - xm) ** 2)) / sxx
    return float(b), float(se)


def chart_by_option(table: pd.DataFrame) -> None:
    fig = make_subplots(rows=1, cols=len(STATS), subplot_titles=list(STATS.values()))
    for i, s in enumerate(STATS, start=1):
        fig.add_trace(
            go.Bar(
                x=table.index.astype(str),
                y=table[f"{s}_change"],
                marker_color=SERIES[0],
                text=table[f"{s}_change"].map("{:+.2f}".format),
                textposition="outside",
                customdata=table.pairs,
                hovertemplate="%{x} off the floor<br>%{y:+.2f} per 36<br>%{customdata:,.0f} pairs"
                "<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=i,
        )
    fig.update_yaxes(title_text="Change per 36 minutes", row=1, col=1)
    fig.update_xaxes(title_text="Teammate who is off the floor")
    title = titled(
        "What teammates gain when a scorer sits",
        "Each bar: the average change in a player's per-36-minute rate when that teammate"
        " is off the floor, against when both are on, within games both played.",
        "Scoring option = rank on the team that season by shots + 0.44 x free throws per"
        f" game. Pairs need {MIN_TOGETHER}+ minutes together and {MIN_APART}+ apart;"
        " 2018-19 onward.",
    )
    save(style(fig, title), "d5_gain_by_option.html")


def chart_who_gains(sp: pd.DataFrame) -> None:
    grid = weighted(sp, ["option", "mate_option"], ["pts_change"]).pts_change.unstack()
    grid = grid.reindex(index=OPTIONS[::-1], columns=OPTIONS)
    fig = go.Figure(
        go.Heatmap(
            z=grid.to_numpy(),
            x=grid.columns.astype(str),
            y=grid.index.astype(str),
            zmid=0,
            colorscale="RdBu_r",
            text=np.vectorize("{:+.1f}".format)(grid.to_numpy()),
            texttemplate="%{text}",
            colorbar_title="Points<br>per 36",
            hovertemplate="%{y} with the %{x} off the floor: %{z:+.2f} points per 36"
            "<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Teammate who is off the floor")
    fig.update_yaxes(title_text="Player")
    title = titled(
        "Who picks up the scoring",
        "Each cell: the average change in the row player's points per 36 minutes when the"
        " column teammate is off the floor, against when both are on.",
        "Scoring option = rank on the team that season by shots + 0.44 x free throws per"
        " game. Same pairs as the bar chart.",
    )
    save(style(fig, title), "d5_who_gains.html")


def chart_carry_over(co: pd.DataFrame) -> None:
    fig = make_subplots(rows=1, cols=len(STATS), subplot_titles=list(STATS.values()))
    for i, s in enumerate(STATS, start=1):
        x, y, w = (co[c].to_numpy() for c in (f"{s}_earlier", f"{s}_actual", "minutes"))
        bins = pd.qcut(x, 8, duplicates="drop")
        g = pd.DataFrame({"x": x, "y": y, "w": w}).groupby(bins, observed=True)
        mean_x = g.apply(lambda d: np.average(d.x, weights=d.w), include_groups=False)
        mean_y = g.apply(lambda d: np.average(d.y, weights=d.w), include_groups=False)
        label = [f"{b.left:+.1f} to {b.right:+.1f}" for b in mean_x.index]
        b, _ = slope(x, y, w)
        ends = np.array([mean_x.min(), mean_x.max()])
        fig.add_trace(
            go.Scatter(
                x=ends, y=ends, mode="lines", line=dict(color=MUTED, dash="dot"),
                name="Carries over in full", showlegend=i == 1, hoverinfo="skip",
            ),
            row=1, col=i,
        )  # fmt: skip
        centre_x, centre_y = np.average(x, weights=w), np.average(y, weights=w)
        fig.add_trace(
            go.Scatter(
                x=ends, y=centre_y + b * (ends - centre_x), mode="lines",
                line=dict(color=SERIES[1]), name="Fitted", showlegend=i == 1, hoverinfo="skip",
            ),
            row=1, col=i,
        )  # fmt: skip
        fig.add_trace(
            go.Scatter(
                x=mean_x, y=mean_y, mode="markers", marker=dict(color=SERIES[0], size=10),
                name="Eighths of the cases", showlegend=i == 1, customdata=label,
                hovertemplate="Earlier change %{customdata} per 36<br>Change in games missed:"
                " %{y:+.2f}<extra></extra>",
            ),
            row=1, col=i,
        )  # fmt: skip
    fig.update_yaxes(title_text="Change in games the teammate missed (per 36)", row=1, col=1)
    fig.update_xaxes(title_text="Change in earlier games, teammate sitting")
    title = titled(
        "Does the on/off change carry over to games a teammate misses?",
        "Each dot: one eighth of player-games with a rotation teammate out, grouped by the"
        " pair's change in earlier games (per-36 rate with the teammate sitting minus with"
        " him on the floor).",
        "Vertical: the player's per-36 rate in the missed game minus his earlier rate with"
        " the teammate on the floor. Earlier change and baseline come from alternating"
        " games, so no number is on both axes.",
    )
    save(style(fig, title), "d5_carry_over.html")


def main() -> None:
    games = pd.read_parquet(TIDY / "games.parquet")
    games = games[games.season_type.isin(SEASON_PHASES)][["espn_game_id", "tip_utc", "season"]]
    box = pd.read_parquet(TIDY / "box_scores.parquet")
    box = box[~box.did_not_play & (box.minutes > 0)].rename(columns={"espn_player_id": "player"})
    box = box.merge(games, on="espn_game_id")
    names = box.drop_duplicates("player", keep="last").set_index("player").player_name
    stints = pd.read_parquet(TIDY / "stints.parquet")
    stints = stints[stints.espn_game_id.isin(games.espn_game_id)]
    plays = pd.read_parquet(
        TIDY / "plays.parquet",
        columns=["espn_game_id", "stint", "category", "player_id", "assist_id", "score_value"],
    )
    plays = plays[plays.espn_game_id.isin(games.espn_game_id)]

    pairs = pair_games(on_floor(stints, plays))
    team = box[["espn_game_id", "player", "team", "season", "tip_utc"]]
    pairs = pairs.merge(team, on=["espn_game_id", "player"])
    print(f"pair-games: {len(pairs):,} in {pairs.espn_game_id.nunique():,} games")

    opts = options(box)
    sp = season_pairs(pairs, opts)
    changes = [f"{s}_change" for s in STATS]
    print(f"\npairs with {MIN_TOGETHER}+ minutes together and {MIN_APART}+ apart: {len(sp):,}")
    by_mate = weighted(sp, "mate_option", changes)
    print("\nChange per 36 when the teammate is off the floor, by the teammate's option")
    print(by_mate.round(2).to_string())
    print("\nSame, by the player's own option, when the 1st option is off the floor")
    print(weighted(sp[sp.mate_option == OPTIONS[0]], "option", changes).round(2).to_string())
    print("\nRebounds per 36 when the team's top rebounder is off the floor, or anyone else")
    print(weighted(sp, "mate_top_reb", ["reb_change"]).round(2).to_string())
    spread = sp.pts_change.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict()
    print("\nSpread of the points change across pairs (percentiles):", spread)
    top = sp[(sp.min_apart >= 400) & (sp.mate_option == OPTIONS[0])].nlargest(12, "pts_change")
    top = top.assign(player=top.player.map(names), mate=top.mate.map(names))
    cols = ["season", "team", "player", "mate", "min_with", "min_apart", "pts_change"]
    print("\nLargest points gains with the 1st option sitting (400+ minutes apart)")
    print(top[cols].round(1).to_string(index=False))
    chart_by_option(by_mate)
    chart_who_gains(sp)

    co = carry_over(pairs, box)
    print(f"\ncarry-over: {len(co):,} player-games with a rotation teammate out")
    rows = {}
    for s, name in STATS.items():
        b, se = slope(co[f"{s}_earlier"].to_numpy(), co[f"{s}_actual"].to_numpy(), co.minutes)
        rows[name] = {
            "average change in games missed": np.average(co[f"{s}_actual"], weights=co.minutes),
            "average earlier change": np.average(co[f"{s}_earlier"], weights=co.minutes),
            "share that carries over": b,
            "se": se,
        }
    print(pd.DataFrame(rows).T.round(3).to_string())
    chart_carry_over(co)


if __name__ == "__main__":
    main()
