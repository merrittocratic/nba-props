"""EDA B11: how fast form fades. The best half-life by stat and by tier of player.

Catalog entry B11 in docs/eda_catalog.md. Box scores only, nine seasons (2018-19 onward),
regular season and postseason, games the player appeared in.

    Recency-weighted average  an average of all a player's EARLIER games in which a game
                              h games back counts half as much as the most recent one;
                              h is the half-life. "Career" is the plain average of all
                              earlier games (no fading).
    Miss                      average absolute gap between that average and what he did
                              tonight. Scored on games with MIN_HISTORY+ earlier games.
    Points per 36             recency-weighted points over recency-weighted minutes, x 36;
                              scored on games of RATE_MINUTES+ minutes, weighted by minutes.
    Tiers, from his previous 20 games (10+ needed):
        Star       STAR_MINUTES+ minutes and STAR_POINTS+ points a game
        Regular    REGULAR_MINUTES+ minutes, not a star
        Mid-level  MID_MINUTES to REGULAR_MINUTES minutes
        Bench      under MID_MINUTES minutes
    Elevated role player      a state, not a tier: his previous 3 games average
                              ELEVATED_JUMP+ minutes above the 20 games before those, and
                              that earlier average is under REGULAR_MINUTES.
    Two half-lives together   a straight-line fit of tonight on the SHORT and LONG
                              averages, fitted on seasons through 2023-24 and scored
                              after; compared with the best single half-life there.

Expected (written before running, 2026-12-02): best half-life 3-5 games for minutes, 8-12
for points, 10-15 for rebounds and assists, 15-25 for threes; 20+ for points per 36.
Stars longest (15+ for points), mid-level shorter (5-8), elevated role players shortest
(2-3 for minutes). The miss changes by under 1% across a doubling of half-life near the
best. Two half-lives together beat the best single one by 0.5-1.5%.

    uv run --group eda python eda/21_half_life.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MUTED, SERIES, save, style, titled
from gameplay import load_box, load_games, prior
from plotly.subplots import make_subplots

HALF_LIVES = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]
CAREER = "career"
STATS = {"minutes": "Minutes", "pts": "Points", "reb": "Rebounds", "ast": "Assists",
         "fg3m": "Threes", "pts36": "Points per 36"}  # fmt: skip
MIN_HISTORY, RATE_MINUTES = 10, 10
STAR_MINUTES, STAR_POINTS, REGULAR_MINUTES, MID_MINUTES = 30, 18, 24, 14
ELEVATED_JUMP = 6
TIERS = ["Star", "Regular", "Mid-level", "Bench"]
ELEVATED = "Elevated role player"
SHORT, LONG = 2, 20
FIT_THROUGH = 2024


def faded(box: pd.DataFrame, col: str, half_life) -> pd.Series:
    """Recency-weighted average of `col` over each player's earlier games."""
    earlier = box.groupby("player")[col].shift(1)
    by = earlier.groupby(box.player)
    out = by.expanding().mean() if half_life == CAREER else by.ewm(halflife=half_life).mean()
    return out.reset_index(level=0, drop=True).reindex(box.index)


def add_tiers(box: pd.DataFrame) -> pd.DataFrame:
    minutes20 = prior(box, "player", "minutes", 20, 10)
    pts20 = prior(box, "player", "pts", 20, 10)
    star = (minutes20 >= STAR_MINUTES) & (pts20 >= STAR_POINTS)
    box["tier"] = np.select(
        [star, minutes20 >= REGULAR_MINUTES, minutes20 >= MID_MINUTES, minutes20.notna()],
        TIERS,
        default=None,
    )
    last3 = prior(box, "player", "minutes", 3, 3)
    before = box.groupby("player").minutes.transform(
        lambda s: s.shift(4).rolling(20, min_periods=10).mean()
    )
    box["elevated"] = (last3 - before >= ELEVATED_JUMP) & (before < REGULAR_MINUTES)
    box["history"] = box.groupby("player").cumcount()
    return box


def predictions(box: pd.DataFrame) -> dict:
    """{stat: DataFrame of predictions, one column per half-life}."""
    out = {}
    for stat in STATS:
        cols = {}
        for h in [*HALF_LIVES, CAREER]:
            if stat == "pts36":
                cols[h] = faded(box, "pts", h) / faded(box, "minutes", h) * 36
            else:
                cols[h] = faded(box, stat, h)
        out[stat] = pd.DataFrame(cols)
    return out


def misses(box: pd.DataFrame, preds: dict, rows: pd.Series) -> pd.DataFrame:
    """Average miss by half-life (rows) and stat (columns) over the chosen player-games."""
    table = {}
    for stat, p in preds.items():
        keep = rows & (box.history >= MIN_HISTORY)
        if stat == "pts36":
            keep &= box.minutes >= RATE_MINUTES
            actual, weight = box.pts / box.minutes * 36, box.minutes
        else:
            actual, weight = box[stat], pd.Series(1.0, index=box.index)
        gap = p[keep].sub(actual[keep], axis=0).abs()
        table[stat] = gap.mul(weight[keep], axis=0).sum() / weight[keep].sum()
    return pd.DataFrame(table)


def best(table: pd.DataFrame) -> pd.Series:
    return table.idxmin().map(str)


def flat_range(column: pd.Series, within: float = 0.01) -> str:
    """The half-lives whose miss is within `within` of the best one."""
    ok = column[column <= column.min() * (1 + within)].index
    numbers = [h for h in ok if h != CAREER]
    span = f"{min(numbers)}-{max(numbers)}" if numbers else ""
    return span + (" and career" if CAREER in ok else "")


def two_together(box: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Out-of-sample miss: best single half-life against SHORT and LONG fitted together."""
    rows = {}
    ready = box.history >= MIN_HISTORY
    for stat in ["minutes", "pts", "reb", "ast", "fg3m"]:
        p, y = preds[stat], box[stat]
        fit, score = ready & (box.season <= FIT_THROUGH), ready & (box.season > FIT_THROUGH)
        single = p[fit].sub(y[fit], axis=0).abs().mean().drop(CAREER).idxmin()
        x = np.column_stack([np.ones(fit.sum()), p.loc[fit, SHORT], p.loc[fit, LONG]])
        coef, *_ = np.linalg.lstsq(x, y[fit].to_numpy(), rcond=None)
        both = coef[0] + coef[1] * p.loc[score, SHORT] + coef[2] * p.loc[score, LONG]
        one = (p.loc[score, single] - y[score]).abs().mean()
        two = (both - y[score]).abs().mean()
        rows[STATS[stat]] = {
            "best single half-life": single, "its miss": one, "two together": two,
            "gain %": (1 - two / one) * 100, f"weight on {SHORT}": coef[1],
            f"weight on {LONG}": coef[2],
        }  # fmt: skip
    return pd.DataFrame(rows).T


def chart_by_stat(table: pd.DataFrame) -> None:
    curve = table.drop(index=CAREER)
    fig = go.Figure()
    for i, (stat, name) in enumerate(STATS.items()):
        rel = (curve[stat] / curve[stat].min() - 1) * 100
        fig.add_trace(
            go.Scatter(
                x=curve.index, y=rel, mode="lines+markers", name=name,
                line=dict(color=SERIES[i % len(SERIES)]),
                hovertemplate=name + ", half-life %{x} games<br>%{y:.2f}% above its best"
                "<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(type="log", tickvals=HALF_LIVES, title_text="Half-life (games, log scale)")
    fig.update_yaxes(title_text="Miss above the stat's best half-life (%)", rangemode="tozero")
    title = titled(
        "How fast form fades, by stat",
        "Each line: the miss of a recency-weighted average of the player's earlier games,"
        " as a % above the miss at that stat's best half-life (0 = best).",
        "Half-life h = a game h games back counts half as much as the most recent one."
        f" All player-games with {MIN_HISTORY}+ earlier games, 2018-19 onward. Points per"
        f" 36 is scored on games of {RATE_MINUTES}+ minutes.",
    )
    save(style(fig, title), "b11_half_life_by_stat.html")


def chart_by_tier(by_tier: dict) -> None:
    shown = ["minutes", "pts", "pts36"]
    fig = make_subplots(rows=1, cols=len(shown), subplot_titles=[STATS[s] for s in shown])
    colours = dict(zip([*TIERS, ELEVATED], [*SERIES[:4], MUTED], strict=True))
    for i, stat in enumerate(shown, start=1):
        for tier, table in by_tier.items():
            curve = table.drop(index=CAREER)[stat]
            fig.add_trace(
                go.Scatter(
                    x=curve.index, y=(curve / curve.min() - 1) * 100, mode="lines+markers",
                    name=tier, legendgroup=tier, showlegend=i == 1,
                    line=dict(color=colours[tier], dash="dot" if tier == ELEVATED else "solid"),
                    hovertemplate=tier + ", half-life %{x} games<br>%{y:.2f}% above its best"
                    "<extra></extra>",
                ),
                row=1, col=i,
            )  # fmt: skip
    fig.update_xaxes(type="log", tickvals=[1, 2, 5, 10, 20, 50], title_text="Half-life (games)")
    fig.update_yaxes(title_text="Miss above the tier's best half-life (%)", row=1, col=1)
    fig.update_yaxes(rangemode="tozero")
    title = titled(
        "How fast form fades, by tier of player",
        "Each line: the miss of a recency-weighted average at each half-life, as a % above"
        " that tier's best (0 = best). Tiers from the previous 20 games:"
        f" Star = {STAR_MINUTES}+ minutes and {STAR_POINTS}+ points a game; Regular ="
        f" {REGULAR_MINUTES}+ minutes, not a star; Mid-level = {MID_MINUTES}-{REGULAR_MINUTES}"
        f" minutes; Bench = under {MID_MINUTES}.",
        f"Elevated role player = last 3 games average {ELEVATED_JUMP}+ minutes above the 20"
        f" games before them, from under {REGULAR_MINUTES}.",
    )
    save(style(fig, title), "b11_half_life_by_tier.html")


def main() -> None:
    box = add_tiers(load_box(load_games()))
    preds = predictions(box)
    everyone = pd.Series(True, index=box.index)
    overall = misses(box, preds, everyone)
    print(f"player-games with {MIN_HISTORY}+ earlier games: {(box.history >= MIN_HISTORY).sum():,}")
    print("\nAverage miss by half-life (games)")
    print(overall.rename(columns=STATS).round(3).to_string())
    summary = pd.DataFrame(
        {
            "best half-life": best(overall),
            "within 1% of best": overall.apply(flat_range),
            "miss at best": overall.min().round(3),
            "miss at 5": overall.loc[5].round(3),
        }
    ).rename(index=STATS)
    print("\nBest half-life by stat")
    print(summary.to_string())
    chart_by_stat(overall)

    slices = {t: box.tier == t for t in TIERS} | {ELEVATED: box.elevated}
    by_tier = {name: misses(box, preds, rows) for name, rows in slices.items()}
    ready = box.history >= MIN_HISTORY
    sizes = {name: int((rows & ready).sum()) for name, rows in slices.items()}
    print("\nBest half-life by tier (games); the range within 1% of the best in brackets")
    rows = {}
    for name, table in by_tier.items():
        cells = {STATS[s]: f"{best(table)[s]} ({flat_range(table[s])})" for s in STATS}
        rows[name] = {"player-games": f"{sizes[name]:,}"} | cells
    print(pd.DataFrame(rows).T.to_string())
    print("\nCost of using half-life 5 for everyone, % above the tier's own best")
    cost = {n: (t.loc[5] / t.min() - 1) * 100 for n, t in by_tier.items()}
    print(pd.DataFrame(cost).T.rename(columns=STATS).round(2).to_string())
    chart_by_tier(by_tier)

    print(f"\nTwo half-lives together ({SHORT} and {LONG}), fitted through 2023-24, scored after")
    print(two_together(box, preds).round(3).to_string())


if __name__ == "__main__":
    main()
