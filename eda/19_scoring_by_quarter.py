"""EDA D8: scoring by quarter, and what the game so far says about the rest of it.

Catalog entry D8 in docs/eda_catalog.md. Points and minutes by period come from the plays
and stints tables, nine seasons (2018-19 onward).

    Quarter share     the share of a player's points scored in a quarter, over his
                      previous 20 games (150+ points needed)
    Regular           previous 10 games average REGULAR_MINUTES+ minutes
    Usual             his points average over his previous 10 games
    In-game model     a straight-line fit of his final points on his usual, his points so
                      far and his minutes so far, at the end of each quarter. Fitted on
                      seasons through 2023-24, scored on 2024-25 onward. Overtime points
                      count toward the final total.

Expected (written before running, 2026-11-30): a player's first-quarter share carries
over from one 20-game block to the next with a correlation of about 0.4, his
fourth-quarter share about 0.3. Neither shifts tonight's points against his usual by more
than 0.2. The in-game model misses final points by about 4.7 before the game, 4.2 after
one quarter, 3.3 at half-time and 2.0 after three. Each point already scored adds
0.15-0.3 points to what he scores in the rest of the game, beyond his usual.

    uv run --group eda python eda/19_scoring_by_quarter.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MUTED, SERIES, save, style, titled
from gameplay import fifths, floor_time, load_box, load_games, load_plays, prior

REGULAR_MINUTES, FORM, WINDOW, MIN_POINTS = 20, 10, 20, 150
TRAIN_THROUGH = 2024
QUARTERS = [1, 2, 3, 4]


def load() -> pd.DataFrame:
    games = load_games()
    box = load_box(games)
    plays = load_plays(games, ["period", "category", "player_id", "score_value"])
    scored = plays[plays.category.isin(["shot", "free_throw"]) & plays.player_id.notna()]
    scored = scored.assign(period=scored.period.clip(upper=5))
    pts = scored.groupby(["espn_game_id", "player_id", "period"]).score_value.sum().unstack()
    pts = pts.reindex(columns=[1, 2, 3, 4, 5], fill_value=0).fillna(0)
    pts.columns = [f"pts_q{q}" for q in pts.columns]
    floor = floor_time(games)
    floor = floor.assign(period=floor.period.clip(upper=5))
    mins = floor.groupby(["espn_game_id", "player", "period"]).seconds.sum().unstack() / 60
    mins = mins.reindex(columns=[1, 2, 3, 4, 5], fill_value=0).fillna(0)
    mins.columns = [f"min_q{q}" for q in mins.columns]
    box = box.merge(pts.reset_index().rename(columns={"player_id": "player"}),
                    on=["espn_game_id", "player"], how="left")  # fmt: skip
    box = box.merge(mins.reset_index(), on=["espn_game_id", "player"], how="left")
    cols = [*pts.columns, *mins.columns]
    box[cols] = box[cols].fillna(0)
    box["usual"] = prior(box, "player", "pts", FORM, 5)
    box["usual_minutes"] = prior(box, "player", "minutes", FORM, 5)
    total = prior(box, "player", "pts", WINDOW, 10, "sum")
    for q in (1, 4):
        share = prior(box, "player", f"pts_q{q}", WINDOW, 10, "sum") / total
        box[f"share_q{q}"] = share.where(total >= MIN_POINTS) * 100
    return box


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)
    return coef


def main() -> None:
    box = load()
    d = box[(box.usual_minutes >= REGULAR_MINUTES) & box.share_q1.notna()].copy()
    league = [box[f"pts_q{q}"].sum() / box.pts.sum() * 100 for q in QUARTERS]
    print("share of all points by quarter (%):", np.round(league, 1).tolist())
    print(f"regulars' games: {len(d):,}")

    blocks = box.assign(block=box.groupby("player").cumcount() // WINDOW)
    sums = blocks.groupby(["player", "block"])[["pts", "pts_q1", "pts_q4"]].sum()
    sums = sums[sums.pts >= MIN_POINTS]
    for q in (1, 4):
        share = sums[f"pts_q{q}"] / sums.pts
        pair = pd.DataFrame({"now": share, "next": share.groupby(level=0).shift(-1)}).dropna()
        d["group"] = fifths(d[f"share_q{q}"], digits=0)
        shift = (d.pts - d.usual).groupby(d.group, observed=True).mean().round(2)
        spread = d[f"share_q{q}"].quantile([0.1, 0.9]).round(0).tolist()
        carry = pair.now.corr(pair.next)
        print(f"\nquarter {q} share: middle 80% of regulars between {spread[0]:.0f}% and"
              f" {spread[1]:.0f}%; block-to-block correlation {carry:.2f}")  # fmt: skip
        print("  tonight minus usual by fifth of share (%):", shift.to_dict())

    # What the game so far says about the final total.
    d = box[box.usual.notna() & (box.usual_minutes >= REGULAR_MINUTES)].copy()
    train, test = d[d.season <= TRAIN_THROUGH], d[d.season > TRAIN_THROUGH]
    rows = {"Before the game": {"average miss": (test.pts - test.usual).abs().mean()}}
    rest_weight = {}
    for q in (1, 2, 3):

        def inputs(frame, q=q):
            so_far = sum(frame[f"pts_q{k}"] for k in range(1, q + 1))
            played = sum(frame[f"min_q{k}"] for k in range(1, q + 1))
            return np.column_stack([frame.usual, so_far, played]), so_far

        x, so_far = inputs(train)
        coef = fit(x, (train.pts - so_far).to_numpy(float))
        xt, so_far_t = inputs(test)
        final = so_far_t + coef[0] + xt @ coef[1:]
        name = {1: "After one quarter", 2: "At half-time", 3: "After three quarters"}[q]
        rows[name] = {
            "average miss": (test.pts - final).abs().mean(),
            "usual": coef[1],
            "points so far": coef[2],
            "minutes so far": coef[3],
        }
        rest_weight[name] = coef[2]
    table = pd.DataFrame(rows).T
    print(f"\nIn-game model, fitted on {len(train):,} games, scored on {len(test):,}")
    print("(weights are for points in the rest of the game)")
    print(table.round(3).to_string())

    fig = go.Figure(
        go.Scatter(
            x=table.index, y=table["average miss"], mode="lines+markers+text",
            line=dict(color=SERIES[0]), marker=dict(size=10),
            text=table["average miss"].map("{:.2f}".format), textposition="top center",
            hovertemplate="%{x}<br>Average miss of final points: %{y:.2f}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_yaxes(title_text="Average miss of final points", rangemode="tozero",
                     linecolor=MUTED)  # fmt: skip
    title = titled(
        "How much of a player's night is known as the game goes on",
        "Each point: the average absolute difference between a player's final points and"
        " a prediction made at that moment from his 10-game average, his points so far and"
        " his minutes so far.",
        f"Fitted on seasons through 2023-24, scored on 2024-25 onward. Regulars only"
        f" ({REGULAR_MINUTES}+ minutes over the previous 10 games).",
    )
    save(style(fig, title), "d8_in_game_miss.html")


if __name__ == "__main__":
    main()
