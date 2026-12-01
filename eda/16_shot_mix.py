"""EDA D2: does where a player shoots from tell us more than his scoring average?

Catalog entry D2 in docs/eda_catalog.md. Shot locations from the plays table, nine
seasons (2018-19 onward).

    Zones             rim (within 4 feet), short (4 to 14 feet), mid-range (a two from 14
                      feet or more), corner three, above-the-break three
    Shot mix          the share of a player's shots from each zone over his previous 20
                      games (100+ shots needed)
    Regular           previous 10 games average REGULAR_MINUTES+ minutes
    Usual / miss      his points average over his previous 10 games; the absolute
                      difference between tonight's points and it
    Shot quality      the points per shot his shot mix would give at league-average
                      accuracy from each zone (league averages from earlier seasons only)
    Points per shot   points from field goals divided by field goal attempts

Expected (written before running, 2026-11-30): shot mix does not shift the average
(tonight minus usual within 0.2 points for every group). At the same scoring level the
most three-heavy third misses by 3-6% more than the least, and the most rim-heavy third
by about 3% less. For predicting tonight's points per shot, shot quality carries a weight
of 0.4-0.6 next to 0.2-0.4 for his own earlier points per shot.

    uv run --group eda python eda/16_shot_mix.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from gameplay import fifths, load_box, load_games, load_plays, prior

REGULAR_MINUTES, FORM, WINDOW, MIN_SHOTS = 20, 10, 20, 100
ZONES = ["rim", "short", "mid-range", "corner three", "above-the-break three"]
BANDS = [5, 10, 15, 20, 60]
BAND_NAMES = ["5 to 10", "10 to 15", "15 to 20", "20 or more"]
HOOP_X, CORNER_SIDE, CORNER_DEPTH = 25, 21, 14


def zone(shots: pd.DataFrame) -> pd.Series:
    three = shots.points_attempted == 3
    corner = three & ((shots.x - HOOP_X).abs() >= CORNER_SIDE) & (shots.y <= CORNER_DEPTH)
    choices = [corner, three, shots.shot_distance <= 4, shots.shot_distance <= 14]
    names = ["corner three", "above-the-break three", "rim", "short"]
    return pd.Series(np.select(choices, names, default="mid-range"), index=shots.index)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = load_games()
    box = load_box(games)
    cols = ["category", "player_id", "made", "points_attempted", "score_value", "x", "y",
            "shot_distance"]  # fmt: skip
    shots = load_plays(games, cols)
    shots = shots[(shots.category == "shot") & shots.player_id.notna()].copy()
    shots["zone"] = zone(shots)
    shots = shots.merge(games[["espn_game_id", "season"]], on="espn_game_id")
    league = shots.groupby(["season", "zone"]).agg(
        shots=("made", "size"), made=("made", "mean"), points=("score_value", "mean")
    )
    counts = shots.groupby(["espn_game_id", "player_id", "zone"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=ZONES, fill_value=0).reset_index()
    points = shots.groupby(["espn_game_id", "player_id"]).score_value.sum().rename("fg_points")
    counts = counts.merge(points.reset_index(), on=["espn_game_id", "player_id"])
    box = box.merge(
        counts.rename(columns={"player_id": "player"}), on=["espn_game_id", "player"], how="left"
    )
    box[[*ZONES, "fg_points"]] = box[[*ZONES, "fg_points"]].fillna(0)
    box["shots"] = box[ZONES].sum(axis=1)
    for col in [*ZONES, "shots", "fg_points"]:
        box[f"{col}_20"] = prior(box, "player", col, WINDOW, 10, "sum")
    enough = box.shots_20 >= MIN_SHOTS
    for z in ZONES:
        box[f"{z} share"] = (box[f"{z}_20"] / box.shots_20).where(enough)
    box["three share"] = box["corner three share"] + box["above-the-break three share"]
    # Shot quality: his mix at the previous season's league points per shot by zone.
    value = league.points.unstack().shift(1)
    quality = sum(box[f"{z} share"] * box.season.map(value[z]) for z in ZONES)
    box["shot_quality"] = quality
    box["earlier_pps"] = (box.fg_points_20 / box.shots_20).where(enough)
    box["usual"] = prior(box, "player", "pts", FORM, 5)
    box["usual_minutes"] = prior(box, "player", "minutes", FORM, 5)
    return box, league


def main() -> None:
    box, league = load()
    all_seasons = league.groupby("zone").apply(
        lambda g: pd.Series(
            {
                "share of shots (%)": g.shots.sum() / league.shots.sum() * 100,
                "made (%)": np.average(g.made, weights=g.shots) * 100,
                "points per shot": np.average(g.points, weights=g.shots),
            }
        ),
        include_groups=False,
    )
    print("League shooting by zone, all nine seasons")
    print(all_seasons.reindex(ZONES).round(2).to_string())

    d = box[(box.usual_minutes >= REGULAR_MINUTES) & box["rim share"].notna()].copy()
    d["band"] = pd.cut(d.usual, BANDS, labels=BAND_NAMES, right=False)
    d["change"] = d.pts - d.usual
    d["miss"] = d.change.abs()
    print(f"\nregulars' games: {len(d):,}")
    tables = {}
    for name in ("three share", "rim share"):
        d["third"] = fifths(d[name] * 100, parts=3, digits=0)
        shift = d.groupby("third", observed=True).change.mean()
        miss = d.groupby(["band", "third"], observed=True).miss.mean().unstack()
        tables[name] = miss
        print(f"\n{name} of his shots (%), thirds. Tonight minus usual:"
              f" {shift.round(2).to_dict()}")  # fmt: skip
        print("Average miss by usual points:")
        print(miss.round(2).to_string())
        print((miss.iloc[:, -1] / miss.iloc[:, 0] - 1).mul(100).round(1).rename(
            "highest third vs lowest (%)").to_string())  # fmt: skip

    miss = tables["three share"]
    fig = go.Figure()
    for i, third in enumerate(miss.columns):
        fig.add_trace(
            go.Bar(
                x=miss.index.astype(str), y=miss[third], name=f"Threes are {third}% of his shots",
                marker_color=SERIES[i],
                hovertemplate="Usual points %{x}<br>Average miss %{y:.2f}<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title_text="Usual points (average of his previous 10 games)")
    fig.update_yaxes(title_text="Average miss (points)")
    title = titled(
        "Scoring steadiness by how many of a player's shots are threes",
        "Each bar: the average absolute difference between tonight's points and the"
        " player's average over his previous 10 games.",
        "Groups: thirds of the share of his shots that were threes, over his previous 20"
        f" games. Regulars only ({REGULAR_MINUTES}+ minutes); 2018-19 onward.",
    )
    save(style(fig, title), "d2_steadiness_by_three_share.html")

    # Does shot quality predict tonight's points per shot beyond his own earlier figure?
    t = d[(d.shots >= 5) & d.shot_quality.notna()].copy()
    t["pps"] = t.fg_points / t.shots
    x = np.column_stack([np.ones(len(t)), t.earlier_pps, t.shot_quality])
    w = np.sqrt(t.shots.to_numpy(float))
    coef, *_ = np.linalg.lstsq(x * w[:, None], t.pps.to_numpy(float) * w, rcond=None)
    alone, *_ = np.linalg.lstsq(x[:, :2] * w[:, None], t.pps.to_numpy(float) * w, rcond=None)
    print(f"\npoints per shot tonight ({len(t):,} games with 5+ shots), weights:"
          f" his earlier points per shot {coef[1]:.3f}, shot quality {coef[2]:.3f}"
          f" (earlier points per shot alone: {alone[1]:.3f})")  # fmt: skip
    print("spread across players: earlier points per shot sd"
          f" {t.earlier_pps.std():.3f}, shot quality sd {t.shot_quality.std():.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
