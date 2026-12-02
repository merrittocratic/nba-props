"""Charts of the permutation importances written by nbaprops.importance.

Reads data/tidy_long/feature_importance.parquet and group_importance.parquet (run
`uv run --group model python -m nbaprops.importance --tidy-dir data/tidy_long` first).
One horizontal bar chart per model with the TOP features ordered from most to least
important, and one chart of the feature groups. The models charted are the five behind
the minutes x rate prediction: minutes, and the per-36 rate models for points, rebounds,
assists and threes.

With `--kept` it reads the _kept files (`python -m nbaprops.importance --kept`: each model
fitted on its pruned list) and writes importance_kept_<model>.html.

    Importance   how much the boosted model's average miss on the 2024-25 validation
                 season grows, in percent, when that feature's values are shuffled across
                 player-games (average of 3 shuffles). The model is not refitted.

The expectation is in the docstring of nbaprops.importance.

    uv run --group eda python eda/20_feature_importance.py
    uv run --group eda python eda/20_feature_importance.py --kept
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from plotly.subplots import make_subplots

TIDY = Path("data/tidy_long")
TOP = 30
NAMES = {"minutes": "Minutes", "rate_pts": "Points per 36 minutes",
         "rate_reb": "Rebounds per 36 minutes", "rate_ast": "Assists per 36 minutes",
         "rate_fg3m": "Threes per 36 minutes"}  # fmt: skip
KEPT = "--kept" in sys.argv
PREFIX = "importance_kept" if KEPT else "importance"
PALETTE = [*SERIES, "#7a5cd6", "#8a8985", "#00a3b4", "#b4521e", "#5b6b12"]
SMALL_PRINT = (
    "Importance = % rise in the boosted model's average miss on the 2024-25 validation"
    " season when the feature's values are shuffled across player-games (average of 3"
    " shuffles; the model is not refitted). A feature with near-copies in the table scores"
    " low because the model leans on the copies."
)


def chart_target(features: pd.DataFrame, target: str, colours: dict) -> None:
    have = features[features[target].notna()]
    top = have.nlargest(TOP, target)
    shown = len(top)
    fig = go.Figure()
    for group, rows in top.groupby("group", sort=False):
        fig.add_trace(
            go.Bar(
                x=rows[target], y=rows.name, orientation="h", name=group,
                marker_color=colours[group], customdata=rows.meaning,
                text=rows[target].map("{:.2f}%".format), textposition="outside",
                hovertemplate="<b>%{y}</b><br>%{customdata}<br>+%{x:.2f}% miss when shuffled"
                "<extra></extra>",
            )
        )  # fmt: skip
    # Most important at the top: the category axis runs bottom-up, so list it reversed.
    fig.update_yaxes(categoryorder="array", categoryarray=top.name[::-1].tolist(), showgrid=False)
    fig.update_xaxes(title_text="Rise in average miss when shuffled (%)")
    fig.update_traces(cliponaxis=False)  # keep the value label of the longest bar whole
    fig.update_xaxes(range=[0, top[target].max() * 1.12])
    fig.update_layout(height=26 * shown + 220, legend_title_text="Feature group")
    pruned = " left after pruning" if KEPT else ""
    title = titled(
        f"{NAMES[target]}: the {shown} features the model leans on most",
        f"Top {shown} of the model's {len(have)} features{pruned}, most important first.",
        SMALL_PRINT,
    )
    save(style(fig, title), f"{PREFIX}_{target}.html")


def chart_groups(groups: pd.DataFrame, sizes: pd.Series) -> None:
    fig = make_subplots(rows=1, cols=len(NAMES), subplot_titles=list(NAMES.values()))
    for i, target in enumerate(NAMES, start=1):
        g = groups.dropna(subset=[target]).sort_values(target, ascending=False)
        labels = [f"{name} ({sizes[target].get(name, 0)})" for name in g.group]
        fig.add_trace(
            go.Bar(
                x=g[target], y=labels, orientation="h", marker_color=SERIES[0],
                text=g[target].map("{:.1f}%".format), textposition="outside",
                hovertemplate="%{y}<br>+%{x:.2f}% miss when shuffled<extra></extra>",
                showlegend=False,
            ),
            row=1, col=i,
        )  # fmt: skip
        fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], showgrid=False,
                         row=1, col=i)  # fmt: skip
    fig.update_layout(height=520)
    fig.update_annotations(font_size=12)
    title = titled(
        "Which feature groups the model leans on",
        "Each bar: % rise in the boosted model's average miss on the 2024-25 validation"
        " season when every feature in the group is shuffled together (the model is not"
        " refitted). Groups ordered most to least important within each panel; the number"
        " in brackets is how many of the group's features the model has.",
    )
    save(style(fig, title), f"{PREFIX}_groups.html")


def main() -> None:
    suffix = "_kept" if KEPT else ""
    features = pd.read_parquet(TIDY / f"feature_importance{suffix}.parquet")
    groups = pd.read_parquet(TIDY / f"group_importance{suffix}.parquet")
    order = features.group.drop_duplicates().tolist()
    colours = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(order)}
    for target in NAMES:
        chart_target(features, target, colours)
    sizes = {t: features[features[t].notna()].group.value_counts() for t in NAMES}
    chart_groups(groups, sizes)


if __name__ == "__main__":
    main()
