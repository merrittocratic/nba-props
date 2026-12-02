"""Charts of the permutation importances written by nbaprops.importance.

Reads data/tidy_long/feature_importance.parquet and group_importance.parquet (run
`uv run --group model python -m nbaprops.importance --tidy-dir data/tidy_long` first).
One horizontal bar chart per target with the TOP features ordered from most to least
important, and one chart of the feature groups.

    Importance   how much the boosted model's average miss on the 2024-25 validation
                 season grows, in percent, when that feature's values are shuffled across
                 player-games (average of 3 shuffles). The model is not refitted.

The expectation is in the docstring of nbaprops.importance.

    uv run --group eda python eda/20_feature_importance.py
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from plotly.subplots import make_subplots

TIDY = Path("data/tidy_long")
TOP = 30
NAMES = {"minutes": "Minutes", "pts": "Points", "reb": "Rebounds", "ast": "Assists",
         "fg3m": "Threes"}  # fmt: skip
PALETTE = [*SERIES, "#7a5cd6", "#8a8985", "#00a3b4", "#b4521e", "#5b6b12"]
SMALL_PRINT = (
    "Importance = % rise in the boosted model's average miss on the 2024-25 validation"
    " season when the feature's values are shuffled across player-games (average of 3"
    " shuffles; the model is not refitted). A feature with near-copies in the table scores"
    " low because the model leans on the copies."
)


def chart_target(features: pd.DataFrame, target: str, colours: dict) -> None:
    top = features.nlargest(TOP, target)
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
    fig.update_layout(height=26 * TOP + 220, legend_title_text="Feature group")
    title = titled(
        f"{NAMES[target]}: the {TOP} features the model leans on most",
        f"Top {TOP} of {len(features)} features, most important first.",
        SMALL_PRINT,
    )
    save(style(fig, title), f"importance_{target}.html")


def chart_groups(groups: pd.DataFrame, sizes: pd.Series) -> None:
    fig = make_subplots(rows=1, cols=len(NAMES), subplot_titles=list(NAMES.values()))
    for i, target in enumerate(NAMES, start=1):
        g = groups.sort_values(target, ascending=False)
        labels = [f"{name} ({sizes[name]})" for name in g.group]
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
    title = titled(
        "Which feature groups the model leans on",
        "Each bar: % rise in the boosted model's average miss on the 2024-25 validation"
        " season when every feature in the group is shuffled together (the model is not"
        " refitted). Groups ordered most to least important within each panel; the number"
        " in brackets is how many features the group has.",
    )
    save(style(fig, title), "importance_groups.html")


def main() -> None:
    features = pd.read_parquet(TIDY / "feature_importance.parquet")
    groups = pd.read_parquet(TIDY / "group_importance.parquet")
    order = features.group.drop_duplicates().tolist()
    colours = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(order)}
    for target in NAMES:
        chart_target(features, target, colours)
    chart_groups(groups, features.group.value_counts())


if __name__ == "__main__":
    main()
