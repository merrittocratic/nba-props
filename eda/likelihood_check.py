"""EDA: when the model says 30%, does it happen about 30% of the time? (2024-25 validation)

    uv run --group eda python eda/likelihood_check.py

Reads data/tidy_long/likelihood_check_validation.parquet (written by
`python -m nbaprops.likelihoods --check`: ahead model, simulation version B, parameters fitted on
the walk fold only, stated chances for 28,265 player-games of 2024-25; no refit here). Prints the
tables and writes eda/figures/likelihood_calibration.html.

One unit = one stated chance: one player-game and one mark ("points, 20 or more" for one player
in one game); happened = 1 if the player's total reached the mark. The marks of one player-game
are not independent (a player who clears 25 points also cleared 20), so the unit counts are
not independent samples; read the bins as a shape, not as exact standard errors.

Bins of the stated chance (fixed ranges, a stated chance on the edge goes to the higher bin;
last bin includes 100%): 0-5%, 5-10%, 10-20%, 20-30%, 30-40%, 40-50%, 50-60%, 60-70%, 70-80%,
80-90%, 90-95%, 95-100%. Fixed ranges rather than equal-count bins because many marks are
stated at or near 0% or 100% (equal-count bins would put most of the table in the end bins).

Families: pts, reb, ast, fg3m (the ladders in nbaprops.likelihoods), combined (pts+reb and
pts+reb+ast), events (double-double, triple-double). Minutes tiers by predicted minutes: under
15, 15 to under 28, 28 and over. Brier score = mean of (stated chance - happened)^2, lower is
better; the baseline states, for every mark, the walk fold's own share for that mark (the
same chance for every player, fitted on 2021-2024 only); skill = 1 - Brier / baseline Brier
(0 = no better than the base rate, 1 = perfect).

Expectation (before the first run; see nbaprops.likelihoods docstring): close to the diagonal
overall (within about 3 points per bin); skill 20% to 50%; too confident at the extremes for
bench players (under 15 predicted minutes) and for high points marks (30+): stated 0%-5% happen
more than 5% of the time, stated 90%+ less than 90%; the other tiers nearer the diagonal.
Double- and triple-double: fine in the middle, rare end under-stated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TIDY = Path("data/tidy_long")
FIG = Path("eda/figures")
EDGES = [0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0000001]
LABELS = [
    "0-5%",
    "5-10%",
    "10-20%",
    "20-30%",
    "30-40%",
    "40-50%",
    "50-60%",
    "60-70%",
    "70-80%",
    "80-90%",
    "90-95%",
    "95-100%",
]
TIERS = [("under 15 min", 0, 15), ("15 to under 28 min", 15, 28), ("28 min and over", 28, 999)]
FAMILY = {
    "pts": "pts",
    "reb": "reb",
    "ast": "ast",
    "fg3m": "fg3m",
    "pts+reb": "combined",
    "pts+reb+ast": "combined",
    "double_double": "events",
    "triple_double": "events",
}


def load() -> pd.DataFrame:
    d = pd.read_parquet(TIDY / "likelihood_check_validation.parquet")
    d["family"] = d.series.map(FAMILY)
    d["tier"] = pd.cut(
        d.pred_minutes,
        [lo for _, lo, _ in TIERS] + [999],
        right=False,
        labels=[t for t, _, _ in TIERS],
    )
    d["bin"] = pd.cut(d.chance, EDGES, right=False, labels=LABELS)
    d["sq"] = (d.chance - d.happened) ** 2
    d["sq_base"] = (d.base_rate - d.happened) ** 2
    return d


def calibration(d: pd.DataFrame, by) -> pd.DataFrame:
    g = d.groupby([*by, "bin"], observed=True)
    out = g.agg(n=("chance", "size"), stated=("chance", "mean"), observed=("happened", "mean"))
    out["gap (obs - stated)"] = out.observed - out.stated
    return out


def brier(d: pd.DataFrame, by) -> pd.DataFrame:
    g = d.groupby(by, observed=True)
    out = g.agg(n=("sq", "size"), brier=("sq", "mean"), baseline=("sq_base", "mean"))
    out["skill"] = 1 - out.brier / out.baseline
    return out


def tails(d: pd.DataFrame, by) -> pd.DataFrame:
    """Stated vs observed for the stated-0-10% end and the stated-90-100% end."""
    rows = {}
    for key, g in d.groupby(by, observed=True):
        for label, sel in [
            ("stated under 10%", g.chance < 0.10),
            ("stated 90% or more", g.chance >= 0.90),
        ]:
            s = g[sel]
            if len(s):
                rows[(*np.atleast_1d(key), label)] = {
                    "n": len(s),
                    "stated": s.chance.mean(),
                    "observed": s.happened.mean(),
                    "gap": s.happened.mean() - s.chance.mean(),
                }
    out = pd.DataFrame(rows).T
    out.index.names = [*np.atleast_1d(by), "end"]
    return out


def chart(d: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="grey", dash="dot"),
            name="exactly right",
        )
    )
    colors = {
        "pts": "#1f77b4",
        "reb": "#2ca02c",
        "ast": "#ff7f0e",
        "fg3m": "#9467bd",
        "combined": "#d62728",
        "events": "#8c564b",
    }
    for fam, g in d.groupby("family"):
        c = calibration(g, [])
        fig.add_trace(
            go.Scatter(
                x=c.stated,
                y=c.observed,
                mode="lines+markers",
                name=fam,
                line=dict(color=colors[fam]),
                marker=dict(size=np.clip(np.sqrt(c.n) / 12, 4, 16)),
                text=[
                    f"{b}: {n:,} stated chances"
                    for b, n in zip(c.index.get_level_values("bin"), c.n, strict=True)
                ],
            )
        )
    stat = d[d.family != "events"]
    for tier, _, _ in TIERS:
        c = calibration(stat[stat.tier == tier], [])
        fig.add_trace(
            go.Scatter(
                x=c.stated,
                y=c.observed,
                mode="lines",
                name=f"all stat marks, {tier}",
                line=dict(dash="dash", width=1),
                visible="legendonly",
            )
        )
    fig.update_layout(
        title="2024-25 validation: stated chance of reaching a mark vs how often it happened",
        xaxis_title=(
            "Stated chance of reaching the mark (mean per bin; bins 0-5%, 5-10%, 10-20%,"
            " ... 90-95%, 95-100%)"
        ),
        yaxis_title=(
            "Share of stated chances that happened (one unit = one player-game and one mark)"
        ),
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1], scaleanchor="x"),
        legend_title="Marks (dashed: by predicted-minutes tier, click to show)",
    )
    return fig


def main() -> None:
    pd.set_option("display.width", 200)
    fmt = "{:.3f}".format
    d = load()
    n_games = d.groupby(["espn_game_id", "espn_player_id"]).ngroups
    print(f"{len(d):,} stated chances, {n_games:,} player-games")
    for fam in ["pts", "reb", "ast", "fg3m", "combined", "events"]:
        print(f"\n=== calibration, {fam} (all marks, all minutes tiers) ===")
        print(calibration(d[d.family == fam], []).to_string(float_format=fmt))
    print("\n=== Brier score by family ===")
    print(brier(d, ["family"]).to_string(float_format=fmt))
    print("\n=== Brier score by series and mark ===")
    print(brier(d, ["series", "at_least"]).to_string(float_format=fmt))
    print("\n=== Brier score by family and predicted-minutes tier ===")
    print(brier(d, ["family", "tier"]).to_string(float_format=fmt))
    stat = d[d.family != "events"]
    for tier, _, _ in TIERS:
        print(f"\n=== calibration, all stat marks, {tier} ===")
        print(calibration(stat[stat.tier == tier], []).to_string(float_format=fmt))
    print("\n=== ends of the range by family and tier ===")
    print(tails(d, ["family", "tier"]).to_string(float_format=fmt))
    pts = d[(d.series == "pts") & (d.at_least >= 30)]
    print("\n=== points 30+, 35+, 40+ pooled, by tier: calibration ===")
    print(calibration(pts, ["tier"]).to_string(float_format=fmt))
    print("\n=== the same marks, ends ===")
    print(tails(pts, ["tier"]).to_string(float_format=fmt))
    FIG.mkdir(parents=True, exist_ok=True)
    chart(d).write_html(FIG / "likelihood_calibration.html")
    print(f"\nwrote {FIG / 'likelihood_calibration.html'}")


if __name__ == "__main__":
    main()
