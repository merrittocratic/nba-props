"""EDA: in-game models scored on 2025, by checkpoint, target and situation.

Reads data/tidy_long/ingame_predictions.parquet (written by nbaprops.ingamemodel and
nbaprops.ingameseq; 2025 rows only, ahead pre-game predictions, no refits here) and scores
four models side by side: linear (the D8-style straight line), pregame (pre-game prediction
x share of the game left), boosted (trees) and network (GRU). Writes eda/figures/
ingame_points_miss.html and data/tidy_long/ingame_split_scores.parquet.

    uv run --group eda python eda/ingame_scores.py

One unit = one player-game at one checkpoint (game minute 6, 12, ..., 42). "Miss" is the
average absolute distance between the final total and the model's 50% quantile (the median
of its 19-quantile range), the same footing for all four models; the scores file's own
"miss" uses the mean for line and trees and the median for the network, which is not like for
like. "Pinball" is the average pinball loss over the 19 quantiles 5% ... 95% (lower is
better). "Inside 80%" is the share of final totals inside the 10%-90% range, with a
randomised position for counts (a count y takes the cdf stretch y-0.5 .. y+0.5 and lands at a
random place in it, seed 42), so continuous and tied quantiles are scored alike.

Splits (same checkpoint, so only the rows differ):
- Blowout: absolute score margin of 20 or more at the checkpoint, against the rest.
- Foul trouble, personal fouls so far at the checkpoint: 2 or more at 6 or 12 minutes, 3 or
  more at 18 or 24, 4 or more at 30 or 36, 5 or more at 42. Against all other rows.

Expected (written 2026-12-03, before the first run): average miss of final points falls with
the checkpoint for every model, from about 4.3 at 6 minutes to about 1.2 at 42; network and
trees within about 1% of each other, the pregame rule and the line 2% to 15% behind, the gap
widest at 42. Share inside 80% near 80% for all (79% to 83%). Blowouts: rows are few at 6 to
18 minutes (margin of 20 is rare early) and common by 42 (about a tenth or more); with the
starters about to sit, minutes misses should be larger than for the rest at 30 to 36, and
final points misses smaller at 42 only because less is left to happen. Foul trouble: few rows
(a few percent), and misses for minutes larger than for the rest, as the first guess; the
earlier importance run found fouls moved nothing (under 0.5%), so I do not expect the trees
or network to do much better or worse relative to the line on these rows.

Observed (2026-12-03, 192,605 rows = 27,515 player-games x 7 checkpoints): average miss of
final points, line / pre-game rule / trees / network: 4.395 / 4.262 / 4.239 / 4.255 at 6
minutes; 1.357 / 1.360 / 1.199 / 1.209 at 42. Trees and network are within 1% on points at
every checkpoint; both beat the line at every checkpoint (3% to 12% on points). Inside
80% (randomised): 0.77 to 0.82 for the line, rule and trees on points, 0.79 to 0.82 for the
network. Blowout rows: none at 6 minutes, 2.4% at 12, 23.5% at 42. Final minutes at 42 miss
1.015 (trees) in blowouts against 1.259 outside, final points 1.060 against 1.242: less is left
to happen. Foul trouble (1.6% to 5.2% of rows per checkpoint): minutes miss is no larger than
for other rows relative to the line; the network is a little better than the trees at 6 to 12
minutes on minutes (4.636 against 4.776 at 6) and worse at 42 (1.455 against 1.316).
Against expectation: points misses are close to the guess at 6 and 42 (4.2 and 1.2) and the
network-trees match held. The guess that blowouts raise minutes misses at 30 to 36 was wrong
for the trees, which beat the line by about 28% there; the blowout rows have larger minutes
misses than the rest at 6 to 36 (3.142 against 2.806 at 30) but not at 42 (1.015 against
1.259). The line's range is too narrow in blowouts (inside 80% of 0.65 to 0.80 for minutes,
0.71 to 0.76 from 24 on; trees 0.77 to 0.84). Foul-trouble differences rest on 437 to 1,438 rows per
checkpoint, so noise is large.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MUTED, SERIES, TEXT, save, style, titled

TIDY = Path("data/tidy_long")
SEED = 42
QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]
Q_NAMES = [f"q{int(round(t * 100)):02d}" for t in QUANTILES]
TARGETS = ["minutes", "pts", "reb", "ast", "fg3m"]
INTEGER = {"pts", "reb", "ast", "fg3m"}
MODELS = ["linear", "pregame", "boosted", "network"]
MODEL_LABEL = {
    "linear": "straight line (D8-style)",
    "pregame": "pre-game rule",
    "boosted": "boosted trees",
    "network": "sequence network",
}
CHECKPOINTS = [6, 12, 18, 24, 30, 36, 42]
BLOWOUT_MARGIN = 20
# Personal fouls so far that count as foul trouble, by checkpoint (game minute).
FOUL_RULE = {6: 2, 12: 2, 18: 3, 24: 3, 30: 4, 36: 4, 42: 5}
FOUL_NOTE = (
    "Foul trouble = personal fouls so far of 2+ at 6 or 12 minutes, 3+ at 18 or 24, "
    "4+ at 30 or 36, 5+ at 42."
)
BLOWOUT_NOTE = "Blowout = absolute score margin of 20 or more at the checkpoint."


def final_col(target: str) -> str:
    return "final_min" if target == "minutes" else f"final_{target}"


def cdf_at(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(result <= x) from 19 quantiles, straight lines between them, outer tails padded."""
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], QUANTILES, [1.0]])
    idx = np.clip((knots <= x[:, None]).sum(axis=1), 1, len(levels) - 1)
    rows = np.arange(len(x))
    lo_v, hi_v = knots[rows, idx - 1], knots[rows, idx]
    width = hi_v - lo_v
    frac = np.where(width > 0, (x - lo_v) / np.where(width > 0, width, 1.0), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    return levels[idx - 1] + frac * (levels[idx] - levels[idx - 1])


def inside80(y: np.ndarray, q: np.ndarray, integer: bool) -> float:
    if integer:
        below, above = cdf_at(q, y - 0.5), cdf_at(q, y + 0.5)
        below = np.where(y <= 0, 0.0, below)
        pos = below + np.random.default_rng(SEED).uniform(size=len(y)) * (above - below)
    else:
        pos = cdf_at(q, y)
    return float(((pos >= 0.1) & (pos < 0.9)).mean())


def score(y: np.ndarray, q: np.ndarray, integer: bool) -> dict:
    taus = np.array(QUANTILES)[None, :]
    diff = y[:, None] - q
    return {
        "miss": float(np.abs(y - q[:, QUANTILES.index(0.5)]).mean()),
        "pinball": float(np.maximum(taus * diff, (taus - 1) * diff).mean()),
        "inside80": inside80(y, q, integer),
    }


def load() -> pd.DataFrame:
    p = pd.read_parquet(TIDY / "ingame_predictions.parquet")
    p = p[p.season <= 2025].reset_index(drop=True)  # validation season only; no test seasons
    have = {c.split("__")[0] for c in p if "__mid" in c}
    missing = [m for m in MODELS if m not in have]
    if missing:
        raise SystemExit(f"models missing from the predictions file: {missing}; rerun ingameseq")
    p["blowout"] = p.margin.abs() >= BLOWOUT_MARGIN
    p["foul_trouble"] = p.pf >= p.checkpoint.map(FOUL_RULE)
    return p


def table(p: pd.DataFrame, mask_by: str | None = None) -> pd.DataFrame:
    """Scores per model, target, checkpoint (0 = all), and optionally per group of a flag."""
    groups = (
        [("all", np.ones(len(p), bool))]
        if mask_by is None
        else [
            (f"{mask_by}", p[mask_by].to_numpy()),
            (f"not {mask_by}", ~p[mask_by].to_numpy()),
        ]
    )
    rows = []
    for gname, gmask in groups:
        for target in TARGETS:
            y = p[final_col(target)].to_numpy(float)
            for model in MODELS:
                q = p[[f"{model}__{target}__{n}" for n in Q_NAMES]].to_numpy(float)
                for c in [0, *CHECKPOINTS]:
                    m = gmask if c == 0 else gmask & (p.checkpoint == c).to_numpy()
                    if m.sum() == 0:
                        continue
                    rows.append(
                        {"group": gname, "target": target, "checkpoint": c, "model": model,
                         "n": int(m.sum())}
                        | score(y[m], q[m], target in INTEGER)
                    )  # fmt: skip
    return pd.DataFrame(rows)


def wide(t: pd.DataFrame, target: str, group: str = "all") -> pd.DataFrame:
    """One row per checkpoint: n, then miss / pinball / inside80 for each model."""
    s = t[(t.target == target) & (t.group == group)]
    out = s[s.model == MODELS[0]].set_index("checkpoint")[["n"]]
    for metric in ["miss", "pinball", "inside80"]:
        piv = s.pivot(index="checkpoint", columns="model", values=metric)[MODELS]
        piv.columns = [f"{metric}:{m}" for m in MODELS]
        out = out.join(piv)
    return out


def chart(t: pd.DataFrame) -> None:
    s = t[(t.target == "pts") & (t.group == "all") & (t.checkpoint > 0)]
    fig = go.Figure()
    for color, model in zip(SERIES[:4], MODELS, strict=True):
        d = s[s.model == model].sort_values("checkpoint")
        fig.add_scatter(
            x=d.checkpoint, y=d.miss, mode="lines+markers", name=MODEL_LABEL[model],
            line=dict(color=color, width=2.5), marker=dict(size=7),
            hovertemplate="%{x} min: %{y:.2f} points<extra>" + MODEL_LABEL[model] + "</extra>",
        )  # fmt: skip
    fig.update_xaxes(title="Game minute of the checkpoint (48-minute game)", tickvals=CHECKPOINTS)
    fig.update_yaxes(title="Average miss of final points (points)", rangemode="tozero")
    n = int(s[s.model == "boosted"].n.iloc[0])
    fig.update_layout(title=None, legend=dict(font=dict(color=TEXT)), font=dict(color=MUTED))
    style(
        fig,
        titled(
            "How far off is the final points total, by game minute? 2024-25 season",
            "One unit = one player-game at one checkpoint; each checkpoint scores "
            f"{n:,} player-games. Miss = average absolute gap between the final total and "
            "the model's 50% quantile (median). Lower is better.",
        ),
    )
    save(fig, "ingame_points_miss.html")


def markdown(df: pd.DataFrame) -> str:
    """Markdown table (no tabulate dependency); the index is the first column."""
    df = df.round(3).reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(markdown(df))


def main() -> None:
    pd.set_option("display.width", 250)
    p = load()
    print(f"rows: {len(p):,} player-game checkpoints, {p.espn_game_id.nunique():,} games, "
          f"seasons {sorted(p.season.unique())}")  # fmt: skip
    base = table(p)
    print("\nTABLE 1. 2025 by target and checkpoint (0 = all checkpoints). miss = average "
          "absolute gap of the final total from the 50% quantile; pinball = average over 19 "
          "quantiles; inside80 = share of finals inside the 10%-90% range (randomised "
          "position for counts).")  # fmt: skip
    for target in TARGETS:
        show(f"{target}:", wide(base, target))
    chart(base)

    out = [base.assign(split="all")]
    for flag, note in [("blowout", BLOWOUT_NOTE), ("foul_trouble", FOUL_NOTE)]:
        t = table(p, flag)
        out.append(t.assign(split=flag))
        n = p.groupby("checkpoint")[flag].agg(["sum", "size"])
        n["share"] = n["sum"] / n["size"]
        print(f"\nSPLIT {flag}. {note} Rows per checkpoint:")
        print(markdown(n.rename(columns={"sum": flag, "size": "all rows"})))
        for target in TARGETS:
            for g in [flag, f"not {flag}"]:
                show(f"{flag} split, {target}, group '{g}':", wide(t, target, g))
    pd.concat(out).to_parquet(TIDY / "ingame_split_scores.parquet", index=False)
    print(f"\nwrote {TIDY / 'ingame_split_scores.parquet'}")


if __name__ == "__main__":
    main()
