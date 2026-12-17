"""Catalog T5 (plan step 4): our in-game forecast of final points beside the in-play points line.

No fit, no network, no new pull. Reads stored forecasts and the tidy in-play table
(`python -m nbaprops.inplaytidy`, data/inplay_tidy/) and the repo's pre-game closing line
(`features.market_rows`: the sportsbooks' most common closing points line, one per player-game).

Seasons scored: 2023-24 (season label 2024) and 2024-25 (label 2025) only. The tidy table also holds
2025-26 and later games (it is market data); they are dropped when the rows are read, before any
outcome is touched, and a check below stops the run if one is left.

Rows: a player-game of the in-game score rows that also has an in-play line near the checkpoint
(the snapshot placed closest to the checkpoint game clock, at most 3 game minutes before it and
never after it). Everything is on those rows ("players with a line").

Which quotes count as an in-play line (review, 2026-12-16). The snapshots hold quotes that are
not a live line for the whole game: one book (EXCLUDED_BOOKS) keeps a line near the pre-game
number on show all game with a fresh stamp (a player on 43 points still listed at 23.5), three
books leave their pre-game line hanging through the first quarter, and every book leaves a line
on show after it stopped pricing it. So the line scored here ("live") is the modal line among
quotes that (1) are not from an excluded book, (2) carry a market stamp at most FRESH_MINUTES
old at the snapshot, and (3) sit above the points the player already had at the snapshot (a line
at or below points already scored cannot be a live line). All three use only what was known at
the snapshot. The first table of the first version (every quote, `all books`) is kept beside it
in the ladder table, with each filter added in turn.

Models, all final points = points so far + rest of game, medians where the model gives a range:
  in-play line   modal line among the live quotes at the snapshot (above)
  closing line   the pre-game closing line, features.market_rows, market player_points
  trees          nbaprops.ingamemodel boosted trees, q50 (the median; the mean is
                 `boosted__pts__mid`)
  straight line  ingamemodel's D8 straight line, q50
  checkpoint GRU nbaprops.ingameseq, median (`network__pts__mid`)
  possession GRU nbaprops.possnet, medians of seeds 42 and 43 (`gru_s42`, `gru_s43`)
A betting line is close to a median of the final total, not a mean, so the comparison is with our
median. No line is an input to any model.

Run (about 1 minute, about 5 GB; no fit):
  uv run --group model python eda/ingame_vs_inplay.py
Outputs go to data/inplay_tidy/ingame_vs_inplay_*.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nbaprops import features  # noqa: E402

CHECKPOINTS = (6, 12, 18, 24, 30, 36, 42)
NEAR_MINUTES = 3.0
EXCLUDED_BOOKS = ("bovada",)  # not a whole-game live line: see book_check_table
FRESH_MINUTES = 2.0  # oldest market stamp (snapshot time minus last_update) that counts as live
BUCKETS = ([0, 12, 24, 36, 42, 48], ["0 to 12", "12 to 24", "24 to 36", "36 to 42", "42 to 48"])
SEASONS = {2025: "2024-25", 2024: "2023-24"}  # label = year the season ends
BOOT = 2000
SEED = 42
KEYS = ["espn_game_id", "espn_player_id", "checkpoint"]
TAUS = np.round(np.arange(0.05, 0.951, 0.05), 2)
QCOLS_T = [f"boosted__pts__q{int(round(t * 100)):02d}" for t in TAUS]
QCOLS_N = [f"network__pts__q{int(round(t * 100)):02d}" for t in TAUS]
MODELS = {
    "inplay": "in-play line",
    "close": "pre-game closing line",
    "trees": "trees (median)",
    "linear": "straight line (median)",
    "ckpt_gru": "checkpoint GRU (median)",
    "poss_s42": "possession GRU seed 42",
    "poss_s43": "possession GRU seed 43",
}


def load_forecasts(tidy: Path, dev: Path) -> pd.DataFrame:
    """Rows of the in-game score tables, seasons 2024 and 2025 only (read-time filter)."""
    cols = [*KEYS, "player_name", "team", "season", "margin", "pts", "min", "final_pts",
            "final_min", "pred_pts", "pred_minutes", "boosted__pts__q50", "boosted__pts__mid",
            "linear__pts__q50", "network__pts__mid", *QCOLS_T, *QCOLS_N]  # fmt: skip
    parts = []
    for path in (tidy / "ingame_predictions.parquet", dev / "ingame_predictions_dev.parquet"):
        df = pd.read_parquet(
            path, columns=list(dict.fromkeys(cols)), filters=[("season", "in", [2024, 2025])]
        )
        parts.append(df)
    fc = pd.concat(parts, ignore_index=True)
    fc["trees"] = fc["boosted__pts__q50"]
    fc = fc.rename(
        columns={
            "boosted__pts__mid": "trees_mean",
            "linear__pts__q50": "linear",
            "network__pts__mid": "ckpt_gru",
        }
    )
    pg = pd.read_parquet(
        dev / "poss_gru_pts_both_seasons.parquet",
        columns=[*KEYS, "season", "gru_s42__pts__mid", "gru_s43__pts__mid"],
        filters=[("season", "in", [2024, 2025])],
    ).rename(columns={"gru_s42__pts__mid": "poss_s42", "gru_s43__pts__mid": "poss_s43"})
    fc = fc.merge(pg.drop(columns="season"), on=KEYS, how="left", validate="1:1")
    for c in ("espn_game_id", "espn_player_id"):
        fc[c] = fc[c].astype(str)
    return fc


def load_book_lines(lines_path: Path, tidy: Path) -> pd.DataFrame:
    """Per-book in-play quotes of 2023-24 and 2024-25 whose snapshot has a game clock, with the
    age of the book's market stamp and the points the player had at the snapshot (made shots and
    free throws stamped at or before the snapshot time, from the stored plays). The table's
    outcome columns are not read."""
    cols = ["season", "espn_game_id", "espn_player_id", "snapshot_ts", "book", "point",
            "fair_over", "last_update", "game_seconds", "before_first_play",
            "after_last_play"]  # fmt: skip
    ln = pd.read_parquet(lines_path, columns=cols, filters=[("season", "in", [2024, 2025])])
    ln = ln[ln.espn_player_id.notna() & ln.game_seconds.notna()]
    ln = ln[~ln.before_first_play & ~ln.after_last_play].drop(
        columns=["before_first_play", "after_last_play"]
    )
    for k in ("espn_game_id", "espn_player_id"):
        ln[k] = ln[k].astype(str)
    # two spellings of one player share an id in a few rows: one quote per book, player and line
    ln = ln.drop_duplicates(["espn_game_id", "espn_player_id", "snapshot_ts", "book", "point"])
    pl = pd.read_parquet(
        tidy / "plays.parquet",
        columns=["espn_game_id", "sequence", "wallclock", "player_id", "score_value"],
    )
    pl["espn_game_id"] = pl.espn_game_id.astype(str)
    pl = pl[pl.espn_game_id.isin(set(ln.espn_game_id))]
    pl = pl[(pl.score_value > 0) & pl.player_id.notna() & pl.wallclock.notna()].copy()
    pl["espn_player_id"] = pl.player_id.astype("int64").astype(str)
    return add_points_so_far(ln, pl)


def add_points_so_far(ln: pd.DataFrame, scoring: pd.DataFrame) -> pd.DataFrame:
    """Adds pts_snap (points from scoring plays stamped at or before the snapshot), age_min (of
    the book's market stamp) and m (game minutes). `scoring` has one row per scoring play."""
    sc = scoring.sort_values(["wallclock", "sequence"], kind="stable").copy()
    sc["cum"] = sc.groupby(["espn_game_id", "espn_player_id"]).score_value.cumsum()
    ln = pd.merge_asof(
        ln.sort_values("snapshot_ts", kind="stable"),
        sc[["espn_game_id", "espn_player_id", "wallclock", "cum"]],
        left_on="snapshot_ts",
        right_on="wallclock",
        by=["espn_game_id", "espn_player_id"],
        direction="backward",
    )
    ln["pts_snap"] = ln.cum.fillna(0.0)
    ln["age_min"] = (ln.snapshot_ts - ln.last_update).dt.total_seconds() / 60
    ln["m"] = ln.game_seconds / 60.0
    return ln.drop(columns=["wallclock", "cum"])


def consensus_of(ln: pd.DataFrame) -> pd.DataFrame:
    """Per game, player and snapshot: the modal line among the quotes given (ties: the line whose
    mean vig-removed over chance is nearest 50%, then the lower line, as nbaprops.inplaytidy),
    the books on it and their mean over chance."""
    keys = ["espn_game_id", "espn_player_id", "snapshot_ts"]
    g = ln.groupby([*keys, "point"], sort=False).agg(
        n_books_modal=("book", "size"), fair_over_modal=("fair_over", "mean"), m=("m", "first")
    )
    g = g.reset_index()
    g["dist"] = (g.fair_over_modal - 0.5).abs().fillna(1.0)
    g = g.sort_values([*keys, "n_books_modal", "dist", "point"],
                      ascending=[True, True, True, False, True, True])  # fmt: skip
    out = g.drop_duplicates(keys).rename(columns={"point": "modal_line"}).drop(columns="dist")
    nb = ln.groupby(keys, sort=False).book.nunique().rename("n_books").reset_index()
    return out.merge(nb, on=keys)


def live_quotes(ln: pd.DataFrame, books: bool = True, fresh: bool = True, above: bool = True):
    """The quotes that count as a live whole-game line; each filter can be switched off."""
    keep = pd.Series(True, index=ln.index)
    if books:
        keep &= ~ln.book.astype(str).isin(EXCLUDED_BOOKS)
    if fresh:
        keep &= ln.age_min <= FRESH_MINUTES
    if above:
        keep &= ln.point > ln.pts_snap
    return ln[keep]


VERSIONS = {
    "all books": dict(books=False, fresh=False, above=False),
    "without the excluded book": dict(books=True, fresh=False, above=False),
    "and stamp at most 2 minutes old": dict(books=True, fresh=True, above=False),
    "and line above points scored (live)": dict(books=True, fresh=True, above=True),
}


def book_check_table(ln: pd.DataFrame) -> pd.DataFrame:
    """By book and stretch of the game: quotes, the share that sit at or below the points the
    player already had at the snapshot (impossible for a live whole-game line), the same among
    quotes with a stamp at most FRESH_MINUTES old, and the median age of the stamp."""
    d = ln.assign(
        stretch=pd.cut(ln.m, BUCKETS[0], labels=BUCKETS[1], include_lowest=True).astype(str),
        below=ln.point <= ln.pts_snap,
        fresh=ln.age_min <= FRESH_MINUTES,
    )
    d = d[d.stretch != "nan"]
    d["below_fresh"] = d.below.where(d.fresh)
    out = d.groupby(["season", "book", "stretch"], observed=True).agg(
        quotes=("below", "size"),
        share_below_points_scored=("below", "mean"),
        share_fresh=("fresh", "mean"),
        share_below_among_fresh=("below_fresh", "mean"),
        median_stamp_age_min=("age_min", "median"),
    )
    out = out.reset_index()
    out["season"] = out.season.map(SEASONS)
    return out


def near_lines(c: pd.DataFrame) -> pd.DataFrame:
    """For each player-game and checkpoint: the snapshot placed closest to the checkpoint clock,
    at most NEAR_MINUTES before it, never after."""
    out = []
    for cp in CHECKPOINTS:
        s = c[(c.m <= cp) & (c.m >= cp - NEAR_MINUTES)]
        s = s.sort_values("m").drop_duplicates(["espn_game_id", "espn_player_id"], keep="last")
        out.append(s.assign(checkpoint=cp, before_min=cp - s.m))
    return pd.concat(out, ignore_index=True)


def near_after(c: pd.DataFrame) -> pd.DataFrame:
    """The other side of the checkpoint, for the bracket only: the first snapshot placed at or
    after the checkpoint clock, at most NEAR_MINUTES after. Such a line has seen plays our
    forecast has not, so it is never the line of a headline score."""
    out = []
    for cp in CHECKPOINTS:
        s = c[(c.m >= cp) & (c.m <= cp + NEAR_MINUTES)]
        s = s.sort_values("m").drop_duplicates(["espn_game_id", "espn_player_id"], keep="first")
        out.append(s.assign(checkpoint=cp, after_min=s.m - cp))
    return pd.concat(out, ignore_index=True)


def load_close(tidy: Path) -> pd.DataFrame:
    """The repo's closing points line per player-game (features.market_rows). Joined on game and
    player_key; the matching player id comes from the box score."""
    rows = features.market_rows(tidy)
    rows = rows[rows.market == "player_points"][["espn_game_id", "player_key", "line", "n_books"]]
    rows = rows.rename(columns={"line": "close", "n_books": "close_books"})
    bx = pd.read_parquet(
        tidy / "box_scores.parquet", columns=["espn_game_id", "espn_player_id", "player_key"]
    )
    for k in ("espn_game_id", "espn_player_id", "player_key"):
        bx[k] = bx[k].astype(str)
        if k in rows:
            rows[k] = rows[k].astype(str)
    rows = rows.merge(
        bx.drop_duplicates(["espn_game_id", "player_key"]), on=["espn_game_id", "player_key"]
    )
    return rows.drop(columns="player_key").drop_duplicates(["espn_game_id", "espn_player_id"])


def build(
    tidy: Path, dev: Path, lines_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, dict]:
    fc = load_forecasts(tidy, dev)
    assert fc.season.isin([2024, 2025]).all()
    ln = load_book_lines(lines_path, tidy)
    assert ln.season.isin([2024, 2025]).all()
    cons = {k: consensus_of(live_quotes(ln, **v)) for k, v in VERSIONS.items()}
    near = {k: near_lines(c) for k, c in cons.items()}
    near["after"] = near_after(cons["and line above points scored (live)"])
    close = load_close(tidy)
    base = fc.merge(close, on=["espn_game_id", "espn_player_id"], how="left")
    live = near["and line above points scored (live)"]
    rows = base.merge(
        live[[*KEYS, "modal_line", "n_books", "n_books_modal", "fair_over_modal", "before_min"]],
        on=KEYS,
        how="left",
        validate="1:1",
    ).rename(columns={"modal_line": "inplay"})
    allb = near["all books"][[*KEYS, "modal_line", "before_min"]].rename(
        columns={"modal_line": "inplay_all", "before_min": "before_min_all"}
    )
    rows = rows.merge(allb, on=KEYS, how="left", validate="1:1")
    notes = {
        "rows_all": int(len(fc)),
        "excluded_books": list(EXCLUDED_BOOKS),
        "fresh_minutes": FRESH_MINUTES,
        "book_quotes_read": int(len(ln)),
    }
    return base, rows, notes, ln, near


def ladder_table(base: pd.DataFrame, near: dict) -> pd.DataFrame:
    """The trees against the in-play line under each definition of the line, each on its own
    rows (a line near the checkpoint by that definition, and a closing line)."""
    rng = np.random.default_rng(SEED)
    out = []
    for name in VERSIONS:
        nl = near[name]
        r = base.merge(nl[[*KEYS, "modal_line"]], on=KEYS, validate="1:1")
        r = r[r.close.notna()]
        for s, label in SEASONS.items():
            for cp in CHECKPOINTS:
                x = r[(r.season == s) & (r.checkpoint == cp)]
                err = pd.DataFrame(
                    {
                        "inplay": (x.modal_line - x.final_pts).abs(),
                        "trees": (x.trees - x.final_pts).abs(),
                    }
                )
                g = boot_gaps(err, x.espn_game_id.to_numpy(), "inplay", rng).iloc[0]
                out.append(
                    {
                        "line": name,
                        "season": label,
                        "checkpoint": cp,
                        "n": len(x),
                        "mean_miss_inplay": float(err.inplay.mean()),
                        "mean_miss_trees": float(err.trees.mean()),
                        "trees_gap_pct": g.gap_pct,
                        "lo": g.lo,
                        "hi": g.hi,
                        "share_line_below_points_at_checkpoint": float(
                            (x.modal_line < x.pts).mean()
                        ),
                        "share_final_over_line": float((x.final_pts > x.modal_line).mean()),
                    }
                )
    return pd.DataFrame(out)


def bracket_table(rows: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """The live line just before the checkpoint (the headline; it has seen less than our forecast)
    and the live line just after it (it has seen more), on the player-games that have both and a
    closing line; the trees against each. A same-moment comparison lies between the two."""
    rng = np.random.default_rng(SEED)
    a = after[[*KEYS, "modal_line", "after_min"]].rename(columns={"modal_line": "inplay_after"})
    r = rows[rows.inplay.notna() & rows.close.notna()].merge(a, on=KEYS, validate="1:1")
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            x = r[(r.season == s) & (r.checkpoint == cp)]
            err = pd.DataFrame(
                {m: (x[m] - x.final_pts).abs() for m in ("inplay", "inplay_after", "trees")}
            )
            game = x.espn_game_id.to_numpy()
            gb = boot_gaps(err[["inplay", "trees"]], game, "inplay", rng).iloc[0]
            ga = boot_gaps(err[["inplay_after", "trees"]], game, "inplay_after", rng).iloc[0]
            out.append(
                {
                    "season": label,
                    "checkpoint": cp,
                    "n": len(x),
                    "mean_seconds_before": float(x.before_min.mean() * 60),
                    "mean_seconds_after": float(x.after_min.mean() * 60),
                    "mean_miss_line_before": float(err.inplay.mean()),
                    "mean_miss_line_after": float(err.inplay_after.mean()),
                    "mean_miss_trees": float(err.trees.mean()),
                    "trees_gap_to_line_before_pct": gb.gap_pct,
                    "before_lo": gb.lo,
                    "before_hi": gb.hi,
                    "trees_gap_to_line_after_pct": ga.gap_pct,
                    "after_lo": ga.lo,
                    "after_hi": ga.hi,
                }
            )
    return pd.DataFrame(out)


def margin_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The headline rows by the score margin at the checkpoint (absolute, points; known at the
    checkpoint): where the trees' late lead over the live line sits."""
    rng = np.random.default_rng(SEED)
    r = rows[rows.inplay.notna() & rows.close.notna()]
    grp = pd.cut(
        r.margin.abs(), [-1, 10, 20, 200], labels=["0 to 10", "11 to 20", "21 or more"]
    ).astype(str)
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            for g in ("0 to 10", "11 to 20", "21 or more"):
                x = r[(r.season == s) & (r.checkpoint == cp) & (grp == g)]
                if len(x) < 200:
                    continue
                err = pd.DataFrame({m: (x[m] - x.final_pts).abs() for m in ("inplay", "trees")})
                b = boot_gaps(err, x.espn_game_id.to_numpy(), "inplay", rng).iloc[0]
                out.append(
                    {
                        "season": label,
                        "checkpoint": cp,
                        "margin_at_checkpoint": g,
                        "n": len(x),
                        "mean_miss_inplay": float(err.inplay.mean()),
                        "mean_miss_trees": float(err.trees.mean()),
                        "trees_gap_pct": b.gap_pct,
                        "lo": b.lo,
                        "hi": b.hi,
                        "share_no_more_points": float((x.final_pts == x.pts).mean()),
                        "share_final_over_line": float((x.final_pts > x.inplay).mean()),
                    }
                )
    return pd.DataFrame(out)


def survival_table(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for s, label in SEASONS.items():
        r = rows[rows.season == s]
        for cp in CHECKPOINTS:
            x = r[r.checkpoint == cp]
            n = len(x)
            has = x.inplay.notna()
            both = has & x.close.notna()
            out.append(
                {
                    "season": label,
                    "checkpoint": cp,
                    "player_games": n,
                    "with_closing_line": int(x.close.notna().sum()),
                    "with_inplay_line": int(has.sum()),
                    "with_any_quote_all_books": int(x.inplay_all.notna().sum()),
                    "share_inplay": round(has.mean(), 3),
                    "with_both": int(both.sum()),
                    "share_both": round(both.mean(), 3),
                    "mean_game_min_before_checkpoint": round(float(x.before_min.mean()), 2),
                    "mean_seconds_before": round(float(x.before_min.mean() * 60), 1),
                    "share_snapshot_at_checkpoint": round(
                        float((x.before_min < 1 / 60).sum() / max(has.sum(), 1)), 3
                    ),
                }
            )
    return pd.DataFrame(out)


def tier_of(m: pd.Series) -> pd.Categorical:
    bins = [-np.inf, 15, 24, 30, np.inf]
    labels = ["under 15 min", "15 to 24 min", "24 to 30 min", "30 min or more"]
    return pd.cut(m, bins=bins, labels=labels, right=False)


def missing_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Who has an in-play line near the checkpoint and who does not. Tier = the ahead model's
    pre-game predicted minutes (known before tip)."""
    rows = rows.assign(tier=tier_of(rows.pred_minutes), has=rows.inplay.notna())
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            x = rows[(rows.season == s) & (rows.checkpoint == cp)]
            for t, g in x.groupby("tier", observed=True):
                out.append(
                    {
                        "season": label,
                        "checkpoint": cp,
                        "predicted_minutes": t,
                        "player_games": len(g),
                        "share_with_line": round(g.has.mean(), 3),
                        "mean_final_minutes_with": round(float(g[g.has].final_min.mean()), 1),
                        "mean_final_minutes_without": round(float(g[~g.has].final_min.mean()), 1)
                        if (~g.has).any()
                        else np.nan,
                    }
                )
            out.append(
                {
                    "season": label,
                    "checkpoint": cp,
                    "predicted_minutes": "all",
                    "player_games": len(x),
                    "share_with_line": round(x.has.mean(), 3),
                    "mean_final_minutes_with": round(float(x[x.has].final_min.mean()), 1),
                    "mean_final_minutes_without": round(float(x[~x.has].final_min.mean()), 1),
                    "mean_pred_pts_with": round(float(x[x.has].pred_pts.mean()), 2),
                    "mean_pred_pts_without": round(float(x[~x.has].pred_pts.mean()), 2),
                }
            )
    return pd.DataFrame(out)


def boot_gaps(err: pd.DataFrame, game: np.ndarray, ref: str, rng) -> pd.DataFrame:
    """Percent change in mean miss of each column against `ref`, with a bootstrap interval over
    games (rows of one game move together). err has absolute misses, one column per model."""
    codes, uniq = pd.factorize(game)
    g = len(uniq)
    sums = np.zeros((g, err.shape[1]))
    np.add.at(sums, codes, err.to_numpy())
    cnt = np.bincount(codes, minlength=g).astype(float)
    counts = rng.multinomial(g, np.full(g, 1.0 / g), size=BOOT).astype(float)
    bs = counts @ sums
    bn = counts @ cnt
    est = sums.sum(0) / cnt.sum()
    res = []
    ri = list(err.columns).index(ref)
    for j, c in enumerate(err.columns):
        if c == ref:
            continue
        gap = (est[j] / est[ri] - 1) * 100
        bgap = (bs[:, j] / bs[:, ri] - 1) * 100
        res.append(
            {
                "model": c,
                "gap_pct": gap,
                "lo": np.percentile(bgap, 2.5),
                "hi": np.percentile(bgap, 97.5),
            }
        )
    mean_boot = bs / bn[:, None]
    del mean_boot
    return pd.DataFrame(res)


def score_table(rows: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            x = rows[(rows.season == s) & (rows.checkpoint == cp)]
            x = x[x.inplay.notna() & x.close.notna()]
            models = ["inplay", "close", "trees", "linear", "ckpt_gru"]
            models += [m for m in ("poss_s42", "poss_s43") if x[m].notna().all()]
            err = pd.DataFrame({m: (x[m] - x.final_pts).abs() for m in models})
            gaps = boot_gaps(err, x.espn_game_id.to_numpy(), "inplay", rng).set_index("model")
            for m in models:
                e = x[m] - x.final_pts
                out.append(
                    {
                        "season": label,
                        "checkpoint": cp,
                        "n": len(x),
                        "games": x.espn_game_id.nunique(),
                        "model": m,
                        "mean_miss": float(e.abs().mean()),
                        "median_miss": float(e.abs().median()),
                        "mean_error": float(e.mean()),
                        "gap_to_inplay_pct": 0.0 if m == "inplay" else gaps.loc[m, "gap_pct"],
                        "lo": np.nan if m == "inplay" else gaps.loc[m, "lo"],
                        "hi": np.nan if m == "inplay" else gaps.loc[m, "hi"],
                    }
                )
    return pd.DataFrame(out)


def pairwise_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Trees against the pre-game closing line and the in-play line against it, on the same rows."""
    rng = np.random.default_rng(SEED)
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            x = rows[(rows.season == s) & (rows.checkpoint == cp)]
            x = x[x.inplay.notna() & x.close.notna()]
            err = pd.DataFrame(
                {m: (x[m] - x.final_pts).abs() for m in ("close", "inplay", "trees")}
            )
            g = boot_gaps(err, x.espn_game_id.to_numpy(), "close", rng)
            for _, r in g.iterrows():
                out.append(
                    {
                        "season": label,
                        "checkpoint": cp,
                        "n": len(x),
                        "vs_closing_line": r.model,
                        "gap_pct": r.gap_pct,
                        "lo": r.lo,
                        "hi": r.hi,
                    }
                )
    return pd.DataFrame(out)


def quantile_at(q: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Our quantile at level tau by straight lines between the 19 stored quantiles (levels 0.05
    to 0.95); a level outside is cut to the nearest stored one."""
    pos = np.clip((tau - 0.05) / 0.05, 0, len(TAUS) - 1.000001)
    lo = np.floor(pos).astype(int)
    fr = pos - lo
    a = np.take_along_axis(q, lo[:, None], 1)[:, 0]
    b = np.take_along_axis(q, lo[:, None] + 1, 1)[:, 0]
    return a * (1 - fr) + b * fr


def pinball_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The line as a quantile forecast. The line L with the books' vig-removed over chance p is the
    forecast that final points exceed L with chance p, i.e. the (1 - p) quantile. Ours is read
    at the same level. Pinball loss at that level, same rows (in-play line with both prices, and a
    closing line), gap to the in-play line with a bootstrap interval over games. Also: how often
    the final went over the line, against the books' own over chance."""
    rng = np.random.default_rng(SEED)
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            x = rows[(rows.season == s) & (rows.checkpoint == cp)]
            x = x[x.inplay.notna() & x.close.notna() & x.fair_over_modal.notna()]
            tau = 1 - x.fair_over_modal.to_numpy()
            y = x.final_pts.to_numpy()

            def pin(f, y=y, tau=tau):
                d = y - f
                return np.maximum(tau * d, (tau - 1) * d)

            err = pd.DataFrame(
                {
                    "inplay": pin(x.inplay.to_numpy()),
                    "trees": pin(quantile_at(x[QCOLS_T].to_numpy(), tau)),
                    "ckpt_gru": pin(quantile_at(x[QCOLS_N].to_numpy(), tau)),
                }
            )
            g = boot_gaps(err, x.espn_game_id.to_numpy(), "inplay", rng).set_index("model")
            out.append(
                {
                    "season": label,
                    "checkpoint": cp,
                    "n": len(x),
                    "books_mean_over_chance": float(x.fair_over_modal.mean()),
                    "share_final_over_line": float((y > x.inplay.to_numpy()).mean()),
                    "share_over_when_book_chance_0.4_to_0.6": float(
                        (y > x.inplay.to_numpy())[
                            (x.fair_over_modal.between(0.4, 0.6)).to_numpy()
                        ].mean()
                    ),
                    "share_rows_chance_0.4_to_0.6": float(
                        x.fair_over_modal.between(0.4, 0.6).mean()
                    ),
                    "pinball_inplay": float(err.inplay.mean()),
                    "pinball_trees": float(err.trees.mean()),
                    "trees_gap_pct": g.loc["trees", "gap_pct"],
                    "trees_lo": g.loc["trees", "lo"],
                    "trees_hi": g.loc["trees", "hi"],
                    "pinball_ckpt_gru": float(err.ckpt_gru.mean()),
                    "ckpt_gru_gap_pct": g.loc["ckpt_gru", "gap_pct"],
                    "ckpt_gru_lo": g.loc["ckpt_gru", "lo"],
                    "ckpt_gru_hi": g.loc["ckpt_gru", "hi"],
                }
            )
    return pd.DataFrame(out)


def timing_split_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean miss of the in-play line and the trees by how far before the checkpoint the snapshot
    sits: 'at' (under 6 seconds of game clock, a quarter break), under 1 minute, 1 to 3 minutes."""
    rng = np.random.default_rng(SEED)
    out = []
    for s, label in SEASONS.items():
        for cp in CHECKPOINTS:
            x = rows[(rows.season == s) & (rows.checkpoint == cp) & rows.inplay.notna()]
            x = x[x.close.notna()]
            bucket = np.where(
                x.before_min < 0.1, "at", np.where(x.before_min < 1, "under 1 min", "1 to 3 min")
            )
            for b in ("at", "under 1 min", "1 to 3 min"):
                z = x[bucket == b]
                if len(z) < 200:
                    continue
                err = pd.DataFrame({m: (z[m] - z.final_pts).abs() for m in ("inplay", "trees")})
                g = boot_gaps(err, z.espn_game_id.to_numpy(), "inplay", rng).set_index("model")
                out.append({"season": label, "checkpoint": cp, "snapshot": b, "n": len(z),
                            "mean_miss_inplay": float(err.inplay.mean()),
                            "mean_miss_trees": float(err.trees.mean()),
                            "trees_gap_pct": g.loc["trees", "gap_pct"], "lo": g.loc["trees", "lo"],
                            "hi": g.loc["trees", "hi"]})  # fmt: skip
    return pd.DataFrame(out)


def hotcold(rows: pd.DataFrame, notes: dict) -> pd.DataFrame:
    """Hot and cold starts at checkpoint 12. excess = points at minute 12 minus the closing line's
    share for 12 of 48 minutes (line * 12 / 48). Hot / cold = the top / bottom tenth of excess among
    player-games with an in-play line at 12 and a closing line, both seasons pooled; the
    thresholds are fixed from that pool and applied to each season."""
    r12 = rows[(rows.checkpoint == 12) & rows.inplay.notna() & rows.close.notna()].copy()
    r12["excess"] = r12.pts - r12.close * 12 / 48
    hi, lo = float(r12.excess.quantile(0.9)), float(r12.excess.quantile(0.1))
    notes["hot_threshold_points"] = hi
    notes["cold_threshold_points"] = lo
    grp = pd.concat(
        [
            r12.assign(
                group="hot",
            ).query("excess >= @hi"),
            r12.assign(group="cold").query("excess <= @lo"),
            r12.assign(group="middle").query("@lo < excess < @hi"),
            r12.assign(group="all"),
        ]
    )[["season", "espn_game_id", "espn_player_id", "group", "excess"]]
    out = []
    for cp in (12, 24, 36):
        x = rows[(rows.checkpoint == cp) & rows.inplay.notna()]
        x = x[
            [
                "season",
                "espn_game_id",
                "espn_player_id",
                "inplay",
                "trees",
                "poss_s43",
                "pts",
                "final_pts",
                "close",
                "pred_pts",
            ]
        ]
        j = grp.merge(x, on=["season", "espn_game_id", "espn_player_id"])
        for (s, g), d in j.groupby(["season", "group"]):
            out.append(
                {
                    "season": SEASONS[s],
                    "group": g,
                    "checkpoint": cp,
                    "n": len(d),
                    "excess_min": round(float(d.excess.min()), 2),
                    "excess_max": round(float(d.excess.max()), 2),
                    "mean_excess_at_12": float(d.excess.mean()),
                    "pregame_close": float(d.close.mean()),
                    "pregame_ahead_model": float(d.pred_pts.mean()),
                    "inplay_line": float(d.inplay.mean()),
                    "inplay_move": float((d.inplay - d.close).mean()),
                    "trees_median": float(d.trees.mean()),
                    "trees_move_from_ahead_model": float((d.trees - d.pred_pts).mean()),
                    "poss_gru_s43_move_from_ahead_model": float((d.poss_s43 - d.pred_pts).mean())
                    if s == 2025 or d.poss_s43.notna().any()
                    else np.nan,
                    "points_so_far": float(d.pts.mean()),
                    "final_minus_close": float((d.final_pts - d.close).mean()),
                    "final_minus_ahead_model": float((d.final_pts - d.pred_pts).mean()),
                }
            )
    return pd.DataFrame(out).sort_values(
        ["season", "group", "checkpoint"], ascending=[False, True, True]
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tidy-dir", default="data/tidy_long")
    ap.add_argument("--dev-dir", default="data/ingame_dev")
    ap.add_argument("--inplay-lines", default="data/inplay_tidy/inplay_lines.parquet")
    ap.add_argument("--out-dir", default="data/inplay_tidy")
    a = ap.parse_args(argv)
    tidy, dev, out = Path(a.tidy_dir), Path(a.dev_dir), Path(a.out_dir)
    base, rows, notes, ln, near = build(tidy, dev, Path(a.inplay_lines))
    assert rows.season.isin([2024, 2025]).all(), "a season after 2024-25 is in the rows"
    assert len(rows) == len(base), "join changed the row count"
    sv = survival_table(rows)
    mt = missing_table(rows)
    sc = score_table(rows)
    pw = pairwise_table(rows)
    hc = hotcold(rows, notes)
    pn = pinball_table(rows)
    ts = timing_split_table(rows)
    bk = book_check_table(ln)
    ld = ladder_table(base, near)
    br = bracket_table(rows, near["after"])
    mg = margin_table(rows)
    keep = [*KEYS, "season", "margin", "pts", "final_pts", "close", "inplay", "n_books",
            "n_books_modal", "before_min", "inplay_all", "before_min_all",
            "trees", "trees_mean", "linear", "ckpt_gru", "poss_s42", "poss_s43", "pred_pts",
            "fair_over_modal", *QCOLS_T, *QCOLS_N]  # fmt: skip
    rows[keep].to_parquet(out / "ingame_vs_inplay_rows.parquet", index=False)
    sv.to_csv(out / "ingame_vs_inplay_survival.csv", index=False)
    mt.to_csv(out / "ingame_vs_inplay_missing.csv", index=False)
    sc.to_csv(out / "ingame_vs_inplay_scores.csv", index=False)
    bk.to_csv(out / "ingame_vs_inplay_book_check.csv", index=False)
    ld.to_csv(out / "ingame_vs_inplay_ladder.csv", index=False)
    br.to_csv(out / "ingame_vs_inplay_bracket.csv", index=False)
    mg.to_csv(out / "ingame_vs_inplay_margin.csv", index=False)
    pn.to_csv(out / "ingame_vs_inplay_pinball.csv", index=False)
    ts.to_csv(out / "ingame_vs_inplay_timing.csv", index=False)
    pw.to_csv(out / "ingame_vs_inplay_vs_closing.csv", index=False)
    hc.to_csv(out / "ingame_vs_inplay_hotcold.csv", index=False)
    (out / "ingame_vs_inplay_notes.json").write_text(json.dumps(notes, indent=1))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(sv.to_string(index=False))
    print(ld.round(3).to_string(index=False))
    print(br.round(3).to_string(index=False))
    print(mg.round(3).to_string(index=False))
    print(sc.round(3).to_string(index=False))
    print(pn.round(3).to_string(index=False))
    print(ts.round(3).to_string(index=False))
    print(hc.round(2).to_string(index=False))
    print(json.dumps(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
