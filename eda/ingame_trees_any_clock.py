"""The checkpoint trees read at any game minute, on 2024-25 (plan_ingame_live.md, step 6, build
step 2, side job F; nbaprops.ingameforecast, nbaprops.ingamelive).

    uv run --group model python eda/ingame_trees_any_clock.py --build --workers 6
    uv run --group model python eda/ingame_trees_any_clock.py --score

The published trees (data/ingame_live/trees.pkl) were fitted at game minutes 6, 12, ..., 42 and
take the clock ("checkpoint") as an input; the shadow run reads them at the feed's own clock.
This scores that, and the refit on rows between checkpoints (trees_refit_k2.pkl, its ranges_b),
at game minutes 3, 6, 9, ..., 45 on the 27,515 validation player-games of 2024-25, no refit.

Rows: T2's "cut" construction at each clock (every play up to the clock present; lineups, counts
and the last six minutes rebuilt from those plays alone, eda/ingame_live_inputs.rows_at), the
pre-game inputs, the started flag and the final totals of the stored validation rows
(trees.pkl's valid). The checkpoint input is the clock itself. Ranges come from the NEAREST
checkpoint's table (nbaprops.ingamelive.nearest_checkpoint: under 6 uses 6, over 42 uses 42, a
tie the earlier one), so minute 3 uses 6's table, 9 uses 6's, 15 uses 12's (tie to the earlier),
45 uses 42's. Scored as eda/possession_scores.py scores: median_miss, pinball and inside80 (the
randomised-position share inside the 10%-90% range) of the FINAL total (so far + rest), against
the stored steptrees, gru_s42/43/44 and gru (the mean of the three seeds' scores) in
data/tidy_long/possession_scores.parquet at the same read minute. At 6, 12, ..., 42 the rows are
the published trees' own cut rows, a control: they must reproduce the stored boosted figures
(catalog T2 found "cut" within 0.1%).

Only 2024-25 is read and scored (season label 2025); nothing from a test season.

Expected (written 2026-12-19, before the run; gates nothing): published trees within 1% of the
step trees on points pinball at the mid-interval minutes (3, 9, 15, 21, 27, 33, 39); 1% to 3%
behind on minutes there; 5% or more behind at 45 (the trees' range tables stop at 42 and no
tree was fitted past it); the refit level with the published trees (within 0.5%) at the
checkpoints and ahead of them by 0% to 1% between checkpoints. The control rows equal the
stored boosted figures within 0.1%.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SEASON = 2025
CUTS = list(range(3, 46, 3))
CHECKPOINTS = [6, 12, 18, 24, 30, 36, 42]
KEYS = ["espn_game_id", "espn_player_id"]
OUT = "data/ingame_live"
SEED = 42
TARGETS = ["minutes", "pts", "reb", "ast", "fg3m"]
STORED = ["steptrees", "gru_s42", "gru_s43", "gru_s44", "gru"]


def _here() -> None:
    d = str(Path(__file__).resolve().parent)
    if d not in sys.path:
        sys.path.insert(0, d)


def one_game(job) -> pd.DataFrame:
    _here()
    from ingame_live_inputs import LIVE

    from nbaprops.ingame import cut_period
    from nbaprops.ingamelive import rows_at

    gid, g, box, games = job
    g = g.reset_index(drop=True)
    box0 = box.assign(minutes=0)
    per, gs = g.period.to_numpy(), g.game_seconds.to_numpy(float)
    out = []
    for c in CUTS:
        cut = c * 60.0
        upto = (per <= cut_period(cut)) & (gs <= cut)
        f = rows_at(gid, g[upto], c, box, box0, games)
        if f is None or f.empty:
            continue
        f = f[[*KEYS, *LIVE]].copy()
        f["cp"] = c
        out.append(f)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def build(tidy: Path, out_dir: Path, workers: int, sample: int) -> None:
    _here()
    from ingame_live_inputs import load_season

    games, plays, box = load_season(tidy)
    plays["espn_game_id"] = plays.espn_game_id.astype(str)
    box["espn_game_id"] = box.espn_game_id.astype(str)
    games = games.assign(espn_game_id=games.espn_game_id.astype(str))
    ids = sorted(set(plays.espn_game_id))
    if sample:
        ids = pd.Series(ids).sample(sample, random_state=SEED).tolist()
    by_play = dict(tuple(plays.groupby("espn_game_id", observed=True, sort=False)))
    by_box = dict(tuple(box.groupby("espn_game_id", sort=False)))
    jobs = [(gid, by_play[gid], by_box[gid], games[games.espn_game_id == gid])
            for gid in ids if gid in by_box]  # fmt: skip
    start = time.time()
    with Pool(workers) as pool:
        parts = pool.map(one_game, jobs, chunksize=8)
    rows = pd.concat([p for p in parts if len(p)], ignore_index=True)
    rows["on_floor"] = rows.on_floor.astype(bool)
    name = "any_clock_rows_s42" + ("_sample" if sample else "") + ".parquet"
    rows.to_parquet(out_dir / name, index=False)
    print(f"{len(jobs):,} games, {len(rows):,} rows, {time.time() - start:.0f} s -> {name}")


def load_trees(out_dir: Path):
    pub = pickle.loads((out_dir / "trees.pkl").read_bytes())
    ref = pickle.loads((out_dir / "trees_refit_k2.pkl").read_bytes())
    return pub, {"models": ref["models"], "ranges": ref["ranges_b"]}


def stored_scores(tidy: Path) -> pd.DataFrame:
    """Stored figures: the steptrees and GRU rows of the "band" split (every third minute, 3 to
    45) and the checkpoint trees' ("boosted") rows of the "all" split."""
    s = pd.read_parquet(tidy / "possession_scores.parquet")
    s = s[(s.group == "all") & (s.target.isin(TARGETS))]
    a = s[(s.split == "band") & s.model.isin(STORED)]
    b = s[(s.split == "all") & (s.model == "boosted")]
    out = pd.concat([a, b], ignore_index=True)
    return out[["target", "read_minute", "model", "n", "median_miss", "pinball", "inside80"]]


def score(tidy: Path, out_dir: Path, rows_file: str) -> None:
    from nbaprops import ingamelive as il
    from nbaprops import ingamemodel as im

    rows = pd.read_parquet(out_dir / rows_file)
    pub, ref = load_trees(out_dir)
    valid = pub["valid"]
    fin = [im.final_name(t) for t in im.TARGETS]
    static = valid[valid.checkpoint == 6][[*KEYS, *im.PRE, "started"]]
    assert static[KEYS].duplicated().sum() == 0
    # Final totals: the stored row of the NEAREST checkpoint (the stint-minutes total differs by
    # up to 2e-6 between a game's checkpoint rows; a player with nothing left to play has his
    # final equal to his count so far, and the cdf of a tied range is sensitive to that).
    finals = {k: valid[valid.checkpoint == k][[*KEYS, *fin]] for k in il.TABLE_CHECKPOINTS}
    out = []
    for c in CUTS:
        d = rows[rows.cp == c].merge(static, on=KEYS, how="inner")
        d = d.merge(finals[il.nearest_checkpoint(c)], on=KEYS, how="inner")
        d["checkpoint"] = float(c)
        x = im.make_features(d).to_numpy(np.float32)
        table = np.full(len(d), il.nearest_checkpoint(c))
        for label, mod in (("trees", pub), ("trees_refit", ref)):
            for t in im.TARGETS:
                mid = im.predict_trees(mod["models"][t], x)
                rq = im.apply_ranges(mod["ranges"][t], table, mid)
                so = d[im.so_far_name(t)].to_numpy(float).round(4)
                actual = d[im.final_name(t)].to_numpy(float).round(4)
                s = im.score_rows(actual, so + mid, so[:, None] + rq, t in im.STATS)
                out.append(
                    {
                        "model": label,
                        "target": t,
                        "read_minute": c,
                        "table": table[0],
                        "n": s["n"],
                        "median_miss": s["median_miss"],
                        "pinball": s["pinball"],
                        "inside80": s["cover80_random"],
                    }
                )
        print(f"  minute {c}: {len(d):,} rows", flush=True)
    s = pd.DataFrame(out)
    s.to_csv(out_dir / "any_clock_scores_s42.csv", index=False)
    # control: the stored checkpoint rows through the same code
    ctrl = []
    for c in CHECKPOINTS:
        d = valid[valid.checkpoint == c].copy()
        x = im.make_features(d).to_numpy(np.float32)
        for t in im.TARGETS:
            mid = im.predict_trees(pub["models"][t], x)
            rq = im.apply_ranges(pub["ranges"][t], d.checkpoint.to_numpy(), mid)
            so = d[im.so_far_name(t)].to_numpy(float)
            sc = im.score_rows(
                d[im.final_name(t)].to_numpy(float), so + mid, so[:, None] + rq, t in im.STATS
            )
            ctrl.append(
                {
                    "model": "trees_stored_rows",
                    "target": t,
                    "read_minute": c,
                    "n": sc["n"],
                    "median_miss": sc["median_miss"],
                    "pinball": sc["pinball"],
                    "inside80": sc["cover80_random"],
                }
            )
    ctrl = pd.DataFrame(ctrl)
    ctrl.to_csv(out_dir / "any_clock_control_s42.csv", index=False)
    st = stored_scores(tidy)
    st.to_csv(out_dir / "any_clock_stored_figures.csv", index=False)
    report(s, ctrl, st, out_dir)


def report(s: pd.DataFrame, ctrl: pd.DataFrame, st: pd.DataFrame, out_dir: Path) -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    ck = st[st.model == "boosted"].set_index(["target", "read_minute"])
    print(
        "\nCONTROL: stored boosted figures (possession_scores) against the checkpoint rows "
        "through this code (pinball):"
    )
    c = ctrl.set_index(["target", "read_minute"])
    t = pd.DataFrame({"stored_boosted": ck.pinball, "stored_rows_here": c.pinball})
    t["pct"] = (t.stored_rows_here / t.stored_boosted - 1) * 100
    print(t.round(4).to_string())
    print(
        "\nCONTROL 2: the cut rows at the checkpoints (this build) against the stored rows "
        "(pinball, trees):"
    )
    a = s[(s.model == "trees") & s.read_minute.isin(CHECKPOINTS)].set_index(
        ["target", "read_minute"]
    )
    t2 = pd.DataFrame({"stored_rows_here": c.pinball, "cut_rows": a.pinball})
    t2["pct"] = (t2.cut_rows / t2.stored_rows_here - 1) * 100
    print(t2.round(4).to_string())
    stw = st.pivot_table(index=["target", "read_minute"], columns="model", values="pinball")
    ours = s.pivot_table(index=["target", "read_minute"], columns="model", values="pinball")
    both = ours.join(stw[["steptrees", "gru"]])
    both["trees_vs_step_%"] = (both.trees / both.steptrees - 1) * 100
    both["trees_vs_gru_%"] = (both.trees / both.gru - 1) * 100
    both["refit_vs_trees_%"] = (both.trees_refit / both.trees - 1) * 100
    print("\nPINBALL of the final total, 2024-25, 27,515 player-games (positive % = behind):")
    print(both.round(4).to_string())
    both.to_csv(out_dir / "any_clock_pinball_table.csv")
    mm = s.pivot_table(index=["target", "read_minute"], columns="model", values="median_miss")
    mm = mm.join(
        st.pivot_table(index=["target", "read_minute"], columns="model", values="median_miss")[
            ["steptrees", "gru"]
        ]
    )
    print("\nMEDIAN MISS of the final total:")
    print(mm.round(4).to_string())
    i80 = s.pivot_table(index=["target", "read_minute"], columns="model", values="inside80")
    i80 = i80.join(
        st.pivot_table(index=["target", "read_minute"], columns="model", values="inside80")[
            ["steptrees", "gru"]
        ]
    )
    print("\nINSIDE 10%-90% (share):")
    print(i80.round(3).to_string())
    n = s[s.target == "pts"].pivot_table(index="read_minute", columns="model", values="n")
    print("\nrows per read minute:")
    print(n.to_string())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--build", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--sample-games", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    tidy, out_dir = Path(args.tidy_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.build:
        build(tidy, out_dir, args.workers, args.sample_games)
    if args.score:
        name = "any_clock_rows_s42" + ("_sample" if args.sample_games else "") + ".parquet"
        score(tidy, out_dir, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
