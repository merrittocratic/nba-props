"""The checkpoint trees refitted on rows between checkpoints, scored on stale rows (catalog T2c).

    uv run --group model python eda/ingame_live_refit.py --build-train
    uv run --group model python eda/ingame_live_refit.py --build-floor
    uv run --group model python eda/ingame_live_refit.py --fit
    uv run --group model python eda/ingame_live_refit.py --score
    uv run --group model python eda/ingame_live_refit.py --fit --score --usual-clocks

--usual-clocks (added in review, 2026-12-16) drops the stale training rows whose believed clock is
after the checkpoint or more than 90 seconds before it (games with play stamps out of order; the
2024-25 scoring rows have none) and writes trees_refit_k2_usual.pkl and
refit_scores_s42_k2_usual.csv beside the first fit's files, which stay as they are.

Sibling of eda/ingame_live_inputs.py (same simulated feed, same delays.json); nothing there and
nothing in nbaprops.ingamemodel is changed, and no existing file is overwritten.

Training rows. For every training game (seasons 2021 to 2023-24, the games and the fit / stop /
calibration split that nbaprops.ingamemodel uses, rows with a pre-game prediction) the feed of
ingame_live_inputs is simulated DRAWS times with new seeds (1000, 1001; the scoring feed is
seed 42). At each of the seven checkpoints a "stale" row is cut exactly as the scoring does it:
the real moment the game clock passes the checkpoint, the reader has only what has reached the
feed, believes the clock is at its newest play (about 25 seconds early, a few seconds to a minute
and a half), and the row carries that believed clock as its checkpoint value. The target of such
a row is the rest of the game after what the reader counts (final minus counts so far), as at
scoring. The refit trees see the stored rows of the seven checkpoints and these, same features,
same tree settings (nbaprops.ingamemodel.fit_trees, poisson boosted, trees counted on the
early-stopping games). Two sets of ranges are fitted on the calibration games: A from stored
rows (used on stored rows), B from the stale rows of those games (used on stale rows).

Scoring is on 2024-25 only (nbaprops.ingamemodel.MAX_SEASON): the published trees and the refit,
on the stored rows, on the stale rows of ingame_live_inputs (seed 42), and on "floor" rows: the
same believed clock with every play up to it in the feed and the true lineups, which is what a
reader forecasting from that earlier clock would have at best. Nothing sees a line.
2024-25 is the season the ahead model's kept lists were chosen on.

Expected (written 2026-12-16, before the fit): the refit gets back about half of the published
trees' stale loss at minute 42 (minutes 1.415 to about 1.35 against stored 1.280, points 1.401
to about 1.37 against 1.338) and little at 6, 18 and 30 (under a quarter of that loss), and
costs under 0.3% on mean miss on the stored rows. The floor sits between: most of the loss at
42 is the clock being earlier, which no refit recovers. Cost: row build about 20 minutes on 6
workers, fit about 20 minutes and 6 GB, score a few minutes. This gates nothing.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

KEYS = ["espn_game_id", "espn_player_id"]
SEED = 42
TRAIN_SEEDS = [1000, 1001]
MID_QUARTER = [6, 18, 30, 42]
OUT = "data/ingame_live"
TRAIN_ROWS = "refit_train_rows_k{k}.parquet"
FLOOR_ROWS = "floor_rows_s42.parquet"
MODELS = "trees_refit_k{k}.pkl"
SCORES = "refit_scores_s42_k{k}.csv"
MAX_EARLY = (
    90.0  # seconds; --usual-clocks keeps believed clocks 0 to this far before the checkpoint
)


# ---------------------------------------------------------------------------------------
# Rows: stale (and floor) at the seven checkpoints for one simulated feed


def one_game(job) -> pd.DataFrame:
    """Stale and/or floor rows of one game for one feed draw, at the checkpoints given."""
    from ingame_live_inputs import KEYS as K
    from ingame_live_inputs import LIVE, publish_times, rows_at

    from nbaprops.ingame import PERIOD_SECONDS

    gid, g, box, games, delays, seed, cps, want = job
    g = g.reset_index(drop=True)
    box0 = box.assign(minutes=0)
    rng = np.random.default_rng([seed, int(gid)])
    pub, base = publish_times(g, delays, rng)
    per, gs = g.period.to_numpy(), g.game_seconds.to_numpy(float)
    out = []

    def keep(frame, version, c, believed):
        if frame is None or frame.empty:
            return
        f = frame[[*K, *LIVE]].copy()
        f["version"], f["cp"], f["believed"], f["seed"] = version, c, believed, seed
        out.append(f)

    for c in cps:
        cut = c * 60.0
        upto = (per <= int(np.ceil(cut / PERIOD_SECONDS))) & (gs <= cut)
        before, after = np.flatnonzero(upto), np.flatnonzero(~upto)
        if not (len(before) and len(after)):
            continue
        i, j = before[-1], after[0]
        span = max(gs[j] - gs[i], 1e-9)
        real = base[i] + (cut - gs[i]) / span * (base[j] - base[i])
        seen = pub <= real
        if not seen.any():
            continue
        k = np.flatnonzero(seen)[-1]
        at_k = (per < per[k]) | ((per == per[k]) & (gs <= gs[k]))
        b = gs[k] / 60.0
        if b <= 0.5:
            continue
        if "stale" in want:
            keep(rows_at(gid, g[seen & at_k], b, box, box0, games), "stale", c, b)
        if "floor" in want:
            keep(rows_at(gid, g[at_k], b, box, box0, games), "floor", c, b)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def season_jobs(tidy: Path, season: int, ids: set, delays: dict, seeds, cps, want, sample: int):
    games = pd.read_parquet(tidy / "games.parquet")
    games = games[(games.season == season) & games.season_type.isin([2, 3])]
    games = games.assign(espn_game_id=games.espn_game_id.astype(str))
    gids = sorted(set(games.espn_game_id) & ids)
    if sample:
        gids = pd.Series(gids).sample(min(sample, len(gids)), random_state=SEED).tolist()
    f = [("espn_game_id", "in", gids)]
    plays = pd.read_parquet(tidy / "plays.parquet", filters=f)
    box = pd.read_parquet(tidy / "box_scores.parquet", filters=f)
    plays["espn_game_id"] = plays.espn_game_id.astype(str)
    box["espn_game_id"] = box.espn_game_id.astype(str)
    by_play = dict(tuple(plays.groupby("espn_game_id", observed=True, sort=False)))
    by_box = dict(tuple(box.groupby("espn_game_id", sort=False)))
    by_game = dict(tuple(games.groupby("espn_game_id", sort=False)))
    return [
        (gid, by_play[gid], by_box[gid], by_game[gid], delays, s, cps, want)
        for s in seeds
        for gid in gids
        if gid in by_box and gid in by_play
    ]


def train_ids(tidy: Path):
    """Games, parts and the stored rows exactly as nbaprops.ingamemodel.run_models sees them."""
    from nbaprops import ingamemodel as im

    d = im.add_pregame(im.add_usual(im.load_checkpoints(tidy)), tidy, False)
    parts = im.split_games(d[d.season <= im.TRAIN_THROUGH].espn_game_id.unique())
    return d, parts


def build_rows(tidy: Path, out_dir: Path, seasons, seeds, cps, want, sample, workers, name):
    from nbaprops import ingamemodel as im

    delays = json.loads((out_dir / "delays.json").read_text())
    d, _ = train_ids(tidy)
    ids = set(d[d.season.isin(seasons)].espn_game_id.astype(str))
    del d
    parts, start = [], time.time()
    for season in seasons:
        assert season <= im.MAX_SEASON
        jobs = season_jobs(tidy, season, ids, delays, seeds, cps, want, sample)
        with Pool(workers) as pool:
            res = pool.map(one_game, jobs, chunksize=8)
        got = [r for r in res if len(r)]
        parts.append(pd.concat(got, ignore_index=True))
        print(f"season {season}: {len(jobs):,} game-draws, {len(parts[-1]):,} rows,"
              f" {time.time() - start:.0f} s", flush=True)  # fmt: skip
        del jobs, res, got
    rows = pd.concat(parts, ignore_index=True)
    rows["on_floor"] = rows.on_floor.astype(bool)
    rows.to_parquet(out_dir / name, index=False)
    print(f"{len(rows):,} rows -> {name}", flush=True)


# ---------------------------------------------------------------------------------------
# Training frame and fit


def live_frame(base: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Stored rows of `base` with the live-style columns of `rows` put in their place.

    base has the stored checkpoint table's columns (checkpoint = nominal), rows has KEYS, cp,
    believed and the live columns. The checkpoint value becomes the believed clock and the
    rest-of-game targets are recomputed as final minus what the reader counts (never below 0).
    """
    from ingame_live_inputs import LIVE

    from nbaprops import ingamemodel as im

    b = base.assign(cp=base.checkpoint)
    live = rows.rename(columns={c: f"live_{c}" for c in LIVE})
    m = b.merge(live.drop(columns=["version"], errors="ignore"), on=[*KEYS, "cp"], how="inner")
    for c in LIVE:
        m[c] = m[f"live_{c}"].to_numpy()
    m = m.drop(columns=[f"live_{c}" for c in LIVE])
    m["checkpoint"] = m.believed.to_numpy(float)
    for t in im.TARGETS:
        rest = m[im.final_name(t)].to_numpy(float) - m[im.so_far_name(t)].to_numpy(float)
        m[im.rest_name(t)] = np.clip(rest, 0.0, None)
    return m


def usual_clocks(rows: pd.DataFrame, max_early: float = MAX_EARLY) -> pd.DataFrame:
    """Rows whose believed clock is at or before the checkpoint and at most max_early seconds
    before it. The rest come from games whose play stamps are out of order."""
    early = (rows.cp.to_numpy(float) - rows.believed.to_numpy(float)) * 60.0
    return rows[(early >= -1e-6) & (early <= max_early)]


def fit(tidy: Path, out_dir: Path, k: int, usual: bool = False) -> None:
    from nbaprops import ingamemodel as im

    d, parts = train_ids(tidy)
    d = d.assign(part=d.espn_game_id.map(parts))
    train = d[(d.season <= im.TRAIN_THROUGH) & d.pred_minutes.notna()]
    del d
    stale = pd.read_parquet(out_dir / TRAIN_ROWS.format(k=k))
    assert (stale.seed.isin(TRAIN_SEEDS[:k])).all()
    if usual:
        n = len(stale)
        stale = usual_clocks(stale)
        print(f"usual clocks only: {n - len(stale):,} of {n:,} stale rows dropped", flush=True)
    s = live_frame(train, stale)
    st = train.assign(cp=train.checkpoint)
    both = pd.concat([st, s], ignore_index=True)
    print(f"train rows: stored {len(st):,}, stale {len(s):,}", flush=True)
    fit_rows = both[both.part == "fit"]
    stop_rows = both[both.part == "stop"]
    x_fit = im.make_features(fit_rows).to_numpy(np.float32)
    x_stop = im.make_features(stop_rows).to_numpy(np.float32)
    cal_st = st[(st.part == "calib") & st.usual_minutes.notna()]
    cal_sl = s[(s.part == "calib") & s.usual_minutes.notna()]
    x_cs = im.make_features(cal_st).to_numpy(np.float32)
    x_cl = im.make_features(cal_sl).to_numpy(np.float32)
    models, ranges_a, ranges_b = {}, {}, {}
    for t in im.TARGETS:
        t0 = time.time()
        model = im.fit_trees(
            x_fit, fit_rows[im.rest_name(t)].to_numpy(float),
            x_stop, stop_rows[im.rest_name(t)].to_numpy(float),
        )  # fmt: skip
        models[t] = model
        ranges_a[t] = im.fit_ranges(
            cal_st.cp.to_numpy(),
            im.predict_trees(model, x_cs),
            cal_st[im.rest_name(t)].to_numpy(float),
        )
        ranges_b[t] = im.fit_ranges(
            cal_sl.cp.to_numpy(),
            im.predict_trees(model, x_cl),
            cal_sl[im.rest_name(t)].to_numpy(float),
        )
        print(f"  {t}: {model.n_iter_} trees, {time.time() - t0:.0f} s", flush=True)
    pub = pickle.loads((out_dir / "trees.pkl").read_bytes())
    got = {"models": models, "ranges_a": ranges_a, "ranges_b": ranges_b,
           "n_fit": len(fit_rows), "n_stop": len(stop_rows), "valid": None}  # fmt: skip
    (out_dir / MODELS.format(k=tag(k, usual))).write_bytes(pickle.dumps(got))
    print("published trees per target:", {t: m.n_iter_ for t, m in pub["models"].items()})


# ---------------------------------------------------------------------------------------
# Scoring


def tag(k: int, usual: bool) -> str:
    return f"{k}_usual" if usual else f"{k}"


def score(tidy: Path, out_dir: Path, k: int, usual: bool = False) -> None:
    from ingame_live_inputs import score_version

    pub = pickle.loads((out_dir / "trees.pkl").read_bytes())
    ref = pickle.loads((out_dir / MODELS.format(k=tag(k, usual))).read_bytes())
    valid = pub["valid"]
    live = pd.read_parquet(out_dir / "live_rows_s42.parquet")
    stale = live[live.version == "stale"].drop(columns="version")
    floor = pd.read_parquet(out_dir / FLOOR_ROWS).drop(columns=["version", "seed"])
    fa = {"models": ref["models"], "ranges": ref["ranges_a"], "valid": valid}
    fb = {"models": ref["models"], "ranges": ref["ranges_b"], "valid": valid}
    tables = [
        score_version(pub, None, "published|stored"),
        score_version(pub, stale, "published|stale"),
        score_version(pub, floor, "published|floor"),
        score_version(fa, None, "refit|stored"),
        score_version(fa, stale, "refit|stale|rangesA"),
        score_version(fb, stale, "refit|stale|rangesB"),
        score_version(fa, floor, "refit|floor"),
    ]
    s = pd.concat(tables, ignore_index=True)
    s.to_csv(out_dir / SCORES.format(k=tag(k, usual)), index=False)
    report(s)


def report(s: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    s = s[s.checkpoint.isin([*MID_QUARTER]) | s.version.str.endswith("stored")]
    order = ["published|stored", "published|stale", "refit|stored", "refit|stale|rangesA",
             "refit|stale|rangesB", "published|floor", "refit|floor"]  # fmt: skip
    for metric in ["miss", "pinball"]:
        t = s.pivot_table(index=["target", "checkpoint"], columns="version", values=metric)[order]
        pct = (t.div(t["published|stored"], axis=0) - 1) * 100
        both = t.round(3).join(pct.drop(columns="published|stored").round(2).add_suffix(" %"))
        print(f"\n{metric} of the final total (% against published|stored, positive is worse):")
        print(both.to_string())
    lost = s.pivot_table(index=["target", "checkpoint"], columns="version", values="miss")
    gain = (lost["published|stale"] - lost["refit|stale|rangesA"]) / (
        lost["published|stale"] - lost["published|stored"]
    )
    print("\nshare of the published trees' stale loss (mean miss) the refit gets back:")
    print(gain.dropna().round(2).to_string())
    print("\ncover80_random:")
    print(s.pivot_table(index=["target", "checkpoint"], columns="version",
                        values="cover80_random")[order].round(3).to_string())  # fmt: skip
    print("\nrows:")
    print(s[s.target == "pts"].pivot(index="checkpoint", columns="version", values="n")
          .to_string())  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--build-train", action="store_true")
    p.add_argument("--build-floor", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--draws", type=int, default=2, help="feed draws per training game")
    p.add_argument("--sample-games", type=int, default=0, help="per season, for a trial")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--train-name", default=None)
    p.add_argument(
        "--usual-clocks", action="store_true", help="drop stale training rows at odd clocks"
    )
    args = p.parse_args(argv)
    tidy, out_dir = Path(args.tidy_dir), Path(args.out_dir)
    from nbaprops import ingamemodel as im
    from nbaprops.ingame import CHECKPOINT_MINUTES

    if args.build_train:
        seasons = list(range(im.FIRST_PREGAME_SEASON, im.TRAIN_THROUGH + 1))
        name = args.train_name or TRAIN_ROWS.format(k=args.draws)
        build_rows(tidy, out_dir, seasons, TRAIN_SEEDS[: args.draws], CHECKPOINT_MINUTES,
                   ("stale",), args.sample_games, args.workers, name)  # fmt: skip
    if args.build_floor:
        name = args.train_name or FLOOR_ROWS
        build_rows(tidy, out_dir, [im.VALIDATION], [SEED], MID_QUARTER, ("floor",),
                   args.sample_games, args.workers, name)  # fmt: skip
    if args.fit:
        fit(tidy, out_dir, args.draws, args.usual_clocks)
    if args.score:
        score(tidy, out_dir, args.draws, args.usual_clocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
