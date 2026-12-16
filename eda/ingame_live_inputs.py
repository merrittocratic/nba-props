"""What a live feed costs the in-game checkpoint trees, on 2024-25 (plan_ingame_live.md, step 2).

    uv run --group model python eda/ingame_live_inputs.py --fit-delays
    uv run --group model python eda/ingame_live_inputs.py --build
    uv run --group model python eda/ingame_live_inputs.py --score
    uv run --group model python eda/ingame_live_inputs.py --calibrate

--fit-delays reads the live captures; --build makes the live-style rows of 2024-25; --score runs
the trees on them; --calibrate judges the simulated feed as catalog Part T judged the real one.

The checkpoint trees (nbaprops.ingamemodel, boosted, ahead-model pre-game forecasts) are fitted
exactly as published and are NOT refitted here. Only the 2024-25 rows they are scored on change:
the so-far counts, minutes so far, on-floor flag and margin are rebuilt from the plays a live
reader of ESPN's game summary would have had. Nothing sees a line. 2024-25 is the season the
ahead model's kept lists were chosen on; no test season is read (ingamemodel.MAX_SEASON).

The simulated feed. Every play of a 2024-25 game gets a time at which it reaches the feed: its
own stamp plus a delay drawn from a distribution fitted on the 37 live games captured in
December 2026 (catalog Part T; --fit-delays). The captures only bracket a play's delay between
two snapshots a minute apart, so a shifted lognormal is fitted to those brackets by maximum
likelihood, one for substitutions and one for every other play. Substitutions logged at the
same clock share one delay. Every play reaches the feed in the end: the 166 plays the captures
never saw live are all in the last minute of their game, after the capture had stopped (the
first run of this script took them for plays that never arrive, which put a permanent error
into a quarter of the games; that run is not reported). Draws are seeded per game.

Versions of the 2024-25 rows, all scored on the final total (what the reader has so far plus
the trees' forecast of the rest) for the same player-games:

- stored: the published rows (after-the-game stints). The reference.
- cut: every play up to the checkpoint clock is in, nothing is late; the lineups are rebuilt
  from those plays alone (as livegame.floor_now does), not from the whole game.
- late: the moment the feed first shows a play past the checkpoint clock. Plays up to the
  clock that have not reached the feed by then are missing, mostly substitutions, which arrive
  about 14 seconds after the plays around them. At a quarter-end checkpoint that moment is
  after the break, so nearly everything is in.
- stale (minutes 6, 18, 30, 42 only): the real moment the game clock passes the checkpoint.
  The reader has only what has reached the feed, so it believes the clock is where its newest
  play is, and forecasts from there. The trees are given that earlier clock as the checkpoint
  (they were fitted on the seven checkpoint clocks only, so this also asks them to work between
  those).

Expectation (written 2026-12-16, before the first run). cut: level with stored (within 0.1%).
late: the quarter-end checkpoints within 0.2% of stored; at minutes 6, 18, 30 and 42 minutes
0.5% to 2% worse on mean miss and the four stats under 0.5% worse. stale: 1% to 3% worse than
stored on every target at those four checkpoints, because the reader is 20 to 40 seconds of
game clock behind, the most at 42. The plan's first guess (1% to 3% at every checkpoint) was
written before Part T showed how short the wrong lineups are. This gates nothing.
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

SEASON = 2025
SEED = 42
MID_QUARTER = [6, 18, 30, 42]
MAX_BRACKET = 90.0  # seconds between two snapshots for a play's bracket to be used
LIVE = ["pts", "reb", "oreb", "dreb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov",
        "stl", "blk", "pf", "min", "margin", "on_floor", "last_min", "last_pts", "last_reb",
        "last_ast", "last_fg3m", "last_fga", "last_fta", "last_tov", "last_pf"]  # fmt: skip
KEYS = ["espn_game_id", "espn_player_id"]


# ---------------------------------------------------------------------------------------
# Delays from the live captures


def capture_brackets(data_dir: Path) -> pd.DataFrame:
    """One row per play of each captured game: is it a substitution, was it ever seen live, and
    the two snapshot times that bracket its arrival, in seconds after its own stamp."""
    from nbaprops.livegame import captured, plays_frame

    rows = []
    shots_by_game = captured(data_dir)
    for gid, shots in shots_by_game.items():
        finals = [p for _, t, p in shots if t == "final"]
        if not finals:
            continue
        fp = plays_frame(json.loads(Path(finals[-1]).read_bytes())).set_index("play_id")
        first: dict[str, tuple] = {}
        prev = None
        for fetched_at, tag, path in shots:
            if tag != "live":
                continue
            when = pd.Timestamp(fetched_at)
            for pid in plays_frame(json.loads(Path(path).read_bytes())).play_id:
                first.setdefault(pid, (when, prev))
            prev = when
        last_period = fp.period.max()
        for pid, r in fp.iterrows():
            if pd.isna(r.wallclock):
                continue
            w, pw = first.get(pid, (None, None))
            rows.append(
                {"espn_game_id": gid, "sub": r.category == "substitution", "seen": w is not None,
                 "ending": bool(r.period == last_period and r.clock_seconds <= 60),
                 "hi": np.nan if w is None else (w - r.wallclock).total_seconds(),
                 "lo": np.nan if w is None or pw is None else (pw - r.wallclock).total_seconds()}
            )  # fmt: skip
    return pd.DataFrame(rows)


def fit_delay(lo: np.ndarray, hi: np.ndarray) -> dict:
    """Shifted lognormal for a delay known only to lie in (lo, hi], by maximum likelihood."""
    from scipy import optimize, stats

    def nll(p):
        mu, sigma, shift = p[0], np.exp(p[1]), np.exp(p[2])

        def cdf(t):
            return stats.lognorm.cdf(np.maximum(t - shift, 1e-9), sigma, scale=np.exp(mu))

        return -np.log(np.maximum(cdf(hi) - cdf(lo), 1e-12)).sum()

    starts = ([3.0, -0.5, 2.0], [3.5, -1.0, 3.0], [2.5, 0.0, 1.0])
    opts = {"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4}
    best = min(
        (optimize.minimize(nll, s, method="Nelder-Mead", options=opts) for s in starts),
        key=lambda r: r.fun,
    )
    return {"mu": float(best.x[0]), "sigma": float(np.exp(best.x[1])),
            "shift": float(np.exp(best.x[2]))}  # fmt: skip


def draw_delay(par: dict, rng, n: int) -> np.ndarray:
    return par["shift"] + rng.lognormal(par["mu"], par["sigma"], n)


def fit_delays(data_dir: Path, out_dir: Path) -> dict:
    b = capture_brackets(data_dir)
    ok = b[b.seen & b.lo.notna() & ((b.hi - b.lo) <= MAX_BRACKET)]
    out = {"games": int(b.espn_game_id.nunique()), "plays": int(len(b))}
    rng = np.random.default_rng(SEED)
    q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    for name, is_sub in (("other", False), ("sub", True)):
        x = ok[ok["sub"] == is_sub]
        par = fit_delay(x.lo.clip(lower=0).to_numpy(), x.hi.to_numpy())
        # the capture stops when the game does, so the last minute's plays are never "seen"
        par["never"] = float((~b[(b["sub"] == is_sub) & ~b.ending].seen).mean())
        par["n"] = int(len(x))
        d = draw_delay(par, rng, 200_000)
        seen = np.quantile(d + rng.uniform(0, 60, len(d)), q).round(0).tolist()
        print(f"{name}: {par}")
        print(f"  delay, seconds, at {q}: {np.quantile(d, q).round(0).tolist()}")
        print(f"  first seen with a snapshot a minute, simulated: {seen}")
        print(f"  first seen, observed: {x.hi.quantile(q).round(0).tolist()}")
        out[name] = par
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "delays.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------
# One game as a live reader would have had it


def publish_times(g: pd.DataFrame, delays: dict, rng) -> np.ndarray:
    """Seconds (on the stamps' own clock) at which each play reaches the feed; inf = never."""
    stamp = g.wallclock.ffill().bfill()
    base = (stamp - stamp.min()).dt.total_seconds().to_numpy(float)
    is_sub = (g.category.astype(str) == "substitution").to_numpy()
    delay = draw_delay(delays["other"], rng, len(g))
    never = rng.random(len(g)) < delays["other"]["never"]
    # substitutions logged at the same clock arrive together
    batch = pd.factorize(pd.MultiIndex.from_arrays([g.period, g.game_seconds]))[0]
    by_batch = draw_delay(delays["sub"], rng, batch.max() + 1)
    never_batch = rng.random(batch.max() + 1) < delays["sub"]["never"]
    delay[is_sub] = by_batch[batch[is_sub]]
    never[is_sub] = never_batch[batch[is_sub]]
    out = base + delay
    out[never] = np.inf
    return out, base


def reader_stints(gid: str, plays: pd.DataFrame, box0: pd.DataFrame) -> pd.DataFrame:
    """The lineups rebuilt from these plays alone (livegame.floor_now's rebuild, all stints)."""
    from nbaprops import lineups
    from nbaprops.livegame import MARK

    last = plays.iloc[[-1]].copy()
    for c in ("player_id", "assist_id", "block_id", "steal_id", "sub_out_id"):
        last[c] = None
    last["category"], last["type"], last["score_value"] = MARK, MARK, 0
    last["home"] = pd.array([pd.NA], dtype="boolean")
    both = pd.concat([plays.astype({"category": object, "type": object}), last])
    _, rows = lineups.game_stints(gid, both.reset_index(drop=True), box0)
    return pd.DataFrame(rows, columns=lineups.STINT_COLUMNS)


def rows_at(gid, visible, cut_minutes, box, box0, games) -> pd.DataFrame | None:
    """The checkpoint table's row block for one game at one cut, from the visible plays."""
    from nbaprops import ingame

    if len(visible) == 0:
        return None
    stints = reader_stints(gid, visible, box0)
    if stints.empty:
        return None
    marks = [cut_minutes] if cut_minutes <= 6 else [cut_minutes - 6, cut_minutes]
    t = ingame.build(visible, stints, box, games, checkpoints=marks)
    return t[t.checkpoint == cut_minutes]


def one_game(job) -> pd.DataFrame:
    gid, g, box, games, delays, seed = job
    from nbaprops.ingame import CHECKPOINT_MINUTES, PERIOD_SECONDS

    g = g.reset_index(drop=True)
    box0 = box.assign(minutes=0)  # minutes are not known while the game is on
    rng = np.random.default_rng([seed, int(gid)])
    pub, base = publish_times(g, delays, rng)
    per, gs = g.period.to_numpy(), g.game_seconds.to_numpy(float)
    is_sub = (g.category.astype(str) == "substitution").to_numpy()
    out = []

    def keep(frame, version, c, believed):
        if frame is None or frame.empty:
            return
        f = frame[[*KEYS, *LIVE]].copy()
        f["version"], f["cp"], f["believed"] = version, c, believed
        out.append(f)

    for c in CHECKPOINT_MINUTES:
        cut = c * 60.0
        upto = (per <= int(np.ceil(cut / PERIOD_SECONDS))) & (gs <= cut)
        keep(rows_at(gid, g[upto], c, box, box0, games), "cut", c, float(c))
        later = ~upto & ~is_sub & np.isfinite(pub)
        if later.any():
            moment = pub[later].min()
            keep(rows_at(gid, g[upto & (pub <= moment)], c, box, box0, games), "late", c, float(c))
        if c in MID_QUARTER:
            before, after = np.flatnonzero(upto), np.flatnonzero(~upto)
            if len(before) and len(after):
                i, j = before[-1], after[0]
                span = max(gs[j] - gs[i], 1e-9)
                real = base[i] + (cut - gs[i]) / span * (base[j] - base[i])
                seen = pub <= real
                if seen.any():
                    k = np.flatnonzero(seen)[-1]
                    here = seen & ((per < per[k]) | ((per == per[k]) & (gs <= gs[k])))
                    b = gs[k] / 60.0
                    if b > 0.5:
                        keep(rows_at(gid, g[here], b, box, box0, games), "stale", c, b)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def load_season(tidy: Path):
    games = pd.read_parquet(tidy / "games.parquet")
    games = games[(games.season == SEASON) & games.season_type.isin([2, 3])]
    ids = games.espn_game_id.astype(str).tolist()
    f = [("espn_game_id", "in", ids)]
    plays = pd.read_parquet(tidy / "plays.parquet", filters=f)
    box = pd.read_parquet(tidy / "box_scores.parquet", filters=f)
    return games, plays, box


def build(tidy: Path, out_dir: Path, sample: int, workers: int, seed: int) -> None:
    delays = json.loads((out_dir / "delays.json").read_text())
    games, plays, box = load_season(tidy)
    plays["espn_game_id"] = plays.espn_game_id.astype(str)
    box["espn_game_id"] = box.espn_game_id.astype(str)
    games = games.assign(espn_game_id=games.espn_game_id.astype(str))
    ids = sorted(set(plays.espn_game_id))
    if sample:
        ids = pd.Series(ids).sample(sample, random_state=SEED).tolist()
    by_play = dict(tuple(plays.groupby("espn_game_id", observed=True, sort=False)))
    by_box = dict(tuple(box.groupby("espn_game_id", sort=False)))
    jobs = [
        (gid, by_play[gid], by_box[gid], games[games.espn_game_id == gid], delays, seed)
        for gid in ids
        if gid in by_box
    ]
    start = time.time()
    with Pool(workers) as pool:
        parts = pool.map(one_game, jobs, chunksize=8)
    rows = pd.concat([p for p in parts if len(p)], ignore_index=True)
    rows["on_floor"] = rows.on_floor.astype(bool)
    name = f"live_rows_s{seed}.parquet" if not sample else f"live_rows_s{seed}_sample.parquet"
    rows.to_parquet(out_dir / name, index=False)
    print(f"{len(jobs):,} games, {len(rows):,} rows, {time.time() - start:.0f} s -> {name}")


# ---------------------------------------------------------------------------------------
# Scoring


def fitted(tidy: Path, out_dir: Path) -> dict:
    """The published trees, fitted once and kept: models, residual ranges, validation rows."""
    from nbaprops import ingamemodel as im

    keep = out_dir / "trees.pkl"
    if keep.exists():
        return pickle.loads(keep.read_bytes())
    d = im.add_pregame(im.add_usual(im.load_checkpoints(tidy)), tidy, False)
    parts = im.split_games(d[d.season <= im.TRAIN_THROUGH].espn_game_id.unique())
    res = im.run_models(d, parts)
    calib, x_cal = res["calib"], im.make_features(res["calib"]).to_numpy(np.float32)
    ranges = {
        t: im.fit_ranges(
            calib.checkpoint.to_numpy(),
            im.predict_trees(res["models"][t], x_cal),
            calib[im.rest_name(t)].to_numpy(float),
        )
        for t in im.TARGETS
    }
    got = {"models": res["models"], "ranges": ranges, "valid": res["valid"]}
    keep.write_bytes(pickle.dumps(got))
    return got


def score_version(got: dict, rows: pd.DataFrame | None, label: str) -> pd.DataFrame:
    """Scores of the final total for one version (rows None = the stored rows)."""
    from nbaprops import ingamemodel as im

    valid = got["valid"]
    d = valid.copy()
    d["cp"] = d.checkpoint
    if rows is not None:
        live = rows.rename(columns={c: f"live_{c}" for c in LIVE})
        d = d.merge(live, on=[*KEYS, "cp"], how="inner")
        for c in LIVE:
            d[c] = d[f"live_{c}"].to_numpy()
        d["checkpoint"] = d.believed.to_numpy(float)
    x = im.make_features(d).to_numpy(np.float32)
    out = []
    for t in im.TARGETS:
        mid = im.predict_trees(got["models"][t], x)
        rest_q = im.apply_ranges(got["ranges"][t], d.cp.to_numpy(), mid)
        so = d[im.so_far_name(t)].to_numpy(float)
        actual = d[im.final_name(t)].to_numpy(float)
        for c in sorted(d.cp.unique()):
            m = (d.cp == c).to_numpy()
            s = im.score_rows(actual[m], so[m] + mid[m], so[m][:, None] + rest_q[m], t in im.STATS)
            out.append({"version": label, "target": t, "checkpoint": int(c)} | s)
    return pd.DataFrame(out)


def score(tidy: Path, out_dir: Path, seed: int) -> None:
    got = fitted(tidy, out_dir)
    rows = pd.read_parquet(out_dir / f"live_rows_s{seed}.parquet")
    valid = got["valid"]
    tables = [score_version(got, None, "stored")]
    for v in ["cut", "late", "stale"]:
        tables.append(score_version(got, rows[rows.version == v].drop(columns="version"), v))
    s = pd.concat(tables, ignore_index=True)
    s.to_csv(out_dir / f"live_scores_s{seed}.csv", index=False)
    pd.set_option("display.width", 220)
    for metric in ["miss", "pinball"]:
        t = s.pivot_table(index=["target", "checkpoint"], columns="version", values=metric)
        t = t[["stored", "cut", "late", "stale"]]
        pct = (t.div(t.stored, axis=0) - 1) * 100
        both = t.round(3).join(pct[["cut", "late", "stale"]].round(2).add_suffix(" %"))
        print(f"\n{metric} of the final total (% = against stored, positive is worse):")
        print(both.to_string())
    print("\ncover80_random (share inside the 10% to 90% range):")
    print(s.pivot_table(index=["target", "checkpoint"], columns="version",
                        values="cover80_random")[["stored", "cut", "late", "stale"]]
          .round(3).to_string())  # fmt: skip
    print("\nrows per checkpoint:")
    print(s[s.target == "pts"].pivot(index="checkpoint", columns="version", values="n")
          .to_string())  # fmt: skip
    # what changed in the inputs
    base = valid[[*KEYS, "checkpoint", "on_floor", "min", "pts"]]
    base = base.rename(columns={"checkpoint": "cp"})
    for v in ["cut", "late", "stale"]:
        m = rows[rows.version == v].merge(base, on=[*KEYS, "cp"], suffixes=("", "_stored"))
        team = m.groupby(["espn_game_id", "cp"]).apply(
            lambda f: (f.on_floor == f.on_floor_stored).all(), include_groups=False
        )
        by = team.groupby(level="cp").mean().round(3).to_dict()
        gap = (m.cp - m.believed).groupby(m.cp).mean().mul(60).round(1).to_dict()
        print(f"\n{v}: games with every on-floor flag equal to stored, by checkpoint: {by}")
        print(f"   mean |minutes so far - stored| {np.abs(m['min'] - m.min_stored).mean():.3f},"
              f" rows with points so far different {(m.pts != m.pts_stored).mean():.3%},"
              f" seconds of game clock behind: {gap}")  # fmt: skip


def calibrate(tidy: Path, out_dir: Path, n_games: int, seed: int) -> None:
    """The simulated feed read once a minute, judged as catalog Part T judged the real one."""
    from nbaprops.livegame import floor_now, right_of_ten, truth_at

    delays = json.loads((out_dir / "delays.json").read_text())
    games, plays, box = load_season(tidy)
    ids = games[games.season_type == 2].espn_game_id.astype(str)
    pick = ids.sample(n_games, random_state=SEED).tolist()
    stints = pd.read_parquet(tidy / "stints.parquet", filters=[("espn_game_id", "in", pick)])
    right = []
    for gid in pick:
        g = plays[plays.espn_game_id.astype(str) == gid].reset_index(drop=True)
        b = box[box.espn_game_id.astype(str) == gid].assign(minutes=0)
        st = stints[stints.espn_game_id.astype(str) == gid]
        rng = np.random.default_rng([seed, int(gid)])
        pub, base = publish_times(g, delays, rng)
        for t in np.arange(base.min() + rng.uniform(0, 60), base.max() + 60, 60.0):
            vis = g[pub <= t]
            now = floor_now(vis, b) if len(vis) else None
            truth = None if now is None else truth_at(st, now["period"], now["game_seconds"])
            if truth is not None:
                right.append(right_of_ten(now, truth))
    r = np.array(right)
    print(f"simulated feed, {n_games} games, {len(r):,} snapshots a minute apart: all ten right"
          f" {np.mean(r == 10):.1%}, players right of ten {r.mean():.2f}"
          f" (the real feed, catalog Part T: 81.3% and 9.65)")  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--data-dir", default="data/mini", help="where the live captures are")
    p.add_argument("--out-dir", default="data/ingame_live")
    p.add_argument("--fit-delays", action="store_true")
    p.add_argument("--build", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--sample-games", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    tidy, out_dir = Path(args.tidy_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.fit_delays:
        fit_delays(Path(args.data_dir), out_dir)
    if args.calibrate:
        calibrate(tidy, out_dir, args.sample_games or 150, args.seed)
    if args.build:
        build(tidy, out_dir, args.sample_games, args.workers, args.seed)
    if args.score:
        score(tidy, out_dir, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
