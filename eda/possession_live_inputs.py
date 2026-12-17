"""What a live feed costs the possession GRU, on 2024-25 (plan_ingame_live.md, step 2b; catalog T3).

    uv run --group model --group torch python eda/possession_live_inputs.py --check-games 60
    uv run --group model --group torch python eda/possession_live_inputs.py --build
    uv run --group model --group torch python eda/possession_live_inputs.py --score

--check-games N rebuilds N games from ALL their plays and from cut plays and compares the
rebuilt possession steps with the stored ones (the correctness check of the rebuild; writes
nothing). --build makes the live-style sequences of 2024-25 for the three versions of step 2a
(eda/ingame_live_inputs.py: same simulated feed, same delays.json, same seed 42), runs the
fitted possession GRUs on them and keeps the rest-of-game quantiles. --score scores them and
sets the result beside the trees' scores of step 2a (data/ingame_live/live_scores_s42.csv).

The possession GRUs (nbaprops.possnet gru_s42, gru_s43, gru_s44; round 2, with the clock
steps of catalog H7) are NOT refitted and the trees are not touched. Only the 2024-25 inputs
the network reads change: possessions (nbaprops.possessions.build), stints (nbaprops.lineups)
and the sequence steps (nbaprops.possseq.build_game) are rebuilt from the plays a live reader
of ESPN's game summary would have had. Nothing sees a line. 2024-25 is the season the ahead
model's kept lists were chosen on; no test season is read (possseq stops at 2025).

Versions, as in 2a (the same visible plays, rule for rule; publish_times and the seed are
imported from that script):
- stored: the published scores (possnet's rest_q.npy, read at the clock step of the stored
  sequence). The reference.
- cut: every play up to the checkpoint clock is in; possessions and lineups rebuilt from those
  plays alone. The last possession is still open at a mid-quarter clock, so it is held open
  (its end set to the end of its period) and the clock step takes the plays of it that have
  happened, as the stored build does; at a quarter end the period-end play closes it.
- late: the moment the feed first shows a play past the checkpoint clock; plays up to the
  clock that have not arrived are missing, so substitutions are late, and the network reads
  the clock step at the checkpoint minute.
- stale (minutes 6, 18, 30, 42): the real moment the clock passes the checkpoint; the reader
  has what has arrived and believes the clock is at its newest play (b minutes, earlier than
  the checkpoint). It reads a clock step placed at b (the network reads at any clock): its
  sequence is the clock steps at every third minute before b, then one at b.
Every version scores the FINAL total of the same 27,515 player-games (the rows of
ingame_predictions.parquet) at the seven checkpoints: what the reader has so far (its own
points, rebounds, assists, threes and floor minutes from the plays it has) plus the network's
rest-of-game quantiles. The roster is the stored one (who appears in the game), as in 2a and
as in the stored scores; the per-player statics (pre-game forecasts, home, started) are the
stored ones. "Miss" below is the average gap from the 50% quantile (the network has no mean).

Expected (written 2026-12-16, before the first scored run; the plan's step-2b expectation
with the numbers of 2a in hand). cut: equal to stored (within 0.1% on every target and
checkpoint; most player-games' step inputs identical, a few differ where the last possession
of a clock is classed differently). late: the quarter-end checkpoints (12, 24, 36) within 0.2%
of stored; at minutes 6, 18, 30 and 42 0.3% to 1% worse on miss through 30 (minutes and
points alike), 1% to 2% at 42. stale: 1% to 2.5% worse through minute 30 and 5% to 12% worse
at 42, a little more than the trees on minutes (it reads the lineup at every possession).
Against the trees: the network's lead on minutes at 30 and 36 (about 1% to 1.7% for the seed
mean, in catalog H7) does not survive live inputs at 30, and I expect the lead to shrink by
more than the trees lose. One stated doubt: the network already reads at any clock (it was fit
with a step every three minutes and at every possession), so its stale loss could be below
the trees' rather than above. This gates nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SEASON = 2025
SEED = 42
MODELS = ["gru_s42", "gru_s43", "gru_s44"]
VERSIONS = ["cut", "late", "stale"]
CPS = [6, 12, 18, 24, 30, 36, 42]
MID_QUARTER = [6, 18, 30, 42]
KEYS = ["espn_game_id", "espn_player_id"]
TARGETS = ["minutes", "pts", "reb", "ast", "fg3m"]
OUT = "data/ingame_live"

_STORED: dict = {}


def _here() -> None:
    d = str(Path(__file__).resolve().parent)
    if d not in sys.path:
        sys.path.insert(0, d)


# ---------------------------------------------------------------------------------------
# One game as a live reader would have the possession steps


def reader_steps(gid, visible, box0, players, marks, plays_cols):
    """Possession steps of one game from the visible plays only.

    Returns (x (P, T, 48) float16 up to and including the last clock step, so_far (P, 5)) or
    None if the reader has nothing to go on. marks: game minutes of the clock steps, increasing;
    the last one is the read."""
    from nbaprops import lineups, possessions, possseq
    from nbaprops.livegame import MARK

    if len(visible) < 2:
        return None
    last = visible.iloc[[-1]].copy()
    for c in ("player_id", "assist_id", "block_id", "steal_id", "sub_out_id"):
        last[c] = None
    last["category"], last["type"], last["score_value"] = MARK, MARK, 0
    last["home"] = pd.array([pd.NA], dtype="boolean")
    both = pd.concat([visible.astype({"category": object, "type": object}), last])
    both = both.reset_index(drop=True)
    stint_of, rows = lineups.game_stints(gid, both, box0)
    stints = pd.DataFrame(rows, columns=lineups.STINT_COLUMNS)
    if stints.empty:
        return None
    plays = visible.reset_index(drop=True).copy()
    plays["stint"] = stint_of[:-1]
    poss, ev, _ = possessions.build(plays, stints)
    if poss.empty:
        return None
    poss = poss.sort_values("possession").reset_index(drop=True)
    per = int(plays.period.iloc[-1])
    done = bool((plays.category.astype(str).eq("period_end") & (plays.period == per)).any())
    end_last = str(poss.ending.iloc[-1])
    if not done and end_last == "end_period":
        # finish() closed the possession in progress because the plays stop: hold it open
        poss.loc[poss.index[-1], "end_seconds"] = possessions.period_stop(per)
    elif end_last != "end_period" and not done:
        # the last possession ended and the next has begun but nobody has acted in it yet:
        # the other side has the ball since the last one ended (a possession with no action
        # is dropped by the builder, the stored sequence has it from the first action later)
        a = poss.iloc[-1]
        extra = {c: a[c] for c in ("period", "start_stint")}
        extra |= {"possession": int(a.possession) + 1, "start_seconds": float(a.end_seconds),
                  "end_seconds": possessions.period_stop(int(a.period)),
                  "offense_home": not bool(a.offense_home), "ending": "other"}  # fmt: skip
        poss = pd.concat([poss, pd.DataFrame([extra])], ignore_index=True)
    res = possseq.build_game(poss, ev, stints, players, marks)
    k = int(res["clk"][-1])
    x = res["x"][: k + 1].transpose(1, 0, 2).astype(np.float16)
    return x, res["so_far"][k]


def one_game(job):
    _here()
    from ingame_live_inputs import publish_times

    from nbaprops.ingame import CHECKPOINT_MINUTES, PERIOD_SECONDS
    from nbaprops.possseq import CLOCK_MINUTES

    gid, g, box, players, srows, xpath, delays, seed = job
    g = g.reset_index(drop=True)
    box0 = box.assign(minutes=0)
    rng = np.random.default_rng([seed, int(gid)])
    pub, base = publish_times(g, delays, rng)
    per, gs = g.period.to_numpy(), g.game_seconds.to_numpy(float)
    is_sub = (g.category.astype(str) == "substitution").to_numpy()
    if "x" not in _STORED:
        _STORED["x"] = np.load(xpath, mmap_mode="r")
    sx = _STORED["x"]
    out = []

    def keep(version, c, believed, visible, marks):
        r = reader_steps(gid, visible, box0, players, marks, None)
        if r is None:
            return
        x, so = r
        exact = np.full(len(players), np.nan)
        maxdiff = np.full(len(players), np.nan)
        if version == "cut":
            exact = np.zeros(len(players))
            maxdiff = np.zeros(len(players))
            for i, (o, ck) in enumerate(zip(srows["offset"], srows[f"clk{c}"], strict=True)):
                s = np.asarray(sx[o : o + ck + 1])
                if s.shape == x[i].shape:
                    d = np.abs(s.astype(np.float32) - x[i].astype(np.float32))
                    exact[i] = float(d.max() == 0)
                    maxdiff[i] = float(d.max())
                else:
                    exact[i], maxdiff[i] = 0.0, np.inf
        out.append((version, c, believed, x, so, exact, maxdiff))

    for c in CHECKPOINT_MINUTES:
        cut = c * 60.0
        upto = (per <= int(np.ceil(cut / PERIOD_SECONDS))) & (gs <= cut)
        grid = [m for m in CLOCK_MINUTES if m <= c]
        keep("cut", c, float(c), g[upto], grid)
        later = ~upto & ~is_sub & np.isfinite(pub)
        if later.any():
            moment = pub[later].min()
            keep("late", c, float(c), g[upto & (pub <= moment)], grid)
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
                        marks = [m for m in CLOCK_MINUTES if m < b] + [b]
                        keep("stale", c, b, g[here], marks)
    return gid, players.espn_player_id.astype(str).to_numpy(), out


# ---------------------------------------------------------------------------------------
# Setup


def setup(tidy: Path, games_limit: int = 0):
    """Plays, boxes, the stored sequences' rows and the validation rows of 2024-25."""
    from nbaprops import possnet
    from nbaprops import possseq as ps

    ss = ps.load_season(tidy, SEASON, mmap=True)
    rows = possnet.validation_rows(tidy, ss)
    ids = sorted(set(rows.espn_game_id))
    if games_limit:
        ids = pd.Series(ids).sample(games_limit, random_state=SEED).tolist()
    f = [("espn_game_id", "in", ids)]
    plays = pd.read_parquet(tidy / "plays.parquet", filters=f)
    box = pd.read_parquet(tidy / "box_scores.parquet", filters=f)
    plays["espn_game_id"] = plays.espn_game_id.astype(str)
    box["espn_game_id"] = box.espn_game_id.astype(str)
    return ss, rows[rows.espn_game_id.isin(ids)].reset_index(drop=True), plays, box, ids


def make_jobs(ss, rows, plays, box, ids, delays, seed, tidy):
    ix = ss.index.assign(
        espn_game_id=ss.index.espn_game_id.astype(str),
        espn_player_id=ss.index.espn_player_id.astype(str),
        pos=np.arange(len(ss.index)),
    )
    ix = ix.merge(rows[KEYS], on=KEYS, how="inner")
    by_play = dict(tuple(plays.groupby("espn_game_id", observed=True, sort=False)))
    by_box = dict(tuple(box.groupby("espn_game_id", sort=False)))
    xpath = str(tidy / "possseq" / str(SEASON) / "X.npy")
    jobs = []
    for gid, gi in ix.groupby("espn_game_id", sort=True):
        if gid not in by_play or gid not in by_box:
            continue
        gi = gi.sort_values(["home", "espn_player_id"], ascending=[False, True])
        players = gi[["espn_player_id", "home"]].reset_index(drop=True)
        srows = gi[["offset", *[f"clk{c}" for c in CPS]]].reset_index(drop=True)
        jobs.append((gid, by_play[gid], by_box[gid], players, srows, xpath, delays, seed))
    return jobs, ix


# ---------------------------------------------------------------------------------------
# Check: the rebuild against the stored steps


def check(tidy: Path, n_games: int, workers: int) -> None:
    ss, rows, plays, box, ids = setup(tidy, n_games)
    delays = json.loads((Path(OUT) / "delays.json").read_text())
    jobs, _ = make_jobs(ss, rows, plays, box, ids, delays, SEED, tidy)
    t0 = time.time()
    with Pool(workers) as pool:
        parts = pool.map(one_game, jobs, chunksize=2)
    tab = []
    for _gid, _pl, out in parts:
        for version, c, _believed, x, _so, exact, maxdiff in out:
            tab.append(
                pd.DataFrame(
                    {
                        "version": version,
                        "cp": c,
                        "exact": exact,
                        "maxdiff": maxdiff,
                        "n_steps": x.shape[1],
                    }
                )
            )
    t = pd.concat(tab)
    c = t[t.version == "cut"]
    print(f"{len(jobs)} games, {time.time() - t0:.0f} s")
    print("cut: share of player-games whose steps equal the stored ones, by checkpoint")
    print(c.groupby("cp").exact.mean().round(4).to_string())
    print("cut: share with max abs difference under 0.01 (float16 noise)")
    print(c.assign(ok=c.maxdiff < 0.01).groupby("cp").ok.mean().round(4).to_string())
    print(t.groupby(["version", "cp"]).n_steps.mean().round(1).unstack(0).to_string())


# ---------------------------------------------------------------------------------------
# Build: sequences -> network -> rest quantiles


def infer(nets, results):
    """Rest quantiles (n, 5, 19) of each fitted model at the last step of each sequence."""
    import torch

    from nbaprops import possnet

    xs, lens, stat = [], [], []
    for x, s in results:
        xs.append(x.reshape(-1, x.shape[-1]))
        lens.append(np.full(x.shape[0], x.shape[1]))
        stat.append(s)
    lens = np.concatenate(lens)
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    out = {}
    for name, (net, norm, device) in nets.items():
        X = torch.from_numpy(np.concatenate(xs)).to(device)
        pool = possnet.Pool(
            X, torch.zeros(1, 5, device=device).expand(len(X), 5),
            torch.from_numpy(np.concatenate(stat).astype(np.float32)).to(device),
            torch.from_numpy(off).to(device), torch.from_numpy(lens).to(device),
            np.zeros(len(lens)), np.arange(len(lens)),
        )  # fmt: skip
        ids = torch.arange(len(lens), device=device)
        steps = (lens - 1)[:, None]
        q = possnet.predict_rest(net, pool, ids, steps, norm)
        out[name] = q[:, 0]
        del X, pool
    return out


def build(tidy: Path, out_dir: Path, sample: int, workers: int, seed: int, models: list[str]):
    from nbaprops import possnet
    from nbaprops.torchmodel import pick_device

    ss, rows, plays, box, ids = setup(tidy, sample)
    delays = json.loads((out_dir / "delays.json").read_text())
    jobs, ix = make_jobs(ss, rows, plays, box, ids, delays, seed, tidy)
    statics = ss.S
    nets = {}
    for m in models:
        device = pick_device("auto")
        net, norm, _ = possnet.load_net(tidy, m, device)
        net.eval()
        nets[m] = (net, norm, device)
    print(f"{len(jobs)} games, models {models}, device {next(iter(nets.values()))[2]}",
          flush=True)  # fmt: skip
    meta, chunk_res, q_parts = [], [], {m: [] for m in models}
    pos_of = ix.set_index(KEYS).pos
    steps_in_chunk = 0
    t0 = time.time()

    def flush():
        nonlocal chunk_res, steps_in_chunk
        if not chunk_res:
            return
        q = infer(nets, chunk_res)
        for m in models:
            q_parts[m].append(q[m])
        chunk_res, steps_in_chunk = [], 0

    done = 0
    with Pool(workers) as pool:
        for gid, pl, out in pool.imap_unordered(one_game, jobs, chunksize=2):
            n = len(pl)
            st = statics[pos_of.reindex(pd.MultiIndex.from_arrays([[gid] * n, pl])).to_numpy(int)]
            for version, c, believed, x, so, exact, maxdiff in out:
                meta.append(pd.DataFrame({
                    "espn_game_id": gid, "espn_player_id": pl,
                    "version": version, "cp": c, "believed": believed,
                    **{f"so_{t}": so[:, j] for j, t in enumerate(TARGETS)},
                    "exact": exact, "maxdiff": maxdiff, "n_steps": x.shape[1],
                }))  # fmt: skip
                chunk_res.append((x, st))
                steps_in_chunk += x.size // x.shape[-1]
            done += 1
            if steps_in_chunk > 6_000_000:
                flush()
            if done % 100 == 0:
                print(f"  {done} games, {time.time() - t0:.0f} s", flush=True)
    flush()
    df = pd.concat(meta, ignore_index=True)
    name = f"poss_live_rows_s{seed}" + ("_sample" if sample else "")
    df.to_parquet(out_dir / f"{name}.parquet", index=False)
    for m in models:
        np.save(out_dir / f"{name}_{m}_rest_q.npy", np.concatenate(q_parts[m]))
    print(f"{len(jobs)} games, {len(df):,} rows, {time.time() - t0:.0f} s -> {name}")


# ---------------------------------------------------------------------------------------
# Score


def score(tidy: Path, out_dir: Path, seed: int, models: list[str]) -> None:
    from nbaprops import ingamemodel as im
    from nbaprops import possnet
    from nbaprops import possseq as ps

    ss = ps.load_season(tidy, SEASON, mmap=True)
    rows = possnet.validation_rows(tidy, ss)
    pos = rows.pos.to_numpy(int)
    steps = possnet.read_steps(ss, possnet.READ_MINUTES)[pos]
    so_st = possnet.so_far_at(ss, pos, steps)
    actual = rows[ps.FINAL_COLUMNS].to_numpy(float)
    live = pd.read_parquet(out_dir / f"poss_live_rows_s{seed}.parquet")
    keyed = rows[KEYS].assign(i=np.arange(len(rows)))
    tables = []
    for m in models:
        rq_st = np.load(tidy / "possnet" / m / "rest_q.npy")  # (n, 15, 5, 19)
        rq_live = np.load(out_dir / f"poss_live_rows_s{seed}_{m}_rest_q.npy")
        for t_i, t in enumerate(TARGETS):
            integer = t != "minutes"
            for c in CPS:
                r = possnet.READ_MINUTES.index(c)
                q = so_st[:, r, t_i][:, None] + rq_st[:, r, t_i, :]
                tables.append(one_score(im, "stored", m, t, c, actual[:, t_i], q, integer))
            for v in VERSIONS:
                for c in CPS:
                    sel = (live.version == v) & (live.cp == c)
                    if not sel.any():
                        continue  # stale has minutes 6, 18, 30, 42 only
                    d = live[sel].reset_index(drop=True).merge(keyed, on=KEYS, how="left")
                    i = d.i.to_numpy(int)
                    q = d[f"so_{t}"].to_numpy(float)[:, None] + rq_live[sel.to_numpy()][:, t_i, :]
                    tables.append(one_score(im, v, m, t, c, actual[i, t_i], q, integer))
    s = pd.concat(tables, ignore_index=True)
    s.to_csv(out_dir / f"poss_live_scores_s{seed}.csv", index=False)
    report(s, out_dir, seed, live)


def one_score(im, version, model, target, c, actual, q, integer) -> pd.DataFrame:
    # float32 for the final and the quantiles alike, as possnet.build_predictions stores them:
    # a player whose night is over has low rest quantiles of exactly 0, so his final EQUALS
    # the low quantiles, and with the final in float64 and the quantiles in float32 that tie
    # was broken by rounding noise (the minutes range share at 36 and 42 came out 3 to 13
    # points low; review of 2026-12-16). Miss and pinball do not move (8th decimal).
    actual = np.asarray(actual, np.float32).astype(float)
    q = np.sort(np.asarray(q, np.float32).astype(float), axis=1)
    mid = q[:, im.QUANTILES.index(0.5)]
    return pd.DataFrame([{"version": version, "model": model, "target": target, "checkpoint": c}
                         | im.score_rows(actual, mid, q, integer)])  # fmt: skip


def pct(a, b):
    return (a / b - 1) * 100


def report(s: pd.DataFrame, out_dir: Path, seed: int, live: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    seedmean = (
        s.groupby(["version", "target", "checkpoint"])[["n", "median_miss", "pinball",
                                                          "cover80_random"]].mean().reset_index()
    )  # fmt: skip
    seedmean["model"] = "seed_mean"
    s = pd.concat([s, seedmean], ignore_index=True)
    trees = pd.read_csv(out_dir / "live_scores_s42.csv")
    s.to_csv(out_dir / f"poss_live_scores_with_mean_s{seed}.csv", index=False)
    for model in ["gru_s42", "seed_mean"]:
        g = s[s.model == model]
        for metric in ["median_miss", "pinball"]:
            t = g.pivot_table(index=["target", "checkpoint"], columns="version", values=metric)
            t = t[["stored", "cut", "late", "stale"]]
            tt = trees.pivot_table(index=["target", "checkpoint"], columns="version",
                                   values=metric)[["stored", "cut", "late", "stale"]]  # fmt: skip
            both = (
                t.round(3).join(pct(t[["cut", "late", "stale"]], t[["stored"]].values)
                                .round(2).add_suffix(" %"))
                .join(pct(tt[["cut", "late", "stale"]], tt[["stored"]].values)
                      .round(2).add_suffix(" trees %"))
            )  # fmt: skip
            print(
                f"\n{model}: {metric} of the final total, % against stored (positive is "
                "worse), network then trees (step 2a):"
            )
            print(both.to_string())
    print("\nnetwork (seed mean) against the trees, same version, % (negative = network ahead):")
    g = s[s.model == "seed_mean"]
    for metric in ["median_miss", "pinball"]:
        a = g.pivot_table(index=["target", "checkpoint"], columns="version", values=metric)
        b = trees.pivot_table(index=["target", "checkpoint"], columns="version", values=metric)
        print(f"{metric}:")
        print(pct(a[["stored", "cut", "late", "stale"]], b[["stored", "cut", "late", "stale"]])
              .round(2).to_string())  # fmt: skip
    print("\ncover80_random, network seed mean:")
    print(g.pivot_table(index=["target", "checkpoint"], columns="version",
                        values="cover80_random")[["stored", "cut", "late", "stale"]]
          .round(3).to_string())  # fmt: skip
    ex = live[live.version == "cut"]
    print("\ncut: share of player-games with steps identical to stored, by checkpoint")
    print(ex.groupby("cp").exact.mean().round(4).to_string())
    print("rows per version and checkpoint:")
    print(live.groupby(["version", "cp"]).size().unstack(0).to_string())


# ---------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--check-games", type=int, default=0)
    p.add_argument("--build", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--sample-games", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--models", default=",".join(MODELS))
    args = p.parse_args(argv)
    tidy, out_dir = Path(args.tidy_dir), Path(args.out_dir)
    models = args.models.split(",")
    if args.check_games:
        check(tidy, args.check_games, args.workers)
    if args.build:
        build(tidy, out_dir, args.sample_games, args.workers, args.seed, models)
    if args.score:
        score(tidy, out_dir, args.seed, models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
