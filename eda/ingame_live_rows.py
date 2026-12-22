"""Live rows against rows from the finished game, on the captured live games (plan_ingame_live.md,
step 6, build step 1; nbaprops.ingamelive).

    uv run --group model python eda/ingame_live_rows.py --workers 4

For every captured game (data/mini/raw/espn_live, 2026-27 games: INPUTS only, no forecast and no
score is made or compared with what a player did) and every third game minute (3, 6, ..., 45, then
48, 51, ... through the game's last clock), take the live snapshot whose newest play is nearest
that clock (within two minutes), and, separately, the first snapshot that shows each period's end.
Build the read from that snapshot (nbaprops.ingamelive.read_frames: the trees' row and the GRU's
steps for every player in its box) and build it again from the FINISHED game's plays (the final
snapshot) cut at the same feed clock, every play up to it present, with the finished box score
(minutes blanked, its did_not_play flag not used). Differences are the live feed's: plays that had
not arrived, a changed play, a box score that lagged. The pre-game inputs are a constant stand-in
(the same for both sides of a comparison; only the row kind depends on them).

Reported by clock mark: share of player rows with points, rebounds, assists and threes so far
equal; minutes so far within 0.05 and the mean absolute gap; the on-floor flag equal; reads with
all players' flags equal (all ten right); player rows whose whole tree row is identical;
share of GRU step sequences identical and the largest difference; the "appeared" flag equal; and
the so-far counts against the snapshot's OWN box score at the same moment. Against the
after-the-game lineups of the whole game (livegame --check's measure) there are two columns:
all_ten_vs_full reads the models' on_floor flag (the checkpoint rule, which leaves out a
substitution stamped at the feed clock's own second) and all_ten_feed_vs_full reads
on_floor_feed (the lineup after every play in the snapshot).

The reads are not a fair sample of a game: the marks at 12, 24 and 36 and the period-end reads
sit in the breaks, where the lineup is settled, so the pooled lineup shares run higher than over
every live snapshot (3,730 snapshots, reviewed 2026-12-19: 66.4% by on_floor, 81.2% by
on_floor_feed, so-far counts equal the snapshot's own box in 98.9% of player rows).

Expected (written 2026-12-19, before the first run; gates nothing): so-far counts equal the
snapshot's box score in 99% or more of player rows; rows at quarter breaks identical to the
finished-game rows; all ten right in about 81% of reads (catalog Part T).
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

MARKS = list(range(3, 46, 3))
MAX_GAP = 2.0  # game minutes between a mark and the nearest snapshot's feed clock
STATS = ["pts", "reb", "ast", "fg3m"]
ROW_COLS = ["pts", "reb", "oreb", "dreb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov",
            "stl", "blk", "pf", "margin", "on_floor", "started", "last_min", "last_pts",
            "last_reb", "last_ast", "last_fg3m", "last_fga", "last_fta", "last_tov",
            "last_pf"]  # fmt: skip
STAND_IN = {"pred_minutes": 20.0, "pred_pts": 9.0, "pred_reb": 3.5, "pred_ast": 2.5,
            "pred_fg3m": 1.0}  # fmt: skip


def stand_in(box: pd.DataFrame) -> pd.DataFrame:
    ids = box.espn_player_id.astype(str).unique()
    return pd.DataFrame({"espn_player_id": ids, **{k: [v] * len(ids) for k, v in STAND_IN.items()}})


def one_game(job):
    from nbaprops.ingamelive import read_frames
    from nbaprops.livegame import box_frame, plays_frame, truth_at
    from nbaprops.tidy import parse_summary

    gid, shots = job
    finals = [p for _, t, p in shots if t == "final"]
    if not finals:
        return []
    final = json.loads(Path(finals[-1]).read_bytes())
    fp, fb, game = plays_frame(final), box_frame(final), parse_summary(final)[0]
    pre = stand_in(fb)
    from nbaprops import lineups

    _, st_rows = lineups.game_stints(
        gid, fp, fb
    )  # the after-the-game lineups (as livegame --check)
    full_stints = pd.DataFrame(st_rows, columns=lineups.STINT_COLUMNS)
    live = []
    for fetched_at, tag, path in shots:
        if tag != "live":
            continue
        body = json.loads(Path(path).read_bytes())
        pf = plays_frame(body)
        if len(pf) < 2:
            continue
        last = pf.iloc[-1]
        live.append({"path": path, "fetched_at": fetched_at, "period": int(last.period),
                     "gs": float(last.game_seconds), "clock": float(last.game_seconds) / 60,
                     "ends": str(last.category) == "period_end"})  # fmt: skip
    if not live:
        return []
    lv = pd.DataFrame(live)
    last_clock = float(fp.game_seconds.max()) / 60
    marks = MARKS + [m for m in range(48, int(last_clock) + 1, 3)]
    picks = []  # (label, mark, row)
    for m in marks:
        i = (lv.clock - m).abs().idxmin()
        if abs(lv.clock[i] - m) <= MAX_GAP:
            picks.append(("mark", m, lv.loc[i]))
    for per, grp in lv[lv.ends].groupby("period"):
        picks.append(("break", per, grp.iloc[0]))
    out = []
    cache = {}
    for kind, tag, r in picks:
        if r.path not in cache:
            cache[r.path] = json.loads(Path(r.path).read_bytes())
        body = cache[r.path]
        sp, sb, sg = plays_frame(body), box_frame(body), parse_summary(body)[0]
        t0 = time.time()
        a = read_frames(gid, sp, sb, sg, pre)
        t_live = time.time() - t0
        b = read_frames(gid, fp, fb, game, pre, upto=(int(r.period), float(r.gs)),
                        use_box_flags=False)  # fmt: skip
        if a is None or b is None:
            out.append({"game": gid, "kind": kind, "tag": tag, "clock": r.clock,
                        "fetched_at": r.fetched_at, "read_live": a is not None,
                        "read_final": b is not None, "players": pd.DataFrame()})  # fmt: skip
            continue
        truth = truth_at(full_stints, int(r.period), float(r.gs))
        floor = a.rows[a.rows.on_floor]
        right = None
        if truth is not None:
            right = len(set(floor[floor.home].espn_player_id) & set(map(str, truth[0]))) + len(
                set(floor[~floor.home].espn_player_id) & set(map(str, truth[1]))
            )
        right_feed = None
        if truth is not None:
            ff = a.rows[a.rows.on_floor_feed]
            right_feed = len(set(ff[ff.home].espn_player_id) & set(map(str, truth[0]))) + len(
                set(ff[~ff.home].espn_player_id) & set(map(str, truth[1]))
            )
        out.append({"game": gid, "kind": kind, "tag": tag, "clock": r.clock, "right10": right,
                    "right10_feed": right_feed,
                    "fetched_at": r.fetched_at, "period": a.period, "read_live": True,
                    "read_final": True, "seconds": t_live,
                    "players": compare(a, b, sb)})  # fmt: skip
    return out


def compare(a, b, live_box: pd.DataFrame) -> pd.DataFrame:
    ra = a.rows.set_index("espn_player_id")
    rb = b.rows.set_index("espn_player_id")
    ids = ra.index.intersection(rb.index)
    pos_a = {p: i for i, p in enumerate(a.rows.espn_player_id)}
    pos_b = {p: i for i, p in enumerate(b.rows.espn_player_id)}
    lb = live_box.assign(espn_player_id=live_box.espn_player_id.astype(str)).set_index(
        "espn_player_id"
    )
    out = []
    for p in ids:
        x, y = ra.loc[p], rb.loc[p]
        row = {"espn_player_id": p, "home": bool(x.home), "only_live": False}
        for s in STATS:
            row[f"eq_{s}"] = int(x[s]) == int(y[s])
            row[f"box_eq_{s}"] = int(x[s]) == int(np.nan_to_num(lb.loc[p, s]) if p in lb.index
                                                 else 0)  # fmt: skip
        row["min_gap"] = abs(float(x["min"]) - float(y["min"]))
        row["on_floor_eq"] = bool(x.on_floor) == bool(y.on_floor)
        row["appeared_eq"] = bool(x.appeared) == bool(y.appeared)
        row["row_identical"] = bool(
            all(float(x[c]) == float(y[c]) for c in ROW_COLS) and row["min_gap"] <= 0.05
        )
        row["steps_shape_eq"] = np.nan
        row["steps_maxdiff"] = np.nan
        if a.steps is not None and b.steps is not None:
            sa, sb_ = a.steps[pos_a[p]].astype(np.float32), b.steps[pos_b[p]].astype(np.float32)
            row["steps_shape_eq"] = float(sa.shape == sb_.shape)
            if sa.shape == sb_.shape:
                row["steps_maxdiff"] = float(np.abs(sa - sb_).max())
        out.append(row)
    d = pd.DataFrame(out)
    d["only_live_n"] = len(set(ra.index) - set(rb.index))
    d["only_final_n"] = len(set(rb.index) - set(ra.index))
    return d


def summarise(reads: list[dict], by: str) -> pd.DataFrame:
    rows = []
    for key, _grp in pd.DataFrame(
        [{k: v for k, v in r.items() if k != "players"} for r in reads]
    ).groupby(by):
        sel = [r for r in reads if r[by] == key and len(r["players"])]
        if not sel:
            continue
        pl = pd.concat([r["players"].assign(read=i) for i, r in enumerate(sel)])
        row = {by: key, "reads": len(sel), "player_rows": len(pl)}
        for s in STATS:
            row[f"eq_{s}"] = pl[f"eq_{s}"].mean()
        row["eq_all4"] = pl[[f"eq_{s}" for s in STATS]].all(axis=1).mean()
        row["min_within_0.05"] = (pl.min_gap <= 0.05).mean()
        row["min_gap_mean"] = pl.min_gap.mean()
        row["on_floor_eq"] = pl.on_floor_eq.mean()
        row["all_ten_right"] = pl.groupby("read").on_floor_eq.all().mean()
        rt = pd.Series([r["right10"] for r in sel if r.get("right10") is not None], dtype=float)
        row["all_ten_vs_full"] = (rt == 10).mean() if len(rt) else np.nan
        row["right_of_ten"] = rt.mean() if len(rt) else np.nan
        rf = pd.Series(
            [r["right10_feed"] for r in sel if r.get("right10_feed") is not None], dtype=float
        )
        row["all_ten_feed_vs_full"] = (rf == 10).mean() if len(rf) else np.nan
        row["right_of_ten_feed"] = rf.mean() if len(rf) else np.nan
        row["appeared_eq"] = pl.appeared_eq.mean()
        row["row_identical"] = pl.row_identical.mean()
        se = pl.steps_shape_eq.dropna()
        sd = pl.steps_maxdiff.dropna()
        row["steps_shape_eq"] = se.mean() if len(se) else np.nan
        row["steps_identical"] = (pl.steps_maxdiff.fillna(1.0) == 0).sum() / max(len(se), 1)
        row["steps_maxdiff"] = sd.max() if len(sd) else np.nan  # same-shape pairs only
        row["box_eq_all4"] = pl[[f"box_eq_{s}" for s in STATS]].all(axis=1).mean()
        for s in STATS:
            row[f"box_eq_{s}"] = pl[f"box_eq_{s}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default="data/mini")
    p.add_argument("--out-dir", default="data/ingame_shadow")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--games", type=int, default=0, help="first N captured games (0 = all)")
    args = p.parse_args(argv)
    from nbaprops.livegame import captured

    shots = captured(Path(args.data_dir))
    jobs = [(g, v) for g, v in sorted(shots.items()) if any(t == "final" for _, t, _ in v)]
    if args.games:
        jobs = jobs[: args.games]
    t0 = time.time()
    with Pool(args.workers) as pool:
        parts = pool.map(one_game, jobs, chunksize=1)
    reads = [r for part in parts for r in part]
    print(f"{len(jobs)} games, {len(reads)} reads, {time.time() - t0:.0f} s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    miss = [r for r in reads if not (r["read_live"] and r["read_final"])]
    print(f"reads where one side returned nothing: {len(miss)}")
    marks = [r for r in reads if r["kind"] == "mark"]
    breaks = [r for r in reads if r["kind"] == "break"]
    tm = summarise(marks, "tag").round(4)
    tb = summarise(breaks, "tag").round(4)
    allr = summarise([{**r, "all": "all"} for r in reads], "all").round(4)
    print("\nby clock mark (game minutes; the nearest snapshot within 2 minutes):")
    print(tm.to_string(index=False))
    print("\nfirst snapshot showing each period's end, by period:")
    print(tb.to_string(index=False))
    print("\nall reads:")
    print(allr.to_string(index=False))
    tm.to_csv(out / "rowcheck_by_mark.csv", index=False)
    tb.to_csv(out / "rowcheck_by_break.csv", index=False)
    secs = pd.Series([r["seconds"] for r in reads if "seconds" in r])
    print(
        f"\nseconds to build one live read (rows and steps), {len(secs)} reads: "
        f"median {secs.median():.2f}, 90th {secs.quantile(0.9):.2f}, max {secs.max():.2f}"
    )
    n_live = sum(r["players"].only_live_n.iloc[0] for r in reads if len(r["players"]))
    n_final = sum(r["players"].only_final_n.iloc[0] for r in reads if len(r["players"]))
    print(f"players only in the live box: {n_live}, only in the final box: {n_final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
