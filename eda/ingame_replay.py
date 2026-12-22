"""Replay the stored live snapshots as if live and time one forecast pass (plan_ingame_live.md,
step 6, build step 2; nbaprops.ingameforecast).

    uv run --group model --group torch python eda/ingame_replay.py run --models all --tag all
    uv run --group model python eda/ingame_replay.py run --models trees,trees_refit --tag trees
    uv run --group model python eda/ingame_replay.py describe --tag all

No request of any kind: the snapshots are the files nbaprops.livegame stored on the Mini and
pulled to data/mini (37 games of 2026-27, 2026-12-05 to 2026-12-12). NO SCORE: a forecast is
never compared with what a player finally did. Only snapshots tagged "live" are read (never a
game's "final" summary), so nothing here can see an outcome.

`run`: walks the snapshots in fetch-time order. --align relative (default) puts every chosen game
on its own first snapshot, so N games are on at once (a full slate; padded with other nights'
games); --align night keeps real time and takes one night's games. A pass happens each
--step seconds (default 60) of replay time; it reads the newest snapshot at or before that time
for each game whose newest snapshot is new, builds the rows and steps (nbaprops.ingamelive), and
makes every model's forecast (nbaprops.ingameforecast.forecast_reads). The pre-game inputs are
NOT real daily forecasts for most games (the laptop holds archived forecasts from 2026-12-12
only); see `pregame_for`: each row says where its inputs came from (pre_source). Stand-ins are
for exercising the code and timing it, never for judging a forecast.

Start-up, load and per-pass seconds, and the process's peak memory, are written to the timing
json beside the forecasts; wrap the command in /usr/bin/time -l for the OS figure.

`describe`: counts and shapes of the stored forecasts without any outcome: rows by kind, share
past 42 or in overtime, how a few players' median final moves through the game, how far the
models' medians sit from each other by part of the game, empty or inverted ranges, NaN,
forecasts below the count so far.

Expected (written 2026-12-19, before the first run; gates nothing): a 10-game pass under 15 s
including start-up and under 2 GB for the trees and step trees; the GRUs add a few seconds; a
one-minute cadence holds; one long-running process is better than one process per pass (start-up
is imports, model loads and torch, several seconds). No empty or inverted range, no NaN, no final
below its count so far.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

T_START = time.time()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("data/ingame_shadow")
MINI = Path("data/mini")
ARCHIVE = MINI / "site_build" / "archive"
TIDY = Path("data/tidy_long")


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


# ---------------------------------------------------------------------------------------
# Pre-game inputs for the replay


def archive_forecasts() -> list[dict]:
    """Archived daily forecasts on the laptop, oldest first: as_of, run time, table."""
    out = []
    for p in sorted(ARCHIVE.glob("forecast_????-??-??.parquet")):
        info = json.loads(
            (
                ARCHIVE / p.name.replace("forecast_", "forecast_info_").replace(".parquet", ".json")
            ).read_text()
        )
        f = pd.read_parquet(p)
        f["espn_player_id"] = f.espn_player_id.astype(str)
        f["espn_game_id"] = f.espn_game_id.astype(str)
        out.append({"as_of": info["as_of"], "run_at": pd.Timestamp(info["run_at_utc"]), "table": f})
    return out


def last_walkforward() -> pd.DataFrame:
    """Each player's last 2024-25 pre-game prediction (walkforward_ahead.parquet): a stand-in
    for a player who has no archived forecast at all."""
    w = pd.read_parquet(
        TIDY / "walkforward_ahead.parquet",
        columns=[
            "espn_player_id",
            "tip_utc",
            "season",
            "pred_minutes",
            "pred_pts",
            "pred_reb",
            "pred_ast",
            "pred_fg3m",
        ],
    )
    w = w[w.season <= 2025].sort_values("tip_utc").drop_duplicates("espn_player_id", keep="last")
    w["espn_player_id"] = w.espn_player_id.astype(str)
    return w.set_index("espn_player_id")


def pregame_for(gid: str, tip: pd.Timestamp, ids, arch: list[dict], wf: pd.DataFrame):
    """One row per player id with pred_* and where they came from (pre_source, pre_as_of).

    1. daily_forecast: the player's row for THIS game in the most recent archived forecast whose
       run time is before the tip (the real input, for games from 2026-12-12 on).
    2. standin_archive: his row in the earliest archived forecast (any game). A stand-in.
    3. standin_walkforward: his last pre-game prediction of 2024-25. A stand-in.
    4. none: no row (read as "no_pregame": counted, not forecast)."""
    from nbaprops.ingameforecast import pregame_from_forecast

    ids = [str(i) for i in ids]
    out = pd.DataFrame({"espn_player_id": ids})
    out["pre_source"], out["pre_as_of"] = "none", ""
    cols = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m"]
    for c in cols:
        out[c] = np.nan
    before = [a for a in arch if a["run_at"] < tip and (a["table"].espn_game_id == gid).any()]
    got = set()
    if before:
        a = before[-1]
        t = a["table"][a["table"].espn_game_id == gid]
        pg = pregame_from_forecast(t).drop_duplicates("espn_player_id").set_index("espn_player_id")
        for i, pid in enumerate(ids):
            if pid in pg.index:
                out.loc[i, cols] = pg.loc[pid, cols].to_numpy(float)
                out.loc[i, ["pre_source", "pre_as_of"]] = ["daily_forecast", a["as_of"]]
                got.add(pid)
    if arch:
        a = arch[0]
        pg = pregame_from_forecast(a["table"]).drop_duplicates("espn_player_id")
        pg = pg.set_index("espn_player_id")
        for i, pid in enumerate(ids):
            if pid not in got and pid in pg.index:
                out.loc[i, cols] = pg.loc[pid, cols].to_numpy(float)
                out.loc[i, ["pre_source", "pre_as_of"]] = ["standin_archive", a["as_of"]]
                got.add(pid)
    for i, pid in enumerate(ids):
        if pid not in got and pid in wf.index:
            out.loc[i, cols] = wf.loc[pid, cols].to_numpy(float)
            out.loc[i, ["pre_source", "pre_as_of"]] = ["standin_walkforward", "2025"]
    return out


# ---------------------------------------------------------------------------------------
# The replay


def load_games(n_games: int, night: str | None) -> dict:
    """{event id: [(fetched_at, path)]} of live snapshots, games with the most snapshots first
    (a night's games if `night`)."""
    from nbaprops.livegame import captured

    cap = captured(MINI)
    out = {}
    for gid, shots in cap.items():
        live = [(pd.Timestamp(f), p) for f, t, p in shots if t == "live"]
        if not live:
            continue
        if night and live[0][0].strftime("%Y-%m-%d") != night:
            continue
        out[gid] = sorted(live)
    order = sorted(out, key=lambda g: -len(out[g]))
    return {g: out[g] for g in order[:n_games]}


def schedule(games: dict, align: str, step: float):
    """(replay times in seconds, {gid: the clock time replay second 0 maps to}). relative: each
    game starts at its own first snapshot; night: real time from the earliest first snapshot."""
    first = {g: s[0][0] for g, s in games.items()}
    zero = min(first.values())
    base = {g: (first[g] if align == "relative" else zero) for g in games}
    t_end = max((s[-1][0] - base[g]).total_seconds() for g, s in games.items())
    return np.arange(0.0, t_end + step, step), base


def run(args) -> int:
    from nbaprops import ingameforecast as fc
    from nbaprops import ingamelive as il
    from nbaprops.tidy import parse_summary

    names = fc.MODEL_NAMES if args.models == "all" else args.models.split(",")
    uses_torch = bool({*fc.GRU_SEEDS, "gru_mean"} & set(names))
    if uses_torch:  # counted in start-up only when a GRU is asked for; trees need no torch
        import torch  # noqa: F401
    t0 = time.time()
    models = fc.load_models(args.model_dir, names, args.device)
    t_models = time.time() - t0
    start_seconds = time.time() - T_START
    games = load_games(args.games, args.night)
    arch, wf = archive_forecasts(), last_walkforward()
    times, base = schedule(games, args.align, args.step)
    times = times[times >= args.from_seconds]
    pre_cache: dict = {}
    seen: dict = {}
    parts, passes = [], []
    n_pass = 0
    for tt in times:
        reads, ids_game = [], []
        t_read0 = time.time()
        for gid, shots in games.items():
            now = base[gid] + pd.Timedelta(seconds=float(tt))
            idx = [i for i, (f, _) in enumerate(shots) if f <= now]
            if not idx or idx[-1] == seen.get(gid, -1):
                continue
            i = idx[-1]
            seen[gid] = i
            body = json.loads(Path(shots[i][1]).read_bytes())
            if gid not in pre_cache:
                game = parse_summary(body)[0]
                from nbaprops.livegame import box_frame

                box = box_frame(body)
                tip = pd.Timestamp(game["tip_utc"])
                pre_cache[gid] = pregame_for(
                    str(game["espn_game_id"]),
                    tip,
                    box.espn_player_id.astype(str).unique(),
                    arch,
                    wf,
                )
            r = il.read_snapshot(
                body,
                pre_cache[gid],
                with_steps=bool({"steptrees", *fc.GRU_SEEDS, "gru_mean"} & set(names)),
            )
            if r is not None:
                reads.append(r)
                ids_game.append((gid, shots[i][0], shots[i][1]))
        tr = time.time() - t_read0
        if not reads:
            continue
        timing: dict = {}
        t1 = time.time()
        f = fc.forecast_reads(reads, models, names, timing)
        t_fc = time.time() - t1
        n_pass += 1
        meta = {r.game_id: (g[1], g[2]) for r, g in zip(reads, ids_game, strict=True)}
        f["fetched_at"] = f.espn_game_id.map({g: v[0] for g, v in meta.items()})
        f["snapshot"] = f.espn_game_id.map({g: Path(v[1]).name for g, v in meta.items()})
        f["pass_no"] = n_pass
        src = pd.concat([pre_cache[r.game_id] for r in reads])
        f = f.merge(
            src[["espn_player_id", "pre_source", "pre_as_of"]].drop_duplicates("espn_player_id"),
            on="espn_player_id",
            how="left",
        )
        parts.append(f)
        passes.append(
            {
                "pass": n_pass,
                "replay_s": float(tt),
                "games": len(reads),
                "players": int(sum(len(r.rows) for r in reads)),
                # read but not forecast (no pre-game row): they are not in the forecast frame
                "no_pregame": int(sum((r.rows.kind == "no_pregame").sum() for r in reads)),
                "read_s": tr,
                "forecast_s": t_fc,
                "total_s": tr + t_fc,
                "peak_gb": peak_gb(),
                **{f"t_{k}": v for k, v in timing.items()},
            }
        )
        if args.max_passes and n_pass >= args.max_passes:
            break
    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / f"replay_{args.tag}.parquet", index=False)
    info = {
        "models": names,
        "device": str(models.device),
        "align": args.align,
        "step": args.step,
        "games": list(games),
        "start_seconds": start_seconds,
        "model_load_seconds": t_models,
        "load_parts": models.seconds,
        "peak_gb_end": peak_gb(),
        "passes": passes,
        "torch_threads": __import__("torch").get_num_threads() if uses_torch else None,
    }
    (OUT / f"replay_{args.tag}_timing.json").write_text(json.dumps(info, default=str))
    p = pd.DataFrame(passes)
    print(
        f"{len(res):,} forecast rows, {n_pass} passes, {len(games)} games; start-up "
        f"{start_seconds:.1f} s (model load {t_models:.1f} s); peak {peak_gb():.2f} GB"
    )
    if len(p):
        print(
            f"player rows read {int(p.players.sum()):,}, of them no_pregame (not forecast) "
            f"{int(p.no_pregame.sum()):,}"
        )
        print(
            p[["games", "players", "read_s", "forecast_s", "total_s"]]
            .describe()
            .round(3)
            .to_string()
        )
        full = p[p.games >= 10]
        print(
            f"passes with 10+ games: {len(full)}; total_s median "
            f"{full.total_s.median() if len(full) else float('nan'):.2f}, max "
            f"{full.total_s.max() if len(full) else float('nan'):.2f}"
        )
    return 0


# ---------------------------------------------------------------------------------------
# Describe (no outcome)


def describe(args) -> int:
    f = pd.read_parquet(OUT / f"replay_{args.tag}.parquet")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    rest = [c for c in f.columns if c.startswith("rest_q")]
    fin = [c for c in f.columns if c.startswith("final_q")]
    key = ["espn_game_id", "espn_player_id"]
    print("rows", len(f), "passes", f.pass_no.nunique(), "games", f.espn_game_id.nunique())
    timing = OUT / f"replay_{args.tag}_timing.json"
    if timing.exists():  # no_pregame rows get no forecast, so only the pass log counts them
        tp = pd.DataFrame(json.loads(timing.read_text())["passes"])
        if "no_pregame" in tp:
            print(
                f"player rows read {int(tp.players.sum()):,}; no_pregame (read, not forecast) "
                f"{int(tp.no_pregame.sum()):,}"
            )
    one = f[(f.model == f.model.iloc[0]) & (f.target == "pts")]
    print("\nrows per pass (one model, one target, i.e. players forecast) by kind:")
    print(
        one.groupby(["pass_no", "kind"])
        .size()
        .unstack(fill_value=0)
        .describe()
        .round(1)
        .to_string()
    )
    print(
        "\nshare of player-reads by kind:", one.kind.value_counts(normalize=True).round(4).to_dict()
    )
    print(
        "pre-game source share of player-reads:",
        one.pre_source.value_counts(normalize=True).round(4).to_dict(),
    )
    print(
        f"share past 42: {one.past_42.mean():.4f}; overtime: {one.overtime.mean():.4f}; "
        f"passes with a read past 42: {one[one.past_42].pass_no.nunique()}"
    )
    print("models:", sorted(f.model.unique()), "targets:", sorted(f.target.unique()))
    # problems
    q = f[rest].to_numpy(float)
    fq = f[fin].to_numpy(float)
    print(f"\nNaN in rest quantiles: {int(np.isnan(q).sum())}; final: {int(np.isnan(fq).sum())}")
    inv_r = int((np.diff(q, axis=1) < -1e-9).any(axis=1).sum())
    inv_f = int((np.diff(fq, axis=1) < -1e-9).any(axis=1).sum())
    print(f"inverted ranges (a quantile below the one before): rest {inv_r}, final {inv_f}")
    empty = q[:, -1] - q[:, 0] <= 0
    print(f"empty ranges (q95 == q05): {int(empty.sum())} of {len(f):,}; by model/target:")
    print(f[empty].groupby(["model", "target"]).size().to_string() if empty.any() else "  none")
    below = fq < f.so_far.to_numpy()[:, None] - 1e-6
    print(f"forecast quantiles below the count so far: {int(below.any(axis=1).sum())}")
    print("negative rest quantiles:", int((q < -1e-9).sum()))
    # medians by part of the game
    f["part"] = pd.cut(
        f.clock,
        [0, 12, 24, 36, 42, 48, 200],
        labels=["Q1", "Q2", "Q3", "Q4 to 42", "42 to 48", "after 48"],
    )
    med = f.pivot_table(
        index=[*key, "pass_no", "target", "part", "clock"], columns="model", values="final_q50"
    ).reset_index()
    nm = [
        m
        for m in ["trees", "trees_refit", "steptrees", "gru_s42", "gru_s43", "gru_s44", "gru_mean"]
        if m in med.columns
    ]
    print("\nmean absolute gap between medians of final (model against trees), by target, part:")
    out = []
    for m in nm:
        if m == "trees":
            continue
        d = (med[m] - med["trees"]).abs()
        out.append(d.groupby([med.target, med.part], observed=True).mean().rename(m))
    print(pd.concat(out, axis=1).round(3).to_string())
    if "gru_s42" in nm:
        print("\nmean absolute gap between the GRU seeds (s42 vs s43, s42 vs s44):")
        g = pd.concat(
            [
                (med.gru_s42 - med.gru_s43)
                .abs()
                .groupby([med.target, med.part], observed=True)
                .mean()
                .rename("s42_s43"),
                (med.gru_s42 - med.gru_s44)
                .abs()
                .groupby([med.target, med.part], observed=True)
                .mean()
                .rename("s42_s44"),
            ],
            axis=1,
        )
        print(g.round(3).to_string())
    # a few players through a game: pts median final by model
    top = one[one.kind == "appeared"].groupby(key).clock.max().sort_values(ascending=False)
    sel = top.head(40).index
    pick = [sel[i] for i in (0, 10, 20, 30)]
    for gid, pid in pick:
        w = f[(f.espn_game_id == gid) & (f.espn_player_id == pid) & (f.target == "pts")]
        w = w.pivot_table(index="clock", columns="model", values="final_q50")
        w = w.iloc[np.linspace(0, len(w) - 1, 10).astype(int)]
        print(f"\nplayer {pid}, game {gid}: points, median final by feed clock (minutes)")
        print(w.round(1).to_string())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", default="all")
    r.add_argument("--tag", default="all")
    r.add_argument("--model-dir", default="data/ingame_shadow_models")
    r.add_argument("--device", default="cpu")
    r.add_argument("--games", type=int, default=12)
    r.add_argument("--night", default=None)
    r.add_argument("--align", choices=["relative", "night"], default="relative")
    r.add_argument("--step", type=float, default=60.0)
    r.add_argument("--max-passes", type=int, default=0)
    r.add_argument(
        "--from-seconds", type=float, default=0.0, help="start this many seconds into the replay"
    )
    d = sub.add_parser("describe")
    d.add_argument("--tag", default="all")
    args = p.parse_args(argv)
    return run(args) if args.cmd == "run" else describe(args)


if __name__ == "__main__":
    sys.exit(main())
