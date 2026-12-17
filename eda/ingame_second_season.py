"""EDA: the in-game models on a second season, 2023-24 beside 2024-25 (catalog T4).

Step 3 of docs/plan_ingame_live.md. Two seasons, the same models, everything fitted on earlier
seasons only:

  main  2024-25: fitted through 2023-24 (the published files in data/tidy_long)
  dev   2023-24: fitted through 2022-23 (nbaprops.ingamemodel --dev, nbaprops.ingameseq --dev,
                 outputs in data/ingame_dev/; the possession GRU is possjoint's dev refit,
                 data/tidy_long/possjoint_work/gru_dev_s42 and gru_dev_s43, fitted on
                 2020-21 to 2022-23 by nbaprops.possjoint devgru; no refit here)

Stages (one at a time; the first needs torch and the laptop's GPU or CPU, inference only):

    uv run --group model --group torch python eda/ingame_second_season.py gru  # GRU reads
    uv run --group model python eda/ingame_second_season.py score  # tables

gru: for the player-games of each season's ingame_predictions file, the possession GRU's
rest-of-game quantiles at the clock steps of the seven checkpoints (possjoint's
gru_rest_at_checkpoints; seeds 42 and 43), saved as final = so far + rest in
data/ingame_dev/poss_gru_<fold>_s<seed>_rest_q.npy, with the key list. For the main fold the
reads are checked against possession_predictions.parquet (the stored H7 reads).
score: the same rows for every model in a season (the rows of that season's ingame_predictions
file that have a possession GRU read), median miss, pinball and share inside 10-90 (randomised,
igm.score_rows) per model, target and checkpoint; the two seasons side by side; each model's
standing against the checkpoint trees in both seasons. Writes
data/ingame_dev/second_season_scores.parquet and second_season_side_by_side.csv, and
data/ingame_dev/poss_gru_pts_both_seasons.parquet (final points quantiles of the possession GRU
seeds, both seasons).

Rows: the rows of ingamemodel (seasons 2 and 3, not game 401838140, players with stint time,
a pre-game prediction and a usual of 5 earlier games), all seven checkpoints. The possession
models read the same player-games. Nothing from 2025-26 or later is read: the parquet reads
are filtered to season <= 2025 and the dev fold reads nothing after 2023-24.

Expected (written 2026-12-16, before the run): the same order of models on 2023-24 as on
2024-25 (straight line and pre-game rule behind, trees, checkpoint GRU and possession GRU close
together), each model's standing against the trees within 1 percentage point of its 2024-25
standing on pinball at every target and checkpoint, looser (up to 2 points) on minutes at 42 and
for the possession GRU on threes (two seeds only). Rows scored on 2023-24 close to 27,500. A
fit through three seasons instead of four should leave the trees about 0.5% to 1.5% worse on
their own absolute scores.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import ingamemodel as igm

TIDY = Path("data/tidy_long")
OUT = Path("data/ingame_dev")
CK = list(igm.CHECKPOINT_MINUTES)
TARGETS = list(igm.TARGETS)  # minutes, pts, reb, ast, fg3m (the possession GRU's channel order)
SEEDS = (42, 43)
FOLDS = {
    "main": {"label": "2024-25", "pred": TIDY / "ingame_predictions.parquet", "season": 2025},
    "dev": {"label": "2023-24", "pred": OUT / "ingame_predictions_dev.parquet", "season": 2024},
}
FIXED = ["linear", "pregame", "boosted", "network"]


def load_pred(fold: str) -> pd.DataFrame:
    f = FOLDS[fold]
    p = pd.read_parquet(f["pred"], filters=[("season", "<=", 2025)])
    assert set(p.season) == {f["season"]}, set(p.season)
    return p.reset_index(drop=True)


def keys_of(p: pd.DataFrame) -> pd.DataFrame:
    k = p.drop_duplicates(igm.KEYS)[[*igm.KEYS, "season"]].reset_index(drop=True)
    k["espn_game_id"] = k.espn_game_id.astype(str)
    k["espn_player_id"] = k.espn_player_id.astype(str)
    return k


def stage_gru(device: str) -> None:
    from nbaprops import possjoint as pj

    OUT.mkdir(parents=True, exist_ok=True)
    for fold in ("dev", "main"):
        p = load_pred(fold)
        keys = keys_of(p)
        for seed in SEEDS:
            gd = pj.gru_dir(TIDY, fold, seed)
            t0 = time.time()
            rq, so = pj.gru_rest_at_checkpoints(TIDY, gd, keys, device)
            print(
                f"{fold} seed {seed}: {len(keys):,} player-games, "
                f"{int(np.isnan(rq).any(axis=(1, 2, 3)).sum())} without a sequence, "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
            np.save(OUT / f"poss_gru_{fold}_s{seed}_rest_q.npy", rq.astype(np.float32))
        keys.to_parquet(OUT / f"poss_gru_{fold}_keys.parquet", index=False)


def poss_columns(p: pd.DataFrame, fold: str, seed: int, keys: pd.DataFrame) -> dict:
    """gru_s<seed>__<target>__mid / qNN as FINAL totals, aligned to the rows of p. The so-far
    value is ingamemodel's (checkpoint table), as for every other model."""
    rq = np.load(OUT / f"poss_gru_{fold}_s{seed}_rest_q.npy")
    kix = pd.MultiIndex.from_frame(keys[igm.KEYS]).get_indexer(
        pd.MultiIndex.from_frame(p[igm.KEYS].astype({"espn_game_id": str, "espn_player_id": str}))
    )
    ci = p.checkpoint.map({c: i for i, c in enumerate(CK)}).to_numpy()
    assert (kix >= 0).all()
    r = rq[kix, ci]  # (rows, 5, 19)
    cols = {}
    med = igm.QUANTILES.index(0.5)
    for i, t in enumerate(TARGETS):
        so = p[igm.so_far_name(t)].to_numpy(float)
        cols[f"gru_s{seed}__{t}__mid"] = (so + r[:, i, med]).astype("float32")
        for j, qn in enumerate(igm.Q_NAMES):
            cols[f"gru_s{seed}__{t}__{qn}"] = (so + r[:, i, j]).astype("float32")
    return cols


def check_main_against_stored(p: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """The rest quantiles read here for 2024-25 against possession_predictions.parquet (H7)."""
    s = pd.read_parquet(
        TIDY / "possession_predictions.parquet",
        filters=[("season", "<=", 2025)],
    )
    s = s[s.read_minute.isin(CK)]
    out = []
    for seed in SEEDS:
        cols = poss_columns(p, "main", seed, keys)
        mine = pd.concat(
            [p[[*igm.KEYS, "checkpoint"]].reset_index(drop=True), pd.DataFrame(cols)], axis=1
        )
        mine["espn_game_id"] = mine.espn_game_id.astype(str)
        mine["espn_player_id"] = mine.espn_player_id.astype(str)
        s2 = s.assign(
            espn_game_id=s.espn_game_id.astype(str),
            espn_player_id=s.espn_player_id.astype(str),
            checkpoint=s.read_minute,
        )
        m = mine.merge(s2, on=[*igm.KEYS, "checkpoint"], suffixes=("", "_stored"))
        for t in ("pts", "minutes"):
            a = m[f"gru_s{seed}__{t}__q50"].to_numpy(float)
            b = m[f"gru_s{seed}__{t}__q50_stored"].to_numpy(float)
            out.append(
                {
                    "seed": seed,
                    "target": t,
                    "rows": len(m),
                    "max_abs_diff": np.nanmax(np.abs(a - b)),
                }
            )
    return pd.DataFrame(out)


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def stage_score() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    long = []
    forecast = []
    for fold in ("main", "dev"):
        p = load_pred(fold)
        keys = pd.read_parquet(OUT / f"poss_gru_{fold}_keys.parquet")
        cols = {}
        for seed in SEEDS:
            cols |= poss_columns(p, fold, seed, keys)
        rq = np.load(OUT / f"poss_gru_{fold}_s{SEEDS[0]}_rest_q.npy")
        kix = pd.MultiIndex.from_frame(keys[igm.KEYS]).get_indexer(
            pd.MultiIndex.from_frame(
                p[igm.KEYS].astype({"espn_game_id": str, "espn_player_id": str})
            )
        )
        ci = p.checkpoint.map({c: i for i, c in enumerate(CK)}).to_numpy()
        ok = np.isfinite(rq[kix, ci]).all(axis=(1, 2))
        for seed in SEEDS[1:]:
            rq2 = np.load(OUT / f"poss_gru_{fold}_s{seed}_rest_q.npy")
            ok &= np.isfinite(rq2[kix, ci]).all(axis=(1, 2))
        # drop whole player-games with any missing checkpoint read
        bad = p.loc[~ok, igm.KEYS].drop_duplicates()
        drop = p.set_index(igm.KEYS).index.isin(pd.MultiIndex.from_frame(bad))
        p = p[~drop].reset_index(drop=True)
        cols = {k: v[~drop] for k, v in cols.items()}
        n_pg = p.drop_duplicates(igm.KEYS).shape[0]
        n_games = p.espn_game_id.nunique()
        print(
            f"{FOLDS[fold]['label']}: {n_pg:,} player-games in {n_games:,} games, "
            f"{len(p):,} rows; dropped {len(bad)} player-games with no possession read",
            flush=True,
        )
        full = pd.concat([p, pd.DataFrame(cols, index=p.index)], axis=1)
        sc = igm.score_table(full)
        sc["season_label"] = FOLDS[fold]["label"]
        sc["fold"] = fold
        sc["player_games"] = n_pg
        long.append(sc)
        if fold == "main":
            print(check_main_against_stored(p, keys).round(6).to_string(index=False))
        # forecast file: pts final totals of the possession GRU seeds
        keep = [*igm.KEYS, "player_name", "team", "season", "tip_utc", "checkpoint", "final_pts"]
        f = p[keep].reset_index(drop=True)
        for seed in SEEDS:
            f = pd.concat(
                [
                    f,
                    pd.DataFrame(
                        {k: v for k, v in cols.items() if k.startswith(f"gru_s{seed}__pts__")}
                    ),
                ],
                axis=1,
            )
        forecast.append(f)
    sc = pd.concat(long, ignore_index=True)
    # the possession GRU: mean of the two seeds' scores
    g = sc[sc.model.isin([f"gru_s{s}" for s in SEEDS])]
    keycols = ["fold", "season_label", "target", "checkpoint", "player_games"]
    gm = g.groupby(keycols, as_index=False)[
        ["n", "miss", "median_miss", "pinball", "cover80", "cover80_random"]
    ].mean()
    gm["model"] = "poss_gru"
    sc = pd.concat([sc, gm], ignore_index=True)
    sc.to_parquet(OUT / "second_season_scores.parquet", index=False)
    pd.concat(forecast, ignore_index=True).to_parquet(
        OUT / "poss_gru_pts_both_seasons.parquet", index=False
    )

    models = ["linear", "pregame", "boosted", "network", "poss_gru"]
    names = {
        "linear": "straight line",
        "pregame": "pre-game rule",
        "boosted": "trees",
        "network": "checkpoint GRU",
        "poss_gru": "possession GRU (2 seeds)",
    }
    rows = []
    for metric in ("median_miss", "pinball", "cover80_random"):
        for t in TARGETS:
            for c in [0, *CK]:
                r = {"metric": metric, "target": t, "checkpoint": c}
                for fold in ("main", "dev"):
                    s = sc[(sc.fold == fold) & (sc.target == t) & (sc.checkpoint == c)]
                    s = s.set_index("model")[metric]
                    lab = FOLDS[fold]["label"]
                    for m in models:
                        r[f"{lab} {names[m]}"] = s[m]
                        if metric != "cover80_random":
                            r[f"{lab} {names[m]} vs trees %"] = pct(s[m], s["boosted"])
                for m in models:
                    if metric != "cover80_random":
                        r[f"standing change {names[m]} (pts of %)"] = (
                            r[f"2023-24 {names[m]} vs trees %"]
                            - r[f"2024-25 {names[m]} vs trees %"]
                        )
                rows.append(r)
    wide = pd.DataFrame(rows)
    wide.to_csv(OUT / "second_season_side_by_side.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for metric in ("median_miss", "pinball"):
        for t in TARGETS:
            w = wide[(wide.metric == metric) & (wide.target == t)]
            cols_abs = [f"{FOLDS[f]['label']} {names[m]}" for f in ("main", "dev") for m in models]
            print(f"\n{metric}, {t} (checkpoint 0 = all seven):")
            print(w.set_index("checkpoint")[cols_abs].round(3).to_string())
            cols_rel = [
                f"{FOLDS[f]['label']} {names[m]} vs trees %"
                for m in models
                if m != "boosted"
                for f in ("main", "dev")
            ]
            print(f"\n{metric}, {t}: % against the trees, 2024-25 then 2023-24 for each model")
            print(w.set_index("checkpoint")[cols_rel].round(2).to_string())
    w = wide[wide.metric == "cover80_random"]
    for t in TARGETS:
        cols_abs = [f"{FOLDS[f]['label']} {names[m]}" for f in ("main", "dev") for m in models]
        print(f"\ninside 10-90 (randomised), {t}:")
        print(w[w.target == t].set_index("checkpoint")[cols_abs].round(3).to_string())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["gru", "score"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    if args.stage == "gru":
        stage_gru(args.device)
    else:
        stage_score()


if __name__ == "__main__":
    sys.exit(main())
