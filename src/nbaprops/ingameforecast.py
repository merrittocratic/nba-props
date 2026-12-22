"""One forecast pass for the in-game shadow run (plan_ingame_live.md, step 6, build step 2).

From the reads of nbaprops.ingamelive (the trees' rows and the GRU's steps for every player in a
live box score) make the rest-of-game and final-total quantiles (19 of them, 5% to 95%) for
minutes, points, rebounds, assists and threes from each model:

- trees: the published checkpoint trees (nbaprops.ingamemodel) at the feed's own clock (the
  clock is a continuous input), ranges from the nearest checkpoint's table;
- trees_refit: the trees refitted on rows between checkpoints (catalog T2c), its ranges_b (the
  ranges fitted on stale rows), same nearest-table rule;
- steptrees: the step trees (nbaprops.posstrees) on the GRU's last step, ranges by the step's
  3-minute band;
- gru_s42, gru_s43, gru_s44: the possession GRUs (nbaprops.possnet) at the last clock step;
- gru_mean: the three seeds' rest quantiles averaged and sorted (possnet's "gru_ens"). NOTE: the
  published figure called "gru" in possession_scores.parquet is NOT this: it is the mean of the
  three seeds' SCORES. No forecast sits behind that figure; gru_mean is the ensemble forecast.

Final = so far + rest, so a final is never below the count so far. Rows of kind "no_pregame"
get no forecast (no model ever saw a missing pre-game input). A read past minute 42 or in
overtime is forecast and flagged (past_42, overtime): nothing was scored there.

Models are used as fitted (through 2023-24). Slim copies for the Mini are written by `save_slim`
(trees and refit: models and ranges only; GRUs: model.pt, norm.npz and a one-line log.json,
which possnet.load_net reads; no season's sequence files are read). torch and scikit-learn are
imported inside the functions that need them.

Expected (written 2026-12-19, before the first run; gates nothing): a pass over a 10-game slate
(about 260 players) under 15 seconds with start-up and under 2 GB for the trees and step trees;
the GRUs add a few seconds. Checked by eda/ingame_replay.py.
"""

from __future__ import annotations

import json
import pickle
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import ingamelive as il

TARGETS = ["minutes", "pts", "reb", "ast", "fg3m"]
QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]
Q_NAMES = [f"q{int(round(t * 100)):02d}" for t in QUANTILES]
GRU_SEEDS = ["gru_s42", "gru_s43", "gru_s44"]
TREE_MODELS = ["trees", "trees_refit"]
MODEL_NAMES = [*TREE_MODELS, "steptrees", *GRU_SEEDS, "gru_mean"]
SO_COLUMNS = {"minutes": "min", "pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "fg3m"}
BAND_MINUTES = 3.0
N_BANDS = 15
MODEL_DIR = "data/ingame_shadow_models"
LIVE_DIR = "data/ingame_live"
TIDY_DIR = "data/tidy_long"
STEPTREES_FILE = "steptrees.pkl"
FORECAST_COLUMNS = [
    "espn_game_id", "espn_player_id", "team", "home", "kind", "period", "clock", "past_42",
    "overtime", "on_floor", "on_floor_feed", "model", "range_table", "target", "so_far",
]  # fmt: skip
REST = [f"rest_{q}" for q in Q_NAMES]
FINAL = [f"final_{q}" for q in Q_NAMES]


# ---------------------------------------------------------------------------------------
# Slim model files


def save_slim(out_dir: Path, live_dir: Path, tidy_dir: Path, steptrees: Path | None = None) -> dict:
    """Write the slim model files the pass needs under out_dir and return their sizes (bytes).

    trees.pkl and trees_refit.pkl hold {"models", "ranges"} only (the published pickles also
    carry the validation rows); the refit's ranges are its ranges_b. steptrees.pkl is copied
    without its fit log. possnet/<name>/ holds model.pt, norm.npz and a log.json with the kind
    (all possnet.load_net reads)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = {}
    pub = pickle.loads((live_dir / "trees.pkl").read_bytes())
    (out_dir / "trees.pkl").write_bytes(
        pickle.dumps({"models": pub["models"], "ranges": pub["ranges"]})
    )
    ref = pickle.loads((live_dir / "trees_refit_k2.pkl").read_bytes())
    (out_dir / "trees_refit.pkl").write_bytes(
        pickle.dumps({"models": ref["models"], "ranges": ref["ranges_b"]})
    )
    st = pickle.loads((steptrees or live_dir / STEPTREES_FILE).read_bytes())
    keep = {k: st[k] for k in ("models", "ranges", "features", "targets")}
    (out_dir / STEPTREES_FILE).write_bytes(pickle.dumps(keep))
    for name in GRU_SEEDS:
        src = tidy_dir / "possnet" / name
        dst = out_dir / "possnet" / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("model.pt", "norm.npz"):
            shutil.copy2(src / f, dst / f)
        log = json.loads((src / "log.json").read_text())
        (dst / "log.json").write_text(json.dumps({"name": name, "kind": log["kind"],
                                                  "seed": log["seed"]}))  # fmt: skip
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            sizes[str(p.relative_to(out_dir))] = p.stat().st_size
    return sizes


@dataclass
class Models:
    trees: dict | None = None  # {"models", "ranges"}
    refit: dict | None = None
    step: dict | None = None
    nets: dict = field(default_factory=dict)  # name -> (net, norm)
    device: object = None
    seconds: dict = field(default_factory=dict)  # load time by part


def pick_device(name: str = "cpu"):
    import torch

    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_models(model_dir: Path | str = MODEL_DIR, names: list[str] | None = None,
                device: str = "cpu") -> Models:  # fmt: skip
    """Load the slim model files for the models in `names` (default all). Trees: pickles read
    with scikit-learn installed. GRUs: possnet.load_net on the slim folder."""
    model_dir = Path(model_dir)
    names = list(names or MODEL_NAMES)
    m = Models()
    t0 = time.time()
    if "trees" in names:
        m.trees = pickle.loads((model_dir / "trees.pkl").read_bytes())
        m.seconds["trees"] = time.time() - t0
    t0 = time.time()
    if "trees_refit" in names:
        m.refit = pickle.loads((model_dir / "trees_refit.pkl").read_bytes())
        m.seconds["trees_refit"] = time.time() - t0
    t0 = time.time()
    if "steptrees" in names:
        m.step = pickle.loads((model_dir / STEPTREES_FILE).read_bytes())
        m.seconds["steptrees"] = time.time() - t0
    seeds = [n for n in GRU_SEEDS if n in names or "gru_mean" in names]
    if seeds:
        t0 = time.time()
        from nbaprops import possnet

        m.device = pick_device(device)
        for n in seeds:
            net, norm, _ = possnet.load_net(model_dir, n, m.device)
            net.eval()
            m.nets[n] = (net, norm)
        m.seconds["grus"] = time.time() - t0
    return m


# ---------------------------------------------------------------------------------------
# The rules


def band_table(t_min: np.ndarray) -> np.ndarray:
    """The step trees' range table (a 3-minute band, 1 to 15) of the steps' game minutes."""
    return np.clip(np.rint(np.asarray(t_min, float) / BAND_MINUTES), 1, N_BANDS).astype(int)


def apply_tables(ranges: dict, tables: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """(rows, 19) rest quantiles from the residual tables keyed by `tables` (ingamemodel's
    apply_ranges: max(0, middle + residual), non-decreasing)."""
    from nbaprops import ingamemodel as im

    return im.apply_ranges(ranges, np.asarray(tables, int), mid)


def tree_rest(models: dict, x: pd.DataFrame, tables: np.ndarray) -> np.ndarray:
    """(rows, 5, 19) rest quantiles of the checkpoint trees at the given range tables."""
    from nbaprops import ingamemodel as im

    xa = x.to_numpy(np.float32)
    out = np.zeros((len(x), len(TARGETS), len(QUANTILES)))
    for j, t in enumerate(TARGETS):
        mid = im.predict_trees(models["models"][t], xa)
        out[:, j] = apply_tables(models["ranges"][t], tables, mid)
    return out


def step_rest(models: dict, steps_last: np.ndarray, statics: np.ndarray):
    """(rows, 5, 19) rest quantiles of the step trees and the band of each row, from the last
    step (rows, 48) and the eight statics (rows, 8) of each player."""
    from nbaprops import ingamemodel as im
    from nbaprops import posstrees as pt

    f = pt.features(steps_last.astype(np.float32), statics)
    band = band_table(steps_last[:, pt.CW["t_min"]].astype(np.float32))
    out = np.zeros((len(f), len(TARGETS), len(QUANTILES)))
    for j, t in enumerate(TARGETS):
        mid = im.predict_trees(models["models"][t], f)
        out[:, j] = apply_tables(models["ranges"][t], band, mid)
    return out, band


def gru_rest(net, norm, device, steps: list[np.ndarray], statics: np.ndarray) -> np.ndarray:
    """(rows, 5, 19) rest quantiles of one GRU at the last step of each player's sequence.
    steps: one (P_i, T_i, 48) array per read; statics (sum P_i, 8) in the same row order."""
    import torch

    from nbaprops import possnet

    xs = [x.reshape(-1, x.shape[-1]) for x in steps]
    lens = np.concatenate([np.full(x.shape[0], x.shape[1]) for x in steps])
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    X = torch.from_numpy(np.concatenate(xs)).to(device)
    pool = possnet.Pool(
        X, torch.zeros(1, 5, device=device).expand(len(X), 5),
        torch.from_numpy(statics.astype(np.float32)).to(device),
        torch.from_numpy(off).to(device), torch.from_numpy(lens).to(device),
        np.zeros(len(lens)), np.arange(len(lens)),
    )  # fmt: skip
    ids = torch.arange(len(lens), device=device)
    q = possnet.predict_rest(net, pool, ids, (lens - 1)[:, None], norm)
    return q[:, 0]


# ---------------------------------------------------------------------------------------
# The pass


def eligible(read: il.LiveRead) -> np.ndarray:
    """Rows that get a forecast: not "no_pregame"."""
    return (read.rows.kind != "no_pregame").to_numpy()


def forecast_reads(
    reads: list[il.LiveRead],
    models: Models,
    names: list[str] | None = None,
    timings: dict | None = None,
) -> pd.DataFrame:
    """Long frame of forecasts for every eligible player of every read, one row per (player,
    model, target): FORECAST_COLUMNS, then 19 rest and 19 final quantiles. Reads without GRU
    steps get no step-tree or GRU rows. A model is made only if its files are loaded."""
    names = list(names or MODEL_NAMES)
    timings = {} if timings is None else timings
    parts_rows, parts_s, parts_steps = [], [], []
    for r in reads:
        if r is None:
            continue
        ok = eligible(r)
        if not ok.any():
            continue
        rows = r.rows[ok].reset_index(drop=True)
        parts_rows.append(rows)
        parts_s.append(r.statics[ok])
        parts_steps.append(None if r.steps is None else r.steps[ok])
    if not parts_rows:
        return pd.DataFrame(columns=[*FORECAST_COLUMNS, *REST, *FINAL])
    rows = pd.concat(parts_rows, ignore_index=True)
    statics = np.concatenate(parts_s)
    has_steps = np.concatenate([np.full(len(p), s is not None) for p, s in
                                zip(parts_rows, parts_steps, strict=True)])  # fmt: skip
    so = np.column_stack([rows[SO_COLUMNS[t]].to_numpy(float) for t in TARGETS])
    rest: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # name -> (mask, rest, table)

    all_rows = np.ones(len(rows), bool)
    if ("trees" in names or "trees_refit" in names) and (models.trees or models.refit):
        t0 = time.time()
        x = il.tree_features(rows)
        tables = rows.table_checkpoint.to_numpy(int)
        timings["tree_features"] = time.time() - t0
        for name, mod in (("trees", models.trees), ("trees_refit", models.refit)):
            if name in names and mod is not None:
                t0 = time.time()
                rest[name] = (all_rows, tree_rest(mod, x, tables), tables)
                timings[name] = time.time() - t0
    seq = has_steps
    last = None
    if seq.any():
        last = np.concatenate([p[:, -1, :] for p in parts_steps if p is not None])
    if "steptrees" in names and models.step is not None and last is not None:
        t0 = time.time()
        q, band = step_rest(models.step, last, statics[seq])
        rest["steptrees"] = (seq, q, band)
        timings["steptrees"] = time.time() - t0
    seeds = [n for n in GRU_SEEDS if n in models.nets]
    if seeds and seq.any():
        steps = [p for p in parts_steps if p is not None]
        got = []
        for n in seeds:
            t0 = time.time()
            net, norm = models.nets[n]
            q = gru_rest(net, norm, models.device, steps, statics[seq])
            timings[n] = time.time() - t0
            got.append(q)
            if n in names:
                rest[n] = (seq, q, np.full(int(seq.sum()), -1))
        if "gru_mean" in names and len(got) == len(GRU_SEEDS):
            q = np.sort(np.mean(got, axis=0), axis=-1).astype(np.float32)
            rest["gru_mean"] = (seq, q, np.full(int(seq.sum()), -1))
    base = rows[["espn_game_id", "espn_player_id", "team", "home", "kind", "period", "clock",
                 "past_42", "overtime", "on_floor", "on_floor_feed"]]  # fmt: skip
    out = []
    for name in names:
        if name not in rest:
            continue
        mask, rq, table = rest[name]
        b = base[mask].reset_index(drop=True)
        s = so[mask]
        for j, t in enumerate(TARGETS):
            f = b.copy()
            f["model"], f["range_table"], f["target"] = name, table, t
            f["so_far"] = s[:, j]
            f[REST] = rq[:, j, :]
            f[FINAL] = s[:, j][:, None] + rq[:, j, :]
            out.append(f)
    res = pd.concat(out, ignore_index=True)
    return res[[*FORECAST_COLUMNS, *REST, *FINAL]]


def pregame_from_forecast(f: pd.DataFrame) -> pd.DataFrame:
    """The five pre-game inputs from nbaprops.daily's forecast table: its <stat>_mean columns
    (before the absence shift, daily's docstring) are the walk-forward pred_* quantity."""
    out = pd.DataFrame({"espn_player_id": f.espn_player_id.astype(str)})
    for stat in TARGETS:
        out[f"pred_{stat}"] = f[f"{stat}_mean"].to_numpy(float)
    return out
