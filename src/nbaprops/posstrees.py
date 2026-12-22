"""Entry point: python -m nbaprops.posstrees --tidy-dir data/tidy_long [--steps-per-seq N]

The step trees (step 5 of the possessions plan): boosted trees refitted on the
possession-step inputs of nbaprops.possseq, using ONLY the columns of each step (no
sequence): the 47 step columns (running totals, stretch and floor-time columns, margin, time
left, period, what happened in the possession), the pre-game predictions, home, started, the
pre-game predictions times the share of the game left, the absolute margin and floor share.
This tells "finer steps" (trees at every possession) apart from "a sequence model" (the GRU
of nbaprops.possnet, which reads the whole path).

    uv run --group model python -m nbaprops.posstrees --tidy-dir data/tidy_long

Same method as nbaprops.ingamemodel's boosted trees: HistGradientBoostingRegressor with
poisson loss (minutes too, as there), one model per target for the REST-of-game amount, the
number of trees picked on the early-stopping games, and ranges from the misses (actual rest
minus middle) on the calibration games, 19 quantiles per time band and per fifth of the
middle (a cell under 200 rows falls back to its band). The band is the step's game time in
3-minute bands (round(t / 3 minutes), 1 to 15), the finer analogue of the checkpoint.
Final = so far + max(0, middle + residual quantile), made non-decreasing.

Rows. Every step would be about 17 million fit rows, too many for the laptop and for 1500
trees x 5 targets. The fit uses a seeded random sample of steps per sequence (default 10 steps
of each fit sequence, drawn without replacement, seed 42), the early-stopping games and the
calibration games the same number each. Sequences, splits and the games are those of
nbaprops.possnet (seasons 2021 to 2024 that have a pre-game prediction from
walkforward_ahead.parquet only, split by game with ingamemodel.split_games, seed 42). Nothing
after 2024-25 is read (possseq stops above 2025). Scoring set: the 27,515 player-games of
ingame_predictions.parquet, read at 3, 6, ..., 45 game minutes exactly as possnet reads them
(the last step with t_k <= minute x 60 that meets ingame's period rule). No betting line is an
input. The columns steptrees__<target>__q05 ... q95 (final totals) are added to
data/tidy_long/possession_predictions.parquet without touching the other columns.

Expected (written 2026-12-04, before the fit). Rows: about 867,000 fit rows (86,735 fit
sequences x 10), about 108,000 early-stopping and about 108,000 calibration rows; the
checkpoint trees fitted on roughly 0.5 to 0.6 million rows, so this is one and a half times as
many, drawn from all game times instead of 7. Trees picked: 600 to 1500 for each target (the
cap is 1500 and more rows push the count up). Fit time: 5 to 15 minutes a target, 25 to 75
minutes in all on the 12-core laptop. Scores, pinball loss of the final total on the 27,515
player-games at the seven checkpoints: level with the checkpoint trees (within 1%) on points,
rebounds, assists and threes at every checkpoint; minutes within 2% of them, and a little
better at 30 and 36 (0% to 1.5%) if finer steps matter. Against the GRU ensemble: behind it
or level on minutes at 30 and 36 (0% to 2%), level on the other targets. Against nohist (the
network with its history hidden, same inputs): level within 1.5%, since both read one step.
If the trees at every possession already match the GRU, the path adds nothing and the gain of
the GRU over the checkpoint trees (seen in step 4) is "finer steps"; if they sit with the
checkpoint trees, it is the sequence. I expect them near the checkpoint trees. Share inside
the 10%-90% range 78% to 83% (randomised position).

Observed (2026-12-04). Rows: 867,350 fit (86,735 sequences x 10), 107,820 early-stopping and
106,180 calibration, 61 features; 412,725 validation reads (27,515 player-games x 15 read
minutes), every read found a step. Trees picked: minutes 1,498 (the cap is 1,500), points
1,252, rebounds 1,231, assists 1,257, threes 578. Fit time 58 to 64 seconds a target, 333
seconds for the whole run including setup, ranges and predictions (a second run, after a
change that only touched how the output frame is assembled, gave identical quantiles in every
steptrees column and left every other column of the predictions file unchanged). Scores on the
27,515 player-games, pinball loss of the final total against the checkpoint trees (boosted):
points +0.1% to +0.4% at 6 to 36 minutes and +0.9% at 42; rebounds +0.0% to +0.3% and +1.4%
at 42; assists +0.0% to +0.2% and +1.0% at 42; threes -0.1% to +0.1% and +0.5% at 42; minutes
+0.2% to +0.9% at 6 to 36 and +5.2% at 42 (0.476 against 0.453). Against gru (mean of three
seeds), steptrees is level within 0.5% on minutes and 0.3% on points at 6 to 24 minutes, and
0.9%, 1.7%, 1.0% worse on minutes and 0.4%, 1.3%, 1.0% worse on points at 30, 36, 42; against
the GRU ensemble 2.5%, 3.7%, 4.3% worse on minutes and 1.0%, 1.9%, 1.5% worse on points at 30,
36, 42 (0.4% to 1.4% on minutes and points at 6 to 24). Against nohist, level (within 0.7% on
minutes to 36 and within 0.3% on points everywhere; steptrees 2.3% ahead of nohist on minutes
at 42). Inside 80%: 0.77 to 0.83 for the four stats and
0.785 to 0.815 for minutes.

Against expectation: the time was wrong, far shorter than guessed (5 minutes, not 25 to 75;
one fit is about a minute on the 12-core laptop for 0.87 million rows). Trees picked were
inside the guess 600 to 1500 except threes (578) and minutes sat at the cap, so more trees
could still have helped minutes. As guessed, the trees at every possession are level with the
checkpoint trees (within 0.4% on the four stats at 6 to 36 minutes) and do not show the
finer-steps gain; so the gap of the network to the checkpoint trees in step 4 (minutes at 30
and 36, threes) is not "finer steps": it comes from the sequence or from the network's
different form, not from reading more steps. Wrong: minutes at 42 are 5.2% behind the
checkpoint trees (expected within 2%), and the other stats at 42 are 0.5% to 1.4% behind
(expected within 1%). A likely reason (not tested here): the ranges and the fit pool steps
from a 3-minute band (plus or minus 1.5 minutes), and a step read just before minute 42 has
six minutes left while the band's calibration mixes steps with 4.5 to 7.5 minutes left; the
checkpoint trees were fitted and calibrated at 42 exactly. Against nohist, level as guessed.
Ahead of nohist on minutes at 42 (2.3%) is a surprise, since both read one step.

Review (2026-12-04, after the run; nothing above was changed, nothing was refitted). The
features hold nothing from after t_k (the 47 step columns and per-sequence values only, one
row at a time), the sample of steps is seeded, and the scores were recomputed with separate
code and match. The reason guessed above for minutes at 42 was tested and is not the main
one. The step read for a mid-quarter checkpoint ends 8.5 to 9.3 seconds before the clock on
average, and substitutions come at dead balls in that gap: at 42, 3.1% of player-games (852)
have a different on-floor flag at the step than the checkpoint table has at the clock. On
those rows the step trees' minutes loss is 1.016 against 0.394 for the checkpoint trees; on
the other 26,663 it is 0.459 against 0.455 (0.9% behind, as at 36). The same split takes
points at 42 from 0.9% behind to 0.1%. So the 5.2% is the read handicap, not the bands.

Second round (2026-12-05), at Steve's request. Two changes: the sequences now hold a step at
each clock mark and the read is at that step (see nbaprops.possseq; 48 step columns, 62
features, the 10 sampled steps per sequence are drawn from possession and clock steps alike),
and the cap on trees is 4,000 here (MAX_TREES; ingamemodel's own 1,500 is untouched) because
minutes stopped at 1,498 of 1,500. Expected (before the fit): minutes picks 1,800 to 3,500
trees and the other four targets about what they picked before (578 to 1,257), since they
stopped under the old cap; the extra trees are worth 0% to 0.3% on minutes. With the read at
the clock, minutes at 42 go from 5.2% behind the checkpoint trees to within 1.5%, and the
other targets at 42 to within 0.5%; 6 to 36 stay within 1% as before. Fit time 1 to 4
minutes a target.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import ingamemodel as igm
from nbaprops import possnet as pn
from nbaprops import possseq as ps

SEED = 42
STEPS_PER_SEQ = 10
BAND_MINUTES = 3.0
N_BANDS = 15
MODEL = "steptrees"
MAX_TREES = 4000  # ingamemodel.MAX_ITER is 1500; minutes sat at that cap in the first round
TARGETS = igm.TARGETS  # minutes, pts, reb, ast, fg3m
Q_NAMES = igm.Q_NAMES
READ_MINUTES = pn.READ_MINUTES
STATIC_USED = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m", "home", "started"]
FEATURE_NAMES = [
    *ps.INPUT_COLUMNS, *STATIC_USED, *[f"left_{c}" for c in ps.PRE], "abs_margin", "floor_share",
]  # fmt: skip
CW = ps.COL


def features(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(n, len(FEATURE_NAMES)) float32 from raw step columns x (n, 47) and the raw statics of
    each row's sequence s (n, 8). Elementwise per row: a row reads nothing from other steps."""
    x = np.asarray(x, np.float32)
    s = np.asarray(s, np.float32)
    cols = ps.STATIC_COLUMNS
    used = s[:, [cols.index(c) for c in STATIC_USED]]
    left = s[:, : len(ps.PRE)] * x[:, CW["game_left_min"] : CW["game_left_min"] + 1] / 48.0
    absm = np.abs(x[:, CW["margin"]])[:, None]
    share = (x[:, CW["floor_min"]] / np.maximum(x[:, CW["t_min"]], 1.0))[:, None]
    return np.hstack([x, used, left, absm, share]).astype(np.float32)


def band_of(t_min: np.ndarray) -> np.ndarray:
    """Time band 1 .. 15 of a step: round(game minutes elapsed / 3), clipped."""
    return np.clip(np.rint(np.asarray(t_min, float) / BAND_MINUTES), 1, N_BANDS).astype(int)


def sample_steps(length: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """k distinct random positions (sorted) within each sequence (all of them if shorter)."""
    return [np.sort(rng.choice(n, size=min(k, n), replace=False)) for n in length]


def draw(ss: ps.SeqSeason, ids: np.ndarray, k: int, rng: np.random.Generator):
    """Features (n, F), rest targets (n, 5) and bands (n,) at k random steps of the sequences
    `ids` of season `ss`."""
    off = ss.index.offset.to_numpy()[ids]
    ln = ss.index.length.to_numpy()[ids]
    pick = sample_steps(ln, k, rng)
    rows = np.concatenate([o + p for o, p in zip(off, pick, strict=True)])
    seq = np.repeat(ids, [len(p) for p in pick])
    x = np.asarray(ss.X[rows], np.float32)
    f = features(x, ss.S[seq])
    y = ps.rest_float(ss.Y[rows])
    return f, y, band_of(x[:, CW["t_min"]])


def training_data(tidy: Path, k: int):
    """{part: (features, rest, band)} for fit, stop and calib over the sequences of 2021-2024
    with a pre-game prediction, split by game exactly as possnet does."""
    parts = pn.split_ids(tidy)
    rng = np.random.default_rng(SEED)
    acc = {p: ([], [], []) for p in ["fit", "stop", "calib"]}
    for season in pn.TRAIN_SEASONS:
        ss = ps.load_season(tidy, season, mmap=True)
        part = ss.index.espn_game_id.astype(str).map(parts)
        has = ss.index.has_pregame.to_numpy() == 1
        for p in acc:
            ids = np.nonzero((part == p).to_numpy() & has)[0]
            f, y, b = draw(ss, ids, k, rng)
            for lst, a in zip(acc[p], (f, y, b), strict=True):
                lst.append(a)
    return {p: tuple(np.concatenate(a) for a in v) for p, v in acc.items()}


def validation_data(tidy: Path):
    """Features at every read of every like-for-like 2025 player-game, one row per
    (player-game, read minute) in the order of possession_predictions.parquet, with the keys,
    steps and so-far counts."""
    ss = ps.load_season(tidy, 2025, mmap=True)
    m = pn.validation_rows(tidy, ss)
    if m.pos.isna().any():
        raise SystemExit("validation player-games without a sequence")
    pos = m.pos.to_numpy(int)
    steps = pn.read_steps(ss, READ_MINUTES)[pos]
    if (steps < 0).any():
        raise SystemExit(f"{int((steps < 0).sum())} reads have no step (not expected)")
    so = pn.so_far_at(ss, pos, steps)
    R = len(READ_MINUTES)
    off = ss.index.offset.to_numpy()[pos]
    rows = (off[:, None] + steps).reshape(-1)
    seq = np.repeat(pos, R)
    x = np.asarray(ss.X[rows], np.float32)
    keys = pd.DataFrame({
        "espn_game_id": np.repeat(m.espn_game_id.to_numpy(), R),
        "espn_player_id": np.repeat(m.espn_player_id.to_numpy(), R),
        "read_minute": np.tile(np.array(READ_MINUTES, dtype=np.int16), len(pos)),
        "step": steps.reshape(-1).astype(np.int32),
    })  # fmt: skip
    return features(x, ss.S[seq]), band_of(x[:, CW["t_min"]]), keys, so.reshape(-1, len(TARGETS))


def fit_trees(train_x, train_y, stop_x, stop_y, max_trees: int = MAX_TREES):
    """ingamemodel.fit_trees with a higher cap on trees: poisson boosted trees, the number of
    trees counted on the early-stopping games, then trimmed."""
    model = igm.boosted("poisson")
    model.set_params(early_stopping=False, max_iter=max_trees)
    model.fit(train_x, train_y)
    igm.truncate(model, igm.best_trees(model, stop_x, stop_y))
    return model


def fit_target(target: str, d: dict, j: int, verbose: bool = True):
    """Trees for one target (rest amount, column j), as ingamemodel.run_models does."""
    t0 = time.time()
    model = fit_trees(d["fit"][0], d["fit"][1][:, j].astype(float),
                      d["stop"][0], d["stop"][1][:, j].astype(float))  # fmt: skip
    if verbose:
        print(f"  {target}: {model.n_iter_} trees, {time.time() - t0:.0f} s", flush=True)
    return model, time.time() - t0


def rest_quantiles(model, d: dict, j: int, fv: np.ndarray, bv: np.ndarray) -> np.ndarray:
    """(n, 19) quantiles of the REST amount at the validation rows: ranges from the
    calibration games' misses, per time band and fifth of the middle."""
    ranges = calib_ranges(model, d, j)
    return igm.apply_ranges(ranges, bv, igm.predict_trees(model, fv))


def calib_ranges(model, d: dict, j: int) -> dict:
    """The residual-quantile tables {band: (edges, table, pooled)} of one target's trees, from
    the calibration games' misses (what rest_quantiles applies)."""
    f_cal, y_cal, b_cal = d["calib"]
    mid_cal = igm.predict_trees(model, f_cal)
    return igm.fit_ranges(b_cal, mid_cal, y_cal[:, j].astype(float))


def run(tidy: Path, k: int, keep: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Fit, calibrate and predict. `keep`, if given, is filled with {"models": {target: trees},
    "ranges": {target: {band: ...}}} so the caller can save them."""
    t0 = time.time()
    d = training_data(tidy, k)
    n = {p: len(v[0]) for p, v in d.items()}
    print(f"rows: fit {n['fit']:,}, stop {n['stop']:,}, calibration {n['calib']:,}; "
          f"{len(FEATURE_NAMES)} features; {k} steps per sequence; "
          f"setup {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    fv, bv, keys, so = validation_data(tidy)
    print(f"validation reads: {len(keys):,}", flush=True)
    cols = {}
    info = {"rows": n, "steps_per_seq": k, "trees": {}, "seconds": {}}
    for j, target in enumerate(TARGETS):
        model, secs = fit_target(target, d, j)
        info["trees"][target] = int(model.n_iter_)
        info["seconds"][target] = secs
        ranges = calib_ranges(model, d, j)
        if keep is not None:
            keep.setdefault("models", {})[target] = model
            keep.setdefault("ranges", {})[target] = ranges
        rq = igm.apply_ranges(ranges, bv, igm.predict_trees(model, fv))
        fq = so[:, j][:, None] + rq
        for qi, qn in enumerate(Q_NAMES):
            cols[f"{MODEL}__{target}__{qn}"] = fq[:, qi].astype(np.float32)
        cols[f"_so_{target}"] = so[:, j]
    info["seconds_total"] = time.time() - t0
    return pd.concat([keys, pd.DataFrame(cols)], axis=1), info


def add_to_predictions(tidy: Path, new: pd.DataFrame) -> pd.DataFrame:
    """The predictions file with the steptrees columns added (replacing earlier ones) and
    every other column left as it was. Checks the so-far counts agree."""
    path = tidy / "possession_predictions.parquet"
    p = pd.read_parquet(path)
    p = p[[c for c in p.columns if not c.startswith(f"{MODEL}__")]]
    key = ["espn_game_id", "espn_player_id", "read_minute"]
    qcols = [c for c in new.columns if c.startswith(f"{MODEL}__")]
    merged = p.merge(new[[*key, *qcols, *[f"_so_{t}" for t in TARGETS]]], on=key, how="left",
                     validate="one_to_one")  # fmt: skip
    if merged[qcols[0]].isna().any():
        raise SystemExit("some rows of the predictions file have no step-tree columns")
    for t in TARGETS:
        if not np.allclose(merged[f"so_{t}"], merged[f"_so_{t}"], atol=1e-4):
            raise SystemExit(f"so-far counts differ for {t}")
    merged = merged.drop(columns=[f"_so_{t}" for t in TARGETS])
    assert list(merged.columns[: len(p.columns)]) == list(p.columns)
    return merged


def compare_stored(tidy: Path, new: pd.DataFrame) -> None:
    """Largest and mean absolute difference between this run's steptrees columns and the stored
    ones in possession_predictions.parquet (read only)."""
    cols = [c for c in new.columns if c.startswith(f"{MODEL}__")]
    old = pd.read_parquet(
        tidy / "possession_predictions.parquet",
        columns=["espn_game_id", "espn_player_id", "read_minute", *cols],
    )
    key = ["espn_game_id", "espn_player_id", "read_minute"]
    for df in (old, new):
        df[key[:2]] = df[key[:2]].astype(str)
    m = old.merge(new[[*key, *cols]], on=key, suffixes=("_old", "_new"), validate="one_to_one")
    print(f"compare with stored: {len(m):,} of {len(old):,} stored rows matched")
    for t in TARGETS:
        a = m[[f"{MODEL}__{t}__{q}_old" for q in Q_NAMES]].to_numpy(float)
        b = m[[f"{MODEL}__{t}__{q}_new" for q in Q_NAMES]].to_numpy(float)
        d = np.abs(a - b)
        print(
            f"  {t}: max abs diff {d.max():.6g}, mean {d.mean():.3g}, "
            f"rows with any difference {(d.max(axis=1) > 0).mean():.4%}"
        )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--steps-per-seq", type=int, default=STEPS_PER_SEQ)
    p.add_argument(
        "--save-models",
        metavar="FILE",
        default=None,
        help="pickle the fitted trees and their ranges to FILE (new file; refuses to "
        "overwrite) and write nothing else unless --write-predictions is given",
    )
    p.add_argument(
        "--write-predictions",
        action="store_true",
        help="with --save-models: also add the columns to possession_predictions"
        ".parquet and write steptrees_log.json (the default without --save-models)",
    )
    p.add_argument(
        "--compare-stored",
        action="store_true",
        help="with --save-models: print how close the run's validation columns are to "
        "the stored steptrees columns of possession_predictions.parquet",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse(argv)
    tidy = Path(args.tidy_dir)
    keep: dict | None = {} if args.save_models else None
    out = Path(args.save_models) if args.save_models else None
    if out is not None and out.exists():
        raise SystemExit(f"{out} exists: not overwriting")
    new, info = run(tidy, args.steps_per_seq, keep)
    if out is not None:
        import pickle

        out.parent.mkdir(parents=True, exist_ok=True)
        got = {"models": keep["models"], "ranges": keep["ranges"],
               "features": FEATURE_NAMES, "targets": TARGETS, "info": info}  # fmt: skip
        out.write_bytes(pickle.dumps(got))
        print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
        if args.compare_stored:
            compare_stored(tidy, new)
        if not args.write_predictions:
            print(json.dumps(info))
            return 0
    merged = add_to_predictions(tidy, new)
    merged.to_parquet(tidy / "possession_predictions.parquet", index=False)
    (tidy / "possnet").mkdir(exist_ok=True)
    (tidy / "possnet" / "steptrees_log.json").write_text(json.dumps(info))
    print(f"wrote possession_predictions.parquet: {merged.shape[0]:,} rows, "
          f"{merged.shape[1]} columns")  # fmt: skip
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
