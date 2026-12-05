"""EDA: possession models scored like for like against the checkpoint models, 2024-25.

Step 5 of the possessions plan. Reads data/tidy_long/possession_predictions.parquet
(nbaprops.possnet and nbaprops.posstrees; 2025 only, 27,515 player-games x 15 read minutes)
and data/tidy_long/ingame_predictions.parquet (the saved linear, pregame, boosted and network
numbers, 2025 only, read only). Nothing is refitted here and nothing after 2024-25 is read
(every read filters season <= 2025 first). Writes data/tidy_long/possession_scores.parquet
(long) and eda/figures/possession_points_miss.html.

    uv run --group eda python eda/possession_scores.py

One unit = one player-game at one read minute. The checkpoint models are read at game minutes
6, 12, ..., 42 (the seven checkpoints); the possession models at every 3 minutes (3, 6, ...,
45) at the last possession with t <= minute x 60, so a possession may be in progress and they
sit slightly behind the checkpoint clock in information (not adjusted). Scores of the FINAL
total: median_miss (average absolute gap from the model's 50% quantile, the only miss that is
like for like, see nbaprops.ingameseq), pinball (average over the 19 quantiles 5% ... 95%) and
inside80 (share of finals inside the 10%-90% range with a randomised position for counts,
seed 42, as eda/ingame_scores.py). Models: linear, pregame, boosted, network (saved checkpoint
models), steptrees (trees at every possession), nohist (network with its history hidden),
gru_reset (diagnostic), gru_s42 / gru_s43 / gru_s44 (the three GRU seeds), gru (the mean of
the three seeds' scores, with the range across seeds), gru_ens (quantiles of the seeds
averaged), attn if present. "All" = the seven checkpoints together.

Comparison with the checkpoint trees: the % difference of gru (seed mean) against boosted,
and whether it is larger than the seed range (the largest minus the smallest of the three
seeds, as a % of boosted; "bigger" when the absolute difference exceeds it).

Splits (same rows for every model, at the seven checkpoints):
- Blowout: absolute score margin of 20 or more at the checkpoint (ingame_predictions' margin).
- Foul trouble: eda/ingame_scores.py's rule, personal fouls so far of 2 or more at 6 or 12
  minutes, 3 or more at 18 or 24, 4 or more at 30 or 36, 5 or more at 42.
- Just back: on the floor at the read step, current stretch on the floor of 3 minutes or less,
  played earlier in the game, and the rest before it lasted 6 game minutes or more (from the
  possession step's stretch columns).
- Time bands: every 3 game minutes, possession models only (3, 6, ..., 45), all rows.

Chart: average (median-based) miss of final points by game minute, one line per model:
possession models (gru seed mean, gru_ens, nohist, steptrees) at every 3 minutes, the
checkpoint models (linear, pregame, boosted, network) at their 7 points.

Expected (written 2026-12-04, before the first scoring run; the step-4 sanity table was seen,
the step trees were not scored yet). Main table: gru (seed mean) against the checkpoint trees,
pinball loss: points within 1% at every checkpoint (0.2% to 1.0% lower at 24 to 36 minutes),
rebounds and assists within 0.7%, threes 0% to 1.5% lower, minutes 0.3% to 2% lower at 12 to
36 and level or 0.5% to 3% higher at 42. The difference is larger than the seed range in a
minority of the 35 target-checkpoint cells (about a quarter to a half), mostly minutes at 30
and 36 and points at 36. Inside 80%: 78% to 84% for every model; the trees and the GRU within
1.5 points of each other. Path check: gru (seed mean) against nohist, points within 1% and
minutes level at 3 to 24 and 1% to 4% better at 30 to 42; against steptrees, points level
within 1%, minutes 0% to 3% better at 30 to 42. I expect steptrees to sit near the
checkpoint trees (within 1%), so that finer steps alone add little. Splits: blowouts (no rows
at 6, about 2% at 12, about a quarter at 42): the GRU's gain over the trees on minutes is
larger there at 30 and 36 (2% to 5%) because the sit-down shows in the stretch columns of the
last few possessions; foul trouble: 1% to 5% of rows, differences between models noisy and
within 3%; just back: 2% to 6% of rows at the checkpoints, the GRU's gain over the trees on
minutes 1% to 3%, not reliable on that many rows. Time bands: the possession models' miss
falls smoothly from about 4.3 points at 3 minutes to under 1 at 45, with no jump at
checkpoint minutes; gru and steptrees within 1.5% of each other at every band; the checkpoint
models' lines (7 points) sit on the possession lines within 2% except pregame and linear,
which are 2% to 30% above, the gap widest from minute 30 on. If the network only ties the
trees, that is what is reported.

Observed (2026-12-04; 192,605 rows = 27,515 player-games x 7 checkpoints, and 412,725 rows for
the 15 read minutes of the band table). Main table, gru (seed mean) against the checkpoint
trees, pinball at 6, 12, ..., 42 minutes: points -0.9% to +0.3% (clearly ahead only at 36,
-0.9%), rebounds -0.3% to +0.6%, assists -0.5% to +0.7% (behind at 6 to 30), threes -0.6% to
-2.9% (all three seeds below the trees in all eight cells, 'all' included), minutes +0.3% to
+0.8% at 6 to 24, -0.7% and -0.8% at 30 and 36, +4.1% at 42 (0.471 against 0.453). The
difference is larger than the seed range in 9 of 35 cells: threes at all seven checkpoints,
assists at 12 (behind the trees) and points at 36 (ahead); none for minutes. Seed range as a
% of the trees: 0.3% to 1.5% for the four stats, 0.6% to 2.2% for minutes and 4.1% at 42
(gru_s44 0.483, gru_s43 0.464). The seed average of the quantiles (gru_ens) is what beats the
trees on minutes: -0.5% to -0.8% at 6 to 24, -2.3% and -2.7% at 30 and 36, +0.8% at 42;
points -0.2% to -1.5%; threes -0.8% to -3.1%. Inside 80%: points 0.77 to 0.81 and rebounds,
assists, threes 0.80 to 0.83 for trees, steptrees and gru alike; minutes 0.78 to 0.80 for gru
against 0.80 to 0.81 for the trees (the seeds range 0.74 to 0.85; gru_s44 is below 0.79 at
every checkpoint). Path check, gru against nohist: points within 0.2% at 6 to 24 and -0.3%,
-1.3%, -0.9% at 30, 36, 42; minutes within 0.6% at 6 to 24 and -0.9%, -2.3%, -3.3% at 30, 36,
42. Against steptrees: points within 0.3% at 6 to 24 and -0.4%, -1.3%, -1.0% at 30, 36, 42;
minutes within 0.5% at 6 to 24 (+0.5% at 24) and -0.9%, -1.6%, -1.0% at 30, 36, 42. The step
trees sit +0.1% to +0.4% from the checkpoint trees on points and +0.2% to +0.9% on minutes at
6 to 36, and +0.9% and +5.2% at 42 (posstrees docstring). Splits (gru mean against the
checkpoint trees, minutes pinball). Blowout rows: none at 6, 2.4% at 12, then 5.9%, 10.4%,
14.8%, 22.0%, 23.5% at 18 to 42. In blowouts the gru is +0.5% and +1.0% against the trees at
30 and 36, outside them -0.9% and -1.3% (the ensemble -1.2% and -0.8% in blowouts, -2.5% and
-3.3% outside); at 42 +8.0% in blowouts and +3.1% outside. Foul trouble: 1.6% to 5.2% of rows
(437 to 1,438); minutes -0.9% to +2.8% at 6 to 36 and +13.2% at 42 (496 rows, 0.538 against
0.475); points -2.8% to +1.1% at 6 to 36. Just back: 0.0% of rows at 6, 0.3% at 12 (85 rows),
13.6% at 18, 2.7%, 4.8%, 5.1%, 8.1% at 24 to 42; gru on minutes -2.5% at 30 (1,316 rows),
+0.1% to +0.5% at 18, 24, 36, +6.4% at 42 (the ensemble -4.0% at 30, -2.3% at 36). Time
bands, points miss of gru: 4.38 at 3 minutes, 3.70 at 15, 3.07 at 24, 2.06 at 36, 1.19 at 42,
0.73 at 45; smooth, no step at the checkpoint minutes. gru against steptrees: points within
0.3% at 3 to 24 and -0.6% to -1.8% from 27 on; minutes within 1.0% at 3 to 24 (+0.5% at 24)
and -0.6% to -1.9% from 27 on. Checkpoint models on points miss against gru: boosted within
0.7% at every checkpoint; pregame +0.3% at 6, +0.7% at 12, +2.7%, +2.9%, +6.9%, +9.2%, +14.1%
at 18 to 42; linear +2.8% to +13.9%.

Against expectation: points, rebounds and assists held within 1% as guessed, but the guessed
minutes gain of 0.3% to 2% at 12 to 36 is absent in the seed mean (+0.3% to +0.8% at 6 to 24,
-0.7% and -0.8% at 30 and 36) and shows only in the ensemble (-2.3% and -2.7% at 30 and 36).
Threes were better than guessed (0.6% to 2.9% below the trees, every cell). Minutes at 42 were
4.1% behind, the top of the guess (level or 0.5% to 3% higher): wrong. The number of cells
where the difference exceeds the seed range (9 of 35, 26%) is at the low end of the guess
(a quarter to a half), and they were threes, not minutes and points as guessed. Inside 80%
held for points, rebounds, assists and threes; minutes for the seed mean sit at 0.78 to 0.80,
inside the 78% to 84% guessed but 1 to 3 points under the trees at 30 and 36 (gru_s44 below
78% everywhere). Path check: held for points (within 1.3%); on minutes, gru is 1% to 4% better
than nohist at 30 to 42 as guessed except at 30 (0.9%), and level at 6 to 24; against steptrees
0% to 1.6% better at 30 to 42 on minutes (guessed 0% to 3%), level on points. Step trees near
the checkpoint trees (within 1%) held except minutes at 42. Splits: wrong on blowouts (the
GRU's gain over the trees on minutes at 30 and 36 is smaller in blowouts, not larger, and its
loss at 42 is bigger there); foul-trouble differences are noisy and mostly within 3% as
guessed, with +13% at 42 on 496 rows; just back: the share of rows is 13.6% at 18 minutes and
8.1% at 42 against 2% to 6% guessed (the rule counts anyone back from a 6-minute rest, which
includes the start of the second quarter and the second half), and the gain on minutes is not
1% to 3% except -2.5% at 30. Time bands: smooth with no checkpoint step, as guessed; gru and
steptrees within 1.5% held only to 24 minutes (1.6% to 1.9% from 33 minutes on minutes, 1.8%
at 45 on points); checkpoint models: boosted on the possession line as guessed, pregame and
linear 0.3% to 14% above, below the guessed 2% to 30% at most minutes. In short, the network
ties the trees on points, rebounds and assists, is ahead on threes, and, as an average of
seeds, ahead on minutes in the second half; one seed alone is not.

Review (2026-12-04, after the run; nothing above was changed). The tables were recomputed with
separate code from the two predictions files: median miss and pinball agree to 8 decimals in
all 440 cells of the main table, inside80 within 0.0004 in the 24 cells checked. Row set: the
same 27,515 player-games as ingame_predictions.parquet at each checkpoint, finals that file's,
no fallback rows (0 of 412,725 reads). Two things were added to this script and it was rerun;
every earlier row of possession_scores.parquet came out identical.
- ck_ens: the saved trees' and checkpoint network's quantiles averaged, the like-for-like
  yardstick for gru_ens (an average too). ck_ens against the trees, pinball: minutes -0.6% to
  -0.9% at 6 to 24, -1.7% and -2.2% at 30 and 36, -1.1% at 42; points -0.2% to -0.9% at 6 to
  36. gru_ens against ck_ens: minutes within 0.25% at 6 to 24, -0.6% and -0.5% at 30 and 36,
  +2.0% at 42; points within 0.2% to 30, -0.6% and -1.0% at 36 and 42; rebounds and assists
  within 0.5%; threes -0.4% to -2.6% at every checkpoint. So the ensemble's lead over the
  trees on minutes is mostly what averaging two checkpoint models also gives; about half a
  percent at 30 and 36 is left, and the lead on threes stays.
- Split 'floor flag differs': the step read has the player on the floor and the checkpoint
  table has him off at the clock, or the reverse (a substitution in the gap; the step is 8.5
  to 9.3 seconds behind the clock at 6, 18, 30, 42 and 0.7 to 0.8 at 12, 24, 36). Rows: 3.3%,
  0.3%, 4.0%, 0.5%, 2.9%, 0.3%, 3.1% at 6 to 42. At 42 on those 852 rows minutes pinball is
  0.394 for the trees and 0.96 to 1.08 for the possession models; on the other rows gru_ens
  is 3.1% ahead of the trees (0.440 against 0.455), the seed mean level (+0.1%) and the step
  trees 0.9% behind. So the minute-42 results above (minutes +4.1% for the seed mean, +5.2%
  for the step trees, and the +8%, +13% and +6% of the blowout, foul-trouble and just-back
  rows at 42) are this handicap. The path check does not depend on it: on rows without a
  differing flag gru is 1.0%, 2.3% and 2.9% better than nohist on minutes at 30, 36, 42.
- Noise. Resampling the 2024-25 games 1,000 times gives a 95% interval of about plus or
  minus 0.3 to 0.5 points of a percent on a pinball difference between two models at one
  checkpoint (1.0 for minutes at 42), smaller than the seed range on minutes (0.7 to 2.2, 4.1
  at 42). Seed by seed against the trees on minutes at 30 and 36: gru_s42 -1.3% and -1.7%,
  gru_s43 -0.9% and -1.1%, gru_s44 +0.1% and +0.5%. Against nohist at 36 and 42 all three
  seeds are better (1.1% to 3.2% and 1.0% to 4.8%); at 30 two of three.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
from charts import MUTED, SERIES, TEXT, save, style, titled

TIDY = Path("data/tidy_long")
SEED = 42
QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]
Q_NAMES = [f"q{int(round(t * 100)):02d}" for t in QUANTILES]
TARGETS = ["minutes", "pts", "reb", "ast", "fg3m"]
INTEGER = {"pts", "reb", "ast", "fg3m"}
KEYS = ["espn_game_id", "espn_player_id"]
CHECKPOINTS = [6, 12, 18, 24, 30, 36, 42]
READ_MINUTES = list(range(3, 46, 3))
SAVED = ["linear", "pregame", "boosted", "network"]
CK_ENS = "ck_ens"  # review: boosted and network quantiles averaged, to weigh gru_ens against
OLD = [*SAVED, CK_ENS]
SEEDS = ["gru_s42", "gru_s43", "gru_s44"]
NOHIST = ["nohist", "nohist_s43", "nohist_s44"]  # history hidden, seeds 42, 43, 44
POSS = ["steptrees", *NOHIST, "gru_reset", *SEEDS, "gru_ens", "attn"]
BLOWOUT_MARGIN = 20
FOUL_RULE = {6: 2, 12: 2, 18: 3, 24: 3, 30: 4, 36: 4, 42: 5}
JUST_BACK_REST, JUST_BACK_STRETCH = 6.0, 3.0
METRICS = ["median_miss", "pinball", "inside80"]
LABEL = {
    "linear": "straight line (D8-style)", "pregame": "pre-game rule",
    "boosted": "boosted trees (checkpoints)", "network": "sequence network (checkpoints)",
    "steptrees": "boosted trees at every possession", "nohist": "network, history hidden",
    "gru": "possession GRU (mean of 3 seeds)", "gru_ens": "possession GRU (seeds averaged)",
    CK_ENS: "checkpoint trees and network averaged",
    "nohist3": "network, history hidden (mean of 3 seeds)", "attn": "possession attention",
}  # fmt: skip
FLOOR_NOTE = (
    "Floor flag differs = the possession step read for the checkpoint has the player on (or "
    "off) the floor while the checkpoint table has the opposite at the checkpoint clock: a "
    "substitution fell between the end of the last possession and the checkpoint."
)
SPLIT_NOTE = (
    f"Blowout = absolute margin of {BLOWOUT_MARGIN}+ at the checkpoint. Foul trouble = personal "
    "fouls so far of 2+ at 6 or 12 minutes, 3+ at 18 or 24, 4+ at 30 or 36, 5+ at 42 (the rule of "
    f"eda/ingame_scores.py). Just back = on the floor, current stretch <= {JUST_BACK_STRETCH:g} "
    f"minutes, played before, and the rest before it >= {JUST_BACK_REST:g} game minutes."
)


def final_col(target: str) -> str:
    return "final_min" if target == "minutes" else f"final_{target}"


def cdf_at(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(result <= x) from 19 quantiles, straight lines between them, outer tails padded."""
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], QUANTILES, [1.0]])
    idx = np.clip((knots <= x[:, None]).sum(axis=1), 1, len(levels) - 1)
    rows = np.arange(len(x))
    lo_v, hi_v = knots[rows, idx - 1], knots[rows, idx]
    width = hi_v - lo_v
    frac = np.where(width > 0, (x - lo_v) / np.where(width > 0, width, 1.0), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    return levels[idx - 1] + frac * (levels[idx] - levels[idx - 1])


def inside80(y: np.ndarray, q: np.ndarray, integer: bool) -> float:
    if integer:
        below, above = cdf_at(q, y - 0.5), cdf_at(q, y + 0.5)
        below = np.where(y <= 0, 0.0, below)
        pos = below + np.random.default_rng(SEED).uniform(size=len(y)) * (above - below)
    else:
        pos = cdf_at(q, y)
    return float(((pos >= 0.1) & (pos < 0.9)).mean())


def score(y: np.ndarray, q: np.ndarray, integer: bool) -> dict:
    taus = np.array(QUANTILES)[None, :]
    diff = y[:, None] - q
    return {
        "median_miss": float(np.abs(y - q[:, QUANTILES.index(0.5)]).mean()),
        "pinball": float(np.maximum(taus * diff, (taus - 1) * diff).mean()),
        "inside80": inside80(y, q, integer),
    }


# ---------------------------------------------------------------------------------------
# Data


def just_back_flags(p: pd.DataFrame) -> np.ndarray:
    """Per row of p (possession reads): the 'just back' flag, from the sequence's stretch
    columns at the read step and the last off-floor step before the current stretch."""
    from nbaprops import possseq as ps

    ss = ps.load_season(TIDY, 2025, mmap=False)
    ix = ss.index.assign(pos=np.arange(len(ss.index)))
    ix["espn_game_id"] = ix.espn_game_id.astype(str)
    ix["espn_player_id"] = ix.espn_player_id.astype(str)
    m = p[KEYS].merge(ix[[*KEYS, "pos"]], on=KEYS, how="left", validate="many_to_one")
    pos = m.pos.to_numpy(int)
    off = ss.index.offset.to_numpy()[pos]
    k = p.step.to_numpy(int)
    c = ps.COL
    on_col, st_col = c["on_floor_now"], c["on_stretch_min"]
    offs_col, fl_col = c["off_stretch_min"], c["floor_min"]
    out = np.zeros(len(p), bool)
    cache: dict[int, np.ndarray] = {}
    for i in range(len(p)):
        kk = k[i]
        row = ss.X[off[i] + kk].astype(np.float32)
        if row[on_col] < 0.5 or row[st_col] > JUST_BACK_STRETCH:
            continue
        if row[fl_col] - row[st_col] <= 0.05:  # had not played before this stretch
            continue
        seq = pos[i]
        if seq not in cache:
            o, n = off[i], int(ss.index.length.iat[seq])
            cache = {seq: ss.X[o : o + n].astype(np.float32)}
        x = cache[seq][: kk + 1]
        was_off = np.nonzero(x[:, on_col] < 0.5)[0]
        if len(was_off):
            out[i] = x[was_off[-1], offs_col] >= JUST_BACK_REST
    return out


def floor_flag_differs(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per row of p (checkpoint reads): whether on_floor_now at the possession step differs
    from the checkpoint table's on_floor, and the seconds from the step's time to the
    checkpoint clock (the step time is stored in half precision, so about 2 seconds coarse
    late in a game)."""
    from nbaprops import possseq as ps

    ss = ps.load_season(TIDY, 2025, mmap=True)
    ix = ss.index.assign(pos=np.arange(len(ss.index)))
    ix[KEYS] = ix[KEYS].astype(str)
    m = p[KEYS].merge(ix[[*KEYS, "offset"]], on=KEYS, how="left", validate="many_to_one")
    x = np.asarray(ss.X[(m.offset.to_numpy(np.int64) + p.step.to_numpy(np.int64))], np.float32)
    ck = pd.read_parquet(
        TIDY / "ingame_checkpoints.parquet",
        columns=[*KEYS, "season", "checkpoint", "on_floor"],
        filters=[("season", "==", 2025)],
    )
    ck = ck[ck.season == 2025].drop(columns="season")
    ck[KEYS] = ck[KEYS].astype(str)
    c = p[[*KEYS, "read_minute"]].merge(
        ck.rename(columns={"checkpoint": "read_minute"}), on=[*KEYS, "read_minute"], how="left",
        validate="one_to_one",
    )  # fmt: skip
    if c.on_floor.isna().any():
        raise SystemExit("checkpoint rows missing from ingame_checkpoints.parquet")
    on_now = x[:, ps.COL["on_floor_now"]] > 0.5
    lag = p.read_minute.to_numpy(float) * 60.0 - x[:, ps.COL["t_min"]].astype(float) * 60.0
    return on_now != c.on_floor.to_numpy(bool), lag


def load() -> tuple[pd.DataFrame, list[str]]:
    names = pq.read_schema(TIDY / "ingame_predictions.parquet").names
    old_cols = [
        c for c in names if c.startswith(tuple(f"{m}__" for m in SAVED)) and "__mid" not in c
    ]
    old = pd.read_parquet(
        TIDY / "ingame_predictions.parquet",
        columns=[*KEYS, "season", "checkpoint", "margin", "pf", *old_cols],
        filters=[("season", "<=", 2025)],
    )
    old = old[old.season <= 2025].drop(columns="season")
    old[KEYS] = old[KEYS].astype(str)
    p = pd.read_parquet(TIDY / "possession_predictions.parquet", filters=[("season", "<=", 2025)])
    p = p[p.season <= 2025].reset_index(drop=True)
    p[KEYS] = p[KEYS].astype(str)
    models = [m for m in POSS if f"{m}__pts__q50" in p]
    if "steptrees" not in models:
        raise SystemExit("steptrees columns missing: run nbaprops.posstrees first")
    p = p.merge(
        old.rename(columns={"checkpoint": "read_minute"}),
        on=[*KEYS, "read_minute"], how="left", validate="one_to_one",
    )  # fmt: skip
    ck = p.read_minute.isin(CHECKPOINTS)
    if p.loc[ck, "boosted__pts__q50"].isna().any():
        raise SystemExit("checkpoint rows without saved checkpoint-model columns")
    ens = {}
    for target in TARGETS:  # review: the two saved checkpoint models' quantiles averaged
        both = (qmat(p, "boosted", target) + qmat(p, "network", target)) / 2.0
        both = np.sort(both, axis=1)
        for i, n in enumerate(Q_NAMES):
            ens[f"{CK_ENS}__{target}__{n}"] = both[:, i]
    p = pd.concat([p, pd.DataFrame(ens, index=p.index)], axis=1)
    p["blowout"] = p.margin.abs() >= BLOWOUT_MARGIN
    p["foul_trouble"] = p.pf >= p.read_minute.map(FOUL_RULE)
    p["just_back"] = False
    jb = just_back_flags(p[ck].reset_index())
    p.loc[ck, "just_back"] = jb
    p["floor_differs"], p["lag_seconds"] = False, np.nan
    fd, lag = floor_flag_differs(p[ck].reset_index())
    p.loc[ck, "floor_differs"] = fd
    p.loc[ck, "lag_seconds"] = lag
    print(f"models: {OLD} + {models}; rows {len(p):,} = {p[KEYS].drop_duplicates().shape[0]:,} "
          f"player-games x {p.read_minute.nunique()} read minutes")  # fmt: skip
    return p, models


# ---------------------------------------------------------------------------------------
# Scores


def qmat(p: pd.DataFrame, model: str, target: str) -> np.ndarray:
    return p[[f"{model}__{target}__{n}" for n in Q_NAMES]].to_numpy(float)


def score_models(p: pd.DataFrame, models: list[str], mask: np.ndarray, minutes: list[int],
                 split: str, group: str, with_old: bool = True) -> list[dict]:  # fmt: skip
    """Rows of scores per model, target and read minute (0 = the seven checkpoints together,
    only when `minutes` holds checkpoints)."""
    rows = []
    names = [*(OLD if with_old else []), *models]
    for target in TARGETS:
        y = p[final_col(target)].to_numpy(float)
        for model in names:
            q = qmat(p, model, target)
            groups = [(m, mask & (p.read_minute == m).to_numpy()) for m in minutes]
            if set(minutes) <= set(CHECKPOINTS):
                groups.append((0, mask & p.read_minute.isin(CHECKPOINTS).to_numpy()))
            for m, k in groups:
                if k.sum() == 0:
                    continue
                rows.append({"split": split, "group": group, "target": target,
                             "read_minute": m, "model": model, "n": int(k.sum())}
                            | score(y[k], q[k], target in INTEGER))  # fmt: skip
    return rows


def add_gru_mean(t: pd.DataFrame, seeds=None, name: str = "gru") -> pd.DataFrame:
    """Rows for 'gru' (or `name`): the mean of the seeds' scores, with min and max across
    seeds."""
    s = t[t.model.isin(SEEDS if seeds is None else seeds)]
    key = ["split", "group", "target", "read_minute"]
    agg = s.groupby(key).agg(n=("n", "first"), **{
        f"{m}": (m, "mean") for m in METRICS
    }, **{f"{m}_seed_min": (m, "min") for m in METRICS},
       **{f"{m}_seed_max": (m, "max") for m in METRICS}).reset_index()  # fmt: skip
    agg["model"] = name
    return pd.concat([t, agg], ignore_index=True)


def wide(t: pd.DataFrame, target: str, metric: str, models: list[str], split="all",
         group="all", minutes=None) -> pd.DataFrame:  # fmt: skip
    s = t[(t.target == target) & (t.split == split) & (t.group == group)]
    if minutes is not None:
        s = s[s.read_minute.isin(minutes)]
    piv = s.pivot(index="read_minute", columns="model", values=metric)
    cols = [m for m in models if m in piv]
    out = piv[cols]
    n = s[s.model == cols[0]].set_index("read_minute").n
    out.insert(0, "n", n)
    out.index = ["all" if i == 0 else i for i in out.index]
    return out


def markdown(df: pd.DataFrame, nd: int = 3, first: str = "minute") -> str:
    df = df.round(nd).reset_index()
    df = df.rename(columns={df.columns[0]: first})
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def show(title: str, df: pd.DataFrame, nd: int = 3, first: str = "minute") -> None:
    print(f"\n{title}")
    print(markdown(df, nd, first))


def vs_trees(t: pd.DataFrame) -> pd.DataFrame:
    """gru (seed mean) against the checkpoint trees: % difference in pinball, the seed range
    as a % of the trees, and whether the difference is bigger than that range."""
    s = t[(t.split == "all") & (t.group == "all") & (t.read_minute.isin([0, *CHECKPOINTS]))]
    g = s[s.model == "gru"].set_index(["target", "read_minute"])
    b = s[s.model == "boosted"].set_index(["target", "read_minute"])
    out = pd.DataFrame(index=g.index)
    out["boosted"] = b.pinball
    out["gru_mean"] = g.pinball
    out["diff_pct"] = (g.pinball / b.pinball - 1) * 100
    out["seed_range_pct"] = (g.pinball_seed_max - g.pinball_seed_min) / b.pinball * 100
    out["bigger_than_range"] = out.diff_pct.abs() > out.seed_range_pct
    seeds = s[s.model.isin(SEEDS)].pivot(index=["target", "read_minute"], columns="model",
                                         values="pinball")  # fmt: skip
    below = seeds.lt(b.pinball, axis=0).sum(axis=1)
    out["seeds_below_trees"] = below
    return out


def path_check(t: pd.DataFrame, other: str) -> pd.DataFrame:
    s = t[(t.split == "all") & (t.group == "all") & (t.read_minute.isin([0, *CHECKPOINTS]))]
    g = s[s.model == "gru"].set_index(["target", "read_minute"])
    o = s[s.model == other].set_index(["target", "read_minute"])
    out = pd.DataFrame(index=g.index)
    out["gru_pinball"] = g.pinball
    out[f"{other}_pinball"] = o.pinball
    out["pinball_diff_pct"] = (g.pinball / o.pinball - 1) * 100
    out["gru_miss"] = g.median_miss
    out[f"{other}_miss"] = o.median_miss
    out["miss_diff_pct"] = (g.median_miss / o.median_miss - 1) * 100
    out["gru_inside80"] = g.inside80
    out[f"{other}_inside80"] = o.inside80
    return out


# ---------------------------------------------------------------------------------------
# Chart


def hover(model: str) -> str:
    return "%{x} min: %{y:.2f} points<extra>" + LABEL[model] + "</extra>"


def chart(t: pd.DataFrame) -> None:
    s = t[(t.target == "pts") & (t.split == "all") & (t.group == "all") & (t.read_minute > 0)]
    poss = [("gru", SERIES[0]), ("gru_ens", SERIES[5]), ("nohist", SERIES[2]),
            ("steptrees", SERIES[3])]  # fmt: skip
    old = [("linear", SERIES[4]), ("pregame", MUTED), ("boosted", SERIES[1]),
           ("network", "#7a4fd0")]  # fmt: skip
    fig = go.Figure()
    for model, color in poss:
        d = s[s.model == model].sort_values("read_minute")
        fig.add_scatter(
            x=d.read_minute,
            y=d.median_miss,
            mode="lines",
            name=LABEL[model],
            line=dict(color=color, width=2.5),
            hovertemplate=hover(model),
        )
    for model, color in old:
        d = s[s.model == model].sort_values("read_minute")
        fig.add_scatter(
            x=d.read_minute,
            y=d.median_miss,
            mode="lines+markers",
            name=LABEL[model],
            line=dict(color=color, width=1.5, dash="dot"),
            marker=dict(size=8),
            hovertemplate=hover(model),
        )
    fig.update_xaxes(title="Game minute of the read (48-minute game)", tickvals=READ_MINUTES)
    fig.update_yaxes(title="Average miss of final points (points)", rangemode="tozero")
    n = int(s[s.model == "gru"].n.iloc[0])
    fig.update_layout(legend=dict(font=dict(color=TEXT)), font=dict(color=MUTED))
    style(
        fig,
        titled(
            "How far off is the final points total, by game minute? 2024-25 season",
            "One unit = one player-game at one read minute; each minute scores "
            f"{n:,} player-games. Miss = average absolute gap between the final total and "
            "the model's 50% quantile (median). Solid lines: possession models, read at "
            "every 3 game minutes; dotted lines with markers: checkpoint models, read at "
            "6, 12, ..., 42. Lower is better.",
        ),
    )
    save(fig, "possession_points_miss.html")


# ---------------------------------------------------------------------------------------


def main() -> None:
    pd.set_option("display.width", 250)
    p, models = load()
    ck_mask = p.read_minute.isin(CHECKPOINTS).to_numpy()
    allrows = np.ones(len(p), bool)
    rows = score_models(p, models, ck_mask, CHECKPOINTS, "all", "all")
    rows += score_models(p, models, allrows, READ_MINUTES, "band", "all", with_old=False)
    flags = {"blowout": "blowout", "foul_trouble": "foul trouble", "just_back": "just back",
             "floor_differs": "floor flag differs"}  # fmt: skip
    split_n = []
    for col, name in flags.items():
        f = p[col].to_numpy()
        for g, m in [(name, f), (f"not {name}", ~f)]:
            rows += score_models(p, models, ck_mask & m, CHECKPOINTS, name, g)
        n = p[ck_mask].groupby("read_minute")[col].agg(["sum", "size"])
        n["share"] = n["sum"] / n["size"]
        split_n.append((name, n))
    t = pd.DataFrame(rows)
    # the band table also has the checkpoint minutes; keep the 'all' split of the main table
    t = add_gru_mean(t)
    three = all(m in models for m in NOHIST)
    if three:
        t = add_gru_mean(t, NOHIST, "nohist3")
    t.to_parquet(TIDY / "possession_scores.parquet", index=False)

    order = ["linear", "pregame", "boosted", "network", CK_ENS, "steptrees", *NOHIST, "nohist3",
             "gru_reset", *SEEDS, "gru", "gru_ens", "attn"]  # fmt: skip
    print("\nTABLE 1. 2025, seven checkpoints plus all of them ('all'). gru = mean of the three "
          "seeds' scores. median_miss, pinball and inside80 of the final total.")  # fmt: skip
    for target in TARGETS:
        for metric in METRICS:
            show(f"{target}, {metric}:", wide(t, target, metric, order, minutes=[0, *CHECKPOINTS]))
    v = vs_trees(t)
    show("gru (seed mean) against the checkpoint trees, pinball (% difference; seed range as a "
         "% of the trees; bigger = |diff| above the range; seeds_below_trees of 3):",
         v.reset_index().set_index("target"), first="target")  # fmt: skip
    print(f"\ncells where |diff| > seed range: {int(v.bigger_than_range.sum())} of {len(v)}"
          f" (excluding 'all': "
          f"{int(v[v.index.get_level_values(1) > 0].bigger_than_range.sum())} of "
          f"{int((v.index.get_level_values(1) > 0).sum())})")  # fmt: skip

    v1 = TIDY / "possession_scores_v1.parquet"
    if v1.exists():  # the first round: read at the last possession ended by the clock
        o = pd.read_parquet(v1)
        key = ["target", "read_minute", "model"]
        both = t[(t.split == "all") & (t.group == "all")].merge(
            o[(o.split == "all") & (o.group == "all")][[*key, "pinball"]],
            on=key,
            suffixes=("", "_v1"),
        )
        both["pct"] = (both.pinball / both.pinball_v1 - 1) * 100
        print("\nBEFORE AND AFTER. Pinball now (read at the clock step, refitted) against the "
              "first round (read at the last possession ended by the clock), % change; negative "
              "= better now.")  # fmt: skip
        for target in TARGETS:
            piv = both[both.target == target].pivot(index="read_minute", columns="model",
                                                    values="pct")  # fmt: skip
            cols = [m for m in ["steptrees", "nohist", *SEEDS, "gru", "gru_ens"] if m in piv]
            piv.index = ["all" if i == 0 else i for i in piv.index]
            show(f"{target}, % change in pinball:", piv[cols], nd=2)

    if "attn" in models:
        a = t[(t.split == "all") & (t.group == "all")]
        for target in TARGETS:
            w = a[a.target == target].pivot(index="read_minute", columns="model", values="pinball")
            cmp = pd.DataFrame({
                "attn": w["attn"], "gru_s42": w["gru_s42"], "gru": w["gru"],
                "vs_gru_s42_pct": (w["attn"] / w["gru_s42"] - 1) * 100,
                "vs_gru_mean_pct": (w["attn"] / w["gru"] - 1) * 100,
                "vs_trees_pct": (w["attn"] / w["boosted"] - 1) * 100,
            })  # fmt: skip
            cmp.index = ["all" if i == 0 else i for i in cmp.index]
            show(f"ATTENTION (seed 42) against the GRU and the checkpoint trees, {target}:", cmp)

    for other in ["nohist3" if three else "nohist", "steptrees"]:
        pc = path_check(t, other)
        print(f"\nTABLE 2. Path check: gru (seed mean) against {other}.")
        for target in TARGETS:
            show(f"{target}:", pc.loc[target].round(3))

    print(f"\nSPLITS. {SPLIT_NOTE} {FLOOR_NOTE}")
    lag = p[ck_mask].groupby("read_minute").lag_seconds.agg(["mean", "median"])
    show("seconds from the possession step read to the checkpoint clock:", lag, nd=1)
    for name, n in split_n:
        print(f"\nrows in '{name}' per checkpoint:")
        print(markdown(n.rename(columns={"sum": name, "size": "all rows"})))
        if n["sum"].sum() == 0:
            print("no rows in this group: split not scored")
            continue
        for target in ["minutes", "pts", "reb", "ast", "fg3m"]:
            for g in [name, f"not {name}"]:
                show(f"{name} split, {target}, group '{g}', pinball:",
                     wide(t, target, "pinball", ["linear", "pregame", "boosted", "network",
                                                 CK_ENS, "steptrees", "nohist", "gru", "gru_ens",
                                                 "attn"],
                          split=name, group=g, minutes=[0, *CHECKPOINTS]))  # fmt: skip
    print("\nTIME BANDS (every 3 game minutes, possession models, all rows).")
    for target in ["minutes", "pts"]:
        for metric in ["median_miss", "pinball", "inside80"]:
            cols = ["steptrees", "nohist", "gru_reset", *SEEDS, "gru", "gru_ens", "attn"]
            show(f"{target}, {metric}:",
                 wide(t, target, metric, cols, split="band", minutes=READ_MINUTES))  # fmt: skip
    for target in ["reb", "ast", "fg3m"]:
        show(f"{target}, pinball:",
             wide(t, target, "pinball", ["steptrees", "nohist", "gru", "gru_ens"],
                  split="band", minutes=READ_MINUTES))  # fmt: skip
    chart(t)
    print(f"\nwrote {TIDY / 'possession_scores.parquet'}")


if __name__ == "__main__":
    main()
