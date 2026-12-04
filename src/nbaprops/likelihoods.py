"""Likelihoods for markets: the chance a player clears a mark, from the simulation's draws.

    uv run --group model python -m nbaprops.likelihoods --tidy-dir data/tidy_long
        [--forecast-dir DIR] [--version B] [--draws 2000] [--out-dir DIR] [--allow-after-2025]
    uv run --group model python -m nbaprops.likelihoods --tidy-dir data/tidy_long --check
        [--version B] [--draws 2000]

Plan step 4. The draws come from forecast.iter_draws (version B by default, A available), which
yields chunk by chunk; a chunk is reduced to chances and dropped, so no set of draws is ever
stored. Chances are shares of the draws, so each carries Monte Carlo noise of up to
sqrt(0.25 / draws) = 1.1 points at 2,000 draws (less for chances near 0 or 1). seed 42 (the
draws' rule: a chunk's random numbers depend on its first row), so the same rows in the same
order repeat exactly. Steals and blocks are not simulated.

Definition of "clearing" (the one rule used everywhere in this file). Counts are whole numbers.
  over      the total is STRICTLY MORE than the mark: total > mark. A half-point mark 24.5 is
            cleared by 25 or more; a whole-number mark 25 is cleared by 26 or more (25 exactly
            is a push and does not clear).
  at_least  total >= mark. For 24.5 this equals "over" (25 or more); for the whole number 25 it
            is 25 or more. The ladders below are "at least" marks ("20+" = 20 or more).
chance_over(..., mark, kind="over" or "at_least") returns either, for any series and mark.

Series by name: "minutes", "pts", "reb", "ast", "fg3m", or any sum joined by "+" of pts, reb,
ast, fg3m ("pts+reb", "pts+reb+ast", "pts+ast+fg3m", ...). A mark is one number for every
row or one number per row; the rows are the player-games given by predicted minutes (n,) and
per-36 rates (n, 4: pts, reb, ast, fg3m), with the minutes input replaceable as in
forecast.iter_draws (fixed_minutes) so the scenario step can call the same functions.

Double-double and triple-double: 10 or more in two (three) of pts, reb, ast. Steals and blocks
are not simulated, so a double-double made with 10+ steals or blocks (rare) is not counted;
the check below scores the simulation against the same pts, reb, ast definition, so it is a
like-for-like test, but a real "double-double" in a box score can be very slightly more common.

Ladders (the chosen marks, "at least k"; written to the likelihood table):
  pts           10, 15, 20, 25, 30, 35, 40
  reb           4, 5, ..., 14
  ast           4, 5, ..., 12
  fg3m          1, 2, ..., 6
  pts+reb       15, 20, ..., 45
  pts+reb+ast   20, 25, ..., 50
plus "double_double" and "triple_double" (at_least = 1 there, meaning the event happens).

Forecast table. Run on a forecast (forecast.py writes forecast_inputs.parquet and
forecast_info.json), this writes <out-dir>/forecast_likelihoods.parquet, LONG: as_of, the ids,
game_date, days_ahead, series, at_least, chance, one row per player-game and mark. The
parameters are refitted exactly as forecast.make_forecast does (forecast.oos_rows on the
walk-forward file named in forecast_info.json, simulation fitted on those rows), so the chances
come from the same simulation as the forecast's simA / simB ranges; forecast.py is not edited.
An as-of date after 2025-06-30 stops the run unless --allow-after-2025.

The check (--check). Predictions: fold "validation" (2024-25) of walkforward_ahead.parquet (the
ahead model, no late groups, no line). Simulation parameters: simulate.fit_params on the walk
fold only, as nbaprops.simulate does. Every ladder mark and the two double events are stated
for every validation player-game and compared with whether it happened; the base-rate baseline
for the Brier score is the walk fold's own share for the same mark. Written to
<tidy-dir>/likelihood_check_validation.parquet (one row per player-game and mark: ids,
pred_minutes, series, at_least, chance, happened, base_rate; 2025 rows only). The calibration
tables, Brier scores, minutes-tier split and the chart are made from that file by
eda/likelihood_check.py (no refit there).

Expected (written 2026-12-03, before the first run). Overall the stated chances sit close to
the diagonal: in each bin the observed share within about 3 points of the stated mean, and the
Brier score clearly better than the base rate (a skill of 20% to 50% depending on the mark; the
players differ a lot, the base rate ignores that). Where it breaks: the simulation's range is
known to be slightly narrow for bench players and for points, so (1) for bench players (predicted
minutes under 15) and for high points marks (30+, 35+, 40+) the chances are too confident at the
extremes: stated 0%-5% happen a bit more than 5% of the time and stated 90%+ a bit less than
90%, the gap a few points; (2) the 15-to-28 and 28-and-over tiers closer to the diagonal than
bench. Double-doubles and triple-doubles: well calibrated in the middle, but the rare end
(stated under 5%) probably happen somewhat more often than stated (the count tails of the
negative binomial are the thinnest part of the range); skill positive. Version A and B agree
exactly on every single-stat points mark (their points draws are identical by design); they
differ only on marks involving reb, ast or fg3m.

Observed (2026-12-03; --check, ahead model, version B, 2,000 draws, 28,265 validation player-
games, 1,384,985 stated chances; about 6 minutes through the lock). Overall close to the
diagonal: in 12 fixed bins (0-5% ... 95-100%) the gap (observed minus stated) is within 3 points
for pts and reb (largest 2.9 and 0.7 points), up to -2.6 points for ast and -2.5 for fg3m (a bit
over-stated in the middle), and up to +2.2 points for the combined totals (a bit under-stated
from 50% up). Brier skill against the walk fold's base rate: ast 0.352, combined 0.392, events
0.280, fg3m 0.255, pts 0.360, reb 0.315; double-double 0.289, triple-double 0.143; falls with
the mark (points 10+ 0.381 down to 40+ -0.007). Against expectation: (1) bench players (under 15
predicted minutes) are NOT miscalibrated: every bin within 2 points except the 70-80% bin (18
chances); their skill is highest (0.36 to 0.71 by family) because most of their marks are near
0%. (2) High points marks (30+, 35+, 40+) are over-stated, not under-stated, in the tail: for
28+ minute players, stated 20-30% happens 20.3%, 30-40% happens 31.1%, stated 10-20% happens
10.3%; the simulated points range is a little WIDE at the top, not narrow. (3) The extremes:
stated 90%+ is close to stated in most families (28+ minutes: pts 94.9% observed against 94.5%
stated) with one exception: fg3m 90-95% is over-stated by about 2 points (0.906 observed against
0.924 stated, 2,475 chances). Stated chances under 10% are over-stated for high points marks:
for 30+, 35+ and 40+ at 28+ minutes the 5-10% bin has 4.6% observed against 7.3% stated (3,951
chances). (4) Events: the rare end is fine (stated 0-5%: 0.7% against 0.6%), the middle 30-80% is
UNDER-stated by 2 to 7 points (observed above stated; the 60-80% bins hold only 207 and 173
chances). The narrow range does not distort the likelihoods enough to need fixing; nothing is
changed in simulate.py. The tables are in eda/likelihood_check.py's output.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import forecast, simulate
from nbaprops.statmodel import STATS, VALIDATION

LADDERS: dict[str, list[int]] = {
    "pts": [10, 15, 20, 25, 30, 35, 40],
    "reb": list(range(4, 15)),
    "ast": list(range(4, 13)),
    "fg3m": list(range(1, 7)),
    "pts+reb": list(range(15, 50, 5)),
    "pts+reb+ast": list(range(20, 55, 5)),
}
EVENTS = ["double_double", "triple_double"]
TENS = 10  # a double-double is 10+ in two of pts, reb, ast
CHECK_FILE = "likelihood_check_validation.parquet"
KEYS = ["as_of", "espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]


# --------------------------------------------------------------------------- definitions


def parts_of(series: str) -> list[str]:
    """The pieces of a series name: "minutes", or stats joined by "+"."""
    if series == "minutes":
        return ["minutes"]
    parts = series.split("+")
    bad = [p for p in parts if p not in STATS]
    if bad or len(set(parts)) != len(parts):
        raise ValueError(f"unknown or repeated series {series!r}; use minutes or sums of {STATS}")
    return parts


def threshold(mark, kind: str = "over") -> np.ndarray:
    """Smallest whole total that clears the mark: over -> floor(mark) + 1 (24.5 -> 25, 25 -> 26);
    at_least -> ceil(mark) (24.5 -> 25, 25 -> 25)."""
    mark = np.asarray(mark, float)
    if kind == "over":
        return np.floor(mark).astype(int) + 1
    if kind == "at_least":
        return np.ceil(mark).astype(int)
    raise ValueError("kind must be 'over' or 'at_least'")


def series_total(minutes: np.ndarray, counts: np.ndarray, series: str) -> np.ndarray:
    """Draws (n, N) of a series from minutes (n, N) and counts (n, 4, N)."""
    if series == "minutes":
        return np.asarray(minutes)
    return sum(counts[:, STATS.index(p), :] for p in parts_of(series))


def chance_from_draws(total: np.ndarray, mark, kind: str = "over") -> np.ndarray:
    """Share of the draws (n, N) that clear the mark (one number, or one per row)."""
    need = threshold(mark, kind)
    if need.ndim == 1:
        need = need[:, None]
    return (total >= need).mean(axis=1)


def event_draws(counts: np.ndarray, event: str) -> np.ndarray:
    """Boolean (n, N): a double-double (two of pts, reb, ast at 10+) or triple-double."""
    tens = (counts[:, :3, :] >= TENS).sum(axis=1)
    return tens >= (2 if event == "double_double" else 3)


# --------------------------------------------------------------------------- from the draws


def chance_over(
    params: simulate.Params,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    series: str,
    mark,
    n_draws: int = 2000,
    version: str = "B",
    fixed_minutes: np.ndarray | None = None,
    kind: str = "over",
) -> np.ndarray:
    """Chance that each row's `series` clears `mark` (a number, or one number per row), by the
    definition in the module docstring. Draws are made chunk by chunk and not kept."""
    parts_of(series)  # fail early on a bad name
    mark = np.asarray(mark, float)
    out = []
    for start, minutes, counts in forecast.iter_draws(
        params, pred_minutes, rate36, n_draws, version, fixed_minutes
    ):
        m = mark if mark.ndim == 0 else mark[start : start + len(minutes)]
        out.append(chance_from_draws(series_total(minutes, counts, series), m, kind))
    return np.concatenate(out) if out else np.empty(0)


def chance_at_least(params, pred_minutes, rate36, series, mark, **kw) -> np.ndarray:
    """chance_over with kind="at_least"."""
    return chance_over(params, pred_minutes, rate36, series, mark, kind="at_least", **kw)


def iter_ladder_chances(
    params: simulate.Params,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    ladders: dict[str, list[int]] | None = None,
    n_draws: int = 2000,
    version: str = "B",
    fixed_minutes: np.ndarray | None = None,
    events: bool = True,
) -> Iterator[tuple[int, dict[tuple[str, int], np.ndarray]]]:
    """Yield (first row, {(series, k): chance of k or more}) per chunk; the event chances are
    keyed (event, 1). Nothing is stored beyond the chunk."""
    ladders = LADDERS if ladders is None else ladders
    for start, minutes, counts in forecast.iter_draws(
        params, pred_minutes, rate36, n_draws, version, fixed_minutes
    ):
        out: dict[tuple[str, int], np.ndarray] = {}
        for series, marks in ladders.items():
            total = series_total(minutes, counts, series)
            for k in marks:
                out[(series, k)] = (total >= k).mean(axis=1)
        if events:
            for ev in EVENTS:
                out[(ev, 1)] = event_draws(counts, ev).mean(axis=1)
        yield start, out


def ladder_chances(
    params,
    pred_minutes,
    rate36,
    ladders=None,
    n_draws: int = 2000,
    version: str = "B",
    fixed_minutes=None,
    events: bool = True,
) -> dict[tuple[str, int], np.ndarray]:
    """Chance of k or more for every (series, k) of the ladders, for every row."""
    parts = [
        c
        for _, c in iter_ladder_chances(
            params, pred_minutes, rate36, ladders, n_draws, version, fixed_minutes, events
        )
    ]
    if not parts:
        return {}
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def long_chances(keys: pd.DataFrame, chances: dict[tuple[str, int], np.ndarray]) -> pd.DataFrame:
    """One row per row of `keys` and mark: the key columns, series, at_least, chance."""
    frames = []
    for (series, k), c in chances.items():
        frames.append(
            keys.reset_index(drop=True).assign(series=series, at_least=k, chance=np.asarray(c))
        )
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- results (check)


def actual_total(df: pd.DataFrame, series: str) -> np.ndarray:
    return df[parts_of(series)].sum(axis=1).to_numpy(float)


def actual_events(df: pd.DataFrame) -> dict[str, np.ndarray]:
    tens = (df[STATS[:3]].to_numpy(float) >= TENS).sum(axis=1)
    return {"double_double": tens >= 2, "triple_double": tens >= 3}


def happened(df: pd.DataFrame, series: str, k: int) -> np.ndarray:
    if series in EVENTS:
        return actual_events(df)[series]
    return actual_total(df, series) >= k


def check_table(
    walk: pd.DataFrame, val: pd.DataFrame, n_draws: int = 2000, version: str = "B"
) -> pd.DataFrame:
    """Stated chances for every validation row and ladder mark, whether it happened, and the
    walk fold's base rate for that mark. Parameters fitted on `walk` only."""
    params = simulate.fit_params(walk.assign(fold="walk"))
    rate = val[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    chances = ladder_chances(
        params, val.pred_minutes.to_numpy(float), rate, n_draws=n_draws, version=version
    )
    keys = val[["espn_game_id", "espn_player_id", "pred_minutes"]].reset_index(drop=True)
    frames = []
    for (series, k), c in chances.items():
        base = float(happened(walk, series, k).mean())
        frames.append(
            keys.assign(
                series=series,
                at_least=k,
                chance=c,
                happened=happened(val, series, k).astype(np.int8),
                base_rate=base,
            )
        )
    return pd.concat(frames, ignore_index=True)


def run_check(tidy: Path, n_draws: int, version: str) -> None:
    wf = pd.read_parquet(tidy / "walkforward_ahead.parquet", filters=[("season", "<=", VALIDATION)])
    wf = wf[wf.season <= VALIDATION].reset_index(drop=True)
    walk = wf[wf.fold == "walk"].reset_index(drop=True)
    val = wf[wf.fold == "validation"].reset_index(drop=True)
    print(
        f"check: ahead model, version {version}, {n_draws} draws; params fitted on the walk fold"
        f" ({len(walk):,} rows, seasons {sorted(walk.season.unique())}); stated for"
        f" {len(val):,} validation player-games"
    )
    table = check_table(walk, val, n_draws, version)
    path = tidy / CHECK_FILE
    table.to_parquet(path, index=False)
    print(f"wrote {path}: {len(table):,} rows")


# --------------------------------------------------------------------------- the forecast table


def run_forecast(
    tidy: Path, fdir: Path, out_dir: Path, n_draws: int, version: str, allow: bool
) -> int:
    info = json.loads((fdir / "forecast_info.json").read_text())
    as_of = date.fromisoformat(info["as_of"])
    if as_of > forecast.LAST_DAY_2025 and not allow:
        print(f"STOP: as-of {as_of} is in a test season; pass --allow-after-2025 when open")
        return 2
    preds = pd.read_parquet(fdir / "forecast_inputs.parquet")
    walk = pd.read_parquet(
        tidy / info["walkforward_file"], filters=[("season", "<=", VALIDATION)]
    ).pipe(lambda d: d[d.season <= VALIDATION])
    season = max(info["oos_seasons"]) + 1  # the as-of season: oos_rows keeps seasons before it
    oos = forecast.oos_rows(walk, as_of, season)
    params = simulate.fit_params(oos.assign(fold="walk"))
    rate = preds[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    chances = ladder_chances(
        params, preds.pred_minutes.to_numpy(float), rate, n_draws=n_draws, version=version
    )
    keys = preds[[c for c in [*KEYS, "game_date", "days_ahead"] if c in preds]]
    out = long_chances(keys, chances).assign(version=version)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "forecast_likelihoods.parquet", index=False)
    print(f"wrote {out_dir / 'forecast_likelihoods.parquet'}: {len(out):,} rows, version {version}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nbaprops.likelihoods", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument(
        "--forecast-dir",
        type=Path,
        default=None,
        help="where forecast.py wrote; default: the tidy dir",
    )
    p.add_argument("--out-dir", type=Path, default=None, help="default: the tidy dir")
    p.add_argument("--version", choices=["A", "B"], default="B")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--check", action="store_true", help="the 2024-25 calibration check")
    p.add_argument("--allow-after-2025", action="store_true")
    args = p.parse_args(argv)
    if args.check:
        run_check(args.tidy_dir, args.draws, args.version)
        return 0
    return run_forecast(
        args.tidy_dir,
        args.forecast_dir or args.tidy_dir,
        args.out_dir or args.tidy_dir,
        args.draws,
        args.version,
        args.allow_after_2025,
    )


if __name__ == "__main__":
    sys.exit(main())
