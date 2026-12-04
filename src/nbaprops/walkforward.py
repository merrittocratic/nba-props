"""Walk-forward predictions: honest out-of-sample residuals for the simulation.

    uv run --group model python -m nbaprops.walkforward --tidy-dir data/tidy_long
    uv run --group model python -m nbaprops.walkforward --tidy-dir data/tidy_long --ahead

For each season S in 2021-2024 the models are fitted on seasons before S and predict S
(fold "walk"). The models are then fitted on seasons through 2024 and predict 2025 (fold
"validation"). Models, fitted as nbaprops.importance.fit_model does, each on its own pruned
list at the fixed boosted settings: minutes, and the per-36 rate models for pts, reb, ast
and fg3m (rows of 4+ minutes, weighted by minutes). A feature with no value in the training
rows is left out of that fold's fit. In features_wide the game-market features (kept:
abs_spread, team_spread, team_implied, implied_vs_avg) are 0% present in 2019-2022, 2.6%
in 2023 (playoff rows after lines start in May 2023) and about 100% in 2024-2025. So the
2021, 2022 and 2023 folds drop them; the 2024 fold keeps them but they are present in only
about 0.5% of its training rows. In effect all four walk seasons' residuals come from
models with no usable game-market signal, while the tip-off model they stand in for has
it. The residual correlations used by the simulation are fitted on these rows.
pred_<stat> = pred_rate36_<stat> * pred_minutes / 36.
Rows with season > 2025 are dropped on load (the parquet read filters on season).

--ahead uses kept_features_ahead_<model>.txt (no late groups) and writes
walkforward_ahead.parquet; without it the tip-off lists and walkforward.parquet.

Writes <tidy-dir>/walkforward.parquet (or walkforward_ahead.parquet), one row per
player-game for seasons 2021-2025. Prints the average miss per season and the 5 x 5
correlation table of residuals (actual minus predicted) on the walk rows.

Expected (written before the first run, 2026-12-02): the 2025 fold matches the pruned-list
tip-off validation scores to about 0.002: minutes 4.346, pts 4.383, reb 1.828, ast 1.286,
fg3m 0.873. Earlier walk seasons miss slightly more (less training history), by a few
percent. Residual correlations: pts, reb, ast positively correlated with minutes (0.3 to
0.6, since minutes surprises move every counting stat), and with each other 0.05 to 0.3
(pts-reb and pts-ast positive); fg3m correlates most with pts.

Observed (validation season 2025 and walk seasons; average miss, minutes/pts/reb/ast/fg3m):
2021 4.431/4.360/1.834/1.247/0.834; 2022 4.483/4.398/1.840/1.246/0.851;
2023 4.453/4.429/1.834/1.245/0.841; 2024 4.424/4.338/1.798/1.284/0.838;
2025 4.346/4.383/1.828/1.286/0.873. The 2025 row matches the expected numbers. The
expectation that earlier walk seasons miss a few percent more was wrong: only minutes is
slightly worse (4.42 to 4.48 against 4.346); pts, reb, ast and fg3m are about the same
as 2025. Residual correlations on the walk rows: minutes-pts 0.519, pts-fg3m 0.658 (see
the printed table for the rest).
Caveat: the pruned lists were chosen by fitting through 2024 and scoring on 2025, so the
walk folds use lists selected with knowledge of their own and later seasons' outcomes;
walk-season misses may be slightly flattering. fit_model uses the untuned boosted()
settings, so tuned settings (statmodel.TUNED) are ignored by design -- unless --tuned PATH
is given (added 2026-12-03): the settings file is loaded into statmodel.TUNED, every fit uses
its model's entry (a model with no entry keeps the fixed settings), and the output is
walkforward[_ahead]_tuned.parquet. Without --tuned nothing changes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nbaprops import statmodel
from nbaprops.importance import fit_model
from nbaprops.statmodel import (
    MIN_RATE_MINUTES,
    STATS,
    TARGETS,
    TRAIN_THROUGH,
    VALIDATION,
    load_kept,
    mae,
)

FIRST_WALK = 2021
KEYS = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc", "season"]
RATE_MODELS = [f"rate_{stat}" for stat in STATS]


def fold_plan() -> list[tuple[int, str]]:
    """(season to predict, fold name); each is fitted on seasons before it."""
    walk = [(s, "walk") for s in range(FIRST_WALK, TRAIN_THROUGH + 1)]
    return [*walk, (VALIDATION, "validation")]


def output_name(ahead: bool, tuned: bool) -> str:
    """walkforward[_ahead][_tuned].parquet: a tuned run never overwrites the fixed-setting one."""
    return "walkforward" + ("_ahead" if ahead else "") + ("_tuned" if tuned else "") + ".parquet"


def predict_season(
    df: pd.DataFrame, season: int, kept: dict[str, list[str]], tuned: bool = False
) -> pd.DataFrame:
    """Fit on seasons < season, predict `season`. Returns keys, actuals and predictions.

    tuned=True fits each model at its statmodel.TUNED settings (load them first)."""
    train = df[df.season < season]
    score = df[df.season == season]
    out = score[[*KEYS, *TARGETS]].copy()
    for name in ["minutes", *RATE_MODELS]:
        # A feature with no value at all in the training rows (the game-market features
        # before 2023) cannot be used, and sklearn's binning errors on an all-NaN column.
        fit_rows = train[train.minutes >= MIN_RATE_MINUTES] if name != "minutes" else train
        cols = [c for c in kept[name] if fit_rows[c].notna().any()]
        extra = {"tuned": True} if tuned else {}  # the default call is unchanged
        model = fit_model(name, train, cols, **extra)
        pred = model.predict(score[cols].to_numpy(dtype="float32"))
        out["pred_minutes" if name == "minutes" else f"pred_rate36_{name[5:]}"] = pred
    for stat in STATS:
        out[f"pred_{stat}"] = out[f"pred_rate36_{stat}"] * out.pred_minutes / 36
    return out


def walkforward(df: pd.DataFrame, kept: dict[str, list[str]], tuned: bool = False) -> pd.DataFrame:
    df = df[df.season <= VALIDATION]  # no test season is ever used
    parts = []
    for season, fold in fold_plan():
        part = predict_season(df, season, kept, tuned)
        part.insert(len(KEYS), "fold", fold)
        parts.append(part)
        print(f"season {season} ({fold}): {len(part):,} player-games", flush=True)
    return pd.concat(parts, ignore_index=True)


def miss_by_season(wf: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for season, g in wf.groupby("season"):
        rows[season] = {t: mae(g[t], g[f"pred_{t}"]) for t in TARGETS}
    return pd.DataFrame(rows).T


def residual_correlations(wf: pd.DataFrame) -> pd.DataFrame:
    walk = wf[wf.fold == "walk"]
    resid = pd.DataFrame({t: walk[t] - walk[f"pred_{t}"] for t in TARGETS})
    return resid.corr()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--ahead", action="store_true", help="the ahead model's pruned lists")
    ap.add_argument(
        "--tuned",
        type=Path,
        help="tuned settings file (e.g. tuned_settings_ahead.json); fits use them and the "
        "output is walkforward[_ahead]_tuned.parquet",
    )
    args = ap.parse_args()
    tidy = args.tidy_dir
    if args.tuned is not None:
        statmodel.load_tuned(args.tuned)
        print(f"tuned settings from {args.tuned}: {sorted(statmodel.TUNED)}")
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    kept = load_kept(tidy, dictionary, ahead=args.ahead)
    need = sorted({c for name in ["minutes", *RATE_MODELS] for c in kept[name]})
    df = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=[*KEYS, *TARGETS, *need],
        filters=[("season", "<=", VALIDATION)],
    )
    df = df[df.season <= VALIDATION]
    wf = walkforward(df, kept, tuned=args.tuned is not None)
    name = output_name(args.ahead, args.tuned is not None)
    wf.to_parquet(tidy / name, index=False)
    print(f"\nwrote {tidy / name}: {len(wf):,} rows")
    print("\nAverage miss per season (actual vs prediction)")
    print(miss_by_season(wf).round(3).to_string())
    print("\nCorrelation of residuals (actual minus predicted), walk rows")
    print(residual_correlations(wf).round(3).to_string())


if __name__ == "__main__":
    main()
