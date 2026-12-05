"""The two-part absence correction: lower full-strength teams, raise teammates of absent players.

    uv run --group model python eda/absence_adjust.py [--tidy-dir data/tidy_long]

eda/absence_share.py found (catalog F8) that the plain forecast runs high when a team is at
full strength and low for the teammates of an absent starter, and that the reader page's
single multiplier (0.6) does only half the job. This script fits the full correction on
seasons before 2024-25 and scores it once on 2024-25. Steve asked for it on 2026-12-05.

Method. For every player-game of 2020-21 to 2024-25 in the walk-forward file (each season
predicted by a model that had not seen it):
  - effect = the scenario model's prediction with the teammates-out features as they really
    were that night (every expected-rotation teammate who did not dress counted out, starter
    or not, several at once: what nbaprops.absent does with the injury list) minus its
    prediction with nobody out. The scenario model is fitted on earlier seasons only. With
    nobody out the two are the same row, so effect is exactly 0 on full-strength team-games.
  - resid = actual minus the plain forecast's mean.
Two forms are fitted by least squares on 2021 to 2024 pooled, per stat:
    A (flat):          resid = c + k x effect
    B (proportional):  resid = c x forecast + k x effect
c is the full-strength correction (everyone, every night), k the multiplier on the absence
effect. B takes a share off each player instead of the same amount, so a 4-point bench
forecast is not cut by the same 0.6 as a 25-point one. Scored on 2024-25: bias on
full-strength rows and on rows with someone out, root mean square and mean miss overall, and
bias by thirds of the forecast (where A and B differ).

Expected (written 2026-12-05 before the run). k for points 1.0 to 1.2 and minutes 1.0 to 1.1
in both forms. Form A: c about -0.6 points, -1.0 minutes. Form B: c about -0.05 to -0.07 for
points and -0.04 to -0.05 for minutes. Both steady by season. On 2024-25: bias on
full-strength rows from about -0.6 points to within 0.1 of zero, and on rows with someone
out to within 0.15; root mean square better by 0.3% to 1% for points and 1% to 2% for
minutes; A and B within 0.1% of each other overall, B closer to zero bias in the lowest
third of forecasts. Fewer than half of team-games will be at full strength, because any
rotation player out counts here, not only starters.

Observed (2026-12-05). ALL ABSENCES, known or not (108,936 tuning rows; 25.2% of
player-games on full-strength teams; 1.66 rotation players out per team-game). Form A: points
c -0.75, k 0.85; minutes -1.04, 0.67; rebounds -0.17, 0.66; assists -0.13, 0.76; threes
-0.07, 0.69. On 2024-25 the points bias on full-strength rows goes from -0.69 to +0.06 and
with someone out from +0.26 to -0.06; root mean square 1.3% better for points and 3.8% for
minutes. Against expectation: k is 0.85, not 1.0 to 1.2 (counting every rotation absence,
not only starters, lowers it); the gain is larger than expected; and A beats B. B, forced
through zero, over-corrects low forecasts (minutes bias -1.07 in the lowest third against
-0.65 for A). A third form with both a flat and a proportional part changes nothing for
points and gains 0.1% on minutes.
THE TRAP, and the version used. That fit counts absences nobody knew a day ahead (a player
resting that night). A forecast made ahead that lowered every team its injury list shows
whole would lower many teams that end up short. --known counts only absences a day-ahead
forecast could know: the player missed the team's previous game too (41.5% of player-games
are then on "full-strength" teams, 1.07 known out per team-game). Form A: points c -0.354,
k 0.654; minutes -0.450, 0.504; rebounds -0.063, 0.495; assists -0.062, 0.627; threes
-0.038, 0.521; by season the points k is 0.55, 0.62, 0.60, 0.50 (form B's). On 2024-25:
points bias on full-strength rows from -0.28 to +0.07, with someone out from +0.24 to +0.02;
minutes from -0.53 and +0.25 to -0.08 and -0.13; root mean square 0.3% better for points and
0.8% for minutes. These are the numbers in nbaprops.absent.ADJUST. "Missed the previous game"
stands in for the injury list, whose own history starts 2026-12-05; refit on the list itself
once a season of it exists. On the page the shifts are mostly under half a point, so a range
shown in whole numbers moves only for the largest effects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import forecast, scenarios, statmodel, wide
from nbaprops.statmodel import STATS, TARGETS

SEASONS = [2021, 2022, 2023, 2024, 2025]
TUNE = [2021, 2022, 2023, 2024]
HELD = 2025
SERIES = ["minutes", *STATS]
KEY = ["espn_game_id", "espn_player_id"]


def fit2(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least squares of y on the two columns a and b, no intercept."""
    coef, *_ = np.linalg.lstsq(np.column_stack([a, b]), y, rcond=None)
    return float(coef[0]), float(coef[1])


def build_rows(tidy: Path, known: bool = False) -> pd.DataFrame:
    tuned_path = forecast.choose_tuned(tidy, None)
    tuned = tuned_path is not None
    if tuned:
        statmodel.load_tuned(tuned_path)
    games, box, plays, stints = scenarios.load_history(tidy)
    p, tg = scenarios.build_p(games, box)
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    _, scn = scenarios.scenario_kept(tidy, dictionary)
    names = scenarios.group_names(dictionary)
    real = wide.expected_rotation(p, wide.dressed_tonight(box, tg))
    if known:
        # only the absences a forecast made the day before could know: he missed the team's
        # previous game as well (gap > 1). A first game out counts as playing.
        real = real.assign(playing=real.playing | (real.gap <= 1))
    n_out = (
        real.assign(out=~real.playing).groupby(["team", "team_game_no"]).out.sum().rename("n_out")
    )
    base = scenarios.nobody_out_features(p, real, names)
    pkey = p[[*KEY, "team", "team_game_no"]].join(base.add_prefix("b_"))
    if known:
        named = scenarios.group_features(p, real, plays, stints)
        pkey = pkey.join(named.add_prefix("n_"))
    pkey = pkey.merge(n_out.reset_index(), on=["team", "team_game_no"], how="left")

    need = sorted({c for n in [*forecast.RATE_MODELS, "minutes"] for c in scn[n]})
    ids = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
    wide_rows = scenarios.read_wide(tidy, [*ids, "season", *TARGETS, *need])
    walk = pd.read_parquet(tidy / forecast.choose_walk_name(tidy, tuned))
    parts = []
    for season in SEASONS:
        rows = walk[walk.season == season].merge(pkey, on=[*KEY, "team"], how="inner")
        feats = wide_rows[wide_rows.season == season][[*KEY, *need]]
        rows = rows.merge(feats, on=KEY, how="inner").reset_index(drop=True)
        nobody = rows.copy()
        for c in names:
            if c in rows and f"b_{c}" in rows:
                nobody[c] = rows[f"b_{c}"]
            if known and c in rows and f"n_{c}" in rows:
                rows[c] = rows[f"n_{c}"]
        train = wide_rows[wide_rows.season < season]
        preds = forecast.fit_and_predict(train, pd.concat([nobody, rows], ignore_index=True),
                                         scn, tuned)  # fmt: skip
        k = len(rows)
        a, b = preds.iloc[:k].reset_index(drop=True), preds.iloc[k:].reset_index(drop=True)
        keep = rows[[*KEY, "team", "team_game_no", "season", "n_out"]].copy()
        for s in SERIES:
            col = "pred_minutes" if s == "minutes" else f"pred_{s}"
            keep[f"plain_{s}"] = rows[col].to_numpy(float)
            keep[f"effect_{s}"] = (b[col] - a[col]).to_numpy(float)
            keep[f"resid_{s}"] = (rows[s] - rows[col]).to_numpy(float)
        parts.append(keep)
        full = int((keep.n_out == 0).sum())
        print(f"season {season}: fitted on {len(train):,} rows; {k:,} player-games,"
              f" {full:,} on full-strength teams", flush=True)  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def report(t: pd.DataFrame) -> dict:
    tune, held = t[t.season.isin(TUNE)], t[t.season == HELD]
    print(f"\nrows: tuning {len(tune):,}, 2024-25 {len(held):,}; full-strength share of"
          f" player-games {float((t.n_out == 0).mean()):.1%}; players out per team-game"
          f" {t.drop_duplicates(['espn_game_id', 'team']).n_out.mean():.2f}")  # fmt: skip
    coefs, table = {}, []
    for s in SERIES:
        e, y, f = (tune[f"{c}_{s}"].to_numpy() for c in ("effect", "resid", "plain"))
        ca, ka = fit2(np.ones(len(e)), e, y)
        cb, kb = fit2(f, e, y)
        coefs[s] = {"flat": {"c": ca, "k": ka}, "proportional": {"c": cb, "k": kb}}
        row = {"stat": s, "A: c": ca, "A: k": ka, "B: c": cb, "B: k": kb}
        for season in TUNE:
            g = tune[tune.season == season]
            cs, ks = fit2(g[f"plain_{s}"].to_numpy(), g[f"effect_{s}"].to_numpy(),
                          g[f"resid_{s}"].to_numpy())  # fmt: skip
            row[f"B {season}"] = f"{cs:+.3f}, {ks:.2f}"
        table.append(row)
    print("\nFITTED ON 2021 TO 2024 (c = full-strength correction, k = multiplier on the effect;"
          " B by season as 'c, k'):")  # fmt: skip
    print(pd.DataFrame(table).round(3).to_string(index=False))

    print("\n2024-25, bias (actual minus prediction) and accuracy. none = the plain forecast.")
    out = []
    for s in SERIES:
        e, y, f = (held[f"{c}_{s}"].to_numpy() for c in ("effect", "resid", "plain"))
        full = held.n_out.to_numpy() == 0
        third = pd.qcut(f, 3, labels=["low", "mid", "high"]).to_numpy()
        fa, fb = coefs[s]["flat"], coefs[s]["proportional"]
        for label, err in [("none", y), ("A flat", y - fa["c"] - fa["k"] * e),
                           ("B proportional", y - fb["c"] * f - fb["k"] * e)]:  # fmt: skip
            out.append({"stat": s, "correction": label,
                        "bias, full strength": err[full].mean(),
                        "bias, someone out": err[~full].mean(),
                        "bias low third": err[third == "low"].mean(),
                        "bias mid third": err[third == "mid"].mean(),
                        "bias high third": err[third == "high"].mean(),
                        "root mean square": float(np.sqrt((err**2).mean())),
                        "mean miss": np.abs(err).mean()})  # fmt: skip
    res = pd.DataFrame(out)
    print(res.round(3).to_string(index=False))
    base = res[res.correction == "none"].set_index("stat")["root mean square"]
    res["rms change %"] = [100 * (r / base[s] - 1) for s, r in
                           zip(res.stat, res["root mean square"], strict=True)]  # fmt: skip
    print("\nroot mean square against the plain forecast, % (negative = better):")
    change = res[res.correction != "none"].pivot(
        index="stat", columns="correction", values="rms change %"
    )
    print(change.round(2).to_string())
    return coefs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--reuse", action="store_true", help="read the saved rows; no fit")
    known_help = "count only absences known the day before (he missed the last game too)"
    ap.add_argument("--known", action="store_true", help=known_help)
    args = ap.parse_args()
    tag = "_known" if args.known else ""
    path = args.tidy_dir / f"absence_adjust{tag}_rows.parquet"
    if args.reuse and path.exists():
        t = pd.read_parquet(path)
    else:
        t = build_rows(args.tidy_dir, args.known)
        t.to_parquet(path, index=False)
    coefs = report(t)
    out = args.tidy_dir / f"absence_adjust{tag}.json"
    out.write_text(json.dumps(coefs, indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
