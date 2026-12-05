"""How much of the teammate-out scenario's predicted bump to put on the published forecast.

    uv run --group model python eda/absence_share.py [--tidy-dir data/tidy_long]

The reader page moves a teammate's range by EFFECT_SHARE x (scenario with the player out
minus scenario with nobody out). EFFECT_SHARE was set to 0.6 by hand on 2026-12-05. Steve:
treat it as a setting to tune. This script tunes it on seasons before 2024-25 and then looks
at 2024-25 once with the chosen value.

Method. For each season S of 2020-21 to 2024-25 (ESPN labels 2021 to 2025):
  - the team-games of S in which a regular starter was out, and the teammates who played
    (scenarios.teammate_check's rule: the expected-rotation player who started half or more
    of his last 10 and is not dressed; the highest scorer if several);
  - the scenario model (ahead lists plus the teammates-out features, the forecast's tuned
    settings) fitted on seasons before S only, predicting those rows twice: nobody out
    ("base") and the named starter out ("out"). effect = out minus base, in means (minutes x
    rate / 36; minutes directly), no simulation;
  - the plain forecast of the same rows from the walk-forward file (each season predicted by
    a model that had not seen it). residual = actual minus plain prediction;
  - control rows: the same residual on S's team-games with no regular starter out. The plain
    mean runs a little high or low in general; that offset is not the absence's doing, so
    net = residual minus the season's control mean.
The share for a stat is the least-squares slope through the origin of net on effect (the k
that makes plain + k x effect closest to what happened), beside the simpler ratio of means
(mean net / mean effect). Chosen on seasons 2021 to 2024 pooled; 2025 is then scored with
k = 0, 0.6, 1 and the chosen value (mean miss of plain + control offset + k x effect, the
offset taken from the earlier seasons).

Expected (written 2026-12-05 before the run). The 0.6 came from dividing +0.53 (actual minus
plain on affected rows) by +0.92 (predicted effect) in the 2024-25 check, but the same check
shows control rows at -0.64, so the net gap there is 1.17 and the ratio 1.27. I therefore
expect the ratio of means for points to come out near 1.0 to 1.3 on the earlier seasons, not
0.6, and for minutes 0.8 to 1.2. The slope through the origin should be lower than the ratio
(0.4 to 1.0), because the model is weak at saying WHICH teammate gains (row correlation was
0.11): the average bump is about right or low, its distribution across teammates is noisy.
Rebounds, assists and threes: effects of 0.1 to 0.3, shares too noisy to tell from 1. The
choice of k will change the 2024-25 mean miss by under 0.5%.

Observed (2026-12-05; 7,024 team-games with a regular starter out, 57,959 teammate rows in
the tuning seasons, 15,812 in 2024-25). Control offset (full-strength team-games, actual
minus plain mean): points -0.51 to -0.78 by season, minutes -0.94 to -1.13. The plain
forecast averages over nights with and without absences, so it runs high when everyone plays.
NET OF THAT OFFSET, tuning seasons: points ratio 1.24, slope 1.18 (1.16 to 1.22); minutes
1.24 and 1.06; rebounds 1.17 and 1.05; assists 1.40 and 1.18; threes 1.28 and 1.05. Points
slope by season 1.13, 1.24, 1.28, 1.07 (2025: 1.15). Larger when the top scorer is out (1.34
against 1.01) and in his first game out (1.47 against 0.94). As expected for the ratio; the
slope is higher than I expected (I said 0.4 to 1.0).
AGAINST THE FORECAST AS PUBLISHED (no offset removed, which is how the reader page applies
the bump: it raises the teammates and lowers nobody): points ratio 0.54, slope 0.73 (by
season 0.76, 0.79, 0.77, 0.61); minutes 0.58 and 0.67; rebounds 0.62 and 0.73; assists 0.68
and 0.82; threes 0.46 and 0.65. On 2024-25 with k = 0.6: points bias -0.02 (from +0.54 with
no bump), minutes -0.23 (from +0.76); mean miss changes by under 1.5% for any k, as expected.
DECISION: EFFECT_SHARE stays 0.6 for the page as built. It sits between the ratio (0.54) and
the slope (0.73) and leaves 2024-25 points unbiased. The two readings are the same finding:
a full correction would be about 1.1 to 1.2 x the effect on teammates of an absent starter
AND about 0.65 points (1.05 minutes) off every player on a full-strength team. The page does
only the first half, so the right multiplier for it is about half as large. Not done: the
second half (lowering full-strength teams), and a share that depends on the kind of absence.
"""

from __future__ import annotations

import argparse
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
CURRENT = 0.6


def slope0(x: np.ndarray, y: np.ndarray) -> float:
    return float((x * y).sum() / (x * x).sum())


def boot(x, y, groups, fn, n=400, seed=42) -> tuple[float, float]:
    """10th and 90th percentile of fn over resampled team-games."""
    rng = np.random.default_rng(seed)
    codes, _ = pd.factorize(groups)
    idx = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        vals.append(fn(x[pick], y[pick]))
    return float(np.quantile(vals, 0.1)), float(np.quantile(vals, 0.9))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    tidy = ap.parse_args().tidy_dir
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
    info = tg[["espn_game_id", "team", "team_game_no", "season"]]
    real = real.merge(info, on=["team", "team_game_no"], how="left")
    real["attempts"] = real.attempts.astype(float)
    top = real.groupby(["team", "team_game_no"]).attempts.transform("max")
    real["is_top"] = real.attempts >= top
    cands = real[real.season.isin(SEASONS) & ~real.playing & (real.starts >= 0.5)]
    outs = (
        cands.sort_values(["pts", "espn_player_id"], ascending=[False, True], kind="stable")
        .drop_duplicates(["team", "team_game_no"])
        .reset_index(drop=True)
    )
    print(f"team-games with a regular starter out, 2021 to 2025: {len(outs):,}", flush=True)
    rotation, found = scenarios.scenario_rotation(
        real.drop(columns=["season", "espn_game_id"]), outs
    )
    assert found.all()
    named = scenarios.group_features(p, rotation, plays, stints)
    base = scenarios.nobody_out_features(p, rotation, named.columns)
    pkey = p[[*KEY, "team", "team_game_no"]].join(named.add_prefix("n_"))
    pkey = pkey.join(base.add_prefix("b_"))
    chosen = outs[["team", "team_game_no", "espn_player_id", "is_top", "gap"]].rename(
        columns={"espn_player_id": "out_id", "gap": "out_gap"}
    )

    need = sorted({c for n in [*forecast.RATE_MODELS, "minutes"] for c in scn[n]})
    ids = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
    wide_rows = scenarios.read_wide(tidy, [*ids, "season", *TARGETS, *need])
    walk = pd.read_parquet(tidy / forecast.choose_walk_name(tidy, tuned))
    hit = cands[["team", "team_game_no"]].drop_duplicates().assign(_o=1)

    parts, control = [], {}
    for season in SEASONS:
        val = walk[walk.season == season]
        rows = val.merge(pkey, on=[*KEY, "team"], how="inner").merge(
            chosen, on=["team", "team_game_no"], how="inner"
        )
        rows = rows[rows.espn_player_id != rows.out_id]
        feats = wide_rows[wide_rows.season == season][[*KEY, *need]]
        rows = rows.merge(feats, on=KEY, how="left").reset_index(drop=True)

        def with_group(prefix: str, rows=rows) -> pd.DataFrame:
            out = rows.copy()
            for c in names:
                if f"{prefix}{c}" in rows:
                    out[c] = rows[f"{prefix}{c}"]
            return out

        stacked = pd.concat([with_group("b_"), with_group("n_")], ignore_index=True)
        train = wide_rows[wide_rows.season < season]
        preds = forecast.fit_and_predict(train, stacked, scn, tuned)
        k = len(rows)
        a, b = preds.iloc[:k].reset_index(drop=True), preds.iloc[k:].reset_index(drop=True)
        keep = rows[[*KEY, "team", "team_game_no", "season", "is_top", "out_gap"]].copy()
        quiet = val.merge(pkey[[*KEY, "team_game_no"]], on=KEY)
        quiet = quiet.merge(hit, on=["team", "team_game_no"], how="left")
        quiet = quiet[quiet._o.isna()]
        control[season] = {}
        for s in SERIES:
            col = "pred_minutes" if s == "minutes" else f"pred_{s}"
            keep[f"effect_{s}"] = (b[col] - a[col]).to_numpy(float)
            keep[f"resid_{s}"] = (rows[s] - rows[col]).to_numpy(float)
            control[season][s] = float((quiet[s] - quiet[col]).mean())
            keep[f"net_{s}"] = keep[f"resid_{s}"] - control[season][s]
        parts.append(keep)
        print(f"season {season}: fitted on {len(train):,} rows; {k:,} teammate rows;"
              f" control rows {len(quiet):,}", flush=True)  # fmt: skip
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(tidy / "absence_share_rows.parquet", index=False)

    print("\ncontrol offset (actual minus plain mean, team-games with no starter out):")
    print(pd.DataFrame(control).T.round(3).to_string())

    tune = t[t.season.isin(TUNE)]
    groups = (tune.espn_game_id.astype(str) + tune.team).to_numpy()
    print(f"\nTUNING SEASONS 2021 to 2024 pooled, {len(tune):,} teammate rows. share = slope"
          " through the origin of net on effect; ratio = mean net / mean effect; 10th to 90th"
          " percentile from 400 resamples of team-games.")  # fmt: skip
    rows_out, picked = [], {}
    for s in SERIES:
        x, y = tune[f"effect_{s}"].to_numpy(), tune[f"net_{s}"].to_numpy()
        lo, hi = boot(x, y, groups, slope0)
        rlo, rhi = boot(x, y, groups, lambda u, v: float(v.mean() / u.mean()))
        picked[s] = slope0(x, y)
        rows_out.append({"stat": s, "mean effect": x.mean(), "mean net": y.mean(),
                         "ratio": y.mean() / x.mean(), "ratio 10-90": f"{rlo:.2f} to {rhi:.2f}",
                         "share (slope)": picked[s], "slope 10-90": f"{lo:.2f} to {hi:.2f}",
                         "row corr": float(np.corrcoef(x, y)[0, 1])})  # fmt: skip
    print(pd.DataFrame(rows_out).round(3).to_string(index=False))

    print("\nshare (slope) for points and minutes by season (each season by itself):")
    by = []
    for season, g in t.groupby("season"):
        by.append({"season": season, "rows": len(g),
                   **{f"{s} slope": slope0(g[f"effect_{s}"].to_numpy(), g[f"net_{s}"].to_numpy())
                      for s in ("pts", "minutes")},
                   **{f"{s} ratio": g[f"net_{s}"].mean() / g[f"effect_{s}"].mean()
                      for s in ("pts", "minutes")}})  # fmt: skip
    print(pd.DataFrame(by).round(3).to_string(index=False))

    print("\npoints, tuning seasons, by kind of absence (slope, ratio, rows):")
    for label, sel in [("out player is the top scorer", tune.is_top),
                       ("not the top scorer", ~tune.is_top),
                       ("first game out", tune.out_gap == 1),
                       ("later game out", tune.out_gap > 1)]:  # fmt: skip
        g = tune[sel.to_numpy(bool)]
        x, y = g.effect_pts.to_numpy(), g.net_pts.to_numpy()
        print(f"  {label}: {slope0(x, y):.2f}, {y.mean() / x.mean():.2f}, {len(g):,}")

    held = t[t.season == HELD]
    offset = {s: float(np.mean([control[y][s] for y in TUNE])) for s in SERIES}
    print(f"\nHELD-OUT 2024-25, {len(held):,} teammate rows: mean miss and bias (actual minus"
          " prediction) of plain + offset + k x effect; offset = the tuning seasons' control"
          " mean.")  # fmt: skip
    out = []
    for s in SERIES:
        for label, k in [("0 (no bump)", 0.0), (f"{CURRENT} (current)", CURRENT), ("1", 1.0),
                         (f"{picked[s]:.2f} (tuned)", picked[s])]:  # fmt: skip
            err = held[f"resid_{s}"] - offset[s] - k * held[f"effect_{s}"]
            rms = float(np.sqrt((err**2).mean()))
            out.append({"stat": s, "k": label, "mean miss": err.abs().mean(),
                        "root mean square": rms, "bias": err.mean()})  # fmt: skip
    print(pd.DataFrame(out).round(4).to_string(index=False))

    print("\nAGAINST THE FORECAST AS PUBLISHED (no offset removed; the reader page raises the"
          " teammates and lowers nobody). Tuning seasons: ratio and slope of the raw residual"
          f" on effect; then 2024-25 bias and mean miss with k = 0 and k = {CURRENT}.")  # fmt: skip
    out = []
    for s in SERIES:
        x, y = tune[f"effect_{s}"].to_numpy(), tune[f"resid_{s}"].to_numpy()
        hx, hy = held[f"effect_{s}"].to_numpy(), held[f"resid_{s}"].to_numpy()
        e0, e1 = hy, hy - CURRENT * hx
        out.append({"stat": s, "ratio": y.mean() / x.mean(), "slope": slope0(x, y),
                    "2025 bias, no bump": e0.mean(), f"2025 bias, {CURRENT}": e1.mean(),
                    "2025 miss, no bump": np.abs(e0).mean(),
                    f"2025 miss, {CURRENT}": np.abs(e1).mean()})  # fmt: skip
    print(pd.DataFrame(out).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
