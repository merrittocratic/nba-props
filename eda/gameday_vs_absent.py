"""The tip-off model refitted on game-day inputs against the ahead model WITH the page's absence
handling (not the plain ahead model), 2024-25, the same 26,331 player-games as data/gameday.

    uv run --group model python eda/gameday_vs_absent.py [--tidy-dir data/tidy_long]
        [--gameday-dir data/gameday] [--sameday-dir data/sameday]
        [--out-dir data/gameday/absent_compare]

What the page does (nbaprops.daily, injury_columns): a teammate of a listed-out rotation player
gets the scenario's effect (the scenario model with the listed players out, minus the scenario model
with nobody out; the scenario model is the ahead lists plus the teammates-out group, absent.
scenario_kept), and every row is shifted by absent.adjust_shift: a fixed amount off everyone plus a
share of that effect. A listed-out player's OWN row is not redone (absent.team_inputs drops him), so
he gets the fixed amount only, with an "out" flag. The shift is never below 0 (absent.moved).

How this script reproduces it for a past season (approximations, said plainly):
  * who is out comes from the NBA archived report at the cut (Out and Doubtful, gameday.py's rule;
    the fallback rule where a team had not reported), through the teammates-out columns of
    data/gameday/features_<cut>.parquet, not ESPN's list with the page's rotation test;
  * the "nobody out" side is scenarios.nobody_out_features, the "out" side is features_<cut>'s
    columns, the scenario model is fitted once on seasons before 2024-25 (as absence_adjust.py);
  * the effect is the difference of the model's mean predictions (as ADJUST was fitted), not the
    simulation mean the page reads; the base forecast is the stored walk-forward ahead prediction
    of data/sameday/rows_ahead.parquet (the ladder's base), not a fit at an as-of day;
  * ranges: the stored 10th and 90th points shifted by the same amount, not rounded to whole
    numbers as the page does.
A check: the same scenario pipeline fed the stored TRUE teammates-out columns must give the effects
saved by eda/absence_adjust.py (absence_adjust_rows.parquet, 2024-25).

2024-25 is out of sample for the absence correction (fitted through 2023-24) but is the season
the kept lists and the refit's design were chosen on. No season after 2024-25 is read.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import absent, forecast, scenarios, statmodel, wide
from nbaprops.statmodel import COMBOS, STATS, TARGETS

KEY = ["espn_game_id", "espn_player_id"]
CUTS = ("eve", "six", "last")
PARTS = ("minutes", *STATS)
SERIES = ["minutes", *STATS, *COMBOS]
VERSION = "percut_six6"
BOOT = 1000
SEED = 42
EXPECT = {"minutes": 4.733, "pts": 4.497}
REPRO = {"minutes": 4.7334, "pts": 4.4965}  # as printed by the run, for --render-only
CHECK = {p: (26331, 0.0, 0.0) for p in ("minutes", "pts", "reb", "ast", "fg3m")}
PREDICT = {"minutes": "pred_minutes", **{s: f"pred_{s}" for s in STATS}}


# ------------------------------------------------------------------------------ pure functions


def metrics(actual: np.ndarray, point: np.ndarray) -> dict:
    """Mean miss, mean squared error and lean (forecast minus outcome; positive = high)."""
    err = np.asarray(point, float) - np.asarray(actual, float)
    if not len(err):
        return {"n": 0, "mean_miss": np.nan, "mse": np.nan, "lean": np.nan}
    return {
        "n": len(err),
        "mean_miss": float(np.abs(err).mean()),
        "mse": float(np.square(err).mean()),
        "lean": float(err.mean()),
    }


def inside(actual: np.ndarray, q10: np.ndarray, q90: np.ndarray) -> float:
    """Share of outcomes inside the closed range q10 to q90."""
    a = np.asarray(actual, float)
    return float(((a >= q10) & (a <= q90)).mean()) if len(a) else np.nan


def shift_of(series: str, effect: dict[str, np.ndarray], n: int, self_out: np.ndarray):
    """The amount absent.adjust_shift adds, per row, for a series (a combined series is the sum
    of its parts). effect maps a part to the scenario effect per row; a row that is itself listed
    out gets the fixed amount only (the page does not redo his own row)."""
    total = np.zeros(n)
    for part in COMBOS.get(series, [series]):
        full, share = absent.ADJUST[part]
        e = np.where(self_out, 0.0, np.asarray(effect[part], float))
        total += full + share * e
    return total


def apply_shift(point: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Forecast plus shift, never below 0 (as the page, absent.moved)."""
    return np.clip(np.asarray(point, float) + shift, 0, None)


def same_rows(a: pd.DataFrame, b: pd.DataFrame, what: str) -> None:
    """Stop unless two frames hold the same keys in the same order."""
    if len(a) != len(b) or not (a[KEY].to_numpy() == b[KEY].to_numpy()).all():
        raise AssertionError(f"{what}: rows differ or are in another order")


def boot_diff(
    day: np.ndarray, n_days: int, counts: np.ndarray, err_a, err_b, mask, square: bool = False
) -> dict:
    """Mean of (b - a) loss over the rows in `mask`, with a bootstrap over game dates (counts:
    (draws, n_days) multinomial weights, as nbaprops.gamedayfit.gap_recovered). Lower is better
    for the loss; a negative difference means b is better. Returns diff, lo, hi (95%) and the
    share of draws in which b is better (diff < 0)."""
    f = np.square if square else np.abs
    m = np.asarray(mask, bool)
    la, lb = f(np.asarray(err_a, float))[m], f(np.asarray(err_b, float))[m]
    d = day[m]
    sa = np.bincount(d, weights=la, minlength=n_days)
    sb = np.bincount(d, weights=lb, minlength=n_days)
    nd = np.bincount(d, minlength=n_days).astype(float)
    full = (sb.sum() - sa.sum()) / nd.sum() if nd.sum() else np.nan
    den = counts @ nd
    ok = den > 0
    dist = ((counts @ sb) - (counts @ sa))[ok] / den[ok]
    lo, hi = np.quantile(dist, [0.025, 0.975])
    return {"n": int(nd.sum()), "diff": float(full), "lo": float(lo), "hi": float(hi),
            "share_b_better": float((dist < 0).mean())}  # fmt: skip


# ------------------------------------------------------------------------------ inputs


def read_ahead(sameday: Path) -> pd.DataFrame:
    """Step 1's ahead rows (long, one row per player-game and series), the ladder's base."""
    df = pd.read_parquet(sameday / "rows_ahead.parquet")
    df = df.rename(columns={"prediction": "point"}).drop(columns=["variant"])
    return df.sort_values([*KEY, "stat"]).reset_index(drop=True)


def read_refit(gameday: Path, cut: str, keys: pd.DataFrame) -> pd.DataFrame:
    path = gameday / f"rows_{VERSION}_{cut}_wf.parquet"
    df = pd.read_parquet(path)
    if pd.to_datetime(df.game_date).max() >= pd.Timestamp("2025-06-30"):
        raise ValueError(f"{path}: rows after 2025-06-30")
    df = df.merge(keys, on=KEY, how="inner")
    return df.sort_values([*KEY, "stat"]).reset_index(drop=True)


def build_base_group(tidy: Path, names: list[str], keys: pd.DataFrame) -> pd.DataFrame:
    """Nobody-out teammates-out features for the player-games of `keys` (as absence_adjust)."""
    games, box, plays, stints = scenarios.load_history(tidy)
    del plays, stints
    p, tg = scenarios.build_p(games, box)
    real = wide.expected_rotation(p, wide.dressed_tonight(box, tg))
    base = scenarios.nobody_out_features(p, real, names)
    out = p[[*KEY, "team"]].join(base.add_prefix("b_"))
    out = keys.merge(out, on=KEY, how="left")
    return out


def scenario_effects(tidy: Path, keys: pd.DataFrame, gameday: Path, lap) -> tuple[dict, dict]:
    """(effects, state): per frame name in (true, eve, six, last), per part, the scenario model's
    prediction with those absences minus its prediction with nobody out, one value per row of
    `keys`; and per cut the report columns (own_state, team_out_n)."""
    tuned_path = forecast.choose_tuned(tidy, None)
    tuned = tuned_path is not None
    if tuned:
        statmodel.load_tuned(tuned_path)
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    _, scn = scenarios.scenario_kept(tidy, dictionary)
    names = scenarios.group_names(dictionary)
    need = sorted({c for n in scn for c in scn[n]})
    ids = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
    wide_rows = scenarios.read_wide(tidy, [*ids, "season", *TARGETS, *need])
    lap(f"features_wide read: {len(wide_rows):,} rows, seasons {wide_rows.season.min()}"
        f" to {wide_rows.season.max()}")  # fmt: skip
    if wide_rows.season.max() > 2025:
        raise AssertionError("a season after 2024-25 was read")
    train = wide_rows[wide_rows.season < 2025]
    held = keys.merge(wide_rows[wide_rows.season == 2025], on=KEY, how="left")
    if held.espn_player_id.isna().any() or len(held) != len(keys):
        raise AssertionError("some scored player-games are not in features_wide")
    held = held.reset_index(drop=True)
    del wide_rows
    base = build_base_group(tidy, names, keys)
    lap("nobody-out features built")
    base = base.set_index(KEY).loc[pd.MultiIndex.from_frame(held[KEY])].reset_index()
    nobody = held.copy()
    for c in names:
        if c in nobody:
            nobody[c] = base[f"b_{c}"].to_numpy()
    frames = {"nobody": nobody, "true": held.copy()}
    state = {}
    for cut in CUTS:
        f = pd.read_parquet(gameday / f"features_{cut}.parquet",
                            columns=[*KEY, "team", "own_state", "team_out_n", *names])  # fmt: skip
        m = held[[*KEY, "team"]].merge(f, on=[*KEY, "team"], how="left")
        if len(m) != len(held) or m[names[0]].isna().all():
            raise AssertionError(f"features_{cut}: rows do not join")
        fr = held.copy()
        for c in names:
            fr[c] = m[c].to_numpy()
        frames[cut] = fr
        state[cut] = m[["own_state", "team_out_n"]].reset_index(drop=True)
    order = ["nobody", "true", *CUTS]
    stack = pd.concat([frames[k] for k in order], ignore_index=True)
    lap(f"scenario model: fitting on {len(train):,} player-games, predicting {len(stack):,} rows")
    pred = forecast.fit_and_predict(train, stack, scn, tuned)
    n = len(held)
    got = {k: pred.iloc[i * n : (i + 1) * n].reset_index(drop=True) for i, k in enumerate(order)}
    eff = {}
    for k in ("true", *CUTS):
        eff[k] = {p: (got[k][PREDICT[p]] - got["nobody"][PREDICT[p]]).to_numpy(float)
                  for p in PARTS}  # fmt: skip
    return eff, state


# ------------------------------------------------------------------------------ main


def long_series(wide_df: pd.DataFrame, col: str, stat: str) -> np.ndarray:
    return wide_df[wide_df.stat == stat][col].to_numpy(float)


def run(tidy: Path, gameday: Path, sameday: Path, out: Path) -> None:
    t0 = time.time()

    def lap(what: str) -> None:
        print(f"[{time.time() - t0:6.0f} s] {what}", flush=True)

    ahead = read_ahead(sameday)
    keys = ahead[KEY].drop_duplicates().reset_index(drop=True)
    if len(keys) != 26331:
        raise AssertionError(f"{len(keys)} keys, expected 26,331")
    # reproduction of Part R's plain ahead model
    repro = {s: metrics(ahead[ahead.stat == s].actual, ahead[ahead.stat == s].point)["mean_miss"]
             for s in EXPECT}  # fmt: skip
    lap(f"plain ahead model mean miss {repro}")
    for s, v in EXPECT.items():
        if abs(repro[s] - v) > 0.0006:
            print(f"STOP: plain ahead {s} {repro[s]:.4f} does not reproduce {v}")
            sys.exit(2)

    refit = {cut: read_refit(gameday, cut, keys) for cut in CUTS}
    for cut, df in refit.items():
        same_rows(df[df.stat == "minutes"], ahead[ahead.stat == "minutes"], f"refit {cut}")
    eff, state = scenario_effects(tidy, keys, gameday, lap)

    # the check against eda/absence_adjust.py (true absences, scenario fitted on earlier seasons)
    saved = pd.read_parquet(tidy / "absence_adjust_rows.parquet")
    saved = keys.merge(saved[saved.season == 2025], on=KEY, how="left")
    check = {}
    for p in PARTS:
        ok = saved[f"effect_{p}"].notna().to_numpy()
        d = np.abs(saved[f"effect_{p}"].to_numpy()[ok] - eff["true"][p][ok])
        check[p] = (int(ok.sum()), float(d.max()), float(d.mean()))
    lap(f"check vs absence_adjust_rows (rows, max diff, mean diff): {check}")

    days = pd.to_datetime(ahead[ahead.stat == "minutes"].game_date).to_numpy()
    uniq, day = np.unique(days, return_inverse=True)
    rng = np.random.default_rng(SEED)

    rows, table, diffs = [], [], []
    for stat in SERIES:
        a = ahead[ahead.stat == stat].reset_index(drop=True)
        actual = a.actual.to_numpy(float)
        counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=BOOT)
        counts = counts.astype(float)
        n = len(a)
        versions = {"ahead_plain": (a.point.to_numpy(float), a.q10.to_numpy(float),
                                    a.q90.to_numpy(float))}  # fmt: skip
        sets_by_cut = {}
        for cut in CUTS:
            self_out = state[cut].own_state.isin([4, 5]).to_numpy()
            team_out = (state[cut].team_out_n.fillna(0) > 0).to_numpy()
            shift = shift_of(stat, eff[cut], n, self_out)
            pt = apply_shift(a.point.to_numpy(float), shift)
            versions[f"ahead_absent_{cut}"] = (
                pt,
                np.clip(a.q10.to_numpy(float) + shift, 0, None),
                np.clip(a.q90.to_numpy(float) + shift, 0, None),
            )
            r = refit[cut][refit[cut].stat == stat].reset_index(drop=True)
            if not np.allclose(r.actual.to_numpy(float), actual):
                raise AssertionError("actuals differ between ahead and refit rows")
            versions[f"refit_{cut}"] = (r.point.to_numpy(float), r.q10.to_numpy(float),
                                        r.q90.to_numpy(float))  # fmt: skip
            sets_by_cut[cut] = {
                "all": np.ones(n, bool), "listed_out_self": self_out, "not_listed_out": ~self_out,
                "teammate_out": team_out, "no_teammate_out": ~team_out,
            }  # fmt: skip
            rows.append(pd.DataFrame({
                "espn_game_id": a.espn_game_id, "espn_player_id": a.espn_player_id,
                "game_date": a.game_date, "stat": stat, "cut": cut, "actual": actual,
                "ahead_point": a.point, "absent_shift": shift, "absent_point": pt,
                "absent_q10": versions[f"ahead_absent_{cut}"][1],
                "absent_q90": versions[f"ahead_absent_{cut}"][2],
                "refit_point": r.point, "refit_q10": r.q10, "refit_q90": r.q90,
                "refit_pos": r.pos, "self_out": self_out, "rotation_teammate_out": team_out,
                "effect": eff[cut].get(stat, np.zeros(n)) if stat in PARTS else np.nan,
            }))  # fmt: skip
        for cut in CUTS:
            for name in ("ahead_plain", f"ahead_absent_{cut}", f"refit_{cut}"):
                pt, q10, q90 = versions[name]
                for sname, mask in sets_by_cut[cut].items():
                    m = metrics(actual[mask], pt[mask])
                    m.update(
                        {
                            "version": name.removesuffix(f"_{cut}"),
                            "cut": cut,
                            "series": stat,
                            "row_set": sname,
                            "inside_closed": inside(actual[mask], q10[mask], q90[mask]),
                        }
                    )
                    if name.startswith("refit"):
                        pos = refit[cut][refit[cut].stat == stat].pos.to_numpy(float)[mask]
                        m["inside_10_90_pos"] = float(((pos >= 0.1) & (pos < 0.9)).mean())
                    table.append(m)
        for cut in CUTS:
            ea = versions[f"ahead_absent_{cut}"][0] - actual
            er = versions[f"refit_{cut}"][0] - actual
            ep = versions["ahead_plain"][0] - actual
            for sname, mask in sets_by_cut[cut].items():
                for metric, sq in (("mean_miss", False), ("mse", True)):
                    d = boot_diff(day, len(uniq), counts, ea, er, mask, sq)
                    diffs.append(
                        {
                            "cut": cut,
                            "series": stat,
                            "row_set": sname,
                            "comparison": "refit minus ahead_absent",
                            "metric": metric,
                            **d,
                        }
                    )
                    d = boot_diff(day, len(uniq), counts, ep, ea, mask, sq)
                    diffs.append({"cut": cut, "series": stat, "row_set": sname,
                                  "comparison": "ahead_absent minus ahead_plain",
                                  "metric": metric, **d})  # fmt: skip
        lap(f"series {stat} done")

    out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(table)
    tab = tab[["version", "cut", "series", "row_set", "n", "mean_miss", "mse", "lean",
               "inside_closed", "inside_10_90_pos"]]  # fmt: skip
    dif = pd.DataFrame(diffs)
    guard = [out / n for n in ("table.csv", "diff.csv", "rows.parquet", "summary.md")]
    for g in guard:
        if g.exists():
            print(f"note: overwriting {g} (this script's own output)")
    tab.to_csv(out / "table.csv", index=False)
    dif.to_csv(out / "diff.csv", index=False)
    pd.concat(rows, ignore_index=True).to_parquet(out / "rows.parquet", index=False)
    (out / "summary.md").write_text(render(tab, dif, repro, check))
    lap("written")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(f"peak resident memory {peak:.2f} GB (python's own count; use /usr/bin/time -l too)")


PROSE = """\
Expected (written by the orchestrator before the run, gates nothing): the absence handling moves
the ahead model's points a little (4.497 to about 4.47 to 4.48 at the six cut) and its minutes
hardly at all (4.70 to 4.73); the refit stays ahead by about 0.12 to 0.15 minutes and 0.01 to
0.03 points at the six cut. Landed: points 4.470 (at the low edge of the range); minutes 4.671
(outside: the handling moved minutes by 0.062, not "hardly at all"); the refit is ahead by 0.096
minutes (below the range) and 0.019 points (inside).

What it shows. The page's absence handling is worth having: against the plain ahead model it
lowers mean miss at every cut for minutes (-0.044 eve, -0.062 six, -0.119 last) and points
(-0.023, -0.027, -0.038), each with a bootstrap interval clear of zero, so the refit's gap to the
plain ahead model in Part R overstated what switching the page would gain. The tip-off model
refitted on game-day inputs is still ahead of the ahead model with the page's handling at every
cut on minutes (-0.070 eve, -0.096 six, -0.152 last) and points (-0.012, -0.019, -0.044), with
intervals clear of zero except eve points on rows with no rotation teammate listed out. The
handling gives back about 40% of the refit's minutes gap at eve and six (0.062 of 0.158 at
six) and more than half of its points gap (0.027 of 0.046 at six); on rebounds, assists and
threes the handling is worth 0.004 or less and the refit's lead over it is 0.006 to 0.014
(threes level at six). The handling leans high (minutes +0.20 at six, +0.45 at last; refit +0.10
and +0.16) and its ranges, shifted the same amount, cover less (79% closed-range coverage on
points against 84% for the plain ranges and the refit's).

Rows listed out at the cut who still played (98 at eve, 42 at six, 3 at last): the page shows the
ahead forecast plus the fixed shift only (his own row is not redone); the shift helps a little
over the plain forecast (minutes 2.57 against 2.71 at six) and the refit is not better on these
rows (3.02 minutes, n = 42; intervals include zero). Too few rows to say more.
"""


def render(tab: pd.DataFrame, dif: pd.DataFrame, repro: dict, check: dict) -> str:
    """The md: expectation and prose (PROSE), then tables."""
    from nbaprops.gamedayfit import md_table

    out = [
        "# The tip-off model refitted on game-day inputs against the ahead model with the page's"
        " absence handling\n",
        PROSE,
        "2024-25, 26,331 regular-season player-games. 2024-25 is out of sample for the absence"
        " correction (fitted through 2023-24) but is the season the kept lists and the refit's"
        " design were chosen on. Lean is forecast minus outcome. `ahead_absent` is the ahead model"
        " with absent.adjust_shift, who is out read from the NBA report at the cut (see the module"
        " docstring for what is approximated). `refit` is percut_six6, unpruned. `inside_closed` is"
        " the share of outcomes in [q10, q90] of the rows' own ranges (the ahead ranges are the old"
        " settings, the refit's walk-forward settings, so ranges are not like for like);"
        " `inside_10_90_pos` is the ladder's measure for the refit only.\n",
        f"Plain ahead model reproduces Part R (mean miss): {repro}\n",
        "Pipeline check against eda/absence_adjust.py effects (true absences, 2024-25; rows, max"
        f" diff, mean diff): {check}\n",
    ]
    allr = tab[tab.row_set == "all"]
    order = ["ahead_plain", "ahead_absent", "refit"]
    for cut in CUTS:
        piv = allr[allr.cut == cut].pivot(index="series", columns="version", values="mean_miss")
        out.append(f"## Mean miss, every row, cut {cut}\n")
        out.append(md_table(piv.reindex(SERIES)[order].reset_index()))
    for stat in ("minutes", "pts"):
        for cut in ("six",):
            g = tab[(tab.series == stat) & (tab.cut == cut)].copy()
            g["version"] = pd.Categorical(g.version, order, ordered=True)
            g = g.sort_values(["row_set", "version"]).drop(columns=["series", "cut"])
            out.append(f"## {stat}, cut {cut}, by row set (the other cuts are in table.csv)\n")
            out.append(md_table(g, 4))
    keep = dif[dif.row_set.isin(["all", "teammate_out", "no_teammate_out"])]
    keep = keep[keep.metric.isin(["mean_miss", "mse"])]
    keep = keep[keep.series.isin(["minutes", "pts"]) | (keep.row_set == "all")]
    for comp in ("refit minus ahead_absent", "ahead_absent minus ahead_plain"):
        g = keep[keep.comparison == comp].drop(columns=["comparison"])
        out.append(f"## Difference, {comp}\n")
        out.append(
            "Loss of the first-named version minus the loss of the second; negative = the"
            " first-named is better. Bootstrap over game dates, 1,000 draws, seed 42, 95%"
            " interval; share_b_better is the share of draws with a negative difference."
            " Every row set and series is in diff.csv.\n"
        )
        out.append(md_table(g.sort_values(["metric", "series", "cut", "row_set"]), 4))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--gameday-dir", type=Path, default=Path("data/gameday"))
    ap.add_argument("--sameday-dir", type=Path, default=Path("data/sameday"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/gameday/absent_compare"))
    ap.add_argument("--render-only", action="store_true", help="rewrite summary.md from the csvs")
    args = ap.parse_args(argv)
    if args.render_only:
        o = args.out_dir
        text = render(pd.read_csv(o / "table.csv"), pd.read_csv(o / "diff.csv"), REPRO, CHECK)
        (o / "summary.md").write_text(text)
        return 0
    run(args.tidy_dir, args.gameday_dir, args.sameday_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
