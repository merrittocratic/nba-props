"""The reasons behind one prediction, for a writer.

    uv run --group model python -m nbaprops.reasons --tidy-dir data/tidy_long \
        --player "Stephen Curry" --date 2025-01-09 --stat pts [--ahead] [--top 6]

For one player-game and one stat (pts, reb, ast, fg3m) or minutes the output gives:

    reference   the player's average of the stat over his previous 5 games and over the
                season so far (features already in the table: <stat>_avg5, <stat>_season)
    baseline    what the model predicts for a typical game of his (see below)
    prediction  what the model predicts for this game
    reasons     the gap prediction - baseline split into contributions in the stat's own
                units that ADD UP to the gap, rolled up by feature group (from the feature
                dictionary) and listed as the top individual features pushing up and down,
                each with its plain-English meaning and the feature's value for this row.

Model explained: the one-step boosted model for the stat (a Poisson-loss
HistGradientBoostingRegressor on the union of the minutes list and the stat's rate list, as
statmodel.load_kept gives for onestep_<stat>); for minutes, the minutes model. Fitted here
on seasons <= 2024 with the fixed (untuned) setting. Only rows of season <= 2025 are ever
loaded or explained. A row from season <= 2024 was in the model's training data, so its
explanation is in-sample; a 2025 row is not.

Method. SHAP (shap.TreeExplainer, which supports scikit-learn's HistGradientBoostingRegressor)
splits the model's raw output for the row, which is a log (Poisson loss), into one number
phi_i per feature, with  raw(row) = raw(baseline) + sum_i phi_i  exactly. Two baselines:

    player   (default) the player's previous BACKGROUND_GAMES games in the table (needs at
             least MIN_BACKGROUND; the date span is printed, and it can cross seasons and
             include playoff games). SHAP's interventional form is used when the row and the
             background games have no blank feature (blank-containing background games are
             dropped first): it compares this game with each of those games feature by
             feature, so a feature that is the same in all of them gets exactly zero. If the
             row itself has a blank, or too few clean games remain, the fallback is
             phi(row) - mean phi(games), path-dependent: it adds up exactly but can credit
             features that did not change, and its group sizes can differ from the
             interventional ones by about the size of the gap; the printed header says which
             was used. The baseline is exp(mean raw output) over those games, a GEOMETRIC
             mean of the model's predictions (always at or below the arithmetic mean); the
             arithmetic average is printed beside it.
    league   used when the player has too few earlier games: SHAP's path-dependent form,
             baseline = exp(average raw output over training rows), geometric; the arithmetic
             average of the model's training predictions is printed beside it.

Converting from log space to real units while still adding up. With b = exp(raw baseline)
and p = exp(raw prediction), each feature gets  c_i = phi_i * L  where
L = (p - b) / (ln p - ln b) (the logarithmic mean of p and b; L = b when p == b). Then
sum_i c_i = (ln p - ln b) * L = p - b exactly, with no division by a possibly tiny sum of
phi, and each c_i has the sign of its phi. The approximation: a feature's share of the gap
is its share of the LOG gap, so the units are split in proportion to log-space effects. The
effects really multiply (a feature that is worth +10% is worth more points to a player at 30
than to one at 10), and this proportional split (the logarithmic-mean split) is one standard way
to put multiplicative effects in additive units; a different split (for example crediting
features in a fixed order) would give different units, with the same signs. Group
contributions are sums of feature contributions, so they add up too. Groups can hide large
opposite-signed feature contributions, so up and down are reported per group as well.

The explanation is for the model, not the world: it says why the model predicts what it
does, not what caused the player's form.

Ahead variant (--ahead): no late groups (statmodel.LATE_GROUPS: availability, teammates out,
game market) and the kept_features_ahead_<model>.txt lists. If those files do not exist yet,
the tip-off lists with every late-group feature removed are used and the output says so.

Expected (written before the first run, 2026-12-02): for points in the ahead variant against
the player's own recent games, the "rates" group (points per 36 minutes, recency weighted)
and "form" group (recent point and minute averages) carry most of the gap, together more
than half of its absolute size; "role" (minutes, starting history) is next; "opponent",
"team" and "context" (rest, home) each move the prediction by well under a point.
Observed (2026-12-02, provisional ahead lists, 2024-25 games, interventional player
baseline, 20 previous games): the expectation held in direction and missed in size. Curry
points 2025-01-09 (+1.2 gap): form +0.5 net, game flow +0.6, opponent +0.1, rates -0.2; rates
and form together were not more than half of the gross movement. Tatum points 2025-01-20
(-0.5): form nets +0.0 but is +0.6 up and -0.6 down, the largest gross group; game flow -0.5,
rates +0.3. Jokic rebounds 2024-10-24 (season opener, blank season-to-date features) fell
back to the path-dependent difference, where blank-valued features dominate (form -3.1 net,
+2.8 up, -5.9 down); read that block with its caveat. Gaps against a player's own last 20
games are about a point or less, so the reasons are small nudges. About 60 seconds a run,
nearly all of it fitting the boosted model. The explained model is the untuned one-step
boosted model, not minutes x rate and not the tuned setting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops.statmodel import (
    LATE_GROUPS,
    STATS,
    TARGETS,
    TRAIN_THROUGH,
    VALIDATION,
    boosted,
    load_kept,
    model_name,
)

BACKGROUND_GAMES = 20  # earlier games of the player used as the baseline
MIN_BACKGROUND = 5  # fewer earlier games than this: fall back to the league baseline
UNITS = {
    "minutes": "minutes",
    "pts": "points",
    "reb": "rebounds",
    "ast": "assists",
    "fg3m": "threes",
}
META = ["player_name", "player_key", "tip_utc", "season", "season_type", "minutes", *STATS]
LOCAL_TZ = "America/New_York"


def log_mean(p: float, b: float) -> float:
    """Logarithmic mean of two positive numbers: (p - b) / (ln p - ln b); b when equal."""
    if abs(p - b) <= 1e-12 * max(abs(b), 1.0):
        return float(b)
    return float((p - b) / (np.log(p) - np.log(b)))


def decompose(
    model,
    x_row: np.ndarray,
    background: np.ndarray | None = None,
    league_x: np.ndarray | None = None,
) -> dict:
    """Split one prediction into per-feature contributions in the stat's own units.

    `x_row` is one row of features (1-d). With a `background` (rows x features) the split is
    against the model's behaviour on those rows; without, against its average on `league_x`
    (training rows; if not given the path-dependent expected value is reported only).
    Returns {"baseline" (geometric), "arith_baseline", "prediction", "phi" (log space),
    "units" (stat units), "method"} with sum(units) == prediction - baseline.

    Method with a background: SHAP's interventional form when the row and every background
    row have no blank feature (it is the exact Shapley split against those games, so a
    feature equal in the row and in all background games gets zero). scikit-learn trees
    mishandle blanks in interventional SHAP, so background rows with a blank are dropped
    first; if the row itself has a blank, or fewer than MIN_BACKGROUND clean rows remain, the
    fallback is phi(row) minus the mean phi(background rows), path-dependent. The fallback
    is a different construction: it can credit features that did not change and its group
    sizes can differ from the interventional ones by about the size of the gap.
    """
    import shap  # imported here: only this module needs it

    x = np.asarray(x_row, dtype=float).reshape(1, -1)
    method = "league average"
    if background is not None:
        bg = np.asarray(background, dtype=float)
        clean = bg[~np.isnan(bg).any(axis=1)]
        done = False
        if not np.isnan(x).any() and len(clean) >= MIN_BACKGROUND:
            explainer = shap.TreeExplainer(model, data=clean, feature_perturbation="interventional")
            phi = np.asarray(explainer.shap_values(x, check_additivity=False)).reshape(-1)
            base_raw = float(np.ravel(explainer.expected_value)[0])
            # shap's tree conversion can miss the model output (seen when the training data had
            # no blanks); only trust the interventional split when it adds up
            done = abs(base_raw + phi.sum() - np.log(model.predict(x)[0])) <= 1e-6
            method = "interventional"
            arith = float(model.predict(clean).mean())
        if not done:
            explainer = shap.TreeExplainer(model)
            both = np.vstack([x, bg])
            every = np.asarray(explainer.shap_values(both, check_additivity=False))
            phi = every[0] - every[1:].mean(axis=0)
            base_raw = float(np.log(model.predict(bg)).mean())
            method = "path-dependent difference (blanks present or interventional did not add up)"
            arith = float(model.predict(bg).mean())
    else:
        explainer = shap.TreeExplainer(model)
        phi = np.asarray(explainer.shap_values(x, check_additivity=False)).reshape(-1)
        base_raw = float(np.ravel(explainer.expected_value)[0])
        arith = float(model.predict(league_x).mean()) if league_x is not None else np.nan
    raw = base_raw + float(phi.sum())
    model_raw = float(np.log(model.predict(x)[0]))
    if abs(raw - model_raw) > 1e-6:
        raise RuntimeError(f"SHAP values do not add up to the model output: {raw} vs {model_raw}")
    baseline, prediction = float(np.exp(base_raw)), float(np.exp(raw))
    return {
        "baseline": baseline,
        "arith_baseline": arith,
        "prediction": prediction,
        "model_prediction": float(model.predict(x)[0]),
        "phi": phi,
        "units": phi * log_mean(prediction, baseline),
        "method": method,
    }


def table(
    parts: dict, names: list[str], values: np.ndarray, dictionary: pd.DataFrame, top: int = 6
) -> pd.DataFrame:
    """Group rows and feature rows (top `top` up and `top` down, plus the remainder).

    Columns: kind (group / feature), name, group, meaning, value (the feature's value for
    this row; blank for a group), n_features (groups), contribution (stat units, net), up and
    down (the positive and negative feature contributions summed, so contribution = up + down
    and gross = up - down), gross (groups only; group rows are ordered by it), log_effect
    (log-space SHAP value). Group rows add up to prediction - baseline, and so do feature
    rows (the remainder row is "(all other features)").
    """
    info = dictionary.set_index("name")
    group = [info.group[n] for n in names]
    meaning = [info.meaning[n] for n in names]
    feats = pd.DataFrame(
        {
            "kind": "feature",
            "name": names,
            "group": group,
            "meaning": meaning,
            "value": np.asarray(values, float),
            "contribution": parts["units"],
            "log_effect": parts["phi"],
        }
    )
    feats["up"] = feats.contribution.clip(lower=0)
    feats["down"] = feats.contribution.clip(upper=0)
    groups = (
        feats.groupby("group", sort=False)
        .agg(
            n_features=("name", "size"),
            contribution=("contribution", "sum"),
            log_effect=("log_effect", "sum"),
            up=("up", "sum"),
            down=("down", "sum"),
        )
        .reset_index()
    )
    groups["gross"] = groups.up - groups.down
    groups.insert(0, "kind", "group")
    groups["name"] = groups["group"]
    groups["meaning"] = ""
    groups = groups.reindex(groups.gross.sort_values(ascending=False, kind="stable").index)
    up = feats[feats.contribution > 0].nlargest(top, "contribution")
    down = feats[feats.contribution < 0].nsmallest(top, "contribution")
    shown = pd.concat([up, down]).sort_values("contribution", key=abs, ascending=False)
    rest = feats.drop(shown.index)
    other = pd.DataFrame(
        [
            {
                "kind": "feature",
                "name": "(all other features)",
                "group": "",
                "meaning": f"{len(rest)} more features, net",
                "value": np.nan,
                "contribution": rest.contribution.sum(),
                "log_effect": rest.log_effect.sum(),
                "up": rest.up.sum(),
                "down": rest.down.sum(),
            }
        ]
    )
    return pd.concat([groups, shown, other], ignore_index=True)


def feature_lists(
    tidy: Path, dictionary: pd.DataFrame, ahead: bool
) -> tuple[dict[str, list[str]], str]:
    """(feature list per model name, note). For --ahead see the module docstring."""
    if not ahead:
        return load_kept(tidy, dictionary), "tip-off model (all groups)"
    late = set(dictionary.name[dictionary.group.isin(LATE_GROUPS)])
    files = [
        tidy / f"kept_features_ahead_{m}.txt" for m in ("minutes", *(f"rate_{s}" for s in STATS))
    ]
    if all(f.exists() and f.stat().st_size > 0 for f in files):
        kept = load_kept(tidy, dictionary, ahead=True)
        bad = sorted({c for v in kept.values() for c in v} & late)
        if bad:
            print(f"WARNING: kept_features_ahead lists contain late-group features: {bad[:5]}")
        return kept, "ahead model (kept_features_ahead lists)"
    kept = load_kept(tidy, dictionary)
    out = {k: [c for c in v if c not in late] for k, v in kept.items()}
    return out, (
        "ahead model, PROVISIONAL: tip-off kept lists with the late groups removed "
        "(kept_features_ahead_* not written yet)"
    )


def find_row(df: pd.DataFrame, player: str, date: str) -> int:
    """Index label of the row for `player` (name, case-insensitive) on `date` (local date)."""
    key = player.strip().lower()
    hit = df[df.player_key == key]
    if hit.empty:
        hit = df[df.player_name.str.lower().str.contains(key, regex=False)]
    if hit.empty:
        raise SystemExit(f"no player matching {player!r}")
    names = sorted(hit.player_name.unique())
    if len(names) > 1:
        raise SystemExit(f"{player!r} matches several players: {names}")
    day = pd.Timestamp(date).date()
    local = hit.tip_utc.dt.tz_convert(LOCAL_TZ).dt.date
    rows = hit[(local == day).to_numpy()]
    if rows.empty:
        rows = hit[(hit.tip_utc.dt.date == day).to_numpy()]
    if rows.empty:
        near = sorted(local.astype(str).unique())
        near = [d for d in near if abs((pd.Timestamp(d) - pd.Timestamp(day)).days) <= 7]
        extra = ""
        if day > pd.Timestamp(f"{VALIDATION}-12-31").date():
            extra = f" (seasons after {VALIDATION} are deliberately not loaded)"
        raise SystemExit(f"{names[0]} has no game on {date}; games near then: {near}{extra}")
    return rows.index[-1]


def explain(
    tidy_dir: Path,
    player: str,
    date: str,
    stat: str,
    ahead: bool = False,
    top: int = 6,
    verbose: bool = False,
) -> pd.DataFrame:
    """The reasons for one player-game as a DataFrame (see `table`), plus summary rows.

    Summary rows (kind "reference", "baseline", "prediction", "actual") carry their number
    in `value`. The DataFrame's .attrs hold "note", "baseline_kind" and "units".
    """
    if stat not in TARGETS:
        raise SystemExit(f"stat must be one of {TARGETS}")
    dictionary = pd.read_parquet(tidy_dir / "features_wide_dictionary.parquet")
    lists, note = feature_lists(tidy_dir, dictionary, ahead)
    cols = lists[model_name(stat)]
    want = list(dict.fromkeys([*META, *cols, f"{stat}_avg5", f"{stat}_season"]))
    # never read a season after VALIDATION from disk
    df = pd.read_parquet(
        tidy_dir / "features_wide.parquet", columns=want, filters=[("season", "<=", VALIDATION)]
    )
    df = df[df.season <= VALIDATION].reset_index(drop=True)
    at = find_row(df, player, date)
    row = df.loc[at]
    train = df[df.season <= TRAIN_THROUGH]
    if verbose:
        print(f"fitting {model_name(stat)} on {len(train)} rows, {len(cols)} features", flush=True)
    model = boosted(name=model_name(stat)).fit(train[cols].to_numpy(float), train[stat])
    earlier = df[(df.player_key == row.player_key) & (df.tip_utc < row.tip_utc)]
    earlier = earlier.sort_values("tip_utc").tail(BACKGROUND_GAMES)
    if len(earlier) >= MIN_BACKGROUND:
        parts = decompose(model, row[cols].to_numpy(float), earlier[cols].to_numpy(float))
        first, last = (earlier.tip_utc.min(), earlier.tip_utc.max())
        span = f"{first.tz_convert(LOCAL_TZ).date()} to {last.tz_convert(LOCAL_TZ).date()}"
        n_playoff = int((earlier.season_type != 2).sum())
        mix = f", {n_playoff} of them playoff or play-in" if n_playoff else ""
        baseline_kind = f"his previous {len(earlier)} games, {span}{mix}"
    else:
        parts = decompose(model, row[cols].to_numpy(float), None, train[cols].to_numpy(float))
        baseline_kind = (
            "typical player-games in the training seasons (he has too few earlier games)"
        )
    out = table(parts, cols, row[cols].to_numpy(float), dictionary, top)
    summary = pd.DataFrame(
        [
            {
                "kind": "reference",
                "name": "average over previous 5 games",
                "value": row[f"{stat}_avg5"],
            },
            {"kind": "reference", "name": "season average so far", "value": row[f"{stat}_season"]},
            {"kind": "baseline", "name": baseline_kind, "value": parts["baseline"]},
            {"kind": "arith", "name": "arithmetic", "value": parts["arith_baseline"]},
            {"kind": "prediction", "name": "model prediction", "value": parts["prediction"]},
            {"kind": "actual", "name": "what happened (for checking only)", "value": row[stat]},
        ]
    )
    out = pd.concat([summary, out], ignore_index=True)
    out.attrs.update(
        note=note,
        baseline_kind=baseline_kind,
        method=parts["method"],
        units=UNITS[stat],
        player=row.player_name,
        date=str(row.tip_utc.tz_convert(LOCAL_TZ).date()),
        stat=stat,
        model="one-step boosted model (untuned), minutes x rate in one fit"
        if stat != "minutes"
        else "minutes model (untuned boosted)",
        in_training=bool(row.season <= TRAIN_THROUGH),
    )
    return out


def _fmt(v: float) -> str:
    if pd.isna(v):
        return "blank"
    if abs(v - round(v)) < 1e-9:
        return f"{v:.0f}"
    return f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}" if abs(v) < 1000 else f"{v:.0f}"


def _one(v: float) -> str:
    return "none yet" if pd.isna(v) else f"{v:.1f}"


def _sg(v: float) -> str:
    """Signed one-decimal number; a value that rounds to zero prints as +0.0 not -0.0."""
    return f"{0.0 if abs(v) < 0.05 else v:+.1f}"


def render(out: pd.DataFrame) -> str:
    """The plain-text block a writer can read."""
    a, units = out.attrs, out.attrs["units"]
    ref = out[out.kind == "reference"].set_index("name").value
    num = lambda kind: float(out[out.kind == kind].value.iloc[0])  # noqa: E731
    base, pred, actual, arith = num("baseline"), num("prediction"), num("actual"), num("arith")
    season = ref["season average so far"]
    season_txt = _one(season)
    arith_txt = "" if pd.isna(arith) else f" (arithmetic average {arith:.1f})"
    lines = [
        f"{a['player']}, {a['date']}: {units}  [{a['note']}]",
        f"  model: {a['model']}",
        f"  average over previous 5 games: {_one(ref['average over previous 5 games'])}"
        f"   season average so far: {season_txt}",
        f"  model prediction: {pred:.1f}",
        f"  baseline: {base:.1f}, the geometric average of the model's predictions for"
        f" {a['baseline_kind']}{arith_txt}",
        f"  difference prediction - baseline: {_sg(pred - base)}",
    ]
    if a["in_training"]:
        lines.append("  (this game was in the model's training seasons: in-sample)")
    lines.append(f"  what happened (for checking only): {actual:.0f}")
    lines.append(
        f"Reasons by group, largest total movement first. Net adds up to the difference;"
        f" up and down show what cancels ({a['method']}):"
    )
    for _, r in out[out.kind == "group"].iterrows():
        lines.append(
            f"  {_sg(r.contribution)} {units} net ({_sg(r.up)} up, {_sg(r.down)} down):"
            f" {r['name']} ({int(r.n_features)} features)"
        )
    lines.append(
        "Individual features, largest first. Each feature's share of the difference is its"
        " share of the log-scale effect, so units are split in proportion to log effects:"
    )
    for _, r in out[out.kind == "feature"].iterrows():
        if r["name"].startswith("("):
            lines.append(
                f"  {_sg(r.contribution)} {units}: {r['name']}, {r.meaning}"
                f" ({_sg(r.up)} up, {_sg(r.down)} down)"
            )
        else:
            lines.append(
                f"  {_sg(r.contribution)} {units}: {r.group} - {r.meaning} (value {_fmt(r.value)})"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--player", required=True)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD, the game's local (US Eastern) date")
    ap.add_argument("--stat", required=True, choices=TARGETS)
    ap.add_argument("--ahead", action="store_true", help="no late groups (ahead model)")
    ap.add_argument("--top", type=int, default=6, help="individual features up and down")
    args = ap.parse_args()
    out = explain(args.tidy_dir, args.player, args.date, args.stat, args.ahead, args.top, True)
    print(render(out))


if __name__ == "__main__":
    main()
