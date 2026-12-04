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

Season table (--season-table): the same split for every player-game of the validation
season (2024-25) and every target, written to data/tidy_long:

    reasons_groups[_ahead].parquet    one row per player-game, stat and feature group:
                                      contribution (net, stat units), up, down, n_features,
                                      with the baseline, prediction, actual and method
    reasons_features[_ahead].parquet  the --top features by absolute contribution per
                                      player-game and stat, with value and meaning

    uv run --group model python -m nbaprops.reasons --tidy-dir data/tidy_long \
        --season-table [--ahead] [--stats pts reb] [--jobs 8]

Each row is split exactly as the one-game command splits it (same model, same baseline
games, same choice of method; `method` and `baseline_kind` are columns, so rows can be
filtered to one construction). Baseline games can come from 2023-24, which the model was
trained on.

Expected for the season table (written before the first run, 2026-12-03; ahead model):
for points, "form" and "rates" have the largest average absolute contribution, each 0.3 to
0.6 points; "opponent", "team" and "context" are each under 0.2; the median absolute gap
between prediction and baseline is 0.5 to 1.0 points. About 40% of points rows have a blank
feature (measured before the run) and so use the path-dependent difference, more early in
the season.
Observed (2026-12-03, ahead model, 28,265 player-games per target): against expectation.
Points, average absolute contribution: form 1.09, role 0.28, opponent 0.23, context 0.19,
game flow 0.13, rates 0.12, team 0.10. Median absolute gap 1.04 points; 10.6% of
player-games have a gap of 3 points or more. Methods for points: interventional 57.4%,
path-dependent difference 40.8%, league baseline 1.8%; the two main methods agree on group
sizes except opponent (0.31 against 0.13). About 25 minutes with --jobs 8.
Forecast rows (--forecast-rows): the same split for the upcoming games of nbaprops.upcoming.

    uv run --group model python -m nbaprops.reasons --tidy-dir data/tidy_long --forecast-rows \
        <dir>/upcoming.parquet --as-of 2025-01-06 --out-dir <dir> \
        [--forecast-table <dir>/forecast.parquet] [--example "Stephen Curry"] [--stats pts]

Ahead lists only. For each target the explained model is fitted on games played on an Eastern
day strictly before the as-of date (forecast.played_before, the forecast's own cut) and each
forecast row is split against that player's previous 20 games in that set (never against
another forecast row). Writes forecast_reasons_groups.parquet and
forecast_reasons_features.parquet to --out-dir, in the shape of reasons_groups_ahead and
reasons_features_ahead (actual is blank), plus as_of; with --forecast-table the forecast's
expected value (forecast_pred_mean), its middle estimate (forecast_mid, the current method's
q50) and gap_to_forecast = explained prediction - forecast_pred_mean are added.

What is explained is NOT the forecast's number. The forecast is minutes x rate (a minutes model
and a per-36 rate model, each on its own list, tuned settings if a tuned file is present). The
explained prediction is the untuned one-step boosted model (Poisson loss, minutes and rate in one
fit on the union list), and the minutes model for minutes, which follows statmodel.TUNED when a
tuned file has been loaded (boosted(name="minutes") reads it) and is untuned otherwise; the
one-step stat models are never tuned (the ahead tuning job has no one-step entries). The two
agree in direction, not to the decimal; the gap is printed on every run. The contributions add
up to the explained prediction minus its baseline, not to the forecast's number.

Expected (written before the first run, 2026-12-03; as-of 2025-01-06, 7 days, ahead lists): the
explained prediction is close to the forecast's expected value on average (average signed gap
within 0.2 points on points, 0.1 on rebounds and assists, 0.05 on threes, 0.5 on minutes) and
the average absolute gap is about 5% to 10% of the forecast's mean for points, rebounds and
assists, larger (10% to 20%) for threes. Nearly every row has a player baseline (20 earlier
games); the path-dependent method is used more than in the season table because forecast rows
have blank features for players back from absence.

Observed (2026-12-03; as-of 2025-01-06, 7 days, 1,370 player-games, fixed settings, ahead lists;
3.7 minutes with 4 jobs, after the lock). Against expectation in size: the explained prediction is
closer to the forecast than expected. Average signed gap (explained minus forecast expected value):
pts +0.054, reb +0.022, ast -0.014, fg3m 0.000. Average absolute gap: pts 0.394 (3.9% of the
forecast mean), reb 0.174 (4.5%), ast 0.115 (4.7%), fg3m 0.069 (5.6%), so below the 5% to 10% and
10% to 20% guessed. Minutes: gap exactly 0.000, because with no tuned file the forecast's minutes
model and this one are the same fit (same list, same fixed settings, same rows); with tuned
settings in use the minutes gap will not be zero. The explained value is not the forecast's
middle estimate either: average absolute distance to the current method's q50 (a whole number)
is 0.87 for pts, 0.40 reb, 0.34 ast, 0.30 fg3m, 0.75 minutes. Methods for points: interventional
59.4%, path-dependent difference 40.6% (threes 54.2%, assists 47%); the blank-feature share is as
high as in the season table, not higher. Median absolute gap to baseline: pts 0.88, reb 0.32, ast
0.22, fg3m 0.12, minutes 1.78. Worked example, Stephen Curry points, Golden State against Miami
(2025-01-07 local): explained 23.65, forecast expected value 23.00, middle estimate 22, baseline
23.45; game flow +0.72 (his team's garbage-time minutes), form -0.37, opponent -0.16.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import forecast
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


def _interventional(model, x: np.ndarray, clean: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Interventional SHAP of one row (1 x features) against `clean` background rows.

    Returns (phi, raw baseline, adds_up). shap's tree conversion can miss the model output
    (seen when the training data had no blanks), so the caller trusts the split only when
    it adds up.
    """
    import shap  # imported here: only this module needs it

    explainer = shap.TreeExplainer(model, data=clean, feature_perturbation="interventional")
    phi = np.asarray(explainer.shap_values(x, check_additivity=False)).reshape(-1)
    base_raw = float(np.ravel(explainer.expected_value)[0])
    ok = abs(base_raw + phi.sum() - np.log(model.predict(x)[0])) <= 1e-6
    return phi, base_raw, bool(ok)


PATH_DIFF = "path-dependent difference (blanks present or interventional did not add up)"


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
            phi, base_raw, done = _interventional(model, x, clean)
            method = "interventional"
            arith = float(model.predict(clean).mean())
        if not done:
            explainer = shap.TreeExplainer(model)
            both = np.vstack([x, bg])
            every = np.asarray(explainer.shap_values(both, check_additivity=False))
            phi = every[0] - every[1:].mean(axis=0)
            base_raw = float(np.log(model.predict(bg)).mean())
            method = PATH_DIFF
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


KEYS = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc", "season"]


def _chunk(model, x: np.ndarray, jobs: list[tuple[int, np.ndarray]]) -> list:
    """Interventional splits for several rows; `jobs` is (row position, background positions)."""
    return [(i, *_interventional(model, x[i : i + 1], x[bg])) for i, bg in jobs]


def split_rows(
    model, x: np.ndarray, targets: np.ndarray, backgrounds: list[np.ndarray], jobs: int = 1
) -> dict:
    """Split many rows of `x`, each against its own background rows, as `decompose` would.

    `targets` are row positions in `x`; `backgrounds[k]` are the positions of the earlier
    games of the same player for targets[k] (may be short or empty: league baseline).
    Returns arrays aligned with `targets`: "units" and "phi" (rows x features), "baseline",
    "prediction", "method", "n_background".
    """
    import shap
    from joblib import Parallel, delayed

    explainer = shap.TreeExplainer(model)
    need = np.unique(np.concatenate([targets, *backgrounds]).astype(int))
    where = np.full(len(x), -1)
    where[need] = np.arange(len(need))
    path = np.asarray(explainer.shap_values(x[need], check_additivity=False))
    raw = np.log(model.predict(x[need]))
    league_raw = float(np.ravel(explainer.expected_value)[0])
    blank = np.isnan(x).any(axis=1)

    todo = []
    for k, (i, bg) in enumerate(zip(targets, backgrounds, strict=True)):
        clean = bg[~blank[bg]]
        if len(bg) >= MIN_BACKGROUND and not blank[i] and len(clean) >= MIN_BACKGROUND:
            todo.append((k, int(i), clean))
    size = 200
    parts = [todo[a : a + size] for a in range(0, len(todo), size)]
    done = Parallel(n_jobs=jobs)(
        delayed(_chunk)(model, x, [(i, clean) for _, i, clean in part]) for part in parts
    )
    inter = {}
    for part, res in zip(parts, done, strict=True):
        for (k, _, _), (_, phi, base_raw, ok) in zip(part, res, strict=True):
            if ok:
                inter[k] = (phi, base_raw)

    n, f = len(targets), x.shape[1]
    phi_all, units = np.zeros((n, f)), np.zeros((n, f))
    baseline, prediction = np.zeros(n), np.zeros(n)
    method = np.empty(n, dtype=object)
    for k, (i, bg) in enumerate(zip(targets, backgrounds, strict=True)):
        if k in inter:
            phi, base_raw = inter[k]
            method[k] = "interventional"
        elif len(bg) >= MIN_BACKGROUND:
            phi = path[where[i]] - path[where[bg]].mean(axis=0)
            base_raw = float(raw[where[bg]].mean())
            method[k] = PATH_DIFF
        else:
            phi, base_raw = path[where[i]], league_raw
            method[k] = "league average"
        total = base_raw + float(phi.sum())
        if abs(total - raw[where[i]]) > 1e-6:
            raise RuntimeError(f"SHAP values do not add up for row {i}: {total} vs {raw[where[i]]}")
        baseline[k], prediction[k] = np.exp(base_raw), np.exp(total)
        phi_all[k] = phi
        units[k] = phi * log_mean(prediction[k], baseline[k])
    return {
        "units": units,
        "phi": phi_all,
        "baseline": baseline,
        "prediction": prediction,
        "method": method,
        "n_background": np.array([len(b) for b in backgrounds]),
    }


def earlier_games(df: pd.DataFrame, targets: np.ndarray) -> list[np.ndarray]:
    """For each target row position: positions of the player's previous BACKGROUND_GAMES games."""
    order = df.reset_index(drop=True).sort_values(["player_key", "tip_utc"], kind="stable")
    pos = order.index.to_numpy()
    start = np.r_[
        0, np.flatnonzero(order.player_key.to_numpy()[1:] != order.player_key.to_numpy()[:-1]) + 1
    ]
    first = np.repeat(start, np.diff(np.r_[start, len(pos)]))  # start of each row's player block
    rank = np.empty(len(pos), dtype=int)
    rank[pos] = np.arange(len(pos))
    out = []
    for i in targets:
        r = rank[i]
        out.append(pos[max(first[r], r - BACKGROUND_GAMES) : r])
    return out


def season_frames(
    df: pd.DataFrame,
    model,
    cols: list[str],
    stat: str,
    dictionary: pd.DataFrame,
    top: int = 6,
    jobs: int = 1,
    season: int = VALIDATION,
    targets: np.ndarray | None = None,
    backgrounds: list[np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(group rows, top-feature rows) for every row of `season` in `df`, for one stat.

    `targets` (row positions) and `backgrounds` (one array of positions per target) replace the
    season rows and the player's previous games; forecast_reasons uses them."""
    df = df.reset_index(drop=True)
    x = df[cols].to_numpy(float)
    if targets is None:
        targets = np.flatnonzero((df.season == season).to_numpy())
    if backgrounds is None:
        backgrounds = earlier_games(df, targets)
    res = split_rows(model, x, targets, backgrounds, jobs)
    info = dictionary.set_index("name")
    group = np.array([info.group[c] for c in cols])
    names = list(dict.fromkeys(group))
    units = res["units"]
    head = df.loc[targets, KEYS].reset_index(drop=True)
    head["stat"] = stat
    head["method"] = res["method"]
    head["baseline_kind"] = np.where(res["n_background"] >= MIN_BACKGROUND, "player", "league")
    head["n_background"] = res["n_background"]
    head["baseline"] = res["baseline"]
    head["prediction"] = res["prediction"]
    head["actual"] = df.loc[targets, stat].to_numpy()
    blocks = []
    for g in names:
        u = units[:, group == g]
        b = head.copy()
        b["group"] = g
        b["n_features"] = int((group == g).sum())
        b["contribution"] = u.sum(axis=1)
        b["up"] = u.clip(min=0).sum(axis=1)
        b["down"] = u.clip(max=0).sum(axis=1)
        blocks.append(b)
    groups = pd.concat(blocks, ignore_index=True)

    k = min(top, len(cols))
    best = np.argsort(-np.abs(units), axis=1, kind="stable")[:, :k]
    rows = np.repeat(np.arange(len(targets)), k)
    flat = best.reshape(-1)
    feats = head.loc[rows, [*KEYS, "stat"]].reset_index(drop=True)
    feats["rank"] = np.tile(np.arange(1, k + 1), len(targets))
    feats["feature"] = np.array(cols)[flat]
    feats["group"] = group[flat]
    feats["meaning"] = [info.meaning[c] for c in feats.feature]
    feats["value"] = x[targets][rows, flat]
    feats["contribution"] = units[rows, flat]
    return groups, feats


def season_table(
    tidy_dir: Path, ahead: bool = False, stats: list[str] | None = None, top: int = 6, jobs: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit each target's model on seasons <= TRAIN_THROUGH and split every validation row."""
    dictionary = pd.read_parquet(tidy_dir / "features_wide_dictionary.parquet")
    lists, note = feature_lists(tidy_dir, dictionary, ahead)
    print(note, flush=True)
    all_groups, all_feats = [], []
    for stat in stats or TARGETS:
        cols = lists[model_name(stat)]
        want = list(dict.fromkeys([*KEYS, "player_key", *TARGETS, *cols]))
        # never read a season after VALIDATION from disk
        df = pd.read_parquet(
            tidy_dir / "features_wide.parquet", columns=want, filters=[("season", "<=", VALIDATION)]
        )
        df = df[df.season <= VALIDATION].reset_index(drop=True)
        train = df[df.season <= TRAIN_THROUGH]
        model = boosted(name=model_name(stat)).fit(train[cols].to_numpy(float), train[stat])
        groups, feats = season_frames(df, model, cols, stat, dictionary, top, jobs)
        print(
            f"{stat}: {groups.espn_game_id.size // groups.group.nunique()} player-games", flush=True
        )
        all_groups.append(groups)
        all_feats.append(feats)
    return pd.concat(all_groups, ignore_index=True), pd.concat(all_feats, ignore_index=True)


def season_summary(groups: pd.DataFrame) -> str:
    """Average absolute contribution by group and stat, the gap size and the methods used."""
    size = groups.assign(a=groups.contribution.abs()).pivot_table(
        index="group", columns="stat", values="a", aggfunc="mean", sort=False
    )
    one = groups.drop_duplicates(["espn_game_id", "espn_player_id", "stat"])
    gap = (one.prediction - one.baseline).abs().groupby(one.stat, sort=False).median()
    method = pd.crosstab(
        one.method.str.split(" (", regex=False).str[0], one.stat, normalize="columns"
    )
    return "\n".join(
        [
            "Average absolute contribution by group (units of each stat):",
            size.round(3).to_string(),
            "Median absolute gap, prediction - baseline:",
            gap.round(3).to_string(),
            "Share of player-games by method:",
            method.round(3).to_string(),
        ]
    )


# --------------------------------------------------------------------------- forecast rows


def forecast_reasons(
    wide_rows: pd.DataFrame,
    rows: pd.DataFrame,
    as_of: date,
    lists: dict[str, list[str]],
    dictionary: pd.DataFrame,
    stats: list[str] | None = None,
    top: int = 6,
    jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(group rows, top-feature rows) for the upcoming `rows`, as season_frames gives them.

    For each target the explained model is fitted on the rows of `wide_rows` played on an
    Eastern-time day before `as_of` (forecast.played_before, the forecast's own cut); rows on
    or after the as-of day are dropped first and never reach a fit or a baseline. Each
    forecast row is split against the player's previous BACKGROUND_GAMES games in that fitted
    set (never against another forecast row), exactly as the season table does. `actual` is
    blank. Columns added: as_of, and per stat the explained model's prediction is `prediction`.
    """
    train = forecast.played_before(wide_rows, as_of).reset_index(drop=True)
    rows = rows.reset_index(drop=True)
    pos = train.groupby("player_key").indices
    order = train.tip_utc.to_numpy()
    backgrounds = []
    for key in rows.player_key:
        idx = pos.get(key, np.array([], dtype=int))
        idx = idx[np.argsort(order[idx], kind="stable")]
        backgrounds.append(idx[-BACKGROUND_GAMES:])
    all_groups, all_feats = [], []
    for stat in stats or TARGETS:
        cols = lists[model_name(stat)]
        missing = [c for c in cols if c not in rows]
        if missing:
            raise KeyError(f"forecast rows lack features of {stat}: {missing[:5]}")
        model = boosted(name=model_name(stat)).fit(train[cols].to_numpy(float), train[stat])
        keep = list(dict.fromkeys([*KEYS[:-1], "player_key", *cols]))
        both = pd.concat(
            [
                train[[*keep, "season", stat]],
                rows.assign(**{stat: np.nan})[[*keep, "season", stat]],
            ],
            ignore_index=True,
        )
        targets = np.arange(len(train), len(both))
        groups, feats = season_frames(
            both, model, cols, stat, dictionary, top, jobs, targets=targets, backgrounds=backgrounds
        )
        for frame in (groups, feats):
            frame.insert(0, "as_of", str(as_of))
        all_groups.append(groups)
        all_feats.append(feats)
    return pd.concat(all_groups, ignore_index=True), pd.concat(all_feats, ignore_index=True)


def attach_forecast(frame: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Add the forecast's own numbers for the same row and series, and the gap to them.

    forecast_pred_mean: the forecast's expected value (rate x minutes / 36 for a stat);
    forecast_mid: its middle estimate (cur_q50, a whole number); gap_to_forecast: the explained
    model's prediction minus forecast_pred_mean."""
    one = fc.rename(columns={"series": "stat", "pred_mean": "forecast_pred_mean"})
    one = one[["espn_game_id", "espn_player_id", "stat", "forecast_pred_mean", "cur_q50"]]
    one = one.rename(columns={"cur_q50": "forecast_mid"})
    out = frame.merge(one, on=["espn_game_id", "espn_player_id", "stat"], how="left")
    if "prediction" in out:  # the group rows; the feature rows carry no prediction
        out["gap_to_forecast"] = out.prediction - out.forecast_pred_mean
    return out


def gap_summary(groups: pd.DataFrame) -> str:
    """How far the explained prediction is from the forecast's own estimate, per stat."""
    one = groups.drop_duplicates(["espn_game_id", "espn_player_id", "stat"])
    one = one[one.forecast_pred_mean.notna()]
    if one.empty:
        return "no forecast rows were attached, so the gap to the forecast is not reported"
    g = one.groupby("stat", sort=False)
    tab = pd.DataFrame(
        {
            "rows": g.size(),
            "explained mean": g.prediction.mean(),
            "forecast mean": g.forecast_pred_mean.mean(),
            "avg gap": g.gap_to_forecast.mean(),
            "avg abs gap": g.gap_to_forecast.apply(lambda s: s.abs().mean()),
            "avg abs gap, % of forecast": g.apply(
                lambda d: 100 * d.gap_to_forecast.abs().sum() / d.forecast_pred_mean.sum()
            ),
            "avg abs vs middle est.": g.apply(
                lambda d: (d.prediction - d.forecast_mid).abs().mean()
            ),
        }
    )
    return (
        "Explained prediction (untuned one-step boosted model; minutes model for minutes, tuned"
        " only if tuned settings are loaded) against"
        " the forecast's own estimate (minutes x rate), same rows:\n" + tab.round(3).to_string()
    )


def example_text(groups: pd.DataFrame, feats: pd.DataFrame, player: str, stat: str) -> str:
    """One worked example: the first forecast row of `player` for `stat`."""
    g = groups[(groups.stat == stat) & groups.player_name.str.contains(player, regex=False)]
    if g.empty:
        return f"no forecast row for {player} ({stat})"
    first = g.sort_values("tip_utc").iloc[0]
    g = g[g.espn_game_id == first.espn_game_id]
    f = feats[
        (feats.stat == stat)
        & (feats.espn_game_id == first.espn_game_id)
        & (feats.espn_player_id == first.espn_player_id)
    ].sort_values("rank")
    u = UNITS[stat]
    lines = [
        f"{first.player_name}, {first.team} vs {first.opponent}, {first.tip_utc}: {u}"
        f" (as of {first.as_of})",
        f"  explained prediction {first.prediction:.2f}, baseline {first.baseline:.2f}"
        f" ({first.baseline_kind} baseline, {first.n_background} earlier games; {first.method})",
        f"  forecast's own expected value {first.forecast_pred_mean:.2f}, middle estimate"
        f" {first.forecast_mid:.0f}; explained minus forecast {first.gap_to_forecast:+.2f}",
        "  groups (net, up, down):",
    ]
    for _, r in g.sort_values("contribution", key=abs, ascending=False).iterrows():
        lines.append(f"    {r.contribution:+.2f} ({r.up:+.2f}, {r.down:+.2f}) {r.group}")
    lines.append("  top features:")
    for _, r in f.iterrows():
        lines.append(f"    {r.contribution:+.2f} {r.group} - {r.meaning} (value {_fmt(r.value)})")
    return "\n".join(lines)


def run_forecast(args: argparse.Namespace) -> int:
    as_of = date.fromisoformat(args.as_of)
    if as_of > forecast.LAST_DAY_2025 and not args.allow_after_2025:
        print(f"STOP: as-of {as_of} is after season {VALIDATION}; test seasons are closed.")
        return 2
    tidy = args.tidy_dir
    out_dir = args.out_dir or tidy
    rows = pd.read_parquet(args.forecast_rows)
    if rows.season.max() > VALIDATION and not args.allow_after_2025:
        print(f"STOP: the rows are in season {rows.season.max()}, after {VALIDATION}.")
        return 2
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    lists, note = feature_lists(tidy, dictionary, True)
    print(note, flush=True)
    stats = args.stats or TARGETS
    need = sorted({c for s in stats for c in lists[model_name(s)]})
    cut = pd.Timestamp(as_of + timedelta(days=1), tz="UTC")
    filters = [("tip_utc", "<", cut)]
    if not args.allow_after_2025:
        filters.append(("season", "<=", VALIDATION))
    wide = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=list(dict.fromkeys([*KEYS, "player_key", *TARGETS, *need])),
        filters=filters,
    )
    groups, feats = forecast_reasons(
        wide, rows, as_of, lists, dictionary, stats, args.top, args.jobs
    )
    if args.forecast_table is not None:
        fc = pd.read_parquet(args.forecast_table)
        groups, feats = attach_forecast(groups, fc), attach_forecast(feats, fc)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("groups", groups), ("features", feats)):
        path = out_dir / f"forecast_reasons_{name}.parquet"
        frame.to_parquet(path, index=False)
        print(f"wrote {path} ({len(frame):,} rows)")
    if "forecast_pred_mean" in groups:
        print(gap_summary(groups))
    print(season_summary(groups))
    if args.example:
        print(example_text(groups, feats, args.example, args.example_stat))
    return 0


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
    ap.add_argument("--player")
    ap.add_argument("--date", help="YYYY-MM-DD, the game's local (US Eastern) date")
    ap.add_argument("--stat", choices=TARGETS)
    ap.add_argument("--season-table", action="store_true", help="every 2024-25 player-game")
    ap.add_argument("--stats", nargs="+", choices=TARGETS, help="with --season-table")
    ap.add_argument("--jobs", type=int, default=4, help="processes for --season-table")
    ap.add_argument("--ahead", action="store_true", help="no late groups (ahead model)")
    ap.add_argument("--top", type=int, default=6, help="individual features up and down")
    ap.add_argument("--forecast-rows", type=Path, help="upcoming.parquet: explain forecast rows")
    ap.add_argument("--as-of", help="YYYY-MM-DD, with --forecast-rows; the fit sees earlier days")
    ap.add_argument("--out-dir", type=Path, help="with --forecast-rows (default: tidy dir)")
    ap.add_argument("--forecast-table", type=Path, help="forecast.parquet, for the gap columns")
    ap.add_argument("--example", help="print one worked example for this player (--forecast-rows)")
    ap.add_argument("--example-stat", default="pts", choices=TARGETS)
    ap.add_argument("--allow-after-2025", action="store_true", help="live run, test seasons open")
    args = ap.parse_args()
    if args.forecast_rows:
        if not args.as_of:
            ap.error("--as-of is required with --forecast-rows")
        raise SystemExit(run_forecast(args))
    if args.season_table:
        groups, feats = season_table(args.tidy_dir, args.ahead, args.stats, args.top, args.jobs)
        tag = "_ahead" if args.ahead else ""
        for name, frame in (("groups", groups), ("features", feats)):
            path = args.tidy_dir / f"reasons_{name}{tag}.parquet"
            frame.to_parquet(path, index=False)
            print(f"wrote {path} ({len(frame):,} rows)")
        print(season_summary(groups))
        return
    if not (args.player and args.date and args.stat):
        ap.error("--player, --date and --stat are required unless --season-table is given")
    out = explain(args.tidy_dir, args.player, args.date, args.stat, args.ahead, args.top, True)
    print(render(out))


if __name__ == "__main__":
    main()
