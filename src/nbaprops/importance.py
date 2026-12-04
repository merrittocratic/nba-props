"""Permutation importance of every feature in the wide table, on the validation season.

    uv run --group model python -m nbaprops.importance --tidy-dir data/tidy_long
    uv run --group model python -m nbaprops.importance --tidy-dir data/tidy_long --kept

With --kept each model is fitted on its pruned list (kept_features_<model>.txt from
nbaprops.prune; a one-step stat model gets the union of the minutes list and its rate
list) and the output files end in _kept. A feature a model does not have is blank there.

Nine boosted models are covered: the five one-step models (minutes, pts, reb, ast, fg3m)
and the four per-36 rate models inside minutes x rate (rate_pts, rate_reb, rate_ast,
rate_fg3m; fitted on games of 4+ minutes, weighted by minutes). Each is fitted on the
training seasons. Each feature in turn is then shuffled across the validation season's
rows and the model's average miss is measured again. Importance = how much the miss
grows, as a percentage of the unshuffled miss, averaged over REPEATS shuffles. Nothing is
refitted and the test seasons are not touched.

A rate model's miss is measured on the stat itself: its per-36 prediction times the
minutes model's predicted minutes (left unshuffled) over 36, against the stat, on every
validation row.

Read it with one caution: when several features carry the same information (the same stat
over 3, 5, 10 and 20 games), shuffling one of them costs little because the model leans on
the others. A low score means "not needed given the rest", not "carries no information".
The group table shuffles every feature of a group together, which does not have that
problem within a group.

Writes <tidy-dir>/feature_importance.parquet (one row per feature, one column per model)
and <tidy-dir>/group_importance.parquet.

Expected (written before the first run, 2026-12-01): for minutes, recent minutes averages,
whether he starts tonight and the availability totals lead. For points, the
recency-weighted points average, minutes and shot volume lead. The teammates-out features
sit mid-table, the "minutes without" ones highest. Several hundred features score at or
near zero.

Speed (2026-12-02): the first version took 56 minutes for five models. Two changes: a
feature the fitted trees never split on is scored 0 without predicting (shuffling it
cannot change a prediction), and each worker shuffles columns in place in its own copy of
the table, where the first version copied the whole table twice per shuffle.

Expected for the rate models (written before the first run, 2026-12-02): each rate model
leans on its own stat's per-36 and per-minute recency-weighted averages; minutes features
and `starting` matter much less than in the one-step models, because the rate model does
not have to predict playing time; the share of features scoring under 0.01% is higher
than for the one-step models.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nbaprops.statmodel import (
    MIN_RATE_MINUTES,
    STATS,
    TARGETS,
    TRAIN_THROUGH,
    VALIDATION,
    boosted,
    load_kept,
    mae,
    model_name,
)

REPEATS = 3
SEED = 42
RATE_MODELS = [f"rate_{stat}" for stat in STATS]
MODELS = [*TARGETS, *RATE_MODELS]


def fit_model(name: str, train: pd.DataFrame, cols: list[str], tuned: bool = False):
    """One boosted model: a one-step model for a target, or the per-36 rate model.

    tuned=True uses the settings loaded into statmodel.TUNED for this model name (the fixed
    settings for a name with none); the default ignores TUNED, as before."""
    make = (lambda: boosted(name=name)) if tuned else boosted
    if name.startswith("rate_"):
        stat = name.removeprefix("rate_")
        long = train[train.minutes >= MIN_RATE_MINUTES]
        x = long[cols].to_numpy(dtype="float32")
        return make().fit(x, long[stat] / long.minutes * 36, sample_weight=long.minutes)
    return make().fit(train[cols].to_numpy(dtype="float32"), train[name])


def actual_for(name: str, valid: pd.DataFrame) -> np.ndarray:
    return valid[name.removeprefix("rate_")].to_numpy(dtype=float)


def used_features(model, n_features: int) -> np.ndarray:
    """True for each feature the fitted trees split on at least once."""
    used = np.zeros(n_features, dtype=bool)
    try:
        for stage in model._predictors:
            for tree in stage:
                nodes = tree.nodes
                used[nodes["feature_idx"][nodes["is_leaf"] == 0]] = True
    except (AttributeError, KeyError, ValueError):  # sklearn internals moved: test everything
        used[:] = True
    return used


def _shuffled_chunk(model, x, y, scale, column_sets, seeds) -> list[float]:
    x = np.array(x)  # this worker's own copy; columns are shuffled in place and put back
    out = []
    for columns, seed in zip(column_sets, seeds, strict=True):
        rng = np.random.default_rng(seed)
        original = x[:, columns].copy()
        total = 0.0
        for _ in range(REPEATS):
            x[:, columns] = original[rng.permutation(len(x))]
            total += mae(y, model.predict(x) * scale)
        x[:, columns] = original
        out.append(total / REPEATS)
    return out


def shuffled_misses(model, x, y, scale, column_sets, seeds, n_jobs: int = -1) -> np.ndarray:
    """Average miss with each set of columns shuffled together (rows kept aligned).

    `scale` multiplies the model's prediction before it is compared with y: 1 for a
    one-step model, predicted minutes / 36 for a rate model.
    """
    if not column_sets:
        return np.array([])
    workers = min(len(column_sets), 12 if n_jobs == -1 else n_jobs)
    parts = np.array_split(np.arange(len(column_sets)), workers)
    done = Parallel(n_jobs=n_jobs)(
        delayed(_shuffled_chunk)(
            model, x, y, scale, [column_sets[i] for i in part], [seeds[i] for i in part]
        )
        for part in parts
        if len(part)
    )
    return np.array([miss for chunk in done for miss in chunk])


def permutation(model, x, y, scale, groups: dict[str, list[int]] | None = None):
    """(unshuffled miss, % rise per feature, % rise per group) for one fitted model."""
    base = mae(y, model.predict(x) * scale)
    used = np.flatnonzero(used_features(model, x.shape[1]))
    misses = shuffled_misses(model, x, y, scale, [[i] for i in used], [SEED + int(i) for i in used])
    by_feature = np.zeros(x.shape[1])
    by_feature[used] = (misses / base - 1) * 100
    by_group = {}
    if groups:
        names = list(groups)
        sets = [groups[g] for g in names]
        group_misses = shuffled_misses(model, x, y, scale, sets, [SEED] * len(sets))
        by_group = dict(zip(names, (group_misses / base - 1) * 100, strict=True))
    return base, by_feature, by_group


def importance(
    train, valid, dictionary: pd.DataFrame, kept: dict[str, list[str]] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    every = dictionary.name.tolist()
    group_of = dict(zip(dictionary.name, dictionary.group, strict=True))
    by_feature, by_group = {}, {}
    minutes_pred = None
    for name in MODELS:
        started = time.time()
        cols = every
        if kept is not None:
            cols = kept[name if name.startswith("rate_") else model_name(name)]
        x = valid[cols].to_numpy(dtype="float32")
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(cols):
            groups.setdefault(group_of[c], []).append(i)
        model = fit_model(name, train, cols)
        if name == "minutes":
            minutes_pred = model.predict(x)
        scale = minutes_pred / 36 if name.startswith("rate_") else 1.0
        base, scores, by_group[name] = permutation(model, x, actual_for(name, valid), scale, groups)
        by_feature[name] = pd.Series(scores, index=cols)
        split_on = int(used_features(model, len(cols)).sum())
        print(
            f"{name}: unshuffled miss {base:.3f}, trees split on {split_on} of {len(cols)}"
            f" features, {time.time() - started:.0f}s",
            flush=True,
        )
    features = pd.DataFrame(by_feature).reindex(every).rename_axis("name").reset_index()
    features = dictionary.merge(features, on="name")
    order = list(dictionary.group.drop_duplicates())
    return features, pd.DataFrame(by_group).reindex(order).rename_axis("group").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--kept", action="store_true", help="each model on its pruned list")
    args = ap.parse_args()
    df = pd.read_parquet(args.tidy_dir / "features_wide.parquet")
    dictionary = pd.read_parquet(args.tidy_dir / "features_wide_dictionary.parquet")
    train, valid = df[df.season <= TRAIN_THROUGH], df[df.season == VALIDATION]
    kept = load_kept(args.tidy_dir, dictionary) if args.kept else None
    features, groups = importance(train, valid, dictionary, kept)
    suffix = "_kept" if args.kept else ""
    features.to_parquet(args.tidy_dir / f"feature_importance{suffix}.parquet", index=False)
    groups.to_parquet(args.tidy_dir / f"group_importance{suffix}.parquet", index=False)

    print("\n% rise in the validation miss when a whole group is shuffled")
    print(groups.set_index("group").round(2).to_string())
    for name in MODELS:
        top = features.nlargest(args.top, name)[["name", "group", name]]
        print(f"\n{name}: top {args.top} features (% rise in miss when shuffled)")
        print(top.round(3).to_string(index=False))
    print("\nFeatures whose shuffle raises the miss by under 0.01% (of", len(features), ")")
    print((features[MODELS] < 0.01).sum().to_string())
    print("under 0.01% for every model:", int((features[MODELS] < 0.01).all(axis=1).sum()))


if __name__ == "__main__":
    main()
