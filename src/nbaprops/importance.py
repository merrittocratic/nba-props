"""Permutation importance of every feature in the wide table, on the validation season.

    uv run --group model python -m nbaprops.importance --tidy-dir data/tidy_long

For each target the boosted model is fitted on the training seasons. Each feature in turn
is then shuffled across the validation season's rows and the model's average miss is
measured again. Importance = how much the miss grows, as a percentage of the unshuffled
miss, averaged over REPEATS shuffles. Nothing is refitted and the test seasons are not
touched.

Read it with one caution: when several features carry the same information (the same stat
over 3, 5, 10 and 20 games), shuffling one of them costs little because the model leans on
the others. A low score means "not needed given the rest", not "carries no information".
The group table shuffles every feature of a group together, which does not have that
problem within a group.

Writes <tidy-dir>/feature_importance.parquet (one row per feature, one column per target)
and <tidy-dir>/group_importance.parquet.

Expected (written before the first run, 2026-12-01): for minutes, recent minutes averages,
whether he starts tonight and the availability totals lead. For points, the
recency-weighted points average, minutes and shot volume lead. The teammates-out features
sit mid-table, the "minutes without" ones highest. Several hundred features score at or
near zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nbaprops.statmodel import TARGETS, TRAIN_THROUGH, VALIDATION, boosted, mae

REPEATS = 3
SEED = 42


def shuffled_miss(model, x: np.ndarray, y: np.ndarray, columns: list[int], seed: int) -> float:
    """Average miss with the given columns shuffled together (rows kept aligned)."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(REPEATS):
        changed = x.copy()
        changed[:, columns] = x[rng.permutation(len(x))][:, columns]
        total += mae(y, model.predict(changed))
    return total / REPEATS


def importance(train, valid, dictionary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = dictionary.name.tolist()
    x = valid[cols].to_numpy(dtype="float32")
    groups = {g: [cols.index(n) for n in names] for g, names in dictionary.groupby("group").name}
    by_feature, by_group = {}, {}
    for target in TARGETS:
        model = boosted().fit(train[cols].to_numpy(dtype="float32"), train[target])
        y = valid[target].to_numpy()
        base = mae(y, model.predict(x))
        misses = Parallel(n_jobs=-1)(
            delayed(shuffled_miss)(model, x, y, [i], SEED + i) for i in range(len(cols))
        )
        by_feature[target] = (np.array(misses) / base - 1) * 100
        by_group[target] = {
            g: (shuffled_miss(model, x, y, idx, SEED) / base - 1) * 100 for g, idx in groups.items()
        }
        print(f"{target}: unshuffled miss {base:.3f}", flush=True)
    features = pd.DataFrame(by_feature, index=cols).rename_axis("name").reset_index()
    features = dictionary.merge(features, on="name")
    order = list(dictionary.group.drop_duplicates())
    return features, pd.DataFrame(by_group).reindex(order).rename_axis("group").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    df = pd.read_parquet(args.tidy_dir / "features_wide.parquet")
    dictionary = pd.read_parquet(args.tidy_dir / "features_wide_dictionary.parquet")
    train, valid = df[df.season <= TRAIN_THROUGH], df[df.season == VALIDATION]
    features, groups = importance(train, valid, dictionary)
    features.to_parquet(args.tidy_dir / "feature_importance.parquet", index=False)
    groups.to_parquet(args.tidy_dir / "group_importance.parquet", index=False)

    print("\n% rise in the validation miss when a whole group is shuffled")
    print(groups.set_index("group").round(2).to_string())
    for target in TARGETS:
        top = features.nlargest(args.top, target)[["name", "group", target]]
        print(f"\n{target}: top {args.top} features (% rise in miss when shuffled)")
        print(top.round(3).to_string(index=False))
    print("\nFeatures whose shuffle raises the miss by under 0.01% (of", len(features), ")")
    print((features[TARGETS] < 0.01).sum().to_string())
    print("under 0.01% for every target:", int((features[TARGETS] < 0.01).all(axis=1).sum()))


if __name__ == "__main__":
    main()
