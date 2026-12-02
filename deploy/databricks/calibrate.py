"""Calibration run for Databricks serverless: one boosted fit, timed.

Fits the stat model's boosted trees for points on the training seasons with every feature,
scores the 2024-25 validation season, and prints how long it took and what machine it ran
on. The point is to learn what one fit costs before the tuning search is launched. The
test seasons are not read.

Run as a one-time serverless job (4 cores, 16 GB). Upload this file to
/Workspace/Shared/nba-props/ and the feature table and its dictionary to
<volume>/stat_model/, then `databricks jobs submit` with a spark_python_task pointing at
it and an environment that pins scikit-learn, pandas and pyarrow.

First run, 2026-12-02 (845 features): load 35s, fit 134s, 395 trees, validation miss for
points 4.399.
"""

import os
import sys
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

VOLUME = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/themerrittocracytest/nba_props/landing"
BOOSTED = dict(
    max_iter=600, learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=60,
    l2_regularization=1.0, max_features=0.5, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=30, random_state=42,
)  # fmt: skip

start = time.time()
table = pd.read_parquet(f"{VOLUME}/stat_model/features_wide.parquet")
cols = pd.read_parquet(f"{VOLUME}/stat_model/features_wide_dictionary.parquet").name.tolist()
table = table[table.season <= 2025]
train, valid = table[table.season <= 2024], table[table.season == 2025]
loaded = time.time()
model = HistGradientBoostingRegressor(loss="poisson", **BOOSTED).fit(train[cols], train.pts)
fitted = time.time()
miss = (valid.pts - model.predict(valid[cols])).abs().mean()

memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"cores {os.cpu_count()}, memory {memory_gb:.0f} GB")
print(f"rows: train {len(train):,}, validation {len(valid):,}; features {len(cols)}")
print(f"load {loaded - start:.0f}s, fit {fitted - loaded:.0f}s, trees {model.n_iter_}")
print(f"validation miss for points: {miss:.3f}")
