# Databricks tuning job

Optuna tuning of the stat model on serverless compute. Workspace
https://dbc-7566ad39-08e9.cloud.databricks.com, profile `DEFAULT` on every command. Volume
`/Volumes/themerrittocracytest/nba_props/landing`. Nothing here is launched by the files
themselves; you run the commands below.

Files: `tune.py` (one model's study per task), `tune_job.json` (10 tasks),
`archive/deploy/databricks/tune_job_smoke.json` (one tiny task, archived), `collect.py` (gather results).

## Cost (worst case)

Serverless jobs bill $0.35 per DBU. DBU per hour for one 4-core 16 GB serverless task is
**unverified: assumed 4 DBU/hour** (read the calibration run's real billing first, run
700593430163799: `SELECT sum(usage_quantity) FROM system.billing.usage WHERE
usage_metadata.job_run_id = '700593430163799'`; billing lags by hours).

Every task has a study limit of 60 minutes and a task timeout of 7200 s (2 h); the run
has a timeout of 18000 s (5 h). Worst case: 10 tasks x 2 h x 4 DBU/h x $0.35 = **$28**
(at 8 DBU/h, $56). Typical is lower: studies end at 50 trials or 60 minutes, whichever
comes first. Worst case is 20 task-hours (10 tasks x 2 h), so the run stays under $100 at any rate up
to about 14 DBU/hour. Family comparison caveat: the cap is equal in wall time and trial
count, but one-step studies (more features, all rows) will likely complete fewer trials than
rate studies; read `trials_completed` per model in the result JSON next to the rate vs
one-step comparison. Smoke run: about 5 minutes on one task, cents.

Caps by design: fixed trial count (50; ridge 25 per target), a study timeout, a task
timeout, a run timeout, `max_retries` 0, no loops. `jobs submit` is a one-time run with no
`max_concurrent_runs` field, so that setting does not exist for it; the run is launched once
by hand. After `minutes` finishes, nine tasks run side by side (the number of parallel tasks
is the job's shape, not a setting).

## Before launching

Upload (the table and dictionary are the final ones; the kept lists come from the pruning
step):

```sh
V=dbfs:/Volumes/themerrittocracytest/nba_props/landing/stat_model
databricks fs cp data/tidy_long/features_wide.parquet $V/features_wide.parquet --overwrite --profile DEFAULT
databricks fs cp data/tidy_long/features_wide_dictionary.parquet $V/features_wide_dictionary.parquet --overwrite --profile DEFAULT
for n in minutes rate_pts rate_reb rate_ast rate_fg3m; do
  databricks fs cp data/tidy_long/kept_features_$n.txt $V/kept_features_$n.txt --overwrite --profile DEFAULT
done
databricks workspace import /Workspace/Shared/nba-props/tune.py --file deploy/databricks/tune.py \
  --format AUTO --overwrite --profile DEFAULT
```

(Adjust the local path of the dictionary and kept lists if they live elsewhere. A missing
kept list makes that task fall back to every feature and print a loud banner.)

## Smoke check, then the search

```sh
databricks jobs submit --json @archive/deploy/databricks/tune_job_smoke.json --no-wait --profile DEFAULT
# if it passes (writes tuned/smoke_minutes.json):
databricks jobs submit --json @deploy/databricks/tune_job.json --no-wait --profile DEFAULT
```

Both print a run id. Environment: version 4 with scikit-learn 1.9.1 (matches uv.lock),
pandas 3.1.0, pyarrow 26.0.0 (the calibration run's working set), plus optuna 5.1.0 and
mlflow 3.18.0 (the uv.lock version of mlflow; the serverless image may preinstall its own,
and if the environment fails to resolve, drop the mlflow pin and keep the rest).

## Watch

```sh
databricks jobs get-run RUN_ID --profile DEFAULT -o json | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['state']); [print(t['task_key'], t['state']['life_cycle_state'], t['state'].get('result_state')) for t in d['tasks']]"
databricks jobs get-run-output TASK_RUN_ID --profile DEFAULT   # logs of one task (task run id from get-run)
```

Trials show in MLflow experiment `/Shared/nba-props-baseline` (one parent run per study,
named `tune-<model>`, trials as nested runs).

## Cancel

```sh
databricks jobs cancel-run RUN_ID --profile DEFAULT
```

## Collect

```sh
uv run python deploy/databricks/collect.py            # downloads tuned/*.json, free
# or: databricks fs cp -r dbfs:/Volumes/themerrittocracytest/nba_props/landing/stat_model/tuned DIR --profile DEFAULT
#     uv run python deploy/databricks/collect.py --local-dir DIR
```

Writes `data/tidy_long/tuned_settings.json` and prints fixed against tuned, on the inner
split (fit on seasons through 2023, check on 2024) and on 2025.

## Ahead model (added 2026-12-03)

`tune.py --ahead` reads `kept_features_ahead_<model>.txt` and writes to `tuned_ahead/` on
the volume, so the tip-off settings in `tuned/` are untouched. `tune_job_ahead.json` runs
five tasks (minutes, then the four rate models side by side) with the second pass's limits:
50 trials, 180-minute studies, task timeout 16200 s (4.5 h). Worst case 22.5 task-hours:
about $32 at the assumed 4 DBU/hour; the 2026-12-02 runs billed far less (about $8 for
about 24 task-hours).

```sh
V=dbfs:/Volumes/themerrittocracytest/nba_props/landing/stat_model
for n in minutes rate_pts rate_reb rate_ast rate_fg3m; do
  databricks fs cp data/tidy_long/kept_features_ahead_$n.txt $V/kept_features_ahead_$n.txt --overwrite --profile DEFAULT
done
databricks workspace import /Workspace/Shared/nba-props/tune.py --file deploy/databricks/tune.py \
  --format AUTO --overwrite --profile DEFAULT
databricks jobs submit --json @deploy/databricks/tune_job_ahead.json --no-wait --profile DEFAULT
uv run python deploy/databricks/collect.py --ahead    # writes data/tidy_long/tuned_settings_ahead.json
```

## What a task does

Drops every row after season 2025 on load; fits on season <= 2023 and scores on 2024 for
every trial (trial 0 is the fixed setting); at the end refits best and fixed once on season
<= 2024 and reports the 2025 miss. Writes `tuned/<model>.json` on the volume.
