# Databricks GPU job: the learned game simulator (`nbaprops.gamenet`)

One A10 GPU on Databricks serverless (AI Runtime, `databricks air`) fits the network and samples
the games. Scoring then runs on the laptop. Nothing in this folder launches anything by itself.
**Do not submit until Steve has approved the cost** (estimate below and in catalog Part N2).

**Status (2026-12-10): this job has never been run.** The workspace's GPU service is not
enabled, and the laptop did the whole plan instead (main seeds 42 and 43 and dev seed 42; catalog
N3). Everything below is as built and untried on Databricks. It is kept for a later run on a
GPU; nothing in the reported scores depends on it.
Profile `DEFAULT` on every command. Volume `/Volumes/themerrittocracytest/nba_props/landing`.

Files:

- `workload.yaml`: the workload, with parameters `stage`, `fold`, `seed`, `work_dir`, `batch`,
  `epochs`, `max_minutes`, `max_games`, `sims`, `starts` and `chunk_games`.
- `run.sh`: what the node runs.

The uploaded code is `src/nbaprops` and this folder only (`include_paths`), never `data/` or
`.env`. No secrets: the run reaches the volume with your own workspace identity.

## Cost (an estimate, not a measurement)

Revised in review, 2026-12-10 (catalog Part N, Review). Nothing here has been measured on a GPU.

| Job | A10-hours |
|---|---|
| Main fit + sample, seed 42 | 0.5 to 1.3 (central 0.8) |
| Dev fit + pre-game sample | 0.3 to 0.85 (central 0.5) |
| Second seed, main | 0.5 to 1.3 (central 0.8) |
| All three | 1.3 to 3.4 (central about 2.1) |

- The assumptions are in catalog N2. Sampling is most of every job; the fit is minutes.
- Any one job is capped at 4 hours: `timeout_minutes: 240`, and the fit's own cap is 150 minutes
  (checked at the end of each epoch). `max_retries: 0`.
- The A10's DBU rate is not known here. Read the smoke run's billing first (as in
  `deploy/databricks/README.md`, `system.billing.usage` by job run id), then multiply.
- **The laptop can do all of it.** Measured there: the main fit takes about 10 minutes on the CPU
  (0.47 s per batch of 64 games, 68 batches an epoch) and one seed's draws about 45 minutes on its
  GPU (MPS), so main, dev and a second seed are about 2.3 hours of laptop compute. The GPU job's
  value is not tying up the laptop. Steve decides.

## Before launching: upload the fold folders (about 133 MB)

Built on the laptop by
`uv run --group model --group torch python -m nbaprops.gamenet prepare --fold main` (and
`--fold dev`). `databricks fs cp` fails until the target folder exists, so make each fold folder
first:

```sh
V=dbfs:/Volumes/themerrittocracytest/nba_props/landing/gamenet
for f in main dev; do
  databricks fs mkdir $V/$f -p DEFAULT
  for n in games.parquet steps.npz roster_appeared.parquet roster_earlier.parquet roster_strict.parquet rows.parquet meta.json; do
    databricks fs cp data/tidy_long/gamenet/$f/$n $V/$f/$n --overwrite -p DEFAULT
  done
done
```

`roster_strict.parquet` was added in review (2026-12-10). The other six files are unchanged by
the review (a fresh `prepare` writes the same bytes, apart from the run time in `meta.json`), so
a volume that already has them needs only this one file per fold. Without it the job still runs
and skips the strict pre-game draws.

The second review (2026-12-10) added the in-game rosters that know only the game so far
(`python -m nbaprops.gamenet fair --fold main`, which writes `roster_fair12.parquet`,
`roster_fair24.parquet` and `roster_fair36.parquet`, about 5 MB each, main fold only). Upload
them too if the job is to make those in-game draws; without them it makes only the in-game draws
on the appeared roster, which knows who appears later. The job's `sample` uses the default
length draw (`--length-draw even`), as every reported score does. The stop games' level
(`level`) is not part of the job: run it on the laptop after downloading the fit.

## How the job writes

- A smoke run (`max_games` not 0) writes `fit_s<seed>_smoke<N>/` and `samples_s<seed>_smoke<N>/`,
  never the real `fit_s<seed>/` and `samples_s<seed>/`.
- Every checkpoint, model and draw file is written on the node's local disk and then copied to
  the volume in one pass, because a volume path takes no random writes or appends. Not yet tried
  on a volume: the first smoke run on Databricks is the check.
- A resubmitted fit resumes from its last finished epoch. A fit that already stopped early is
  not trained further; delete its folder to refit. The loss changed in the 2026-12-10 review, so the
  fit refuses to resume a checkpoint written before it (it says which folder to remove), and
  `sample` prints a warning if it is given a model fitted before it.

## Dry run (free), then a smoke run, then the real runs

```sh
databricks air run --file deploy/databricks/gamenet/workload.yaml --dry-run -o json -p DEFAULT
```

The dry run validates the config only. It does not check that the GPU node can read the volume:
that is the first thing the smoke run shows (`ls` of the fold folder at the top of its log).

Smoke run: 300 games, 1 epoch, 40 held games sampled (spread over the season). It writes
`fit_s42_smoke300/` and `samples_s42_smoke300/` beside the real outputs and takes minutes:

```sh
databricks air run --file deploy/databricks/gamenet/workload.yaml \
  --override parameters.max_games=300 --override parameters.epochs=1 \
  --idempotency-key gamenet-smoke-20261210-v1 -o json -p DEFAULT
```

Real runs, one at a time. Bump `v1` on a deliberate resubmit. A resubmitted fit resumes from its
last checkpoint on the volume.

```sh
# main, seed 42: fit, then pre-game and in-game draws
databricks air run --file deploy/databricks/gamenet/workload.yaml \
  --idempotency-key gamenet-main-s42-v1 -o json -p DEFAULT
# dev, seed 42: pre-game draws only (2023-24 has no in-game yardsticks)
databricks air run --file deploy/databricks/gamenet/workload.yaml \
  --override parameters.fold=dev --override parameters.starts=0 \
  --idempotency-key gamenet-dev-s42-v1 -o json -p DEFAULT
# main, seed 43
databricks air run --file deploy/databricks/gamenet/workload.yaml \
  --override parameters.seed=43 --idempotency-key gamenet-main-s43-v1 -o json -p DEFAULT
```

Each prints `data.run_id`.

## Watch, logs, cancel

```sh
databricks air get RUN_ID -o json -p DEFAULT
databricks air logs RUN_ID -p DEFAULT           # one JSON line per epoch: NLL, seconds per batch
databricks air list --all-status -p DEFAULT
databricks air cancel RUN_ID -p DEFAULT
```

## Download, then score on the laptop

```sh
V=dbfs:/Volumes/themerrittocracytest/nba_props/landing/gamenet
databricks fs cp -r $V/main/fit_s42 data/tidy_long/gamenet/main/fit_s42 -p DEFAULT
databricks fs cp -r $V/main/samples_s42 data/tidy_long/gamenet/main/samples_s42 -p DEFAULT
uv run --group model --group torch python -m nbaprops.gamenet score --fold main --seed 42
```

Expected size of one seed's draws: about 0.25 to 0.5 GB (compressed `.npz`, six runs). The
scores go to `data/tidy_long/gamenet/<fold>/scores_s<seed>/`.
