# Work plan: predictions for the week ahead

Written 2026-12-03 for a later session. Read this file in full in a fresh context, then
carry it out. Delete it when the work is done.

## Why

Goal: publishable before Christmas 2026. Steve's main format is "the week ahead, in
ranges": matchups and situations in the coming week, with ranges and likelihoods for
particular markets, written one to three days before the games.

Everything built so far scores games that have already been played (the 2024-25
validation season). Nothing yet produces a prediction for a game that has not been
played. This plan closes that gap, end to end, for the ahead model.

## What exists to build on

- `nbaprops.wide`: the 922-feature table, one row per player-game played.
- Ahead model: `kept_features_ahead_<model>.txt` in `data/tidy_long` (pruned, not tuned).
  `statmodel.LATE_GROUPS` are the groups it leaves out.
- `nbaprops.walkforward`: predictions by season from models fitted on earlier seasons.
- `nbaprops.simulate`: versions A and B, 2,000 draws per player-game, fitted on the
  walk-forward misses of 2020-21 to 2023-24. Quantiles only; no chance-of-a-mark output.
- `nbaprops.reasons`: SHAP split of one prediction, and `--season-table` for a season.
- Catalog entries E10 to E13 in `docs/eda_catalog.md`.

## Rules that carry over

- Test seasons (after 2024-25) are scored once, in step 1, and only with Steve's
  go-ahead in that session. Until then nothing after 2024-25 is scored or looked at.
- Expectation before each run, in the module docstring and `docs/eda_catalog.md`:
  expected, observed, against expectation. No pass/fail bars.
- The main model does not see the betting line. No late groups in the ahead model.
- ASCII only. Leave everything uncommitted and list proposed commits at the end. Agents
  never run git commands. No Co-Authored-By trailer.
- Capture path is off limits. No Odds API calls. Runs on the laptop, except step 0.
- Databricks (step 0 only): `--profile DEFAULT` on every command, Steve's personal
  workspace on his card, $100 a day cap, serverless. Say what a run costs before it starts.
- seed 42; a rerun repeats exactly.
- No content prose in this repo.

## Steps

### 0. Tune the ahead model on Databricks (start first; it runs in the background)

The ahead model is pruned but not tuned. The search already exists in
`deploy/databricks/` (read its README): `tune.py` runs one model's Optuna study per
serverless task, `tune_job.json` holds the tasks, `collect.py` writes the settings file.
It reads `kept_features_<model>.txt` from the volume, so it tunes the tip-off lists as it
stands. Changes needed, all small:

- An `--ahead` option in `tune.py` that reads `kept_features_ahead_<model>.txt`, and a
  results folder of its own so the tip-off settings are not overwritten.
- Upload the five ahead lists to the volume; a job file for the ahead tasks (minutes and
  the four rate models are enough; the one-step and ridge tasks are optional).
- `collect.py --out data/tidy_long/tuned_settings_ahead.json`, and a way for
  `statmodel`, `walkforward` and the forecast to use it for the ahead model.
- Run the archived smoke job first (`archive/deploy/databricks/tune_job_smoke.json`).

Use the second pass's limits (180-minute studies). Cost on 2026-12-02 for that pass: about
24 task-hours, about $8. Expected: minutes improves by about 0.4% (4.743 to about 4.72),
the four stats by 0.1% or less, as with the tip-off model. If the gain is that small,
say so and keep the settings anyway; no second search.

Steps 2 to 7 do not wait for this. Step 1 does.

### 1. Score the test seasons once (needs Steve's yes first; after step 0 has finished)

Ask before running. Then, once: both models (tip-off and ahead), minutes x rate on kept
lists with the tuned settings where they exist, fitted through 2024-25 and scored on every
later season in the table; the simulation's combined ranges beside the current method.
Report the average miss, the range coverage, and the closing-line comparison for the
tip-off model. This replaces the old 1.3% figure, which was produced with leaks in the
code. After this run the settings and lists are frozen for anything published.

### 2. Rows for games not yet played: `nbaprops.upcoming`

- Schedule for the next 7 days from ESPN's scoreboard (the source `outcomes` already
  uses; check what `outcomes` can give before writing a new fetch).
- One row per player per scheduled game, for players on each team's recent rotation
  (define it with a real rule, for example played in at least 3 of the team's last 10
  games; record who is left out).
- Features: everything the ahead model uses, computed from games through the day the
  script runs. A second or third game in the same week cannot see the first; its
  features are frozen at run day, and the output says how many days ahead each row is.
- Before building, check how current `data/tidy_long` is and what refreshing it takes
  (`scripts/pull-from-mini.sh` plus the ESPN seasons); say so if Steve has to run it.
- Test: for a past date, the upcoming rows built from data cut off at that date equal
  the `wide` rows for those games on every ahead feature (the leak test for this path).
- Expected, to be written properly before the run: accuracy falls with days ahead, by
  less than the 9% the late groups cost on minutes.

### 3. Forecast table: `nbaprops.forecast`

Fit the ahead models on every completed season and game to date, predict the upcoming
rows, run the simulation on them, write `data/tidy_long/forecast.parquet`: per player and
game, the middle estimate and the 10%, 25%, 75% and 90% points for minutes, each stat
and each combined total, from both the current method and the simulation (side by side,
per Steve's 2026-12-02 decision).

### 4. Likelihoods for markets

From the simulation draws, without storing all draws: the chance of clearing any mark
(a function taking stat or combination and a number), a double-double, a triple-double,
and a chosen set of marks per stat in the forecast table. Score these on 2024-25 first:
when the model says 30%, does it happen about 30% of the time?

### 5. Scenarios

"If he starts" and "if he sits" as chosen inputs: rerun a player with the minutes input
set by scenario (the simulation was built so that its minutes input can be replaced).
Then "if a named teammate is out": set the teammates-out inputs for the rows affected,
using the tip-off model's features for that one group. Report each scenario beside the
plain forecast. Check on 2024-25 that the "starts" scenario matches games where the
player did start.

### 6. Reasons for the forecast

Run the reasons split on the forecast rows (the `--season-table` code path, pointed at
upcoming rows), so each forecast comes with its group contributions and top features.

### 7. One sheet per week

A single command that runs 2 to 6 and writes one table Steve can sort and write from
(parquet plus an HTML view in `eda/figures/`): player, game, days ahead, ranges,
likelihoods, the largest reasons, and flags for the situations the format is about (a
regular starter out, a role change in the last 5 games, a rest disadvantage). If this
should run nightly on the Mini, add the launchd plist in the same step
(`deploy/launchd/`, never cron) and say so; do not install it.

## Not in this plan

Version C of the simulation, its charts, the teammates step (two teammates together),
tuning the ahead model, the in-game model, the Markov chain, MCMC. The simulation's range
is slightly narrow for bench players and for points; fix it only if step 4's check shows
it distorts the likelihoods.

## How to run it

- Small workflows in sequence, under 10 agents each, Sonnet implementing and the stronger
  model reviewing. Step 0 is launched first by the orchestrator. Steps 2 and 3 first, then 4 and 5 in parallel, then 6 and 7.
- The reviewer checks one thing above all: no upcoming row uses anything from the game
  it predicts or from a later game.
- Finish with a report in the reply: test-season results (if run), a sample of the
  forecast sheet, the likelihood check, what was against expectation, proposed commits.

## After this plan (do not lose these)

Not started, and still wanted by Steve. They are also listed in CLAUDE.md ("Experiments
Steve wants to run") and described in `docs/workplan_montecarlo.md` ("After this plan").
If either plan file is deleted, move this list into `docs/project_summary.md` first.

1. Sequence model on in-game data. The data is built
   (`data/tidy_long/ingame_checkpoints.parquet`, from `nbaprops.ingame`); no model yet.
2. MCMC: a hierarchical model of per-36 rates, whose draws can feed the simulation.
3. Markov chain of possessions from the play-by-play.
4. The rest of the Monte Carlo plan: version C, charts, two teammates together.
