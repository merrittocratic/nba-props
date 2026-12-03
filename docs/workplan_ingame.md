# Work plan: in-game model

Written 2026-12-03 for a later session. Read this file in full in a fresh context, then
carry it out. Delete it when the work is done (first move anything still open into
`docs/project_summary.md`).

It can run in the same session as `docs/workplan_week_ahead.md`, as a separate track:
the two share no code that either one changes.

## Why

Steve wants to use what has happened so far in a game to predict the rest of it, and
later to compare that with how sportsbooks reprice during games. The data is built; no
model has been fitted.

## What exists to build on

- `data/tidy_long/ingame_checkpoints.parquet` (`nbaprops.ingame`): 1,671,684 rows, one
  per player per game per checkpoint at game minutes 6, 12, 18, 24, 30, 36 and 42. Each
  row has the stats so far, the last-stretch stats, and the rest-of-game and final
  targets. Read the module docstring first: it lists rows to filter (preseason and
  season_type 5, game 401838140, players with no stint time).
- The bar to beat (catalog D8, a straight-line fit on usual points, points so far and
  minutes so far): average miss of final points 5.41 before the game, 4.60 after one
  quarter, 3.68 at half-time, 2.63 after three quarters.
- Pre-game predictions from models that had not seen the game:
  `data/tidy_long/walkforward.parquet` and `walkforward_ahead.parquet` (2020-21 to
  2024-25). Use these as inputs, never a prediction from a model trained on the game.
- `nbaprops.torchmodel` for the PyTorch conventions already in the repo (quantile
  outputs, pinball loss, MPS, seed 42).

## Rules that carry over

- No test seasons: nothing after 2024-25 is fitted on, scored or looked at. Train through
  2023-24, validate on 2024-25. Because the walk-forward predictions start in 2020-21,
  models that take the pre-game prediction as an input train on 2020-21 to 2023-24.
- Nothing from after a checkpoint may be an input at that checkpoint. All checkpoints of
  one game stay in the same split.
- Expectation before each run, in the module docstring and a new entry in
  `docs/eda_catalog.md`: expected, observed, against expectation. No pass/fail bars.
- No betting line as an input. Every model gives a range, not only a middle estimate.
- ASCII only. Leave everything uncommitted; list proposed commits at the end. Agents
  never run git commands. Laptop only; no Databricks, no Odds API calls.

## Steps

### 1. Baselines on the split used here

Reproduce the D8 straight-line fit on train through 2023-24 and score it on 2024-25, at
every checkpoint, for points, rebounds, assists, threes and minutes. Add the simplest
alternative: stats so far plus the pre-game prediction scaled by the share of the game
left. These numbers, not the D8 ones above, are what the models are compared with.

### 2. Boosted trees: `nbaprops.ingamemodel`

One model per target for the rest-of-game amount, all checkpoints pooled, with the
checkpoint as a feature. Inputs: stats so far, last-stretch stats, fouls, score margin,
on-floor time so far, the pre-game prediction of minutes and of the stat. Final
prediction = so far + rest of game. Ranges from the misses by checkpoint, or quantile
loss. Then importance by group, as for the main model.

### 3. Sequence network

A small recurrent or attention network that reads the checkpoints of one player-game in
order (up to seven steps) and predicts the rest of the game at each step, with the same
19 quantiles as `torchmodel`. Same inputs as step 2. It sees the path (how the stats
arrived), which the trees see only through the so-far and last-stretch columns.

Expected, to be written properly before running: both beat the straight-line fit at
every checkpoint, by the most at 6 and 12 minutes; trees and network within about 1% of
each other, as with the pre-game models; foul trouble and score margin matter most for
minutes.

### 4. Scoring

On 2024-25, by checkpoint and target: average miss of the final total, pinball loss,
share of results inside the 10%-90% range. One table with the two baselines, the trees
and the network side by side. One chart: average miss of final points by checkpoint, one
line per model (say what is expected before drawing). Split by blowouts (margin 20 or
more at the checkpoint) and by players in foul trouble.

### 5. Write-up

Catalog entries, `docs/project_summary.md` module map and status, README run commands,
CLAUDE.md "Where things stand".

## Not in this plan

Comparing with in-play prices (`data/inplay`), the Markov chain of possessions, MCMC,
play-by-play at finer steps than the seven checkpoints.

## How to run it

One small workflow, under 10 agents: Sonnet implements, the stronger model reviews. The
reviewer checks one thing above all: no input at a checkpoint comes from after it, and
no pre-game prediction comes from a model that saw the game. Heavy fits (the network on
MPS, the trees on CPU) should not overlap with the week-ahead track's fits; run them one
at a time.
