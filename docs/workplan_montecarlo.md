# Work plan: Monte Carlo simulation of player-games

Written 2026-12-02 for a later session. Read this file in full in a fresh context, then
carry it out. Delete it when the work is done.

## Status (2026-12-03)

Done on 2026-12-02: the ahead-model pruning (`prune --ahead`), walk-forward predictions
(`nbaprops.walkforward`), step 0, versions A and B of step 1 (`nbaprops.simulate`), the
scoring tables of step 3 on both models, and the write-up (catalog E10 to E12). The
reasons breakdown was also built (`nbaprops.reasons`), ahead of the "later plan" below.

Left in this plan: version C (network quantiles), the two charts in step 3, step 2
(teammates and the game), and the narrow range for bench players and for points.

## Why

Every stat model so far predicts one stat at a time. The combined totals (points +
rebounds, points + rebounds + assists) are sums of separate predictions, and nothing
describes how one player's stats move together or how teammates move together. A
simulation does: draw many versions of tonight's game for a player, read any combined
range off the draws.

The boosted models stay. They supply the centre of each stat. The simulation is the layer
on top, and it is scored on ranges and combined totals, where the trees have no answer.

## What exists to build on

- `nbaprops.statmodel`: the four families, `fit_predict`, the range shapes
  (`RANGE_SHAPES`, `range_cdf`, `range_report`, `compare_shapes`), `COMBOS`, the time split
  (train through 2023-24, validation 2024-25) and `final_predictions`. Read how the
  combined totals get a range today before changing anything; step 0 records it.
- Pruned lists (`data/tidy_long/kept_features_<model>.txt`) and, if the Databricks search
  finished, `data/tidy_long/tuned_settings.json`. Use `--kept` (and `--tuned` if present).
- `nbaprops.torchmodel`: 19 quantiles per stat per player-game
  (`data/tidy_long/torchmodel_validation.parquet`). A second source of single-stat ranges.
- Validation baseline on pruned lists, minutes x rate: minutes 4.346, points 4.383,
  rebounds 1.828, assists 1.286, threes 0.873, points+rebounds 5.244,
  points+rebounds+assists 5.668.

## Rules that carry over

- No test seasons. Nothing after 2024-25 is scored or looked at. Use `--validation-only`.
- Write the expectation before each run, in the module docstring and in
  `docs/eda_catalog.md` (new entries under Part E or a new Part F): expected, observed,
  against expectation. Expectations gate nothing. No pass/fail bars.
- ASCII only. Leave everything uncommitted and list proposed commits at the end. Agents
  never run git commands that change history.
- The main model does not see the betting line. Lines are a yardstick, later.
- Capture path is off limits. No Odds API calls. No Databricks needed: this runs on the
  laptop.
- seed 42 for anything random, and results must repeat exactly on a rerun.

## Which predictions the simulation runs on (added 2026-12-02, after the plan was written)

Steve writes a couple of days ahead of the games (a Monday piece for Wednesday night, a
Thursday or Friday piece for the weekend). Starting lineups and the inactive list are not
known then, so the model behind the content cannot use the late groups
(`statmodel.LATE_GROUPS`: availability, teammates out, game market). Two models, named:

- **ahead model**: no late groups. The main one for content. On 2024-25, boosted, pruned
  lists with the late groups simply left out: minutes 4.753, points 4.507, rebounds 1.879,
  assists 1.310, threes 0.886.
- **tip-off model**: with the late groups (minutes 4.346, points 4.400, ...). Kept for the
  closing-line comparison only.

The kept lists and tuned settings from 2026-12-02 were chosen with the late groups in the
table, so they are shaped around `starting`. Before step 0, as a small prerequisite (local
compute, about an hour, no agents): prune the ahead model on a table without the late
groups and write its lists under their own names (for example
`kept_features_ahead_<model>.txt`; `nbaprops.prune` needs an option for this). Tuning it
can wait.

The simulation takes its centres and ranges as inputs, so build it to run on either
model, and run and score every step on both. The ahead model's results are the headline.
"If he starts" and "if he sits" as chosen scenarios, predictions for games not yet played,
and the reasons behind one prediction are a later plan (before Christmas 2026), not part
of this one; do not build them here, but do not design the simulation in a way that
blocks a scenario from changing its minutes input.

## The honest-residuals problem (read before step 1)

How stats move together has to be measured on predictions the model made for games it
had not seen. Residuals on the training rows are too small and too tidy. Two sources of
honest residuals:

1. Walk-forward on the training seasons: for each season S from 2020-21 to 2023-24, fit
   on seasons before S, predict S. Gives four seasons of out-of-sample residuals without
   touching validation. Costs four extra fits per model (cheap on pruned lists).
2. The first half of the validation season, as the range shapes already do.

Use 1 to fit the dependence, and keep the validation season whole for scoring. If 1 is
too slow, fall back to 2 and score on the second half only; say which was used.

## Workstreams

### 0. Baseline for combined totals (orchestrator, small)

Record how `statmodel` gives a range to pts+reb and pts+reb+ast today, and score it on
the validation season with the measures in "Scoring" below. Add the naive alternative:
treat the stats as independent and convolve their single-stat ranges. These two are what
the simulation has to be compared with. Also record how often the single-stat pieces are
correlated in the walk-forward residuals (a 5 x 5 table: minutes, pts, reb, ast, fg3m).

Expected, to be confirmed in the session before running: residuals of points, rebounds
and assists are positively correlated (0.1 to 0.3), mostly through minutes; the
independent convolution is therefore too narrow for pts+reb+ast (fewer than 80% of
results inside its 10%-90% range).

### 1. One player, one game: `nbaprops.simulate`

New module. For each player-game, draw N versions (start with 2,000) of
(minutes, pts, reb, ast, fg3m):

- **Version A, minutes first.** Draw minutes from the minutes model's range. Given
  minutes, draw each stat from its per-36 rate range scaled by the drawn minutes. The
  shared minutes draw is what ties the stats together. This follows the minutes x rate
  family that already wins on validation.
- **Version B, A plus linked rates.** Same, but the four rate draws are linked with a
  Gaussian copula whose correlation matrix is fitted on the walk-forward rate residuals
  (does a hot scoring night come with fewer assists per minute?). One matrix to start;
  then one per role tier if it differs.
- **Version C, network quantiles.** Draw from the torch model's quantiles per stat, linked
  with the same copula. Included because it is nearly free once B exists.

A did-not-play or under-4-minutes outcome must be possible: the minutes range needs mass
near zero for players who might not play. Check what the minutes range looks like at the
low end before trusting it; write down what was found.

Outputs: `data/tidy_long/simulated_validation.parquet` with, per player-game and version,
the quantiles (5% to 95%) of each stat and of every total in `COMBOS`, plus the chance of
clearing a few fixed marks if cheap. Do not store raw draws for every row.

Tests: draws repeat with the seed; quantiles are ordered; version A with a single fixed
minutes value reproduces the single-stat range; a copula with the identity matrix equals
version A.

### 2. Teammates and the game (only after 1 is scored)

Stats of teammates are tied through the game: pace, a blowout, and who takes the shots.

- Measure it first: on walk-forward residuals, the correlation between two teammates'
  points residuals (expected slightly negative for two high-usage players, near zero
  otherwise), and between a player's residual and his team's total residual.
- Then add a shared game draw (team total or pace factor, drawn once per team-game and
  applied to every player on the team) and, if the measurement supports it, a negative
  link between the top two options.
- Score on pairs: the range of (player A points + player B points) for teammates.

This is the bridge to the Markov chain work: a possession-level game model would replace
the shared game draw. Do not build the Markov chain in this plan.

### 3. Scoring

All on the 2024-25 validation season, every version beside the step 0 baselines:

- Single stats: average miss of the middle estimate, pinball loss, share of results under
  the 10%, 50% and 90% points, share inside the 10%-90% range (should be 80%). The
  simulation should not make single stats worse; if it does, find out why before going on.
- Combined totals: the same measures for pts+reb and pts+reb+ast. This is the headline.
- Split the combined-total table by role tier (starters, rotation, bench; define the
  tiers with real minute ranges in the table).
- One chart: for pts+reb+ast, share of results inside the 10%-90% range by version, with
  the 80% mark drawn. One chart: a reliability plot (stated quantile against observed
  share) for the baseline and the best version. Say what is expected before drawing.

### 4. Write-up

`docs/eda_catalog.md` entries, `docs/project_summary.md` module map and status, README
run commands, CLAUDE.md "Where things stand".

Decided by Steve on 2026-12-02: run both side by side. `statmodel.final_predictions`
keeps giving combined totals their range the way it does today, and the simulation's
combined ranges are written next to them (its own columns or its own file), never in
place of them. Do not switch the main model over. Every report of combined totals shows
both, scored the same way, so that Steve can see over time whether one pulls ahead; the
switch, if it ever happens, is his call.

## How to run it

- Small workflows in sequence, under 10 agents each: step 0 by the orchestrator; step 1
  as implement-and-review (Sonnet implements, the stronger model reviews, up to three
  rounds); scoring and charts after; step 2 only if step 1 is scored and time is left.
- A reviewer checks one thing above all: no draw, residual or correlation uses a game the
  model had not been kept away from. Residuals come from walk-forward predictions only.
- Finish with a report in the reply: the combined-total table (baseline, independent,
  A, B, C), single-stat table, what the residual correlations were, what was against
  expectation, proposed commits, and what the Markov chain plan should take from this.

## After this plan

1. In-game model on `data/tidy_long/ingame_checkpoints.parquet`: boosted trees and a
   sequence network side by side, predicting the rest of the game from each checkpoint.
2. Markov chain of possessions from the play-by-play (`nbaprops.plays`, `stints`): states,
   transition rates by lineup strength, simulated games feeding step 2 of this plan.
3. MCMC, as its own experiment (asked for by Steve on 2026-12-02). Not the same thing as
   the two above: a Markov chain game model plus Monte Carlo simulation describes and
   draws games; MCMC is a way to fit a statistical model. The natural first use here is a
   hierarchical model of per-36 rates (points, rebounds, assists, threes) in which each
   player's rate is drawn from a group of similar players (position or role tier), so a
   player with few games borrows from the group and every rate comes with its own
   uncertainty. Fit with PyMC or NumPyro (pick one and explain the choice; building the
   skill is part of the goal). Compare, on the validation season, with the rate features
   the trees use now (the recency-weighted per-36 averages) and with the boosted rate
   models, on the average miss and on the ranges, with the largest expected gain for
   players with under about 20 games. Its posterior draws can feed the simulation in this
   plan directly, as an alternative source of rate ranges.
