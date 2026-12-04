# Work plan: possessions table, then a sequence model on it

Written 2026-12-04 for a later session. Read this file in full in a fresh context, then
carry it out. Delete it when the work is done (first move anything still open into
`docs/project_summary.md`).

## Why

The in-game models of 2026-12-03 (catalog Part G) read seven checkpoints per game. On those,
the GRU network and the boosted trees tied (within about 1% at every checkpoint), so reading
the checkpoints in order added nothing over the trees' summary columns. The open question is
whether finer steps change that: a network that reads every possession sees who is taking
the shots in the current lineup, who has just come back on, and the run of play since the
last substitution.

Steve also wants a Markov chain of possessions (a simulator of the rest of a game). Both
need the same first step, a possessions table. This plan builds the table, then the sequence
model on it, and stops before the chain. The chain gets its own plan, written once it is
known how good the network is, because the network could supply the chain's probabilities.

## What exists to build on

- `data/tidy_long/plays.parquet` (`nbaprops.plays`): one row per play in game order, with
  period, clock, game seconds, score, and shot detail, for about 11,000 games.
- `data/tidy_long/stints.parquet`: who is on the floor for each stretch (five a side in 99.6%
  of stints). Reconstructed after the game.
- `nbaprops.ingame` and `data/tidy_long/ingame_checkpoints.parquet`: read the module
  docstring for the rows to filter (preseason and season_type 5, game 401838140, players with
  no stint time).
- `nbaprops.ingamemodel` (baselines and boosted trees) and `nbaprops.ingameseq` (GRU), with
  their saved predictions in `data/tidy_long/ingame_predictions.parquet` and the scoring in
  `eda/ingame_scores.py`. These are the numbers to beat.
- Pre-game predictions from models that had not seen the game:
  `data/tidy_long/walkforward_ahead.parquet` (2020-21 to 2024-25).
- `nbaprops.torchmodel` and `nbaprops.ingameseq` for the PyTorch conventions (19 quantiles,
  pinball loss, MPS, seed 42).

## Rules that carry over

- Train through 2023-24, validate on 2024-25. Models that take the pre-game prediction as an
  input train on 2020-21 to 2023-24. The test seasons were scored once on 2026-12-04 for the
  pre-game models only (catalog F7); this plan does not fit on, score or look at anything
  after 2024-25.
- Nothing from after a moment may be an input at that moment. All possessions of one game
  stay in the same split. Pre-game predictions never come from a model that saw the game.
- Expectation before each run, in the module docstring and a new catalog part in
  `docs/eda_catalog.md`: expected, observed, against expectation. No pass/fail bars.
- No betting line as an input. Every model gives a range.
- ASCII only. Leave everything uncommitted; list proposed commits at the end. Agents never
  run git commands. No Co-Authored-By trailer.
- Laptop only. No Databricks, no Odds API calls. Capture path off limits.
- Heavy fits one at a time. seed 42; a rerun repeats exactly.

## Steps

### 1. Possessions table: `nbaprops.possessions`

One row per possession, in game order, written to `data/tidy_long/possessions.parquet`.

- Columns: game, period, start and end game seconds, length, team with the ball, score
  margin at the start (from that team's side), the five players on the floor for each team
  (from `stints`), how the possession started (after a make, defensive rebound, turnover,
  period start, offensive rebound kept as the same possession or a new one: decide, say
  which, and keep to it), and how it ended.
- Endings, as a short fixed list: made two, made three, missed shot and defensive rebound,
  turnover, free throws (with points scored), end of period. Record the points scored, and
  for each ending the player credited: shooter, assister, rebounder, the player who turned
  it over, the player fouled.
- Cases that need a written rule: and-ones, technical and flagrant fouls, offensive rebounds
  and tip-ins, jump balls, end-of-period heaves, substitutions between free throws, plays
  with a missing or out-of-order clock.
- Checks, printed by the build and written to the catalog:
  - points summed over possessions equal the final score in every game (report the share);
  - each player's points, rebounds, assists and threes summed from possessions equal the box
    score (report the share exact and the average miss, as `plays` does);
  - possessions per team per game against the usual box-score estimate
    (FGA - OREB + TOV + 0.44 x FTA); expected within 2 on average;
  - the two teams' possession counts in a game differ by at most 2.
- Expected, to be written properly before the build: 95 to 105 possessions per team per
  game, median length 13 to 16 seconds, points per possession 1.10 to 1.18 depending on the
  season.

### 2. A first look (EDA, small)

Before any model, three charts with their expectation written first: points per possession
by ending and season; possession length by score margin and time left; share of a team's
shots taken by each of the five on the floor against that player's season share. Catalog
entries for each. This is to catch a broken table, not to screen features.

### 3. Sequence input: per player-game, one step per possession

Build the training table for the network from the possessions table.

- One sequence per player per game. One step per possession of the game (both teams'), in
  order, whether or not he is on the floor.
- Step inputs: time left, period, margin, which team has the ball (his or the other), the
  ending and points, length, whether he is on the floor, whether he took part and how
  (shot, make, three, assist, rebound, turnover, foul drawn or committed), his running totals
  and fouls, his floor time so far, his team's running pace. Per-sequence inputs, repeated or
  fed once: the pre-game prediction of minutes and of each stat, home or away, starter.
- Targets at each step: his rest-of-game minutes, points, rebounds, assists and threes.
- A test that the inputs at step k are unchanged when every later possession of the game is
  altered (the leak test for this path), and a test of the padding mask.
- About 200 steps a game, so sequences are about 30 times longer than the checkpoint ones.
  Say what the table weighs before building it in full; build one season first.

### 4. The network

- First version: a GRU, as in `ingameseq`, on the longer sequences, 19 quantiles per target
  at each step, pinball loss. Train on a random sample of steps per sequence if every step
  is too slow; say what was done.
- Second version, only if the first trains in reasonable time: an attention model with a
  causal mask (each step sees only earlier steps). Same inputs and targets.
- Three seeds for whichever version is reported (the checkpoint network had one).
- Expected, to be written properly before running: at the seven checkpoint times the network
  beats the checkpoint trees by 1% to 3% on minutes and points in the second half, and is
  level in the first quarter; the gain is largest for players who have just changed role
  inside the game (back on after a long rest, or in foul trouble). If it only ties the trees
  again, say so plainly.

### 5. Scoring, like for like

- Read the network's prediction at the last possession before each of the seven checkpoint
  times and score it beside the saved straight-line, pre-game, trees and checkpoint-network
  figures on exactly the same player-games (2024-25): average miss of the final total,
  pinball loss, share inside the 10%-90% range. One table.
- The check that was not run last time: does the path help? Score the network with its
  history hidden (only the current step's running totals), against the full history.
- Also score the trees refitted with the same step inputs at every possession (running
  totals and last-stretch columns only), so "finer steps" and "sequence model" are told
  apart.
- Splits: blowouts (margin 20 or more), foul trouble, and by time left in finer bands than
  the checkpoints (every 3 game minutes). One chart: average miss of final points by game
  minute, one line per model. Say what is expected before drawing.

### 6. Write-up

Catalog part with one entry per step, `docs/project_summary.md` module map and status,
README run commands, CLAUDE.md "Where things stand". In the summary, a short section "What
the Markov chain plan should take from this": whether the network is good enough to supply
next-possession probabilities, what the possessions table could not capture, and the
substitution patterns seen in step 2.

## Not in this plan

- The Markov chain itself (next-possession probabilities, who gets the stat, a substitution
  rule, simulated games). Next plan.
- Comparing with in-play prices (`data/inplay`).
- Live use. The stints are reconstructed after the game; a live model needs who is on the
  floor in real time, which nothing captures yet. Record this as open; do not build it.
- MCMC, version C of the simulation, Part C tracking data.

## How to run it

- Two small workflows in sequence, under 10 agents each: the table and its checks (steps 1
  and 2) first, reviewed before anything is trained on it; then the sequence input, the
  network, scoring and write-up (steps 3 to 6). Sonnet implements, the stronger model
  reviews, Haiku for the docs.
- The reviewer checks one thing above all: no input at a step comes from that possession's
  ending or anything after it when predicting the rest of the game from before it, and no
  pre-game prediction comes from a model that saw the game. Be exact about whether a step's
  prediction is made before or after its possession; pick one and test it.
- Heavy fits (the network on MPS, the refitted trees on CPU) one at a time.
- Finish with a report in the reply: the table's checks, the scoring table, the path check,
  what was against expectation, proposed commits, and what the Markov chain plan should take
  from this.
