# nba-props: where things stand

Written 2026-11-29, stat model figures updated 2026-11-30 and 2026-12-02, possession work added 2026-12-04, Markov chain added 2026-12-06. A high-level map of the repo: how the scripts fit together, what the
EDA found, which models exist, and how they were trained and tested. Detail lives in
`README.md` (how to run things) and `docs/eda_catalog.md` (every EDA entry).

## Objective

Build the best possible prediction of what a player will actually do: his points,
rebounds, assists, threes and the combined totals. Then, as a second step, look at how
that prediction sits against the betting lines.

The sportsbooks' closing line is a yardstick for how good the prediction is. It is not
the target and not a test a feature has to pass.

## Where the work stands against that objective

The early modelling answered a different question: can anything beat the closing
price? That put the line inside the models. It was second-step work done first.

- **The stat model** (`nbaprops.wide` and `nbaprops.statmodel`, built 2026-11-29) is the
  model that matches the objective: 922 features (845 when the scores below were run), no prop line, four model families
  compared. Against the closing line on test player-games that had one:

  | Average miss, test seasons | Points | Rebounds | Assists | Threes | Pts+Reb | Pts+Reb+Ast |
  |---|---|---|---|---|---|---|
  | Closing line | 4.84 | 1.99 | 1.54 | 1.13 | 5.74 | 6.10 |
  | Stat model, every feature | 4.91 | 2.00 | 1.55 | 1.13 | 5.83 | 6.21 |
  | Stat model, earlier games only | 4.99 | 2.02 | 1.57 | 1.13 | 5.95 | 6.36 |

  It is 1.3% behind the line on points, about 1.7% on the combined totals, and within
  1.1% on rebounds, assists and threes. "Earlier games only"
  drops who is out tonight and the game total, which are known shortly before tip-off.
  It trains on nine seasons: box scores and play-by-play back to 2018-19 were pulled
  from ESPN on 2026-11-30 (`data/tidy_long/`). On the seasons since May 2023 alone it
  was 3.5% behind on points; nine seasons made it 2.8%, and a better-shaped range
  (chosen per stat from three shapes on validation) made it 1.3%.

  **Caveat (2026-12-02):** these test-season scores were produced before the leak fixes of
  2026-12-02. Three of the four leaks were in the code that produced them, so the scores are
  optimistic. The re-run after the fixes was made on 2026-12-04 (catalog F7) on a longer test
  period: tip-off model 1.1% behind the closing line on points, ahead model 2.8%. Quote those.

- **Second-step results so far:** at the main line the closing price beats every model
  that uses it. One lead is open at ladder rungs (+8.9%, se 2.2%, almost all at Bovada);
  a simple no-model version of it (A9) does not pay.
- **What the stat model has not tried yet:** tracking data (Part C), tuned settings
  (the Databricks search is built; its results are pending), and sequence models on
  live game action (two in-game models are fitted on the checkpoint table, catalog Part G: boosted trees and a sequence network; neither is live).

## What changed on 2026-12-02

- **Features:** 922 in 12 groups, up from 845. The 77 new ones come from the remaining
  Part D entries (D1-D4, D6-D9) in `nbaprops.gamefeatures`, including a new game flow
  group of 47.
- **Leak audit:** an independent review, fixes and a re-audit. Four leaks were fixed: a
  teammate span that looked ahead, a playmaker check that read tonight's minutes, a game
  market taken from snapshots after tip, and coach's-decision scratches counted as out.
  83 features changed. The re-audit found no leak left. A rebuild is bit-identical.
- **Validation (2024-25, average miss on minutes, points, rebounds, assists, threes):**
  on 922 features with leaks fixed, boosted trees give 4.367, 4.407, 1.839, 1.292 and
  0.876. On pruned lists, boosted trees give 4.346, 4.400, 1.839, 1.291 and 0.876. Best
  family: boosted trees for minutes, minutes x rate for the four stats.
- **Pruning:** five models pruned separately. Kept: minutes 107 of 922, points 51,
  rebounds 35, assists 69, threes 483. Against expectation for threes, which kept more
  than minutes. Miss improved 0.15% to 0.20% on the rate models and 0.48% on minutes.
- **Importance:** covers nine models and runs much faster; `--kept` scores the pruned lists.
- **PyTorch network (experiment):** one network for the five targets. Behind boosted trees
  on the miss and on pinball loss in the second half of 2024-25, and its ranges hold 77%
  to 78% inside the 80% range against 79% to 81% for boosted trees. Boosted trees stay the
  main model; the network is untuned.
- **In-game checkpoints:** 1,671,684 rows over 11,040 games, one per player per checkpoint,
  reconciled against box scores. The in-game models read it (`ingamemodel`, `ingameseq`; catalog Part G).
- **Tuning:** a Databricks Optuna search (10 serverless tasks). Results pending.

Tuning (Databricks Optuna search), first pass, 2026-12-02. Expected: gains under 1%
per model. Observed: the minutes model ran all 50 trials and its 2024-25 miss went from
4.346 to 4.330 (0.4% better); ridge ran 25 trials per target and moved by 0.002 or less.
Seven of the eight rate and one-step models hit the 60-minute search limit after 3 to 20
trials (the eighth, one-step threes, ran 48), so their settings are barely searched and
their tuned scores are level with the fixed settings. Minutes x rate on pruned lists
with these settings: minutes 4.330, points 4.376, rebounds 1.827, assists 1.284, threes
0.872, points+rebounds 5.236, points+rebounds+assists 5.660 (pruned, untuned: 4.346,
4.383, 1.828, 1.286, 0.873, 5.244, 5.668). Against expectation: no. A second pass
gave the seven cut-short models a three-hour search each: rebounds rate ran all 50
trials, the others 24 to 44, threes rate only 8 (its 483-feature list makes a trial take
about 22 minutes). With the second-pass settings minutes x rate scores minutes 4.330,
points 4.379, rebounds 1.827, assists 1.285, threes 0.872, points+rebounds 5.238,
points+rebounds+assists 5.662: level with the first pass (points is 0.003 worse). Outside
the minutes model, tuning is worth 0.1% or less to minutes x rate. Decision: keep the
tuned settings (`data/tidy_long/tuned_settings.json`); no further search planned. The
search is judged on the inner split, but the settings are then used on a table whose
features were pruned on 2024-25, so these scores carry the same small optimism as E5.

**Ahead and tip-off models (2026-12-02).** The stat model now has two named versions. The
tip-off model uses all 12 groups. The ahead model leaves out the late groups
(availability, teammates out, game market), which are not known a day or more before the
game; it is the one content is written from. It has its own pruned lists (minutes 98
features, points rate 55, rebounds rate 15, assists rate 47, threes rate 454) and is not
tuned. On 2024-25, minutes x rate, ahead against tip-off: minutes 4.743 against 4.346,
points 4.498 against 4.383, rebounds 1.872 against 1.828, assists 1.307 against 1.286,
threes 0.884 against 0.873 (catalog E10).

**Simulation (2026-12-02).** `walkforward` gives predictions for 2020-21 to 2023-24 from
models fitted on earlier seasons only. `simulate` uses their misses to draw 2,000 versions
of each 2024-25 player-game: version A draws minutes first and the stats given minutes;
version B also links the four rates. Share of results inside the 10%-to-90% range for
points+rebounds+assists (target 80%), ahead model: version A 78.6%, version B 79.6%, the
current method 80.8%, stats treated as independent 71.7%. Version B's middle estimate
misses by 5.852 against 5.870. The simulation is slightly narrow for bench players and for
points. Both methods are kept side by side; `statmodel.final_predictions` is unchanged
(catalog E11). Not built: version C (PyTorch quantiles), charts, the teammates step.

**Reasons (2026-12-02).** `reasons` splits one prediction into contributions by feature
group and feature, in units of the stat, with SHAP values (catalog E12).

Expectations, observed results and the caveats are in `docs/eda_catalog.md`, Part E.

**In-game models (2026-12-03).** Two models now read the in-game checkpoint table at game
minutes 6 to 42. Boosted trees (`nbaprops.ingamemodel`) and a GRU sequence network
(`nbaprops.ingameseq`) predict the rest of the game for minutes, points, rebounds, assists
and threes, each as a 19-quantile range, with a straight-line and a pre-game rule as
baselines. Pre-game predictions come from the ahead model (`walkforward_ahead.parquet`),
trained through 2024 and validated on 2025; no betting line is an input. On 2025 the trees
beat the straight line at every checkpoint for every stat (points miss 4.239 at 6 minutes,
1.199 at 42, median footing). The network is level with the trees, within about 1%. It does
not show a gain from the path of the game, because the last-step-only check has not been
run. Expectations, observed results, the blowout and foul-trouble splits and the caveats are
in `docs/eda_catalog.md`, Part G.

**Possession models (2026-12-04, catalog Part H).** Every game is cut into possessions
(`nbaprops.possessions`; 1,761,606 possessions for the seasons to 2024-25, box-score checks in
H1). `possseq` gives each player-game one step per possession, `possnet` is a GRU that reads
those steps in order and gives a 19-quantile range for the rest of the game, and `posstrees`
asks the same question of boosted trees given one step at a time. Scored on 2024-25 against the
checkpoint models, on the same 27,515 player-games at game minutes 6 to 42 (H6). One network
ties the checkpoint trees on minutes, points, rebounds and assists, and is ahead on threes (the
seed mean is 0.6% to 2.9% below the trees' pinball loss on threes). On minutes the seed mean is
0.7% and 0.8% ahead at 30 and 36 and 4.1% behind at 42; the average of the three seeds' quantiles
is 2.3% and 2.7% ahead at 30 and 36, but against the averaged checkpoint models that is about
0.5%. Trees given one step at a time match the checkpoint trees, so the gain comes from reading
the sequence, not from finer steps. A second round (2026-12-05, catalog H7) added a step at each clock mark, so the possession
models now read at the same clock as the checkpoint models (the old 9-second handicap is gone:
minutes at 42 went from 0.471 to 0.455, level with the trees). Seed mean against the checkpoint
trees: minutes 1.2% ahead at 30 and 1.7% at 36, threes 0.5% to 2.6% ahead, points, rebounds and
assists level. Attention was run (one seed) and gave no gain; the history-hidden model has three
seeds and the GRU is 0.4% ahead of it on minutes (2.7% at 36). Lineups are rebuilt after the game, so none of this is live.

## How the scripts fit together

Data flows left to right. Each stage is a module run as `python -m nbaprops.<name>`.

```
capture (Mac Mini)  ->  raw files  ->  tidy tables  ->  feature table  ->  models
     backfills      ->                 (parquet)        (one row per       (scored on
     outcomes       ->                                   player, game,      unseen seasons)
                                                         market)
```

### 1. Capture (runs on the Mac Mini, scheduled by launchd)

| Module | What it does |
|---|---|
| `capture` | Every 15 minutes: takes the Odds API snapshot due for each game (open, morning, close) plus Kalshi and Polymarket prices |
| `live` | Every 5 minutes during games: in-game points lines |
| `snapshots` | Defines the three pregame snapshots; shared by capture and backfill |
| `odds_api`, `kalshi`, `polymarket` | One client per source |
| `budget` | Stops the Odds API pulls before the credit plan runs out |
| `recorder`, `storage`, `http` | Fetch, save the raw response, write a manifest row |

Plists are in `deploy/launchd/`; `scripts/with-secrets.sh` loads the API key from the
Keychain before the job starts.

### 2. Backfills (one-off historical pulls, same raw format)

| Module | What it pulls |
|---|---|
| `backfill` | Open, morning and close prop snapshots back to 2023 |
| `intraday` | Pregame points lines every 2 hours before tip |
| `inplay` | In-game points lines every 5 minutes |
| `gamelines` | Moneyline, spread and total for each game |
| `outcomes` | Box scores and play-by-play from ESPN (the actual results) |

### 3. Tidy tables

`tidy` turns the raw files into parquet tables. `scripts/pull-from-mini.sh` copies the
Mini's data to the laptop, where they sit in `data/tidy_mini/`:

| Table | Rows | What one row is |
|---|---|---|
| `games` | 4,473 | One game |
| `box_scores` | 121,568 | One player in one game |
| `game_lines` | 369,496 | One sportsbook's spread, total or moneyline |
| `prop_lines` | 43.1M | One sportsbook's price on one line for one player at one snapshot |
| `prop_outcomes` | 43.1M | The same row with the actual result attached |
| `plays` | 2.1M | One play in a game: who, what, when, and where on the court for shots (built by `nbaprops.plays`) |
| `stints` | 139,616 | One stretch of a game with the same ten players on the floor (same build) |

The same tables, except `plays`, are loaded in Databricks under
`themerrittocracytest.nba_props`.

### 4. EDA (`eda/`, one script per group of catalog entries)

| Script | Catalog entries |
|---|---|
| `01_outcome_profile.py` | A1-A4, A6: how results sit against the line |
| `02_line_price_moves.py` | A7: how a sportsbook moves line and price together |
| `03_adjusted_line.py` | A8: a line with the price folded in |
| `04_minutes_features.py` | B3: minutes level, trend, volatility |
| `05_minutes_projection.py` | B9: a minutes projection |
| `06_recent_form.py` | B8: the line against the player's recent average |
| `07_postseason_output.py` | B10: why output drops in the postseason |
| `08_line_vs_team_total.py` | B6: the line against the team's expected scoring |
| `09_part_b_remaining.py` | B1, B2, B4, B5, B7 |
| `10_book_vs_market.py` | A9: one sportsbook's line against the others' |
| `11_teammate_on_off.py` | D5: a player's output with a given teammate off the floor |
| `12_foul_trouble.py` | D4: early foul trouble |
| `13_garbage_time.py` | D3: garbage time |
| `14_rebound_chances.py` | D9: rebound chances |
| `15_shot_creation.py` | D1: self-created against assisted scoring |
| `16_shot_mix.py` | D2: shot mix by zone |
| `17_lineup_stability.py` | D6: starting lineup stability |
| `18_pace.py` | D7: pace by game and by lineup |
| `19_scoring_by_quarter.py` | D8: scoring by quarter and the game so far |
| `20_feature_importance.py` | Charts of the permutation importances written by `nbaprops.importance` |
| `21_half_life.py` | B11: how fast form fades, the best half-life by stat and tier of player |
| `22_possessions_first_look.py` | Part H2: first look at the possessions table (points per possession, length, shot shares, substitution patterns) |
| `possession_scores.py` | Part H6: possession models scored like for like against the checkpoint models, splits, time bands and the chart |
| `gameplay.py` | Shared loaders for the Part D scripts (nine-season tables) |
| `charts.py` | Shared chart styling |

Each script writes Plotly HTML to `eda/figures/` (not in git; rerun the script to
regenerate) and prints the numbers quoted in the catalog.

### 5. Feature table and models

| Module | What it does |
|---|---|
| `features` | Builds `features_close.parquet`: one row per player, game and market at the close, 22 model inputs, 316,066 rows |
| `wide` | Builds `features_wide.parquet` for the stat model: one row per player-game played, 922 inputs in 12 groups, 222,030 rows over nine seasons, and `docs/feature_dictionary.md` |
| `pairs` | The teammates out features for `wide`: what a player has done without the teammates who are out tonight |
| `gamefeatures` | The game-flow features for `wide` (catalog Part D): expected pace, garbage time, foul trouble, quarter shares, lineup stability, shot quality, rebound chances; 77 features |
| `rolling` | Rolling-window helpers shared by `wide`, `pairs` and `gamefeatures` |
| `importance` | Permutation importance of every feature on the validation season, for nine models; `--kept` scores each model on its pruned list |
| `prune` | Prunes each of the five stat models: group test, then importance rounds; writes the kept lists and the removal record |
| `statmodel` | The main model: predicts minutes, points, rebounds, assists and threes with no prop line; four model families side by side; `--kept` and `--tuned` use pruned lists and tuned settings |
| `torchmodel` | PyTorch network for the five targets with 19 quantiles each (an experiment; needs the `torch` group) |
| `ingame` | In-game checkpoint table, one row per player per checkpoint; read by the two in-game models below |
| `ingamemodel` | In-game models at each checkpoint (game minutes 6 to 42): straight-line and pre-game baselines, and boosted trees for minutes, points, rebounds, assists and threes, each with a 19-quantile range; `--tip-off` exists but has not been run (catalog Part G) |
| `ingameseq` | In-game sequence network (GRU) over one player-game's checkpoints, with the same inputs, split and scoring as `ingamemodel`; needs the `torch` group (catalog Part G) |
| `possessions` | Cuts every game into possessions (both teams', in game order) from the plays and stints: `possessions.parquet` (one row per possession, with the five on the floor for each team, how it started and ended) and `possession_events.parquet` (one row per counted play); checks against the box score (catalog Part H1) |
| `possseq` | Sequence input for the possession network: one sequence per player-game, one step per possession, 47 inputs a step, rest-of-game targets; 2019 to 2025 under `data/tidy_long/possseq/`, not in git (Part H3) |
| `possnet` | Possession network: a GRU that reads a player's steps in order and gives a 19-quantile range for the rest of the game; three seeds, a history-hidden model and a reset diagnostic; writes `possession_predictions.parquet` for 2025 (Part H4) |
| `posstrees` | Step trees: boosted trees on one step at a time, no sequence, the finer-steps reference; adds `steptrees` columns to the predictions file (Part H5); `--save-models` pickles the fitted trees for the shadow run |
| `ingamelive` | From one stored live snapshot (`livegame`): the checkpoint trees' row and the possession GRU's steps for every dressed player, from the plays visible so far (catalog T6) |
| `ingameforecast` | One in-game forecast pass: seven rest-of-game forecasts per player (published trees, between-checkpoint refit, step trees, three GRU seeds and their mean), models as fitted |
| `ingameshadow` | The shadow-run job: reads the snapshots `livegame` stored, makes no request, appends forecasts to `data/ingame_shadow/`; `--check`, `--dry-run`, `--replay`. Not installed on the Mini |
| `chain` | Markov chain of possessions, step 1: a league-average game played one possession at a time from counted tables; `simulate` also takes per-game team offsets, a score table, a start state and a per-possession callback for the later steps; `--check` runs every step against 2024-25 (catalog Part I) |
| `chainteams` | Chain step 2: each team's ending mix on offense and defense and its pace from earlier games (team rates, or the on-floor rates of its players weighted by walk-forward predicted minutes), home court; game total, margin, team points and win chance scored beside a regression and the closing lines (I1) |
| `chainscore` | Chain step 3: a counted table of how endings and possession length change with the margin and the time left (11 time cells by 17 margin bands), and team inputs with the score effect taken out ("net inputs") (I2) |
| `chainplayers` | Chain step 4: who gets the stat (shooter, assister, rebounders, turnover, fouled player) drawn from the five on the floor by each player's earlier shares; scored with the real lineups (I3) |
| `chainsubs` | Chain step 5: the substitution rule (usual on-floor pattern by game minute scaled to predicted minutes, moves at dead balls and period breaks, blowout override), on the roster that appeared and on a roster from earlier games; scored on minutes (I4) |
| `chainwhole`, `chainjoint` | Chain step 6: steps 2 to 5 in one simulated game, pre-game and from the real state at minutes 12, 24 and 36; `chainjoint` scores single stats, combined totals, two teammates, a player with the game total, double-doubles and the in-game finals (I5) |
| `walkforward` | Predictions for each season from models fitted on earlier seasons only; tip-off or ahead (`--ahead`) |
| `simulate` | Monte Carlo draws of each validation player-game (versions A and B), scored beside the current combined-total method |
| `reasons` | One prediction split into contributions by feature group and feature (SHAP), in units of the stat; `--forecast-rows` does the same for the week-ahead forecast rows |
| `upcoming` | Feature rows for games not yet played (next 7 days): one row per rotation player per scheduled game, built by `wide` itself with the ahead features; `upcoming_left_out` says who was left out and why |
| `forecast` | Week-ahead forecast table: the five ahead models fitted on every game before the as-of day (minutes x rate), with the current method's ranges and the simulation's side by side (catalog Part F) |
| `likelihoods` | Chances of clearing a mark (pts, reb, ast, threes, pts+reb, pts+reb+ast, double-double, triple-double) from the simulation draws; `--check` scores them on 2024-25 (Part F) |
| `scenarios` | "If he starts", "if he sits" and "if a named teammate is out": the same simulation with a chosen minutes input; `--check` scores them on 2024-25 (Part F) |
| `weeksheet` | Runs upcoming, forecast, likelihoods, scenarios and reasons in one command; writes one sortable table, an HTML view and the flags (starter out, role change, rest disadvantage). Its launchd plist is committed but not installed (Part F) |
| `deploy/databricks/` | `tune.py` (one Optuna task), `tune_job.json` (10 tasks), `collect.py` (writes the tuned settings) |
| `baseline` | Over/under at the main line: market price, recalibrated price, boosted trees |
| `negbin` | Full distribution of the stat (negative binomial), all six markets, plus the ladder test |
| `skewnormal` | Better-shaped distribution for points and the two combined markets, plus a version pinned to the market price |

Models train on the laptop. `--mlflow` logs each run to the Databricks experiment
`/Shared/nba-props-baseline`.

## What the EDA showed

The benchmark throughout is the sportsbooks' closing line and price. A feature only
matters if it explains the result *beyond* the price.

### Part A: how the market behaves (done)

- **Overs hit less than half the time.** The over rate runs about 1 point below the
  no-vig price in every market (the "under lean"). The vig is about 6.8%, so a bet needs
  roughly 3.4 points of edge to break even. The lean alone is not enough.
- **The close is only about 1% more accurate than the open** (A3).
- **A sportsbook's position is line plus price** (A5, A7). Books shade the price before
  they move the line, so a line with the price folded in (A8) is the right thing to track.
- **Line moves predict results against the opening price, not the closing price** (A4,
  A8). By the close the information is priced in.
- **The postseason is different** (A6): the under lean is larger for high-minute players.
- **A line that differs from the other sportsbooks' line is not a bet** (A9). Betting
  toward the market returns -3.7% against -6.4% blind; better, never profitable.
  Alternate overs are worse still (-12% to -16%).

### Part B: features from box scores and game lines (done)

| Entry | Feature | Decision |
|---|---|---|
| B3, B9 | Minutes level, trend, volatility; minutes projection | Include |
| B8 | Line against the 10-game average; hot or cold streak | Include |
| B6 | Team's implied points against its average; line shortfall | Include |
| B10 | Postseason flag; closing game total | Include |
| B1 | Three-point share | Include, for spread only |
| B7 | Back-to-back | Include, low priority |
| B2 | Free-throw rate | Exclude |
| B4 | Top-usage teammate out | Exclude (the line already adjusts) |
| B5 | Point spread (blowout risk) | Exclude as a direct input |

Common pattern: the features predict the *stat* well and the *margin against the line*
barely at all. The line already knows them.

### Part D: play-by-play and who is on the floor (done)

- **Teammates out** (D5): with a teammate off the floor, a player's points per 36 rise by
  2.2 when that teammate is the top scorer. About a third of the change carries over to
  games the teammate misses. In the stat model as the teammates out group.
- **Shot creation, shot mix, garbage time, foul trouble, lineup stability, pace and
  quarter shares** (D1-D4, D6-D8): each has a feature with a decision, most of them
  include. Built into the stat model on 2026-12-02.
- **Rebound chances** (D9): the EDA said exclude. The features were built anyway, under the
  start-wide rule, and the on-floor group already holds rebound share.
- **Potential assists** (D10): cannot be measured; ESPN names the passer on made shots only.

### Part C: NBA.com tracking data (not started)

Shot location, defender distance, self-creation. No data pulled yet.

## Models built so far

All figures are on the test seasons.

### Stat model (`wide`, `statmodel`): the main model

Predicts the stat itself. See the table at the top and the README section "Stat model"
for the family comparison and the feature-group test. Its split is three-way: train on
2018-19 through 2023-24, compare on 2024-25, score once on 2025-26 onward. The
models below are second-step work and use the two-way split described further down.
Validation scores for the 922 table and the pruned lists are in "What changed on
2026-12-02" above.

### Baseline (`baseline`): over or under at the main line

| Model | Log loss | Bets at a 2% threshold |
|---|---|---|
| Market closing price | 0.68745 | benchmark |
| Recalibrated price (under lean removed) | 0.68715 | 1,152 bets, +1.4% (se 2.7%) |
| Boosted trees on all 22 features | 0.68744 | 4,859 bets, -2.4% (se 1.9%) |

The price carries almost all the signal: shuffling it costs 0.0102 of log loss, the next
feature 0.0001. Nothing beats the price by enough to bet.

### Negative binomial (`negbin`): the whole distribution

One fit per market gives a mean and a spread, so it prices any line, not just the main
one. Two versions:

- **Features only** (never sees the line): misses points by about 5% more than the line
  does. That is the size of what the line knows and our features do not.
- **Anchored** (sees the line and price): fits rebounds, assists and threes well. Too
  lopsided for points and the combined markets, which made it lean under.

### Skew-normal (`skewnormal`): fixing the shape

Points, points+rebounds, points+rebounds+assists only.

- **Free fit:** right overall shape, still wrong by line size (too high on low lines).
- **Pinned fit:** its main-line price is set to the recalibrated market price, so it can
  only disagree with a sportsbook about shape or about that sportsbook's line.

### The ladder test (the open lead)

Bets at rungs off the main line where the model's expected return exceeds 5%:

| Model | Bets | Return | se |
|---|---|---|---|
| Negative binomial | 56,926 | +1.8% | 1.2% |
| Skew-normal, free | 31,534 | +3.7% | 1.4% |
| Skew-normal, pinned | 9,482 | +8.9% | 2.2% |

Three quarters of the pinned model's bets are where the sportsbook's own main line
differs from the market's, and 95% are at Bovada (an offshore sportsbook). Where the
lines agree the return is +2.7% (se 3.9%). Not yet tested at DraftKings or FanDuel.

## Train and test split

The same split is used by all three model modules.

| | Seasons | Rows | Games |
|---|---|---|---|
| Train | Through 2024-25, postseasons included | 202,968 | 2,675 |
| Test | 2025-26 onward, including the first weeks of 2026-27 | 113,098 | 1,398 |

- **Split by time, not at random.** A model is always scored on seasons after the ones
  it learned from, as it would be used.
- **No leakage in the features.** Every box-score feature uses only the player's earlier
  games; market features use snapshots taken before tip-off (the closing snapshot, about an hour
  before tip, for the line models). A leak audit on 2026-12-02 fixed four leaks.
- **Standard errors are clustered by game**, since bets in the same game move together.
- **Bet rules were fixed before scoring** (thresholds of 0%, 2% and 5% expected return).
- **Expected results were written down before each run**; they are in each module's
  docstring with what turned out wrong.
- **EDA entries that fit nothing use every season.** Where an entry fits something (the
  B9 minutes projection), its split is described in the catalog entry.

The stat model uses a three-way split: train 2018-19 to 2023-24, validation 2024-25, test
2025-26 onward. Pruning, the group test, the family comparison and the PyTorch epochs all
use the validation season, so the validation scores after pruning are a little optimistic.

Two limits to keep in mind:

- **The line models have no separate validation set.** Model settings were chosen by hand and not
  tuned, so nothing was fitted to the test seasons, but they have now been looked at
  several times (baseline, negative binomial, skew-normal, pinned). The pinned model was
  designed after seeing test results. Treat its return as a lead to confirm on new
  games, not a clean out-of-sample number.
- **One test period.** A season and a bit, and for the ladder test mostly one sportsbook.

## Week-ahead predictions (status 2026-12-03)

The week-ahead track (catalog Part F) is built end to end for the
ahead model, which is the main model for content: rows for the games not yet played, the
forecast with ranges from the current method and from the simulation, chances for the markets,
the "starts" and "sits" scenarios, the reasons, and one weekly sheet (`weeksheet`). Every trial
so far used 2024-25 dates (2025-01-06 and 2025-02-08) with fixed settings; nothing after season
2025 has been fitted, scored or printed. On 2024-25 the chances sit close to the diagonal (pts and
reb within 3 points of stated in every bin), and the starts scenario cuts the minutes miss from
7.550 to 5.647 on the validation rows. The weekly sheet's flags are guesses from history and have
not yet been checked against what happened. The ahead model was tuned on Databricks after those trials
(catalog F0): minutes 4.743 to 4.732 on 2024-25 (0.22%), the four stats 0.1% or less; the
settings are kept in `tuned_settings_ahead.json` and the forecast uses them by default. The test seasons were scored once on 2026-12-04 (catalog F7): the tip-off model is 1.1% behind
the closing line on points and within 1.4% on every market, the ahead model 2.8% behind on
points and within 3.9%; settings and kept lists are frozen from that run. `data/tidy_long` was
refreshed through the games of 2026-12-03 the same day. Not run yet: a real forecast for the
coming week.

## What the Markov chain plan should take from this

Written 2026-12-04 from the possession work (catalog Part H). The chain gets its own plan.

1. **The network cannot supply next-possession probabilities as it stands.** It predicts the
   rest-of-game totals of one player after a possession, reads one player at a time, and has
   no view of the other nine. It was never asked what happens next. To supply the chain it needs
   a next-possession head (the ending, the points given the ending, and the length, trained with
   cross-entropy, one sequence per game), a credit head (which of the five on the floor takes
   the shot, the assist, the rebound, the turnover or the foul drawn; this needs the ten player
   slots with a mask, since 0.31% of possessions are not five a side), and a substitution model.
   Earlier shares are a strong start for the credit head: a player's share of his team's shots
   while on the floor carries over (slope 0.948 on his earlier share, spread about +/-8 points a
   game, H2). Probabilities would be scored by log loss on 2024-25, a different yardstick from
   the pinball loss used here.
2. **How much state a chain needs.** A model that sees only the current step (running totals,
   floor time, stretch on or off the floor, margin, time left) is within about 1% of the
   full-history network on points everywhere and on minutes to minute 24. History helps minutes
   later: the seed mean is 0.9%, 2.3% and 3.4% better than the one-step network at 30, 36 and 42.
   So a chain whose state is the current step is a fair first version, and the hard part is
   minutes late in a game, which is substitution. Blowout rows (22% to 24% of rows from minute 36)
   are where neither the trees nor the network gained; margin and time left must be in the
   substitution rule.
3. **Be exact about dead balls.** Substitutions come at dead balls just after a possession ends.
   Reading "after possession k" misses them in 3% to 4% of player-games at a mid-quarter clock
   time, and that alone cost about 5% on minutes at minute 42. A chain should treat "possession
   ends, dead-ball substitutions, next possession starts" as separate moves, and take the lineup
   for possession k+1 at its start (`start_stint`), not at the end of possession k.
4. **Substitution patterns (H2).** A team starts a possession with a different five from its
   previous one in 9.6% of possessions (P1 7.4%, P2 11.0%, P3 9.3%, P4 10.7%, overtime 10.4%). A
   stint change falls inside a possession in 5.4%, mostly between free throws. The first
   possession of a period has a different five from the last of the period before in 75.9%. Runs
   of one identical five last 9.95 possessions on average (median 8; 10th percentile 2, 90th
   22); 7.5% of runs last one possession and 40.4% last ten or more. A team uses about 15
   distinct fives a game (max 32). Lineup changes are bursty and tied to period breaks and dead
   balls, not a constant per-possession hazard.
5. **What the possessions table could not capture.**
   - Lineups come from stints rebuilt after the game. Who starts periods 2 to 4 is worked out from
     the whole period's plays; 0.04% of 2024-25 stints are guessed from box minutes. Nothing is
     live.
   - Lineup changes inside a possession show only through `start_stint`, `end_stint` and each
     event's own stint.
   - The fouled player is known only through free throws. Offensive fouls and non-shooting fouls
     before the bonus name no one. Technical fouls are not counted, and technical free throws
     attach to whatever possession is open.
   - Team rebounds and team turnovers have no player. Steals and blocks are not among the event
     kinds used.
   - Timeouts, the bonus and team-foul counts, and the shot clock are not columns. Length runs from
     the previous possession's end, so it includes dead time (8.6% of possessions exceed 24
     seconds).
   - 0.03% of possessions end as `other`, and 1,407 start `unrecorded` (feed gaps). The same team
     has two possessions in a row in 0.89%, nearly all at period starts.
   - Points over possessions equal the final score in 99.72% of games; event totals match the box
     score in 99.9% (points), 99.1% (rebounds) and 99.8% (assists). The checkpoint file's finals
     differ from the events' in 0.04%, 0.70% and 0.29% of player-games, a floor on any miss.
   - The All-Star and exhibition games stay in the parquet files and must be filtered. Seasons
     after 2024-25 were not read.
6. **Yardsticks for a chain's simulated totals,** on the same rows and footing (27,515
   player-games, median miss, pinball over 19 quantiles, randomised cover). At minute 24, points
   pinball: 1.130 for the trees, 1.124 for the averaged checkpoint models (ck_ens) and 1.124 for
   gru_ens; minutes pinball 1.158, 1.149 and 1.152. The pre-game rule gives 1.163 on points and
   1.299 on minutes. A chain that cannot beat the pre-game rule at half-time is not yet useful for
   totals. Its value would be joint outcomes (combined markets, players who move together), which
   none of these models give.

## The Markov chain of possessions (status 2026-12-06)

Built from `docs/workplan_markov.md`, steps 1 to 6 (catalog Part I, entries I1 to I5; step 1 is
in the `nbaprops.chain` docstring). The chain plays a game one possession at a time: how the
possession ends, the points, how long it took, who gets each stat, and who is on the floor for
the next one. Everything is counted from earlier games or taken from the ahead model's
walk-forward predictions; nothing is a fitted network. Tables and settings come from seasons
through 2023-24, every score below is on 2024-25 (1,231 regular-season games, 26,331
player-games), seed 42, 400 simulated games per matchup, after an independent review of each
step. Nothing after 2024-25 was read. A rerun repeats every output file exactly.

**What it is for.** Not a better single-stat forecast: the ahead model wins there, as the plan
expected. The chain gives what only a played-out game gives. Of the joint outcomes tried, it
earns its place on one, a player's points together with the game total.

**The pieces and what each scored.**

- **Teams (step 2, I1).** With each side's ending mix and pace the chain's game total is within
  about 2% of the closing total and level with or 1% ahead of a regression on the same rates
  (mean miss 14.39 for the players version, 14.55 regression, 14.14 closing total). The margin
  is its weak side: 11.16 against 10.54 for the closing spread (5.8% behind), win log loss 0.619
  against 0.582.
- **The score (step 3, I2).** Step 1 found margins too wide and overtime at half the real rate.
  A counted margin-by-time table fixes most of it: sd of the margin 18.2 to 15.5 (real 15.9),
  margins of 20 or more 28.7% to 19.9% (21.0%), overtime 2.2% to 3.4% (4.9%), fourth-period
  points exactly right (27.5). Team rates counted from real games already carry part of the
  score effect, so the table is played on "net inputs" with that taken out; on plain inputs it
  made the margin forecast worse. With net inputs the margin (11.13 / pinball 4.16) and win
  chance (0.615; seed mean 0.612) are level with the regression. Still behind the closing lines:
  5.6% on the margin, 5.7% on win log loss, 1.4% on the total. The total's spread stays narrow
  (18.8 against 19.8): there is no shared game-level factor.
- **Who gets the stat (step 4, I3).** With the real lineups laid on the simulated clock (minutes
  within 0.41 of real), share-based credit is 1% to 2% behind the ahead model's per-36 rates
  times real minutes on every stat, scored like for like (points 3.742 against 3.668 on the mean
  point). Its tails are short: 30-point games 2.6% against 3.8%, 10-assist games 1.3% against
  2.4%, double-doubles 7.2% against 8.5%. A player's share has no hot or cold night.
- **Substitutions (step 5, I4).** The simple rule is the weak part. On the roster of players who
  appeared its minutes (4.52 mean miss) beat the ahead model (4.70 median against median) only
  as much as scaling the ahead model's minutes to 240 a team does (4.51), so the gain is knowing
  who played. On the honest roster from earlier games it is 6.2% behind the ahead model (4.99)
  and 10.2% behind on pinball. Ranges are too narrow (64% and 69% inside 10-90) and lineups
  change too often (a new five in 13.7% of team possessions against a real 8.5%). The blowout
  override does make the top five's minutes fall in simulated blowouts as real ones do (27.8
  against 27.7).
- **The fitted hazard model for substitutions (I6, 2026-12-06).** The plan's fallback for a poor
  simple rule, `nbaprops.chainhazard`, plugs in where the rule does: logistic models fitted on the
  real moves of 2020-21 to 2023-24 for whether a team changes its five at a dead ball or break,
  how many players, and who comes off and on (pattern share now, time in the stretch on or off,
  minutes against the pattern, rank, margin, time left; no fouls). Both rules play the same games.

  | Minutes, 2024-25, 26,331 rows | Mean miss (median) | Pinball | Inside 10-90 | New five, share of possessions | Run of one five | New five at breaks |
  |---|---|---|---|---|---|---|
  | Simple rule, earlier-games roster | 4.994 | 1.946 | 69% | 13.4% | 7.1 | 65% |
  | Hazard rule, earlier-games roster | 5.162 | 1.966 | 85% | 9.1% | 9.8 | 83% |
  | Simple rule, appeared roster | 4.524 | 1.748 | 64% | 13.7% | 6.9 | 65% |
  | Hazard rule, appeared roster | 4.606 | 1.733 | 85% | 9.0% | 9.9 | 83% |
  | Ahead model (version A) | 4.702 | 1.766 | 84% | | | |
  | Real | | | | 8.5% | 10.4 | 80% |

  The real run of one five is counted here as the rules count theirs (a game's first five is not
  a new one); I4 and I5 quote 9.9, which counts it. It fixes churn and ranges and loses on the
  point (3.4% on the honest roster, median against median; 2.3% mean against mean), most in
  games decided by 20 or more, where about half of the gap is the median being the wrong point
  for a blowout nobody knew was coming and the rest is the top five (its top five play 29.0
  minutes in simulated blowouts against a real 27.7: the team part has no term for who is on the
  floor in a blowout). In the whole chain the single stats move by 0.6% or less, the
  combined-total ranges widen from 71% to 73% inside 10-90 to 80% to 81%, and the
  player-with-game-total gain stays (0.7% better than the product). In-game its minutes point is
  worse than the simple rule's at every checkpoint (median miss 4.20 / 3.53 / 2.73 against 4.05 /
  3.29 / 2.72 at 12 / 24 / 36); its wider ranges make pinball level at 12, 1.5% worse at 24 and
  7.3% better at 36 (0.999 against 1.078; trees 0.916). The likely cause is the in-game start,
  which sets minutes behind the pattern to zero where the fit saw the true figure (catalog I6,
  Review). Neither rule wins outright. Steve's decision (2026-12-06): pre-game, use the hazard rule
  (`chain_hazard_whole_*`); in-game, use the simple rule (`chain_whole_ingame.csv`). `--check`
  still writes the simple rule's files and `--hazard-only` the hazard rule's.
- **The whole chain (step 6, I5).** Lead run: earlier-games roster, team inputs from the players
  available in each simulated game, so nothing knows who appeared.

  | Mean miss, median point, 2024-25 | pts | reb | ast | fg3m | pts+reb | pts+reb+ast | minutes |
  |---|---|---|---|---|---|---|---|
  | Whole chain, earlier-games roster (lead) | 4.633 | 1.902 | 1.324 | 0.840 | 5.613 | 6.158 | 4.992 |
  | Whole chain, roster that appeared | 4.484 | 1.841 | 1.295 | 0.829 | 5.382 | 5.870 | 4.524 |
  | Ahead model, simulation version A | 4.471 | 1.849 | 1.265 | 0.825 | 5.396 | 5.864 | 4.702 |

  The lead chain is 1.8% to 4.7% behind on single stats and 4.0% and 5.0% on the combined
  totals; pinball 2.3% to 6.6% behind; the combined-total ranges are much too narrow (71% to
  73% inside 10-90 against 83%).

**Joint outcomes.**

- **A player's points with the game total: the chain earns its place.** Simulated correlation
  +0.165 against a real +0.177. The chance that he clears his mark and the game clears its
  median total is 0.8% better on log loss than multiplying the two single chances (1.0% on the
  appeared roster; the same on a second seed), and the lift is the right size (joint minus
  product 0.025 against a real covariance of 0.027).
- **Two teammates: no gain.** On the lead roster the chain puts no correlation between two
  teammates' points (0.000; the real one is small and negative, -0.015 to -0.03 depending on
  whose forecasts it is measured around). Its joint range for a pair is level with the same
  games with the correlation removed, and simulation version A drawn independently is 2.6%
  ahead.
- **Double-doubles and triple-doubles: behind `nbaprops.likelihoods`.** Mean chance 7.21% against
  a real 8.53% (likelihoods 8.13%), log loss 4.4% behind; triple-doubles 0.22% against 0.57%,
  10.6% behind. The short tails again.

**From a point in the game** (real state at minutes 12, 24 and 36, 25,722 rows; these runs know
who appeared). Points pinball 1.451 / 1.161 / 0.794 against 1.449 / 1.161 / 0.815 for the
pre-game rule and 1.432 / 1.129 / 0.761 for the checkpoint trees: at half-time the chain does
not beat the pre-game rule, which was finding 6's own test. Minutes 1.569 / 1.290 / 1.078
against 1.515 / 1.162 / 0.916 for the trees (4% to 18% behind, up to 21% behind the averaged
possession network), with 51% to 61% inside 10-90.

**Where the chain loses, plainly:** every pre-game single stat and combined total, range width,
teammate pairs, double-doubles and triple-doubles, every in-game target (by far on minutes),
and the closing lines on game total, margin and win chance. **Decision (I5):** keep it as the
joint-outcome tool for a player with the game total; the ahead model, `nbaprops.likelihoods` and
the in-game models stay for everything else.

**Limits and disclosures.** The tables are one seed (seed noise was measured in each review
and is far smaller than the gaps quoted). Several design changes followed a look at 2024-25
and are recorded in the catalog: the regression yardstick (I1), net inputs (I2, confirmed on
2023-24), four parts of the substitution rule (I4) and the in-game minutes target (I5).
Lineups are stints rebuilt after the game, so nothing is live. The full
`python -m nbaprops.chain --check` takes about 58 minutes and 8.9 GB; `--reuse-step5` skips
steps 4 and 5 (about 22 minutes); `--hazard-only` runs the hazard rule beside the simple rule in
steps 5 and 6 (about 53 minutes, 13.7 GB; the existing chain files are left unchanged).

## Joint outcomes without the chain (status 2026-12-06)

Catalog Part J, `nbaprops.gamesim`. Two cheap ways to get outcomes that move together while
keeping the ahead model's forecast for every player (the chain rebuilds each stat line and loses
on single stats). Both draw from versions A and B of `nbaprops.simulate` on the tuned walk-forward
file; fitted on 2020-21 to 2023-24, scored on 2024-25 (the 26,331 rows of the chain's tables).
Both know who appeared, as A and B do; the chain's lead run did not.

- **G, game-linked draws.** One Gaussian copula per game over both teams' points and five normal
  scores per player, with correlations read from the walk fold by teammate or opponent, channel
  pair and predicted-minutes tier. With no links it is B exactly; with links no player's range
  changes.
- **R, resampled real misses.** A whole walk-fold game's real scores applied to today's
  forecasts, player by rank (no shape assumed; rules for a "similar game": none, total band,
  margin band).
- **Team points (no line).** The team sum of the ahead model's player forecasts is not a usable
  team forecast (on the walk fold it misses a team's points by 13.4 to 14.0, worse than a
  constant's 10.0, because the summed predicted minutes vary with sd 25 around 240). A blend of
  chainteams' regression and the players' points per 240 minutes gives a game total mean miss of
  14.40 on 2024-25 (chain players 14.39, regression 14.55, closing total 14.14), team points 9.10,
  margin 10.99 (closing spread 10.54), win log loss 0.601.
- **What it scored.** G's single stats equal B's; R's are 0.3% to 0.4% better on points and
  minutes pinball (the past scores carry the walk fold's calibration). Player's points with the game total: G +0.166
  and R +0.183 against a real +0.179 to +0.183, joint chance 0.9% (G) and 0.5% (R) better than
  the product on log loss, as the chain (0.7% to 0.8%), with joint minus product right in size
  (+0.027 to +0.028 against a real +0.028). Two teammates: no measurable gain (pair pinball 0.04%
  better than the same draws unlinked). Double-doubles and triple-doubles level with
  `likelihoods`. The chain on the appeared roster still does better on the top-five pair's
  points (pinball 2.79 against 2.86).
- **Review (catalog J1, J2).** No leak; reruns repeat byte for byte. The gain of the joint chance
  over the product is mostly level, not dependence: the single chances ran low in 2024-25, and
  with them levelled the dependence is worth 0.27% (not 0.85%). On fixed marks (a player's points
  over 9.5 to 29.5 with the game total over 215.5 to 235.5; the same events for every version,
  `gamesim_fixed.csv`) G and R are level with each other; their joint is 0.45% to 0.55% better
  than the product in 2024-25 and 0.28% to 0.42% worse on 2023-24, where the single chances ran
  high. The chain is not scored on those events yet (its draws were not kept; a 53-minute rerun),
  so "G matches the chain" holds for the size of the dependence only. Team minutes do not add up
  in A, B, G or R (a team's drawn minutes have sd 20 to 26 across draws against a real 6);
  scaling a team's predicted minutes to 240 cuts the ahead point's mean miss on minutes from 4.73
  to 4.51 and on points from 4.50 to 4.40, which is the chain's appeared-roster edge. That needs
  the list of who plays, and the appeared list carries the blowout (the number of rows in a game
  has correlation +0.63 with the size of the final margin).
- `python -m nbaprops.gamesim` takes about 5 minutes and 7.8 GB per seed.

## In-game joint outcomes (status 2026-12-06)

Catalog Part K, `nbaprops.possjoint`. Rest-of-game outcomes that move together, given the state
at a checkpoint (minutes 6 to 42): a player's final points with the game total, two teammates, a
player's combined totals. The players' ranges are the possession GRU's (Part H) or the
checkpoint trees' (Part G), read and never changed. Nothing sees a line, and nothing is live
(lineups are rebuilt after the game). Correlations and nets are fitted on the stop and calib
games of the training seasons, which no marginal model fitted on.
- **main:** fitted on 2020-21 to 2023-24, scored on 2024-25 (27,515 player-games, 1,315
  games).
- **dev:** fitted on 2020-21 to 2022-23, scored on 2023-24, with a GRU refitted on those
  seasons (`possjoint_work/gru_dev_s42` and `_s43`).

- **Team rest of game (K1).** Boosted trees on the score, possessions and the pre-game team
  forecast. Team points miss by 8.9 at minute 6, 7.1 at 24 and 3.9 at 42; the game total by
  14.1, 10.9 and 6.4. The pre-game forecast's share of the time left is level with the trees:
  within 0.3% early, 0.1% to 2% behind late, and slightly ahead on the game total. So the score
  so far adds little to the rest-of-game rate (a plain line per checkpoint on the same inputs
  is 0.1% to 1% ahead of the trees and 0.4% to 2% ahead of the share). With the team link
  (+0.20 to +0.30) the game total's range is right (77% to 84% inside 10-90) and so is the
  margin's (77% to 81%; drawn independently it is too wide, 82% to 87%).
- **Link (K2).** A Gaussian copula per game and checkpoint, with cells by channel and tier.
  - Single stats unchanged (within 0.07%).
  - Combined totals: 0.4% (points + rebounds) and 0.7% (points + rebounds + assists) better on
    pinball, and inside 10-90 from 71% to 74% up to 77% to 78%, in both seasons.
  - A player's points with the game total: correlation simulated about 0.17 against a real 0.18
    to 0.19. 0.5% better than the product of single chances in 2024-25 (0.3% with the singles
    recalibrated), but level in 2023-24 and 0.07% worse recalibrated.
  - Two teammates: no better than the product in either season.
- **Learned joint (K3).** Correlations set row by row from the state (Fisher z of the link
  plus a small net), shrunk toward the link where a game's matrix is not positive definite
  (three quarters of game-checkpoints, mean 0.6 to 0.8 kept).
  - The dependence moves a lot with the state. The real correlation of a player's points with
    his team's is 0.11 in the lowest fifth of rows and 0.35 in the highest, and the learned
    joint matches that.
  - Pooled scores are within 0.07% of the link.
- **Review (2026-12-06).** All six runs repeated. One scoring error fixed (the margin's share
  inside 10-90, above). Added: the fixed-mark table on row-events still open at the checkpoint
  (same conclusions: the link 0.6% to 0.7% better than the product in 2024-25, level in
  2023-24), correlations with extreme misses clipped (the trees and the GRU then agree; an
  earlier "the link overstates the trees' links" was a few extreme rows), and a table that
  separates what the learned nets add from the link's own spread (with the link nearly flat,
  the real correlation runs from about 0.1 to 0.35 across fifths of what the nets add, in both
  seasons). The learned joint does not move the scores because it changes the joint chance by
  a third of what the link does, and the gain goes with the square of that.
- Cost: about 9 minutes per run at 2,000 draws; dev GRU refits about 25 minutes each.

## A Bayesian box-score model fitted by MCMC (status 2026-12-06)

Catalog Part L, `nbaprops.boxbayes`. This is the MCMC experiment: player rates fitted jointly,
so a player with few games borrows from players like him and each rate has its own uncertainty.
- **The model, top down.** It is centred on the ahead model's walk-forward forecasts.
  - Team minutes are fixed at 240 (overtime is ignored).
  - Each team's points, rebounds, assists and threes are forecast without a line (points:
    gamesim's blend; the others: a regression on the players' expected totals and chainteams'
    regression), with a copula tying the eight totals of a game.
  - The totals are split among the available players by Dirichlet-multinomial shares, so
    teammates compete and the players add up to the team in every draw.
  - Partially pooled effects shift each player's rate and minutes: an experience x tier cell, a
    role mean, a lasting player effect and a one-season effect.
- **The fit.** NUTS in numpyro (new `bayes` dependency group), 4 chains x (1,500 + 1,500), on sums
  per player-season-cell; ADVI beside it.
  - Row-level NUTS ran over 15 minutes for 600 iterations of one stat, so the fit uses sums.
  - Fit seasons 2020-21 to 2023-24: largest R-hat 1.009, smallest ESS 358, divergences 0 to 3
    per stat, about 10 minutes in all.
  - The player effects are small: a player's lasting spread is about 2% for points, rebounds
    and assists and 3% for threes; the season spread is 5% for assists.
  - A held-season game updates each player's effect with his earlier games of that season only
    (checked in review: outcomes at or after a tip-off do not move its forecast). The spreads
    are held at their posterior means, so it is not a full posterior predictive.
  - The share concentration's prior is bounded since the review. Unbounded, one chain at MCMC
    seed 43 ran off to 4 x 10^13 for rebounds, a numerical failure; it is 572 to 581 at both
    seeds now.
- **Scores on 2024-25** (fitted on 2020-21 to 2023-24; every development look was on 2023-24).
  - Earlier-games roster (who plays is drawn; the only roster usable before a game): level
    with version A on points (mean miss 4.470 against 4.467), 0.2% to 0.4% behind on rebounds
    and assists, and 2.6% behind on minutes. It is 3.6% ahead of the chain on points and 6.7%
    ahead on minutes.
  - Appeared roster (knows who played, so not a pre-game result): 2.5% ahead of A on points,
    0.7% ahead of scaling minutes to 240 (pinball 0.8%), 0.3% to 0.4% on rebounds and assists,
    and 4.6% ahead of A on minutes. The rescaling gain is all from knowing who appeared:
    scaling a drawn roster to 240 is behind A. On minutes it is 7% where 9 or fewer or 12 or
    more of the team appeared and 0.9% where 10 or 11 did.
  - Team coherence: team points from the players' sums miss by 9.2 (A 11.4 earlier-games, 14.1
    appeared) with 81% inside 10-90 (scaling to 240: 9.7 to 10.0, 94% to 96%, too wide). The
    margin's win log loss is 0.609 against A's 0.684. These are the team forecast's own scores
    (gamesim's blend), dealt out so the players add up to it.
  - Fewer than 10 career games (621 rows): 3.8% ahead of the 240 yardstick on points on the
    appeared roster. On the earlier-games roster 1.3%, with a bootstrap interval of -3.3% to
    +0.6%; on 2023-24 nothing on either roster. Not a supported gain.
  - Teammates of an out regular, appeared roster: the points bias falls from -1.14 (A) to -0.15,
    most of it from plain rescaling (-0.33). This is "if we were told he is out"; the box score
    told it. On the earlier-games roster nothing is gained, because the roster does not know.
  - A player's points with the game total: the simulated correlation is right (0.164 against a
    real 0.169), and the joint chance is 0.3% better than the product of single chances in
    2024-25 but worse in 2023-24, as with gamesim.
  - Seed 43 moved every single-stat mean miss by 0.32% or less.
- **What MCMC bought.** The scores gained nothing over ADVI (within 0.2%), even though ADVI
  understates the effect spreads. The player effects alone (version P) are level with or behind
  the 240 yardstick. What the model adds is the top-down team totals and shares, not the MCMC
  part, and on the usable roster that is coherence, not a better single-stat forecast.
- **Reviewed 2026-12-06** (catalog L1 and L2, Review): refits and reruns repeat exactly; one
  soft leak fixed (the availability chance used this game's prediction, which exists only for
  players who appeared); numbers above are after the fixes and moved by 0.25% or less.

## Our chance against the sportsbook's (status 2026-12-10)

Catalog Part M, `nbaprops.pricecompare`. Step 2 work: the stat model still never sees a line.
- **What it compares.** Our chance of an over, read off the simulation at each posted main prop
  line (the same draws as `likelihoods --check`, exactly), against the book's fair chance: the
  over price's implied chance with the vig taken out (proportional method; the power method moves
  log loss by under 0.0001). 2024-25 only; 243,081 headline rows, one per player-game, market and
  timing (the books' median fair chance at the line most books hang), from 18,493 player-games.
  Players who did not play are dropped from both sides.
- **Timing.** The ahead model is written a day or more ahead, so its nearest clean pairing
  (labelled "fair") is the open: the game's first snapshot with any points line inside 30 hours
  (median 22.6 hours before tip, 1.72 books per row; 20% of rows sit at the 30-hour cap). It is
  not each book's first price. The tip-off model has no clean pairing: it reads tonight's starting
  five and who was out from the box score, and the game's closing spread and total (market
  information from the same hour as the close snapshot, 1.07 hours before tip).
- **Log loss, all markets** (lower is better; 50/50 is 0.69315):

  | | open | close |
  |---|---|---|
  | Book fair chance | 0.68794 | 0.68645 |
  | Ours, ahead model (B) | 0.69084 (fair) | 0.69941 (book later) |
  | Ours, tip-off model (B) | 0.68587 (model later) | 0.68920 (model later) |
  | Blend, ahead model (weight fitted on 2023-24) | 0.68550 | 0.68618 |

- **What it shows.** In the fair pairing the ahead model is 0.4% behind the open book, ahead of it
  on assists and level on threes; blended it is 0.35% ahead (se about 0.06% of the book's log
  loss). At the close the book wins and the blend adds nothing. Read at the book's line our
  chances are further from 50% than the outcome (ahead model at the close: stated 60-70% happens
  55.6%). That is not a fault in the ranges: on marks chosen without a line the same rows are
  calibrated (stated 60-70% happens 65.7%). The line carries the book's information, so the
  outcome falls between our chance and the book's. For players with a line our chances do run
  about 2 points low on points and the combined totals and about 1.5 high on threes; the book's
  own under lean (overs 1.0 point short at the close) is not in ours. In points terms the ahead model's half-point estimate misses 2.65%
  more than the closing line on points, and its chances are as good as the book's line would be
  with random errors of sd 1.25 points.
- **Returns** are a secondary table (`pricecompare_returns.csv`) and are not betting advice. Our
  side where the gap is 10 or more points of chance returns +4.2% at the open (se 1.3% to 1.5%;
  all of it from unders; +6.5% on 2023-24) and -0.9% at the close. These are first posted prices
  from 1.72 books a row; whether they could be bet at size is not in the data.
- **Limits.** The kept feature lists were chosen on 2024-25, so every 2024-25 score of ours here
  is on the season they were picked on, and 2023-24 was training data when they were picked. The
  open has few books. Dropping players who did not play (5.5% of lines at the open) is the same
  for both sides but cannot be undone.
- **Reviewed 2026-12-10** (catalog Part M, Review): no leak found in the ahead/open pairing; the
  builder's numbers were reproduced; the wording on calibration, the open and the tip-off model
  was corrected.

## A learned game simulator (status 2026-12-10: fitted and scored on the laptop, reviewed twice)

Catalog Part N, `nbaprops.gamenet`. Three real runs exist, all on the laptop: main seed 42, main seed 43 and dev seed 42 (fit on the
CPU, 400 draws a game on the laptop's GPU). **The Databricks GPU job was never run**: the
workspace's GPU service is not enabled, so the laptop did the whole plan.
- **What it is.** The chain's game, played by a network instead of counted tables. Before each
  possession each team may change players. Then the network draws the ending, the points, the
  length, the offensive rebounds, and who scored, assisted and rebounded, from the five on the
  floor. There are five a side at every step, so a team's minutes are 240 plus 25 per overtime.
  It has a GRU cell for the game's history, masked-mean pooling over players and 436,310
  parameters. Players are described by the ahead model's walk-forward forecast, their rank and
  their earlier on-floor pattern, never by an id. Team inputs are season-to-date points per
  possession and pace. No line. Trained by teacher forcing; one step function trains and
  samples. In-game starts replay the real possessions so far, then play on.
- **Folds and rosters** as boxbayes: main fits 2020-21 to 2023-24 (4,293 fit games, 477 for
  early stopping) and scores the 26,331 rows of 2024-25; dev scores 2023-24. The earlier-games
  roster is the lead (who plays is drawn); the appeared roster knows who played; the strict
  roster is the lead with every forecast from before the game.
- **Read these with care.** The ahead model's kept lists were chosen on 2024-25 and its
  forecasts describe the players, so the main fold is not a clean test. Lineups are rebuilt
  after the game, so no in-game number is live. Nothing sees a line.
- **Pre-game, 2024-25, earlier-games roster, seed 42** (mean miss of the median):
  - Points 4.540, rebounds 1.876, assists 1.310, threes 0.836, minutes 5.000. The ahead model's
    version A has 4.471, 1.849, 1.265, 0.825 and 4.702; the chain 4.633 and 4.992; boxbayes BB
    4.470 and 4.820. So it is 1.5% behind the ahead model on points and 6.3% on minutes, 2.0%
    ahead of the chain on points and level with it on minutes.
  - Strict roster: points 4.612 (1.6% behind the lead), minutes 5.186 (3.7%). The lead does not
    read who played from the fresh forecasts.
  - Appeared roster: points 4.328, minutes 4.223 (it knows who played).
  - Ranges are honest: 85% inside 10-90 on points, 82% to 83% on the combined totals and
    minutes (the chain: 71% to 73% and 69%).
  - Thirty-point games 3.8% against a real 3.8%. Assists are too tight (ten or more in 1.2% of
    player-games against 2.4%).
- **Game level.** Game total mean miss 14.94 with the median 2.7 points low (closing total
  14.14; the chain 14.34). Margin 11.39 (closing spread 10.54). Overtime in 1.8% of simulated
  games against a real 4.9%.
  - The "-0.7 points per player" in the score table is the median's bias, not missing points:
    the mean of the draws is level. The game total is really 2 to 2.5 short.
  - Where it goes: the simulated game has 2.3 fewer possessions (-2.6 points), slightly more
    points per possession (+1.4), fewer overtimes (-0.7) and no points by the defence (-0.2).
  - Why: three errors in how the sampler spends the clock, which partly cancel. A possession's
    length is drawn evenly inside its 2-second bin though real lengths are whole seconds (0.47 s
    too long); the network's own lengths are about 0.2 s short; and the sampler plays about two
    more scoring possessions in the last 24 seconds of periods than real games have, which also
    break ties. A corrected length draw (`--length-draw fit`) removes the first alone. What
    that leaves depends on the fit: for seed 42 it puts the game 4 to 6 points too high, for
    seed 43 (whose own lengths are not short) it is the better draw. The even draw is the
    default, chosen on seed 42's stop games before seed 43 existed, and every reported score
    uses it. The clock is not fixed; that needs the unplayed seconds in the step data and a
    refit.
  - A level factor counted on each fit's stop games (`level`) is reported beside the raw
    total: seed 42 14.74 against 14.94 raw, seed 43 14.82 against 15.72 raw.
- **Substitutions are the part that works best.** A new five in 8.6% of team possessions
  against a real 8.6% (the chain's simple rule 13.4%, hazard rule 9.1%), runs of 10.3
  possessions against 10.3, a new five at 82% of period starts against 81%. Team minutes are
  240 plus 25 per overtime in every draw.
- **Joint outcomes.** A player's points with the game total: correlation +0.163 against a real
  +0.174. On the fixed marks the joint chance is 0.77% better than the product of its own
  single chances in 2024-25 (seed 43: 1.65%) and 0.67% worse in 2023-24. That gain follows the
  level of its game total, not a better dependence: seed 43 redrawn with the level about right
  is 0.35% worse than its product. In absolute log loss it is 3% to 4% behind gamesim G and
  boxbayes on the same events in every version. Two
  teammates: no gain. Double-doubles 3.9% behind `likelihoods`.
- **In-game: the first result did not survive the review.**
  - The first run handed the simulator everyone who appears later in the game, and it beat the
    checkpoint trees and the possession GRU on every target (minutes by 5% to 7.5%).
  - On the roster known at the checkpoint (players seen so far, plus the rest of the
    earlier-games roster each with a counted chance of still appearing, from the fit seasons;
    `python -m nbaprops.gamenet fair`), minutes pinball at 12, 24 and 36 is 1.496, 1.173 and
    0.894. The trees have 1.515, 1.162 and 0.916 and the possession GRU (three seeds) 1.506,
    1.153 and 0.890. Points: 1.421, 1.123, 0.750 against the trees' 1.435, 1.133, 0.767 and the
    GRU's 1.431, 1.126, 0.758.
  - So it is level with the possession GRU (inside about 2% either way) and about 1% ahead of
    the trees on points, rebounds and threes, not ahead on everything. The chain was 4% to 18%
    behind the trees on minutes.
  - The in-game rows are of players who appeared in the game (the same rows for every model).
    The in-game ranges are not too wide: the 85% to 96% in the score table is the closed rule
    on whole-number quantiles; by randomised position points are 79% to 80% inside and minutes
    80% to 83%.
  - A player who cannot return (six fouls, ejection, injury) is not known to any model here.
- **Dev fold (2023-24), seed 42.** The same order on single stats (points 4.463 against
  boxbayes BB's 4.400 and version A's 4.393; minutes 4.948 against 4.820 and 4.734) and the
  same substitutions (a new five in 9.0% against 8.4%). The game total is 3.3 points high, not
  low (mean miss 15.68; closing 14.24): the level of the game total does not hold from season
  to season.
- **Seed 43 against seed 42 (main).** Players agree: lead points 4.529 against 4.540, minutes
  5.018 against 5.000, every single stat within 0.8%. In-game agrees: the fair roster's
  pinball is within 0.7% at every checkpoint (minutes 1.497, 1.177, 0.895). The game total
  does not: seed 43 plays 8 possessions a game short and its total is 6.4 points low (mean miss
  15.72), 14.82 with its stop-games level, and 14.82 when its lead roster is redrawn with the
  corrected length draw (kept apart under the tag `_fitdraw`).
- **Compute, measured.** A fit is 10 to 11 minutes on the laptop CPU. One seed's nine runs of
  draws are about 70 minutes on the laptop's GPU; scoring 20 s. The Databricks job
  (`deploy/databricks/gamenet/`) is untested.
- **Decision.** An experiment, not a forecast. The ahead model, `likelihoods`, gamesim G and
  the in-game models stay where they are.

## The injury report and who plays (status 2026-12-11)

Catalog Part O, `nbaprops.injhist` and `boxbayes run --avail-file`. The NBA's archived injury
report PDFs (2020-21 to 2024-25, 3,164 files) are parsed and matched to our players. On the
2024-25 earlier-games roster (45,040 rows) the chance a player appears scores, in log loss:
current 0.394; trees on history only 0.365; with the report at 5:30 PM ET the day before 0.322;
at 11:59 PM ET 0.296; with the last report before tip 0.204 (not a day-ahead input). Listed Out
the day before appears 1.2% of the time, Questionable 46%, Probable 85%. At 5:30 PM ET 54% of
rows are on teams that have not reported yet (all second nights of back-to-backs, most late
tips); at 11:59 PM ET 24%.

Fed into the Bayesian box-score model (no refit), the sharper chance moves little: points mean
miss 4.470 to 4.457 day-ahead, 4.444 evening before, 4.416 near tip (4.359 knowing who
appeared); minutes 4.820 to 4.817, 4.808, 4.810 (4.479); no gain on 2023-24. The teammates of
a regular the report turns out do gain (points 4.830 to 4.690) but their bias overshoots, and
the regulars' minutes get worse: proportional scaling to 240 is the limit, not the chance.
Not adopted as a forecast change.

## Off-market prop lines (status 2026-12-11)

Catalog Part P. `nbaprops.offmarket` (step 2; reads pricecompare's per-book rows and the ahead model's chances;
no new pulls). A book-row is off-market when its main line differs from the modal line among at
least three books. Definitions and the one blend weight per timing were set on 2023-24; 2024-25
is the season the kept lists were chosen on. Off almost always means a full point: books' main
lines sit on x.5, so half-point gaps do not occur. On 2024-25 a book is a full point off in
10.1% of book-rows at the open and 12.6% at the close (2023-24: 4.6% and 8.6%), 1.5 points or
more in 0.2% to 0.5%. The off book covers 70% to 77% of a full-point gap with its price, so its
real opinion is 0.3 to 0.4 points from the consensus. At the off line, its own fair chance and
the consensus translated to that line are level on log loss (difference 0.0002 to 0.0008, inside
one to two standard errors); only at 1.5+ points is the consensus ahead (0.0136 at the close, se
0.0046, 2,224 rows). 72% to 75% of full-point gaps at the open are gone by the close, and the
consensus moves to the off book (30%) almost as often as the book moves to it (38%). A blend of
our chance with the translated consensus beats the off book by 0.0050 at the open (se 0.0025;
2023-24 0.0062) and is level at the close. Secondary: a flat stake on the consensus side at the
off book's price loses 3.0% at the open (se 1.6%) and 3.6% at the close; the reverse side loses
9% to 10%. The best posted line differs from the modal line for 16% to 23% of props; taking it
is worth mostly its price (about -3% against -6.4% at the modal line's median price, valued with
the translated consensus), the line itself 0.4 to 0.6 points. The open keeps only 16% of props
under the three-book rule, and a stale line cannot be told from a fresh one in this data.
Reviewed 2026-12-11: rerun repeats exactly; shares, log losses and the consensus-side return
recomputed from the row table. Decision: an off-market line is not an edge by itself; a
best-line column is a price-shopping aid, not a model result.

## The tip-off model refitted on game-day inputs (status 2026-12-14)

Catalog Part R, `nbaprops.starters`, `gameday` and `gamedayfit`. The tip-off model refitted at
four times on game day, 2024-25, 26,331 regular-season player-games, mean miss in minutes and
points. Ahead model 4.733 and 4.497. Refit with the report printed the evening before 4.619 and
4.462; six hours before tip 4.575 and 4.450; the last report 4.463 and 4.415; the confirmed five
4.341 and 4.392. The tip-off model on after-the-fact inputs (the box score) 4.313 and 4.379. The
best design is one fit per cut on six seasons (`percut_six6`), ahead of the other three by 0.0010 to
0.0023 on average mean miss as a ratio to the ahead model; pruning added nothing. The starters
model (chance a player starts) agrees with the real top five on 91.5% / 91.9% / 92.6% of
team-games at the evening, six-hour and last cuts, against 91.0% / 91.2% / 91.4% for the stand-in
("started his last game and not listed out"), on players who appeared. The gain over step 1 (the
frozen model on stand-in inputs) is a minutes gain, and it sits on the rows where the stand-in five
was wrong. Against the closing line the gap in points narrows through the day; against the line
posted at the same time it does not. 2024-25 is the season the kept lists, the design and the pruned
lists were chosen on; the test seasons were not read. The any-time fits peaked at 14.9 and 12.1 GB.
Steve's decision (2026-12-14, after the comparison below): adopt it for the page.

## The game-day forecast built for live use (status 2026-12-14)

Catalog Part S. Laptop and scratch only; nothing installed on the Mini, nothing published. First, the
refit was set beside the ahead model with the page's absence handling (`eda/gameday_vs_absent.py`),
2024-25, 26,331 regular-season player-games, mean miss minutes and points. Plain ahead 4.733 and 4.497;
ahead with the handling 4.671 and 4.470 at six hours before tip and 4.614 and 4.459 at the last report;
refit 4.575 and 4.450 and 4.463 and 4.415. The refit stays ahead at every cut (six hours: minutes
-0.096, points -0.019, intervals clear of zero; threes level), but by less than Part R's gap to the
plain model, because the handling already takes about 40% of the minutes gap and 59% of the points gap
at six hours. The expectation that minutes would hardly move was wrong. Second, the pieces for live use:
`nbaprops.gamedayreports` (the NBA's report files for 2025-26 and 2026-27, new quarter-hour file names,
8,506 files parsed, 98.1% to 99.2% matched), `nbaprops.gamedaylive` (`prepare`, `forecast`, `watch`; one
fit per moment, eve, six or last, by when the latest report was printed), two plists
(`com.merritt.nba-props.gameday` at 05:00 and `gamedaywatch` at minutes 3, 18, 33, 48) and
`sitepage --gameday-dir`. A dry run for three games of 2026-12-03 at three moments ran (forecast 13 to 17
s, 6.6 to 6.8 GB; prepare 1,152 s, 10.4 GB); it was described against the ahead forecast and not scored,
since those are test-season games. A review found and fixed six defects, one of which blanked playmaker
features on every scheduled row; its poison test (the games of the as-of day removed) gave identical
forecasts. Steve's decision (2026-12-14): adopt the refit for the page. Until the
game-day jobs are installed on the Mini the page still shows the ahead model.

## The in-game shadow run (status 2026-12-21: built and replayed on the laptop, not on the Mini)

Catalog Part T has the live feed (T, T2, T3), the refit between checkpoints (T2c), a second season
(T4), the in-play line (T5) and this build (T6); the plan is `docs/plan_ingame_live.md`, step 6.
The shadow run stores in-game forecasts about once a minute during games and shows nothing on the
page. `ingamelive`, `ingameforecast` and `ingameshadow` (table above) are built, tested and
reviewed; the plist is `deploy/launchd/com.merritt.nba-props.ingameshadow.plist`. No forecast on a
2026-27 game has been compared with an outcome; that needs Steve's say.

- The step trees are the lead tree forecast (Steve, 2026-12-21). Inside the published checkpoint
  trees the clock is a step with thresholds at 9, 15, 21, 27, 33 and 39. On 2024-25 between
  checkpoints, at those worst minutes, they are within 0.9% of the step trees on points but 0.9%
  to 2.7% behind on minutes through 21, 8.2% at 27, 4.0% at 33 and 7.2% at 39, and 109% behind at
  45. The refit is not read past minute 42.
- On the 37 captured games the builder's so-far counts equal the snapshot's own box score in 98.9%
  of player rows. All ten on the floor are right in 81.2% of snapshots by the feed's latest
  lineup, and in 66.4% by the flag the models were fitted with; both are stored.
- A pass for a 13-game night takes about 1.2 s and 0.7 to 0.8 GB on the laptop with every model,
  and stores about 15 MB a game.
- On the one night with a real daily forecast, 13 of the 177 players who played had no pre-game
  row (three starters); they get their counts stored and no forecast.

## What is not done

- Tip-off model refitted on game-day inputs (catalog Parts R and S): the measurement and the forecast
  code are done. Not done: installing the two game-day plists on the Mini (and a memory check there),
  the live request path (the nightly refresh of `data/gameday/reports_view` is written:
  `gamedayreports refresh`, run first by `prepare --refresh-reports`)
  run end to end, the page looked at in a real browser, ESPN statuses mapped to report states, a
  confirmed-five source 30 minutes before tip, a forecast for a game not yet played (the laptop's tables
  stop at 2026-12-03), a refit on the true absences beside the report-based ones, and the test seasons (not
  scored). Steve decided on 2026-12-14 to adopt it for the page. The in-game plan is `docs/plan_ingame_live.md`.
- In-game shadow run (catalog T6): installing it on the Mini (torch there, which the step trees also
  need; memory and CPU beside the game-day `watch`; the `livegame` plist reloaded), two to three weeks
  of games, and the comparison of stored forecasts with outcomes (Steve's say first; to be T7). Also
  open: why the daily forecast has no row for some dressed players, whether the models should read the
  feed's latest lineup, and the pass interval.
- Learned game simulator (catalog Part N): the unplayed seconds of a period in the step data
  and a refit (the clock, the game total's level and the overtime rate); in-game runs on a
  second season (the fair rosters exist for the main fold only); a foul count and "cannot
  return"; assists' spread; live lineups. Also not built: refilling finished sampler slots, bf16
  sampling, a team-strength input as rich as chainteams'. The Databricks GPU job was never run.
- Our chance at the line (catalog Part M): the points and combined-total lean (and threes the
  other way) for players with a line, and an ahead-model run against the open on the test seasons
  (not run; the test seasons stay closed). No calibration layer is needed for the ranges.

- Running the pinned model against every sportsbook's main line and alternate rungs.
- A model of the *earlier* price (open or morning), where the EDA says information is
  not yet priced in.
- Part C tracking features (shot locations are already in hand from the plays table).
- For the stat model: a second
  PyTorch version (the first is untuned); the optional arfs first cut from the pruning plan
  (not run).
- Running the rest of this inside Databricks. The tuning search is the first job; the stat
  model still runs on the laptop.
- Monte Carlo: version C, charts and the teammates step (`docs/workplan_montecarlo.md`).
- Week-ahead: a real forecast for the coming week (needs a refresh of `data/tidy_long`, a
  nightly rebuild of `features_wide.parquet` that nothing runs yet; the refresh was done by
  hand on 2026-12-04: ESPN results with `outcomes`, then `tidy`, `features`, `plays`, `wide`); the weekly sheet's launchd plist is not installed; the teammate-out scenario is not
  on the sheet.
- Week-ahead, smaller items: the trial figures in catalog F2 to F6 were produced with fixed
  settings, before the tuned file existed, and the F2 minutes row is stale; the sheet's flags
  have not been checked against what happened; the role-change minutes threshold (8.0) is a
  guess; the reasons explain the one-step model, not minutes x rate (gap about 4% to 6%).
- In-game models, open items from the 2026-12-03 review: live use needs live on-floor time
  (the stints here are reconstructed after the game); the pruned lists behind the pre-game
  inputs were chosen on 2024-25; the network is one seed, and the last-step-only check (does
  the path help) has not been run; `ingameseq` must be rerun after `ingamemodel`; no test of
  the padding mask or of the split in `prepare`; `--tip-off` not run. Comparing with in-play
  prices (`data/inplay`) is the next step and has not been started.
- Still wanted by Steve, not started (carried over from the week-ahead plan, 2026-12-03):
  1. MCMC: built (catalog Part L, `boxbayes`, section above); its draws do not yet feed
     `likelihoods` or the weekly sheet.
  2. The rest of the Monte Carlo plan: version C, charts, two teammates together.
  (The sequence model on in-game data is built: catalog Part G. The Markov chain of possessions
  is built: catalog Part I and the section above.)
- Possession work (catalog Part H; the possessions table, its sequence input, the network and
  the step trees are built; the Markov chain is built too, see the next item): comparing the in-game and possession models
  with in-play prices (`data/inplay`); live use (the stints are reconstructed after the game, and
  nothing captures who is on the floor in real time); simulation version C; Part C tracking
  data. Open choices for Steve: attention model C (not run, 1 second over its rule), two more
  seeds of the history-hidden model, more trees for the minutes step trees (at the 1,500 cap),
  and a partial step at the checkpoint clock to remove the read handicap (needs a rebuild and a
  retrain).
- Joint outcomes (catalog Part J): a team forecast coherent with the players' forecasts (their
  team sums are not usable); G or R behind `likelihoods` and the weekly sheet for joint markets
  (not done); the game total's link to blowout minutes is not in G (its copula is linear); the
  chain scored on the fixed marks (`chainjoint.fixed_mark_events`, needs a chain rerun); a
  version whose team minutes sum to 240 (a new version beside B, it changes every range).
- Bayesian box-score model (catalog Part L): not in `likelihoods` or the weekly sheet; the
  hyperparameters are not refitted through a season; overtime is ignored; the earlier-games
  roster's minutes are 2.5% behind A (scaling a drawn roster to 240 adds noise); within a player
  the stats' shares are independent given the team totals; the rebounds share concentration
  is weakly identified (a second MCMC seed ran it off to a plain multinomial; catalog L1).
- In-game joint (catalog Part K): a learned dependence that is positive definite by
  construction (a per-team factor model with loadings from the state), a heavier-tailed team
  link for the margin, learned opponents' and cross-channel teammate links, options (ii) and
  (iii) of the brief (a joint head on the GRU, a residual net on draws); the trees' real links
  with the team are lower than the GRU's and the link overstates them (cause not known).
- Markov chain (catalog Part I), open items:
  - Substitutions: the fitted hazard model (I6) gives real churn and honest minute ranges but a
    worse point forecast than the simple rule (3.4% on the honest roster, worst in blowouts) and
    no in-game gain before minute 36. A model that keeps both is still to find; this comes
    before any live or in-play use. Two changes the I6 review names and did not make: start the
    in-game hazard rule with the true minutes behind the pattern, and give the team part a term
    for how many of the top five are on the floor in a blowout.
  - A player-level game factor (a hot or cold night) for the credit's short tails, which hold
    back the combined-total ranges and the double-double chances.
  - The clock-runs-out ending by score (overtime is 3.4% against 4.9%), a shared game-level
    scoring factor (the total's spread is 18.8 against 19.8), and the period 1 level.
  - Predicted availability for the roster (the injury report could supply it); 423 rows of
    players new to a team are off the earlier-games roster.
  - An in-game run on the honest roster; seed averages in the tables; a learned next-possession
    model, live use and in-play prices (the plan's "later" list).
  - Housekeeping for Steve: `chainteams`, `chainplayers`, `chainsubs` and `chainwhole` are over
    the plan's guide of about 600 lines (150 to 215 of them docstring each);
    `docs/workplan_markov.md` is to be deleted once the work is committed.
