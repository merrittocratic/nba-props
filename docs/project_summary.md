# nba-props: where things stand

Written 2026-11-29, stat model figures updated 2026-11-30 and 2026-12-02. A high-level map of the repo: how the scripts fit together, what the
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

## What is not done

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
  1. MCMC: a hierarchical model of per-36 rates, whose draws can feed the simulation.
  2. A Markov chain of possessions from the play-by-play.
  3. The rest of the Monte Carlo plan: version C, charts, two teammates together.
  (The sequence model on in-game data, first on that list, is now built: catalog Part G.)
