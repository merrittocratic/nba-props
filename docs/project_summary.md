# nba-props: where things stand

Written 2026-11-29, stat model figures updated 2026-11-30. A high-level map of the repo: how the scripts fit together, what the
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
  model that matches the objective: 765 features (707 when the scores below were run), no prop line, four model families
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

- **Second-step results so far:** at the main line the closing price beats every model
  that uses it. One lead is open at ladder rungs (+8.9%, se 2.2%, almost all at Bovada);
  a simple no-model version of it (A9) does not pay.
- **What the stat model has not tried yet:** features from the play-by-play EDA other
  than the teammate on/off ones, tracking data (Part C), pruning the 765 features one
  at a time, hyperparameter tuning, and neural or sequence models.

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
| `wide` | Builds `features_wide.parquet` for the stat model: one row per player-game played, 765 inputs, 222,030 rows over nine seasons, and `docs/feature_dictionary.md` |
| `pairs` | The teammates out features for `wide`: what a player has done without the teammates who are out tonight |
| `importance` | Permutation importance of every feature on the validation season |
| `statmodel` | The main model: predicts minutes, points, rebounds, assists and threes with no prop line; four model families side by side |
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

### Part C: NBA.com tracking data (not started)

Shot location, defender distance, self-creation. No data pulled yet.

## Models built so far

All figures are on the test seasons.

### Stat model (`wide`, `statmodel`): the main model

Predicts the stat itself. See the table at the top and the README section "Stat model"
for the family comparison and the feature-group test. Its split is three-way: train on
2018-19 through 2023-24, compare on 2024-25, score once on 2025-26 onward. The
models below are second-step work and use the two-way split described further down.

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
  games; market features use the closing snapshot, about an hour before tip.
- **Standard errors are clustered by game**, since bets in the same game move together.
- **Bet rules were fixed before scoring** (thresholds of 0%, 2% and 5% expected return).
- **Expected results were written down before each run**; they are in each module's
  docstring with what turned out wrong.
- **EDA entries that fit nothing use every season.** Where an entry fits something (the
  B9 minutes projection), its split is described in the catalog entry.

Two limits to keep in mind:

- **There is no separate validation set.** Model settings were chosen by hand and not
  tuned, so nothing was fitted to the test seasons, but they have now been looked at
  several times (baseline, negative binomial, skew-normal, pinned). The pinned model was
  designed after seeing test results. Treat its return as a lead to confirm on new
  games, not a clean out-of-sample number.
- **One test period.** A season and a bit, and for the ladder test mostly one sportsbook.

## What is not done

- Running the pinned model against every sportsbook's main line and alternate rungs.
- A model of the *earlier* price (open or morning), where the EDA says information is
  not yet priced in.
- Part C tracking features (shot locations are already in hand from the plays table).
- For the stat model: EDA on the play-by-play and stints tables, more features from
  them, pruning feature by feature, PyTorch and sequence models on play-by-play.
- Running any of this inside Databricks (thin notebooks, a table loader, a job).
- Monte Carlo for combined markets; a hierarchical (MCMC) model.
