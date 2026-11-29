# nba-props

Standing context for any session in this repo. The global `~/.claude/CLAUDE.md` still
applies (ASCII only, git confirmation, secrets, Manfred/Earnest, launchd, EDA catalog,
start wide then prune). This file adds what is specific to this repo.

## What this repo is for

`nba-props` is the NBA model for **Merrittocracy**, Steve's sports analytics brand
(Substack themerrittocracy.substack.com, X @Merrittocratic). The NBA is the one covered
sport with no model behind its write-ups; this repo is that model.

It serves two purposes:

1. **Publishing.** Basketball findings and features Steve can write from.
2. **Learning how betting markets work.** How lines get set and how they move.

## Objective

In this order:

1. **Predict the stat.** Build the best-performing model of what a player will actually
   do: points, rebounds, assists, threes and the combined totals. Scored on how far the
   prediction misses and on whether its range is honest.
2. **Tie it to markets.** Compare those predictions with lines, props and prices.
3. **Study the markets.** How lines and prices move over time and how they get set.

Rules that follow from this:

- The main model does **not** take the betting line as an input.
- The closing line is a **yardstick** for how good the prediction is. It is not the
  target, and it is not a test a feature has to pass.
- Judge a feature by whether it helps predict the stat. "The line already knows it" is a
  note for step 2, not a reason to leave the feature out.
- Models that are anchored or pinned to the line, ladder tests and bet returns are
  step 2 work. Do not lead a summary with them.

## How Steve wants it built

- **Python, on purpose.** pandas and Plotly for EDA; scikit-learn and PyTorch for the
  heavy modelling. No R here, and do not shape outputs for R scripts.
- **Parquet is fine.** No file-format constraints.
- **Wide and experimental.** Throw the kitchen sink at it: many features, several model
  families side by side, report what each scored. Do not get precious about techniques.
- **No pass/fail bars.** Do not add gates, bars or sign-off steps before a feature or a
  model can go in. Say what you expect before a run (global Stop Conditions); that
  expectation gates nothing.
- **Keep the scores honest.** Split by time: train on early seasons, choose between
  models and prune features on a middle slice, hold the latest season back. No feature
  may use anything not known before tip-off (or, for in-game models, before the moment
  being predicted from).
- **Distributions, not just point estimates.** Every stat model gives a range.

## Experiments Steve wants to run

- **Monte Carlo** simulation of games, for combined markets and players who move together.
- **Markov chains**: a game as a sequence of possessions and states.
- **Sequence models** on live game action: use what has happened so far in a game to
  predict the rest of it, and compare with how sportsbooks reprice in-game.
- **Part C tracking data** (shot location, defender distance, self-creation). Not pulled.

## Where things stand

`docs/project_summary.md` is the map: how the scripts fit together, what the EDA found,
the models built, and the train/test split. `docs/eda_catalog.md` has every EDA entry.
`README.md` has how to run things.

Most modelling to date was step 2 work done first (models that see the line). The one
model that matches the objective is the "features only" version in `nbaprops.negbin`:
10 inputs, untuned, about 5% behind the closing line on points. Known gaps for step 1:
no opponent features, and training rows limited to player-games that had a prop line.
Play-by-play is tidy (`nbaprops.plays`: 2.1M plays with shot locations, plus `stints`,
the five on the floor for each team at every play). Neither feeds a model yet.

## Production and data

- **Earnest runs capture on the Mac Mini** through launchd (`deploy/launchd/`):
  `nbaprops.capture` every 15 minutes and `nbaprops.live` every 5 minutes during games.
  Anything changed in the capture path (`capture`, `live`, `snapshots`, `odds_api`,
  `kalshi`, `polymarket`, `budget`, `recorder`, `storage`, `http`) must keep working
  there. Pull before starting work.
- **Odds API credits are limited** (20K tier since 2026-11-25). Do not add or widen a
  pull without saying what it costs first.
- **Data is not in git.** The laptop copy is `data/tidy_mini/` (see
  `scripts/pull-from-mini.sh`). Figures in `eda/figures/` are regenerated, not committed.
- **Databricks** (`themerrittocracytest.nba_props`) is Steve's personal workspace, billed
  to his card. Say what a step costs before running anything bigger than a small query.
  Nothing from an employer goes in it or in this repo.

## Commands

```sh
uv run --group dev pytest -q                          # tests
uv run --group dev ruff check src tests eda           # lint
uv run --group dev ruff format src tests eda          # format
uv run --group eda python eda/<script>.py             # one EDA script
uv run --group model python -m nbaprops.features      # rebuild the feature table
uv run --group model python -m nbaprops.<model>       # baseline, negbin, skewnormal
```

Add `--group model` to the pytest command to include the model tests.

## Writing and content

- Content prose (Substack, X, notes) is drafted in `~/content/draft/`, never in this repo,
  and only when Steve asks.
- Voice guide: `~/nfl-draft-model/CONTENT_GUIDE.md`. Short version: test what everyone
  is saying against the data; "our model"; ranges, not point estimates; no betting-advice
  framing; full player names; every rank names its measure.
- Charts define their groups with real ranges and say what a unit is.
- Keep a feature dictionary (`docs/feature_dictionary.md`) as the feature set grows: one
  line per feature, with its plain-English meaning and how it is computed. Not started.
