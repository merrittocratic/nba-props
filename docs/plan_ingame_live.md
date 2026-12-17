# Plan: in-game forecasts, from scored models to something that can run live

Written 2026-12-13, updated 2026-12-16 (steps 1 and 2a done; hand-over at the end). It is
written for a fresh session; check each fact against the code before relying on it. It is separate from
`docs/plan_tipoff_gameday.md`, which stops at tip-off.

## Where this sits

The page's ladder, in the order information arrives:

| When someone looks | Model | State |
|---|---|---|
| A day or more ahead | Ahead model | Live on the page |
| Game day, before tip | Tip-off model refitted on game-day inputs | Live on the page since 2026-12-15 |
| 30 minutes before tip | Tip-off model on confirmed inputs | Source being measured (`nbaprops.startfive`) |
| During the game | In-game models | **This plan** |

Steve (2026-12-13): in-game simulation should be on the plan. No decision yet on whether or
how it reaches the public page; that is step 5 here and his call.

## What exists (catalog Parts G, H, K, N; all scored on 2024-25, none live)

Each predicts the rest of a game from checkpoints at game minutes 6 to 42.

- `nbaprops.ingamemodel` (two baselines and boosted trees) and `nbaprops.ingameseq` (a GRU):
  within about 1% of each other, both ahead of the straight-line fit at every checkpoint.
- `nbaprops.possnet` (a GRU reading possessions in order) and `posstrees`: level with the
  checkpoint trees on points, rebounds and assists; minutes 1.2% to 1.7% ahead at 30 and 36,
  threes 0.5% to 2.6% ahead (seed mean).
- `nbaprops.possjoint`: a player's final points with the game total and his combined totals.
- `nbaprops.gamenet` on the fair roster: level with the possession GRU, about 1% ahead of the
  trees on points, rebounds and threes.
- The Markov chain is behind the trees in-game on every target and is not a candidate here.

Why none is live: every one uses the ten on the floor from stints rebuilt after the game.

## What exists toward live use

- `nbaprops.livegame` (2026-12-05): captures ESPN's public game summary about once a minute
  for games in progress (free), and `floor_now(plays, box)` rebuilds the ten on the floor from
  the plays so far. Its plist was installed on the Mini on 2026-12-05 for a test of about three
  game nights.
- `--replay` (no fetch, 300 games of 2024-25): all ten right at 99.95% of minute marks. That
  assumes every play is in the feed the moment it happens.
- `--check` was run on 2026-12-11 (recorded only in `docs/handover_site.md`; the module's
  notes, CLAUDE.md and a later line of that handover still say it was not): 28 games, all ten
  right in 80.9% of snapshots, 9.64 of ten on average, substitutions seen a median 82 seconds
  late. Far below the replay's 99.95%: the live feed is late, not the rebuild wrong.
- Steve unloaded the capture job on the Mini on 2026-12-13. Captures through 2026-12-11 are on
  the laptop under `data/mini/raw/espn_live/` (837 MB); later nights are on the Mini until the
  next pull. It can be reloaded if step 2 needs more nights.
- In-play prices: `data/inplay/` (source `odds_api_inplay`, about 123,000 snapshots, points
  lines every 5 minutes during games). No tidy table has been built from them. Check which
  seasons and games they cover before planning the comparison.
- The captures start when a game is in progress, so they do not show whether ESPN posts the
  confirmed five before tip. That question (for the tip-off plan) needs its own small probe.

## Steps

State on 2026-12-16: step 1 is done, step 2 is done for the checkpoint trees only, steps 3 to 5
are open. Results so far are in `docs/eda_catalog.md`, Part T. The section "Hand-over for a fresh
session" below says how the rest is to be run.

1. **The live captures. Done 2026-12-16 (catalog Part T).** 37 captured games, 3,761 snapshots:
   all ten on the floor right in 81.3% of snapshots. Ordinary plays reach the feed a median 29
   seconds after their stamp, substitutions 43 (fitted from the snapshots that bracket each
   arrival). A wrong lineup lasts a median one snapshot. The 166 plays "never seen live" are the
   last minute of each game, after the capture had stopped: nothing was found that never arrives.
2. **What live inputs cost the models, on 2024-25.**
   - **2a, checkpoint trees: done 2026-12-16 (catalog T2, `eda/ingame_live_inputs.py`).** No refit.
     Late substitutions cost 0.3% or less on mean miss through minute 30 and nothing at quarter
     ends. The feed being about 25 seconds of game clock behind costs 0.5% to 1.4% through minute
     30 and 4% to 11% at minute 42 (points 1.338 to 1.401, minutes 1.280 to 1.415).
   - **2b, the possession GRU on live-style inputs: open.** Reuse the simulated feed of 2a
     (`publish_times`, `data/ingame_live/delays.json`, seed 42): rebuild the possession steps of
     2024-25 (`nbaprops.possseq`) from the plays a live reader has, for the same versions (cut,
     late, stale), and score the fitted `gru_s42` (and the seed mean if cheap) beside its stored
     scores on the same 27,515 player-games. No refit. Output: a table like T2's, in the catalog as
     T3.
   - **2c, a refit on live-style rows: open, and only for what 2a and 2b show is lost.** For the
     trees that is the stale version late in the game: refit the trees on rows cut at clocks
     between the seven checkpoints (training seasons only) and score the stale rows again.
3. **A second season.** Score the in-game models on 2023-24 with everything fitted on earlier
   seasons (the dev fold, as `possjoint` did): the checkpoint trees and the two baselines
   (`ingamemodel`, train through 2022-23), the checkpoint GRU (`ingameseq`), and the possession
   GRU (the dev fits exist: `data/tidy_long/possjoint_work/gru_dev_s42` and `_s43`). Output: the
   2024-25 score table and the 2023-24 one side by side by checkpoint, catalog T4. The modules
   have `TRAIN_THROUGH` and `VALIDATION` as constants; add a `--dev` option, do not change the
   defaults or overwrite the 2024-25 output files.
4. **Against in-play prices (step 2 of the project objective).** Build a tidy table from
   `data/inplay` (1.4 GB of raw snapshots, source `odds_api_inplay`, points lines about every 5
   minutes during games; first find which seasons and games it covers, and stop and report if it
   holds no 2024-25 or 2023-24 games, because no model prediction may be scored on 2025-26 or
   later). Then at each checkpoint set our forecast of final points beside the in-play line at
   that moment and the pre-game closing line: mean miss, and how fast each moves after a hot or
   cold start. The line is a yardstick, never an input. No new pull. Output: catalog T5.
5. **Decide what runs live and what the page shows. Steve's decision, not a workflow step.** The
   workflow ends with a one-page summary of 2b to 4 for him: which model (trees are the simplest
   to run; the GRU needs torch on the Mini), how often it reruns, whether the public page shows
   in-game ranges at all or this stays a study of how books reprice, and the Mini's memory beside
   its other jobs.

## Expectation (steps 1 and 2a observed; the rest written 2026-12-16, before any run)

- Step 1, observed: 81.3% of snapshots with all ten right. (The plan's first draft expected 97%
  or more; it was wrong.)
- Step 2a, observed: above. The first guess (1% to 3% at every checkpoint) was too high through
  minute 30 and too low at 42.
- Step 2b: the possession GRU loses more than the trees to late substitutions, because it reads
  the five on the floor at every possession: 0.3% to 1% on mean miss at the mid-quarter
  checkpoints through minute 30, nothing at quarter ends, and on the stale version about what the
  trees lose (0.5% to 1.5%) plus that, with 5% to 12% at minute 42. Its small minutes lead over
  the trees at 30 and 36 (1.2% and 1.7%) does not survive live inputs at 30.
- Step 2c: a refit on rows cut between checkpoints gets back about half of the trees' stale loss
  at 42 and little elsewhere.
- Step 3: the same order of models on 2023-24, each within 1% of its 2024-25 standing against the
  trees.
- Step 4: the in-play line beats our in-game models on points by 1% to 3% at every checkpoint
  (the books see fouls, injuries and who is in the locker room), with the smallest gap early. If
  the in-play data covers only 2025-26 and later, this step stops at the coverage table.

This gates nothing. Report what each step found, including a null result.

## Rules that bind this

- Agents never commit or push. No Odds API request and no new pull.
- The test seasons (2025-26 and later) are not read into a score or scored. Step 1 reads
  2026-27 live captures to judge the feed only.
- Frozen kept lists and tuned settings are not changed.
- Nothing is installed, changed or unloaded on the Mini without asking Steve.
- `data/tidy_long` is not overwritten. A full fit takes about 10 GB: one at a time.
- ASCII only. No pass/fail bar. Say which model and which inputs a number comes from.
- No picks and no sportsbook named on any page.

## Hand-over for a fresh session (written 2026-12-16)

Steve wants steps 2b to 4 run as a workflow from a fresh context. He opts in to each workflow, so
the session proposes the script and its cost and waits for his go-ahead.

- **Order.** Only one model fit or network run on the laptop at a time (they take 5 to 14 GB).
  2b, 2c and 3 run one after another. Step 4's table build has no fit and may run beside them.
- **Shape.** For each of 2b, 3 and 4: one implementer on a cheaper model, then a reviewer on the
  stronger model that reruns the key numbers and reads for leaks (anything from after the
  checkpoint, any 2025-26 or later row in a score). 2c only if 2a and 2b show a loss worth it.
  Last, one agent writes the summary for step 5. About six to eight agents.
- **Agents never commit, push, install, or touch the Mini.** They write code, run it, and write
  the catalog entry (T3, T4, T5) with expectation, observed and limits. The session reports to
  Steve and asks before any git command.
- **Before every run:** state the expected result (above) and what the run costs in time and
  memory. Known times: the trees' fit about 7 minutes and 5 GB; the live-style row build 4
  minutes on 6 workers; a possession GRU dev fit about 25 minutes; `possnet` and `possseq` times
  are in catalog Part H.
- **Checks before reporting done:** `uv run --group dev ruff check .`,
  `uv run --group dev ruff format --check .` and `uv run --group dev pytest -q` on the whole repo
  (CI runs exactly these).
- **A trap already hit once:** in the captures a play "never seen live" is only the game's last
  minute. Do not model plays that never arrive.

## Prompt for that session

Read docs/plan_ingame_live.md first, then CLAUDE.md and catalog Parts G, H, K and T, and pull.
Steps 1 and 2a are done. Propose a workflow for steps 2b, 3 and 4 as the hand-over section
describes (and 2c if the loss warrants it), with its cost in agents and time and what you expect
from each step, and wait for my go-ahead before starting it. Do not change anything on the Mini,
commit or push without asking me first.
