# Plan: in-game forecasts, from scored models to something that can run live

Written 2026-12-13, updated 2026-12-16 (steps 1 to 4 done; step 5, the decision, is Steve's:
`docs/ingame_step5_summary.md`). It is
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
  lines every 5 minutes during games). Tidy table built 2026-12-16 (`nbaprops.inplaytidy`,
  `data/inplay_tidy/`; step 4 below). Not every quote in it is a live line.
- The captures start when a game is in progress, so they do not show whether ESPN posts the
  confirmed five before tip. That question (for the tip-off plan) needs its own small probe.

## Steps

State on 2026-12-16 (evening): steps 1 to 4 are done and reviewed; step 5 is open and is Steve's
decision. Results are in `docs/eda_catalog.md`, Part T (T, T2, T3, T2c, T4, T5), and on one page
in `docs/ingame_step5_summary.md`. Nothing is committed or on the Mini.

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
   - **2b, the possession GRU on live-style inputs: done 2026-12-16 (catalog T3,
     `eda/possession_live_inputs.py`).** No refit, three seeds, the same simulated feed as 2a. It
     loses what the trees lose: nothing at quarter ends, 0.1% to 0.4% from late substitutions
     through minute 30, and on the stale clock 0.5% to 2.1% through 30, then 5.1% (points) and
     11.1% (minutes) at 42 (trees on the same measure 5.4% and 12.8%). Its minutes lead over the
     trees at 30 and 36 (1.2% and 1.7% on pinball) survives live inputs.
   - **2c, the trees refitted on rows between checkpoints: done 2026-12-16 (catalog T2c,
     `eda/ingame_live_refit.py`). A null result.** The refit gets back none of the stale loss at
     42 (minutes 11.4% against 10.6%, points 5.5% against 4.65%) and costs 0.5% to 0.8% at 42 on
     stored rows. 93% of the stale loss at 42 is the forecast being made 25 seconds earlier. The
     narrow minutes range at 42 is fixed by refitting the range alone. No GRU refit was run.
3. **A second season. Done 2026-12-16 (catalog T4; `ingamemodel --dev`, `ingameseq --dev`,
   `eda/ingame_second_season.py`; outputs in `data/ingame_dev/`).** 2023-24, 27,489 player-games,
   everything fitted on earlier seasons. Same order of models; the straight line and the pre-game
   rule behind the trees in every cell; both GRUs within about 1 point of their 2024-25 standing
   before minute 42, with the minutes lead at 30 and 36 and the threes lead repeating. No single
   cell at 42 can be read: one seed is worth plus or minus 3 to 7 points against the trees.
4. **Against in-play prices. Done 2026-12-16 (catalog T5; `nbaprops.inplaytidy`,
   `eda/ingame_vs_inplay.py`; outputs in `data/inplay_tidy/`; step 2 of the project objective).**
   The in-play data covers 2023-24 and 2024-25 (and later seasons, not read). The line scored is
   made from live quotes only (one book dropped, stamp at most 2 minutes old, line above the
   points already scored); the first version scored every quote and was wrong. Trees against the
   live line on mean miss, 2024-25: level at 6 and 12, 1% to 2% ahead at 18 and 24, 5.7% at 30,
   7.1% at 36, 22% at 42, against a line up to a minute older than our forecast; against the line
   just after the checkpoint, level or behind through 30, 3.5% ahead at 36, 5.1% at 42. The late
   lead sits in games decided by 21 or more. After a hot or cold start the line and our median
   move by about the same amount. Our rows use after-the-game lineups; a live version would
   probably be level with the line.
5. **Decide what runs live and what the page shows. Steve's decision, not a workflow step.** The
   one-page summary of 2b to 4 is `docs/ingame_step5_summary.md` (written 2026-12-16): which model (trees are the simplest
   to run; the GRU needs torch on the Mini), how often it reruns, whether the public page shows
   in-game ranges at all or this stays a study of how books reprice, and the Mini's memory beside
   its other jobs.
   **Decided 2026-12-17 (Steve):** aim for a continuous in-game forecast (the summary's option D),
   first as a shadow run: the Mini reads the feed and stores forecasts through the game, nothing
   on the page. Not built; nothing is installed or reloaded on the Mini yet.

## Expected against observed (expectations for 2b to 4 written 2026-12-16, before any run)

- Step 1. Expected (first draft): 97% or more of snapshots with all ten right. Observed: 81.3%.
  Wrong.
- Step 2a. Expected: 1% to 3% at every checkpoint. Observed: too high through minute 30 (0.4% to
  1.4%, minutes 2.2% at 18), too low at 42 (4% to 11%).
- Step 2b. Expected: the possession GRU loses more than the trees to late substitutions (0.3% to
  1% mid-quarter through 30), nothing at quarter ends, 5% to 12% at 42 on the stale version, and
  its minutes lead at 30 does not survive. Observed: quarter ends and the 42 loss (5% and 11%)
  as expected; it does not lose more than the trees (0.1% to 0.4% from late substitutions), and
  the minutes lead survives (1.1% to 1.7%). Wrong on both of the last two.
- Step 2c. Expected: a refit gets back about half of the trees' stale loss at 42 and little
  elsewhere. Observed: it gets back none and is 0.5% to 0.8% worse at 42 on stored rows. Wrong.
- Step 3. Expected: the same order of models on 2023-24, each within 1% of its 2024-25 standing
  against the trees. Observed: the same order; within 1 point in 28 to 33 of 35 cells per model,
  the GRUs' departures all at checkpoint 42, where one seed moves a cell by 3 to 7 points; the
  two baselines also move by 1.1 to 2.0 points on minutes before 36.
- Step 4. Expected: the in-play line beats our models on points by 1% to 3% at every checkpoint,
  smallest gap early. Observed: not so. Level at 6 and 12; through 30 the trees are ahead of a
  line a minute older and level with or behind a line a minute newer; 1% to 5% ahead at 36 on
  either bound, mostly in blowouts; 42 unsettled. Hot and cold starts as expected.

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
