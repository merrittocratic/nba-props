# Plan: in-game forecasts, from scored models to something that can run live

Written 2026-12-13, updated 2026-12-21 (steps 1 to 4 done; step 5 decided by Steve on 2026-12-17
and 2026-12-19: a continuous forecast, first as a shadow run storing the trees and the possession
GRU side by side; the build is step 6 below: its build steps 1 to 3 are done on the laptop,
the Mini is not started). It is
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
in `docs/ingame_step5_summary.md`. Committed and pushed on 2026-12-19 (`c5339cc`). Nothing is on
the Mini.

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
   **Decided 2026-12-19 (Steve):** the shadow run stores two forecasts from the same feed, the
   checkpoint trees and the possession GRU, so the choice between them is made on real live games
   and not on the summary's "trees are simpler to run". The summary's recommendation (trees only,
   quarter breaks only) is not what was chosen.
6. **Build the shadow run. Built and replayed on the laptop (2026-12-21, catalog T6); not on
   the Mini.** See "Step 6: the shadow run" below.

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

## Hand-over for steps 2b to 4 (written 2026-12-16; done, kept as a record)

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

## Prompt for that session (used 2026-12-16)

Read docs/plan_ingame_live.md first, then CLAUDE.md and catalog Parts G, H, K and T, and pull.
Steps 1 and 2a are done. Propose a workflow for steps 2b, 3 and 4 as the hand-over section
describes (and 2c if the loss warrants it), with its cost in agents and time and what you expect
from each step, and wait for my go-ahead before starting it. Do not change anything on the Mini,
commit or push without asking me first.

## Step 6: the shadow run (written 2026-12-19 for a fresh session)

**What it is.** During every game the Mini reads ESPN's live game summary (the `livegame`
capture, free), and about once a minute makes a rest-of-game forecast for each player from two
models, the checkpoint trees and the possession GRU, and stores both. Nothing reaches the page
and no line is read. After two to three weeks the stored forecasts say what the real feed costs
each model, mid-quarter and in the fourth quarter included.

**Why both models.** On every replayed score the possession GRU is level with the trees and 1%
to 2% ahead on minutes at 30 and 36 (two seasons, live-style inputs included). The summary
preferred the trees on running cost alone, and that cost was never measured. The GRU also
forecasts at every possession by design; the trees were fitted at seven checkpoints.

### What exists to build from (check each against the code)

- Feed: `nbaprops.livegame` (`one_pass`, `plays_frame`, `box_frame`, `floor_now`), plist
  `deploy/launchd/com.merritt.nba-props.livegame.plist`, unloaded on the Mini since 2026-12-13.
  37 captured games on the laptop under `data/mini/raw/espn_live/` for dry runs.
- Rows from a partial feed, written for the simulated feed and reusable for a real one:
  `eda/ingame_live_inputs.py` (`reader_stints`, `rows_at`: checkpoint rows for the trees from the
  plays visible so far) and `eda/possession_live_inputs.py` (`reader_steps`: possession steps for
  the GRU from the same). Anything the Mini runs must live under `src/nbaprops/`, so the shared
  parts move there and the EDA scripts import them.
- Fitted models, laptop only: the trees in `data/ingame_live/trees.pkl` (111 MB; also
  `trees_refit_k2.pkl`, fitted on rows between checkpoints, catalog T2c) and the possession GRU
  in `data/tidy_long/possnet/gru_s42`, `gru_s43`, `gru_s44` (loaded by `possnet.load_net`; the
  scored figure is the mean of the three seeds). All are fitted on seasons through 2023-24, with
  2024-25 as the scoring season.
- Pre-game inputs: the trees read a pre-game prediction (in the scored runs from
  `walkforward_ahead.parquet`, which stops at 2024-25) and a usual (mean of the last 10 games).
  For a game tonight the pre-game prediction has to come from the ahead model's daily forecast
  (`nbaprops.daily`, `data/site_build/forecast.*`) and the usual from `data/tidy_long` as the
  nightly refresh leaves it. What the GRU needs per player before the game: read `possseq`.

### Questions to settle first, before code

1. **Trees between checkpoints.** A continuous forecast needs the trees at any clock. Find out
   how the checkpoint enters their features and pick one: the published trees at the latest
   checkpoint passed, the between-checkpoint refit (`trees_refit_k2.pkl`), or both stored.
   Recommendation: store both, they are cheap. State which is the lead before the run.
2. **After minute 42.** Nothing was ever scored past 42 and the trees have no later checkpoint.
   Store forecasts there, flagged as outside what was scored.
3. **Who is in the game.** Every replayed score used the players who appeared. A live reader does
   not know at minute 12 who will appear later. Simplest rule: forecast for players seen so far
   plus the rest of the roster in tonight's daily forecast; store which kind each row is.
4. **Scoring 2026-27 games (Steve's call).** The point of the run is to compare stored forecasts
   with what happened, and the games are in 2026-27, a test season. They are played after
   every in-game model was fitted and nothing is tuned on them, but ask Steve before any score
   is computed, and never tune, prune or choose a setting on them.
5. **Models as fitted, or refitted through 2024-25.** Recommendation: as fitted, so live results
   can be set beside the replayed ones. A refit for live use is a later decision.

### Build order

1. **Laptop: live row builder.** From one stored snapshot, the trees' rows and the GRU's steps
   for every player. Check on the 37 captured games: rows from the snapshot nearest each clock
   mark against rows built from the finished game's stored data.
2. **Laptop: one forecast pass, replayed.** Run the pass over the captured games as if live (no
   request). Measure seconds and peak memory per pass with a full slate (10 or more games at
   once), trees alone and with the GRU. Describe the forecasts; no score before question 4.
3. **Laptop: the job.** A new module under `src/nbaprops/` that reads the snapshots `livegame`
   stored (recommended: a separate job, so a forecast failure cannot stop the capture), writes
   `data/ingame_shadow/` (per game, appended: read time, feed clock, snapshot id, model, the
   range for each stat, stat so far, on-floor flag, row kind, the pre-game inputs used), and
   exits cleanly with no game in progress. Its plist
   (`deploy/launchd/com.merritt.nba-props.ingameshadow.plist`), a README section, tests with
   `pytest.importorskip` where torch or scikit-learn is imported, and a `--check` that reads the
   store (counts, gaps, reads per game) without scoring.
4. **Ask Steve, then the Mini.** In this order: is torch installed there (`uv run --group torch`);
   seconds and memory of one hand-run pass beside the game-day `watch` (6.6 GB for about 14 s up
   to four times an hour; the Mini has 16 GB); copy the models (a script like
   `scripts/push-gameday-to-mini.sh`); reload the `livegame` plist; install the new plist;
   watch one game night by hand. If torch or memory rules the GRU out on the Mini, say so and
   ask: the trees can run there while the GRU is replayed on the laptop from the same stored
   snapshots after each pull.
5. **After two to three weeks.** Pull, then (with Steve's answer to question 4) set each live
   forecast beside the forecast replayed from the finished game's data at the same clock: what
   the real feed cost, by model and by part of the game. A catalog entry (T7; T6 is the build) with expectation,
   observed and limits. Only then the question of the page.

In-play lines: `nbaprops.live` already captures during games on the Mini. Whether those
snapshots are enough to set the shadow forecasts beside a live line is to be checked from what
is stored. No new pull and no added Odds API request without stating the cost first.

### Expected (written 2026-12-19, before any run; gates nothing)

- Row builder: stat so far equals the box score at the same feed clock for 99% or more of
  player rows; all ten on the floor right in about 81% of reads.
- Forecast pass: trees a few seconds and under 2 GB for a full slate. The GRU with its
  possession rebuild is a guess: under a minute and under 4 GB. If a pass cannot finish inside
  a minute, the cadence becomes every two minutes.
- Live against replayed, same games and clock: level at quarter breaks (within 0.1%), 0.5% to
  1.5% worse mid-quarter through minute 30, 4% to 11% worse at 42, for both models alike.
- Trees against GRU on live games: level on points, rebounds and assists; the GRU 1% to 2%
  ahead on minutes at 30 and 36. Three weeks of games (about 150 games, 3,000 player-games) is
  a tenth of a season: a 1% to 2% difference will probably not be separable from noise, so the
  run is more likely to say "both work live, at this cost" than to pick a winner.
- After 42: no expectation; nothing was scored there.

### How to run it

Steve opts in to each workflow. Propose one: an implementer on a cheaper model for build steps
1 to 3, a reviewer on the stronger model that reruns the checks and reads for leaks (anything
from after the read's clock, any pre-game input made after tip), with cost in agents and time,
and wait for his go-ahead. One model run at a time on the laptop. Agents never commit, push or
touch the Mini. Whole-repo `ruff check`, `ruff format --check` and `pytest -q` before reporting.

### Build steps 1 to 3: done on the laptop (2026-12-21, catalog T6)

Built by a workflow of six agents in sequence (an implementer and a reviewer per step; about 2 h
40 min). Nothing is installed on the Mini, nothing was requested from any server, and no
forecast on a 2026-27 game was compared with an outcome.

**The five questions, as settled.**

1. Trees at any clock: the published trees read the feed's own clock, with the range table of the
   nearest checkpoint; the between-checkpoint refit and the step trees (`nbaprops.posstrees`, a
   third forecast Steve added) are stored beside them.
2. After 42: stored and flagged (`past_scored`).
3. Who is in the game: every player dressed in the snapshot's own box score; rows are `appeared`,
   `listed` or `no_pregame` (no row in the daily forecast: counts stored, no forecast made).
4. Scoring 2026-27: still Steve's call, not given.
5. As fitted.

**What exists now.**

- `nbaprops.ingamelive` (rows and GRU steps from one snapshot; `reader_stints`, `rows_at` and
  `reader_steps` moved here from the EDA scripts), `nbaprops.ingameforecast` (seven forecasts per
  player: `trees`, `trees_refit`, `steptrees`, `gru_s42`, `gru_s43`, `gru_s44`, `gru_mean`),
  `nbaprops.ingameshadow` (the job: `--check`, `--dry-run`, `--replay`, `--no-gru`), tests for
  each.
- `deploy/launchd/com.merritt.nba-props.ingameshadow.plist` (every 5 minutes, each start loops
  for 295 s with a pass every 30 s; not installed), `scripts/push-ingameshadow-to-mini.sh` (not
  run), README section "In-game shadow run".
- `posstrees --save-models` (the step trees had never been saved), slim model copies in
  `data/ingame_shadow_models/` (49 to 51 MB, not in git).
- `eda/ingame_live_rows.py`, `eda/ingame_replay.py`, `eda/ingame_trees_any_clock.py`.

**Expected against observed** (numbers and limits in catalog T6).

| Expected | Observed |
|---|---|
| So-far counts equal the box at the same feed clock in 99% or more of rows | 98.9% over all 3,762 snapshots |
| Quarter-break rows identical to the finished game's | No: 85% to 96% (ESPN edits plays later); minutes and on-floor flags 100% equal |
| All ten on the floor right in about 81% of reads | 81.2% by the feed's latest lineup; 66.4% by the flag the models read |
| Trees: a few seconds and under 2 GB. GRU: under a minute and under 4 GB | Every model together: 1.2 to 1.8 s a pass, 0.7 to 0.8 GB live |
| Trees within 1% of the step trees on points between checkpoints, 1% to 3% behind on minutes (2024-25) | Points within 0.9%. Minutes 0.9% to 2.7% through 21, then 8.2% at 27, 4.0% at 33, 7.2% at 39; 109% at 45 |

A 13-game night is 1,320 reads and about 200 MB stored; 13.6% of reads are past minute 42. On the
one night with a real daily forecast, 13 of the 177 players who played had no pre-game row (three
starters).

**Decisions (Steve, 2026-12-21).**

- The step trees are the lead tree forecast (the published trees read the clock as a step with
  thresholds at 9, 15, 21, 27, 33 and 39, and nothing of theirs was fitted past 42). The published
  trees and the refit stay stored beside them.
- The models read the on-floor flag they were fitted with; the feed's latest lineup is stored
  beside it (`on_floor_feed`).
- A player with no pre-game row gets no forecast and is counted.
- The refit is not read past minute 42.

**Open before or during build step 4.**

- Why the daily forecast has no row for some dressed players (21 of 210 on 2026-12-12), to be
  traced in `nbaprops.daily`.
- On the Mini: does torch install (the step trees need it too, through `posstrees`' import of
  `possnet`); memory and CPU of a pass beside the game-day `watch` (a pass keeps about 7 cores
  busy for a second on the laptop); reload the `livegame` plist.
- The pass interval: a forecast is made a median 27 s after its snapshot; `--every 10` or 15 in
  the plist would cut that.
- Whether the models should read the feed's latest lineup: measure on 2024-25 first.
- `ingame.cut_period` is new (equal to the old rule up to 48 minutes; it differs only from double
  overtime on). `possseq` uses it.

### Build step 4: the Mini (started 2026-12-22)

- Pulled, torch 2.15.0 installed clean, model files copied (`scripts/push-ingameshadow-to-mini.sh
  --go`, run by Steve), `livegame` capturing again.
- First hand run during a game (Earnest, 2026-12-22 evening ET, `--for 120`, one game in
  progress, all seven models): two passes of 0.53 s each (read 0.13 to 0.17 s, forecast and write
  0.36 to 0.40 s), 165 rows for 27 players, peak memory 0.58 GB. Laptop, for comparison: about
  1.0 s for a pass with one to three games, 0.7 to 0.8 GB. No game-day `watch` run overlapped, so
  the two together are still unmeasured (watch: 6.6 GB for about 14 s; the Mini has 16 GB).
- Not yet seen on the Mini: a full slate, a pass beside `watch`, a whole night under launchd.
- Next: install the shadow plist, then `--check` the morning after.
- First night under launchd (2026-12-23, 15 games; read on the laptop on 2026-12-25 from a copy
  of `data/ingame_shadow`, the logs and the manifest; `--check` and the logs only, no forecast set
  beside a box score). The plist was loaded on the morning of 12-23 and the first pass ran at
  19:17 ET. Every game has reads from the first two or three minutes to the last minute (one game
  into overtime), 91 to 114 reads a game, median gap 60 s (the feed's own pace). Of 1,544 live
  snapshots stored that night about 1,518 were handled; the rest were overtaken by a newer
  snapshot of the same game before a pass (the job forecasts the newest only). 448 passes, 0 bad;
  median 0.69 s, the 8 passes with 10 or 11 games 1.44 s median and 1.69 s at most; peak memory
  0.90 GB. A snapshot was forecast a median 26 s after its fetch (90th percentile 30 s, max 61 s).
  `watch` ran at 19:48 ET beside it (15 games, 14.6 s, 6.73 GB) with no effect on pass times.
  14 MB stored a game, 230 MB in all for 17 games.
- What was not clean that night: (1) four minutes with nothing, 19:51 to 19:54 ET: the Mini's
  requests to ESPN timed out (`livegame.log`, four errors; `startfive` thinned out too), so there
  were no snapshots to forecast; the shadow job itself did not fail. (2) One snapshot of game
  401910177 had no players yet (two warnings, `KeyError: 'players'`); the next snapshot was read.
  (3) 12% of player-reads (5,059 of 41,165) have no pre-game row and so no forecast: 49 of 389
  dressed players at the last read, 1 to 9 a game. That is above the 13 of 177 seen on the laptop
  and is the `daily` roster question (catalog F9's rule change reached the Mini after that
  morning's forecast). (4) The longest gap in each game is half-time (8 to 18 minutes), as
  expected; other gaps of 3 to 5 minutes are stoppages with no new snapshot.

## Prompt for the step 6 session

Read docs/plan_ingame_live.md first (step 6 is the task), then docs/ingame_step5_summary.md,
CLAUDE.md and catalog Part T, and pull. Settle the five questions under "Questions to settle
first" from the code and tell me what you found and recommend. Then propose a workflow for build
steps 1 to 3 with its cost in agents and time and what you expect, and wait for my go-ahead. Do
not change anything on the Mini, commit or push without asking me first, and compute no score on
2026-27 games until I say so.
