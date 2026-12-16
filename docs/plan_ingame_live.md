# Plan: in-game forecasts, from scored models to something that can run live

Written 2026-12-13. Nothing in this plan has been built or run. It is written for a fresh
session; check each fact against the code before relying on it. It is separate from
`docs/plan_tipoff_gameday.md`, which stops at tip-off.

## Where this sits

The page's ladder, in the order information arrives:

| When someone looks | Model | State |
|---|---|---|
| A day or more ahead | Ahead model | Live on the page |
| Game day, before tip | Tip-off model refitted on game-day inputs | `docs/plan_tipoff_gameday.md` |
| 30 minutes before tip | Tip-off model on confirmed inputs | Same plan, live side |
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

1. **The live captures: judged 2026-12-11, job unloaded 2026-12-13. Done 2026-12-16 (catalog
   Part T: 37 games, 81.3% of snapshots with all ten right, substitutions a median 79 seconds
   late, wrong lineups a median one snapshot long).** What this step asked for: Left to
   do: rerun `livegame --check --data-dir data/mini` on all captured nights and write
   the full result into the catalog (errors by minutes into a period, lag distribution, plays
   changed after publication), since step 2 needs the lag distribution; fix the stale notes.
   These captures are 2026-27 games: judging the feed is not scoring a model on the test
   seasons, and no model prediction is to be scored on them.
2. **Measure what live lineups cost the models, on 2024-25. Done for the checkpoint trees
   2026-12-16 (catalog T2: late substitutions cost 0.3% or less through minute 30; the feed
   being half a minute behind costs 0.5% to 1.4%, and 4% to 11% at minute 42). Not done: the
   possession GRU on live-style inputs, and a refit.** What this step asked for: Build the in-game inputs from
   `floor_now` on plays cut at each checkpoint (as `--replay` does), with the feed lag from
   step 1 applied, and score the checkpoint trees and the possession GRU on them beside their
   existing scores on after-the-game stints. Same 27,515 player-games. No refit at first; if
   the loss is real, refit on live-style inputs (same lesson as catalog Part Q: fit on the
   inputs the model will be fed).
3. **A second season.** Score the in-game models on 2023-24 (dev fold, as `possjoint` did), so
   the 2024-25 order is not a one-season result.
4. **Against in-play prices (step 2 of the project objective).** Build a tidy table from
   `data/inplay`, then at each checkpoint set our rest-of-game points forecast beside the
   in-play line at that moment and the pre-game closing line: mean miss, and how fast each
   reprices after a hot or cold start. The line is a yardstick, never an input. No new pull.
5. **Decide what runs live and what the page shows.** Only after steps 1 to 4. Questions for
   Steve: which model (trees are the simplest to run; the GRU and `gamenet` need torch on the
   Mini), how often it reruns (the feed is read about once a minute), whether the public page
   shows in-game ranges at all or this stays a study of how books reprice, and the Mini's
   memory beside its other jobs.

## Expectation (written 2026-12-13, before any run)

- Step 1 is observed, not expected: 80.9% of snapshots with all ten right, substitutions a
  median 82 seconds late. (This plan's first draft expected 97% or more, written without
  knowing the test had been judged; it was wrong.)
- Step 2: with a wrong player on the floor in about one snapshot in five, the models lose 1%
  to 3% at every checkpoint, most on minutes; a refit on live-style inputs gets about half of
  that back. The errors are short (a substitution seen a minute or two late), so features that
  count time on the floor so far should be hurt less than "is on the floor now".
- Step 3: the same order of models on 2023-24, within 1% of each other.
- Step 4: the in-play line beats our in-game models on points by 1% to 3% at every checkpoint
  (the books see fouls, injuries and who is in the locker room), with the smallest gap early.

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

## Prompt for that session

Read docs/plan_ingame_live.md first, then CLAUDE.md and catalog Parts G, H and K, and pull.
Start with what is left of step 1: rerun `livegame --check` on every captured night, write the
full result into the catalog and fix the stale notes. Before step 2, tell me what you expect
and what it will cost in agents and time. Do not change anything on the Mini, commit or
push without asking me first.
