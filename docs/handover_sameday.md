# Handover: a same-day model for the public page

Written 2026-12-13 at the end of the session that built and published the site. Steve asked for
this as the next piece of work. Nothing here has been built or run. It is a plan for a fresh
session; check each fact against the code before relying on it.

## The gap

The page (merrittocracy.org/nba) shows the AHEAD model for every game, today's included, with
the ESPN injury list applied afterwards (`nbaprops.absent`). The TIP-OFF model is fitted and was
scored on the test seasons (1.1% behind the closing line on points; the ahead model 2.8%), but it
cannot be run on game day as built, because three of its feature groups
(`statmodel.LATE_GROUPS`, 86 features) are filled from things known only afterwards:

- availability (22): who of each team's rotation is out tonight and who is back, from the
  finished box score (`wide.availability`).
- teammates out (58): his rank among the players who play tonight, and how he has done in
  earlier games the players out tonight missed; also from the box score.
- game market (6): the game's CLOSING spread and total (`game_lines.parquet`, kind `close`).

Nothing else separates the two models. So a same-day model is the tip-off model fed with
game-day stand-ins for those inputs; no refit is needed to measure it.

## What exists to build the stand-ins from

- History, for measuring: the NBA's archived injury reports, 2020-21 to 2024-25
  (`nbaprops.injhist`; `injhist_reports.parquet`, `injhist_matched.parquet`,
  `injhist_game_stamps.parquet` with the report times before each tip). Catalog Part O: listed
  Out the day before plays 1.2%, Questionable 46%, Probable 85%; at 5:30 PM ET the day before
  54% of rows are on teams that have not reported, at 11:59 PM ET 24%.
- History, game market: `game_lines.parquet` has kind `morning` (57,584 rows) beside `close`
  (311,912), from 2023-05 to 2026-10-31.
- Live: the ESPN injury list, every 30 minutes on the Mini (`nbaprops.injuries`), already read
  by `nbaprops.daily`. Its statuses are not mapped to the report's states yet (Part O, open).
- Live, missing: the capture job pulls player props only (`odds_api.MARKETS`), so no current
  spread or total is stored; `game_lines.parquet` stops at 2026-10-31. Adding a pull costs Odds
  API credits (20K tier): price it and tell Steve before proposing it. A no-market variant (the
  two availability groups only) avoids the pull and should be measured beside the full one.
- Starters are not known until about 30 minutes before tip. `team_out_starters` and the
  rotation ranks come from earlier games, so they need who is out, not tonight's five; check
  whether any late feature needs the actual starting five.

## Plan

1. Measure first, on 2024-25 (the validation season; the kept lists were chosen on it, so this
   is a development result, and the test seasons stay closed). Rebuild the three late groups
   for that season from what was known at fixed times, leaving every other feature and the
   frozen kept lists and settings alone, and score the tip-off model on them:
   - who is out = the injury report at (a) 11:59 PM ET the day before, (b) the last report at
     least 6 hours before tip, (c) the last report before tip; Out and Doubtful count as out,
     Questionable as playing, and a second run with Questionable at its measured chance if the
     features allow a fraction;
   - game market = the `morning` line where it exists, and a run with the group left out;
   - yardsticks on the same rows: the ahead model, the ahead model plus `absent.adjust_shift`
     (what the page shows today), and the tip-off model with its after-the-fact inputs.
   State the expectation before running (global Stop Conditions). A starting guess: the
   stand-in runs land between the ahead model and the tip-off model, recovering perhaps a third
   to two thirds of the gap on points and minutes, with most of it from who is out and little
   from the morning line.
2. If the gain is real: the live inputs. Map ESPN's statuses to out or playing the same way,
   build the late groups for today's games from the current list, and (only if step 1 says the
   market matters and Steve accepts the cost) a spread and total pull.
3. A game-day run on the Mini (launchd, its own plist; memory beside the other jobs: refresh
   8.2 GB and daily 9.1 GB there on 2026-12-12) that writes today's rows, and `sitepage` using
   them for games tipping today, labelled on the page ("made this morning with the injury
   report as of ..."). Later days stay on the ahead model. One page, the model changes
   underneath (Steve, 2026-12-12).
4. Catalog entry (docs/eda_catalog.md), README and CLAUDE.md updated with what was found,
   including a null result.

## Rules that bind this

- The frozen lists and settings are not re-tuned or re-pruned against the test seasons.
- No pass/fail bar: the expectation gates nothing; report what each variant scored.
- The main model does not take the betting line as an input. The game market group is the
  game's spread and total, already part of the tip-off model; it is not a player line.
- Say which model a number comes from. No picks, no sportsbook named on the page.
- Do not commit, push, install anything on the Mini or add an Odds API pull without asking.

## Prompt for that session

Read docs/handover_sameday.md first, then CLAUDE.md. Pull first. We are building a same-day
model for the public page: the tip-off model fed with what is known on game day in place of
its after-the-fact inputs. Start with step 1 of the plan: check the handover's facts against
the code, tell me what you expect, then measure on 2024-25. Do not touch the test seasons, do
not commit, push, change the Mini or add any Odds API pull without asking me first.

## Workflow prompt (step 1 only, multi-agent)

Use a workflow for this. Read docs/handover_sameday.md first, then CLAUDE.md, and pull.

Goal: step 1 of the handover only, the measurement on 2024-25. How good is the tip-off model
when its three late feature groups are filled from what was known on game day (the archived
injury report at a set time, the morning game line) in place of its after-the-fact inputs?

Before launching anything, tell me in the chat what you expect each variant to score against
the ahead model and the tip-off model, and what the workflow will cost in agents and time.

Shape of the workflow (keep it under 10 agents):
1. Check: one read-only agent checks the handover's facts against the code (which features
   are in the late groups and how each is built, what the injury report history and the
   morning lines cover, whether any late feature needs the actual starting five) and reports
   what is different. If something material is different, stop and tell me.
2. Build: a cheaper model writes the measurement as a new module with tests. It rebuilds
   only the three late groups for 2024-25 from the stand-in inputs and scores the frozen
   tip-off model on them. Variants: who is out from the report at 11:59 PM ET the day before,
   at the last report 6 or more hours before tip, and at the last report before tip; the game
   market from the morning line, and left out. Yardsticks on the same rows: the ahead model,
   the ahead model with the absence correction (what the page shows today), and the tip-off
   model as scored.
3. Review, before any full run: a stronger model reads the code independently, given the
   code and not the builder's summary. It looks for leaks above all (anything from the box
   score, the closing line or a report stamped after the cut-off reaching a stand-in feature),
   and checks that with the true inputs the module reproduces the tip-off model's existing
   2024-25 score. Fix what it finds.
4. Run: the variants, one at a time. A full model run takes about 10 GB on this laptop, so
   never two at once.
5. Review the results: a stronger model recomputes the headline numbers from the row-level
   output and reruns one variant to see that it repeats.

Rules for every agent: agents never commit or push; no Odds API request and no new pull; the
test seasons (2025-26 and later) are not read or scored; the frozen kept lists and tuned
settings are not re-tuned or re-pruned; data/tidy_long is not overwritten (write new files
beside it or in a scratch folder); ASCII only in files; no pass/fail bar, report what each
variant scored including a null result.

When it is done, give me: the score table (points, minutes and the other stats; average miss
and the range's honesty) for every variant beside the yardsticks, how much of the gap between
the ahead model and the tip-off model each variant recovers, what the reviews found, and a
catalog entry drafted for docs/eda_catalog.md. Then stop. Do not start the live inputs, the
game-day job or the page change, and propose the commit without making it.
