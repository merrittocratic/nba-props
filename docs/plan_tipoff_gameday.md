# Plan: the tip-off model refitted on game-day inputs

Written 2026-12-13, after step 1 of `docs/handover_sameday.md` (catalog Part Q). Nothing in this
plan has been built or run except the data pulls in section 1. It is written for a fresh
session; check each fact against the code before relying on it.

## Terms

There are two models, the **ahead model** and the **tip-off model**. There is no "same-day
model". This plan is about versions of the tip-off model:

- **tip-off model on after-the-fact inputs**: as fitted and scored today (box score, closing line).
- **tip-off model on game-day inputs**: the frozen fit fed stand-ins (step 1, catalog Part Q).
- **tip-off model refitted on game-day inputs**: this plan. A new fit, so a named version.

## Goal (Steve, 2026-12-13)

Whenever someone opens the page, each game shows the best forecast that can be made at that
moment. No settling for a model fitted on one kind of input and fed another. The forecast
improves through the day as the injury report fills in and the starting five becomes known, and
that improvement is shown against the books' lines as well as against outcomes.

| When someone looks | What is known | What the page shows |
|---|---|---|
| A day or more ahead | Earlier games only | Ahead model (as today) |
| Game day, morning to late afternoon | Injury report so far, a starters guess | Tip-off model refitted on game-day inputs, rerun when the report changes |
| 30 minutes before tip onward | Confirmed five, final report | Tip-off model on confirmed inputs |

## What step 1 found (catalog Part Q)

On the 26,331 regular-season rows of 2024-25, mean miss, frozen tip-off model:

| inputs | minutes | points |
|---|---|---|
| Ahead model | 4.733 | 4.497 |
| Report the evening before, stand-in starters | 4.769 | 4.469 |
| Report 6+ hours before tip, stand-in starters | 4.706 | 4.455 |
| Last report before tip, stand-in starters | 4.588 | 4.433 |
| Report 6+ hours before tip, true five (bound) | 4.423 | 4.397 |
| Last report before tip, true five (bound) | 4.326 | 4.383 |
| Tip-off model, after-the-fact inputs | 4.313 | 4.379 |

- The top late feature is `starting` (tonight's starter flag), not who is out. The true five is
  worth about 0.29 minutes and 0.06 points at every cut. "Started his last game" agrees with it
  on 91% of rows.
- The frozen model on stand-ins forecasts low (0.26 to 0.45 points at the evening and six-hour
  cuts), its ranges are narrow (77% to 78% inside 10-90), and on squared error the six-hour cut
  recovers 7% of the points gap, not 35%.
- The report misses many absences: at six hours 1,938 of 4,540 rotation absences are listed as
  playing.
- The game market group adds nothing measurable (0.007 points or less). It is left out of this
  plan. A game-line pull for yardsticks is a separate decision.
- With the confirmed five and the last report the frozen model is within 0.3% of its
  after-the-fact score. That end needs live inputs, not a refit.

## 1. Data (pulls approved by Steve 2026-12-13, started that day)

Free NBA archive PDFs, one request a second, no Odds API. Nothing after 2025-06-30.

- Reports 6+ hours before tip: all five seasons done (2,457 files; `injhist pull --six-season N`),
  into `data/injury_reports_nba_six/`. Evening pull done too (670 files). All 6,291 PDFs were
  parsed and matched into the scratch view on 2026-12-13; sections 2 to 8 were run on
  2026-12-13 and 2026-12-14 (catalog Part R).
- The latest report of the day before each game day, all five seasons
  (`injhist pull --eve-season N`, 11 PM stamp first, down to 6 PM), into
  `data/injury_reports_nba_eve/`. In step 1 the evening cut used stamps printed 5:30 PM to
  9:30 PM ET.
- 2020-21 has only 1, 5 and 8 PM stamps, so its cuts are coarser.
- Parse and match into a scratch view, as step 1 did (`data/sameday/raw_view`,
  `data/sameday/tidy_view`); `data/tidy_long` is not overwritten. Check the pull's counts and
  the match rates before building on them.
- Seasons before 2020-21 have no report archive.

## 2. A starters model

The chance each player starts tonight, known before the five is confirmed.

- Inputs from earlier games (started last game, share of last 5, 10 and 20 started, minutes
  rank, position, days since last start) and from the report at the cut (his state, which
  usual starters are listed out, who started the last time each of them was out).
- Target: the box score's starter flag. Boosted trees, fixed settings, seed 42.
- Fitted walk-forward by season, so every training row carries an out-of-sample chance.
- Scored on 2024-25 by log loss and by agreement, beside "started his last game" (91%).

## 3. Game-day features, wide

The late groups rebuilt for every season with reports, at each cut, through `wide`'s own
builders (as `nbaprops.sameday` does), plus new candidates. Everything computable without a
leak goes in; pruning is on the model's own evidence, recorded in the catalog.

- Who is out, three ways: Out and Doubtful as out (step 1's rule); every listed player weighted
  by his chance of appearing (Part O's fitted chance, `injhist`); and the fallback rule where a
  team has not submitted.
- Starters, two ways: the starters model's chance, and "started his last game".
- Report detail: his own state, days listed, reason category, whether his team has submitted,
  hours from the report to tip, count of teammates Questionable.
- Weighted versions of the availability sums and the teammates-out sums (minutes, points and
  shots expected to be missing), since the fitted late features take only out or playing.
- The game market group is left out.

## 4. The fit

Train through 2023-24, choose on 2024-25, test seasons closed. The ahead model's features are
unchanged; only the late groups are replaced. Candidates, scored side by side:

- **One model for any time of day**: rows stacked from every cut (evening, six hours, last
  report, confirmed five), with hours to tip and "five confirmed" as inputs.
- **A separate fit per cut.**
- **Training span**: the four seasons with reports only, against all nine with the earlier
  seasons on the fallback rule and the starters guess.
- Yardstick fits: the frozen tip-off model on the same game-day inputs (step 1's numbers).

Tuned settings: start from the tip-off model's `tuned_settings.json`. Prune with
`nbaprops.prune`'s method on 2024-25. The frozen tip-off and ahead lists are not changed.

## 5. Ranges

Refit the simulation's settings on walk-forward residuals of the game-day predictions (the
step 1 ranges came from after-the-fact residuals and were narrow). Target about 80% inside
10-90 at every cut.

## 6. Scoring: the ladder

One table on the same 26,331 rows of 2024-25 (a development result: the kept lists were chosen
on this season). For each cut (evening before, morning, six hours, last report, confirmed five):

- against outcomes: mean miss, squared error, pinball, share inside 10-90, the average lean;
- against the prop line posted at that time, on rows with a line (open, morning and close
  snapshots are on disk from `nbaprops.pricecompare`; no new pull). The line is a yardstick,
  never an input;
- against the closing line.

Step 1's rows and the two yardsticks (ahead model, tip-off model on after-the-fact inputs) sit
beside every cut.

## 7. Expectation (written 2026-12-13, before any run)

- Six-hour cut: minutes 4.45 to 4.60 (4.71 in step 1; 4.42 with the true five), points 4.40 to
  4.44 (4.455 in step 1). The low lean gone. Ranges back near 80%.
- Evening cut: minutes level with or a little better than the ahead model (4.73), points 4.44
  to 4.47.
- Confirmed five: no change from the frozen model (4.33 and 4.38).
- The single any-time model level with the per-cut fits.
- Against the closing line the gap narrows step by step through the day. Against the line
  posted at the same time it stays roughly level, since the books read the same news; the open
  is the softest comparison.
- The starters model: agreement 93% to 95% against 91%.

This gates nothing. Report what each version scored, including a null result.

## 8. Review

As step 1: a stronger model reviews the code before any full run (leaks above all: nothing from
the game's box score, a report after the cut, or a line reaching a feature; walk-forward chances
truly out of sample), then the results are recomputed from row files and one version is rerun.

## 9. After the measurement (not part of this run)

- ESPN's injury statuses mapped to the report's states (Part O, open).
- A confirmed-five source 30 minutes before tip: check first whether the Mini's `livegame`
  captures carry the five before tip.
- A game-day job on the Mini (launchd, its own plist) that reruns when the list changes and
  before each tip; the page labels what each forecast knew.
- Test seasons: the report archive stops at 2025-06-30. A one-time test score of the new
  version needs that guard lifted; Steve's decision.
- A small daily spread and total pull for yardsticks and the market study: separate, agreed in
  principle, its cost not yet confirmed with a dry call.

Status 2026-12-14 (catalog Parts R and S):

- Built: the NBA report reader for 2025-26 and 2026-27 (`nbaprops.gamedayreports`; pull, parse and match
  run on the laptop); the production fit and forecast (`nbaprops.gamedaylive`: prepare, forecast, watch;
  dry-run on three games of 2026-12-03, described, not scored); the job and its two plists
  (`com.merritt.nba-props.gameday` and `gamedaywatch`, installed on the Mini on 2026-12-14; the site job
  does not read their output yet); the page change
  (`sitepage --gameday-dir`, built in scratch, not published). The comparison with the ahead model as
  the page shows it is in Part S.
- Remains: a confirmed-five source 30 minutes before tip (the `conf` cut has no live input); installing
  the jobs on the Mini and a memory check there (the nightly refresh of `data/gameday/reports_view` is
  written, 2026-12-14: `gamedayreports refresh`, run first by `prepare --refresh-reports`); the live request path run end to end; ESPN statuses mapped to
  report states; a test-season score (the guard is lifted only for the inputs of the production forecast,
  nothing is scored; settings frozen only when Steve says so); the spread and total pull.
- Decided (Steve, 2026-12-14): the refit is adopted for the page. It goes live when the items above
  that the jobs need are done; until then the page shows the ahead model.

## Rules that bind this

- Agents never commit or push. No Odds API request. No pull beyond section 1.
- The test seasons (2025-26 and later) are not read into a score or scored.
- The frozen tip-off and ahead kept lists and tuned settings are not changed; the refit is a
  new, named version with its own files.
- `data/tidy_long` is not overwritten: new files go in `data/sameday/` or beside it under new
  names.
- A full fit takes about 10 GB on the laptop: one model process at a time.
- ASCII only. No pass/fail bar. Say which model and which inputs a number comes from.

## Prompt for that session

Use a workflow for this. Read docs/plan_tipoff_gameday.md first, then CLAUDE.md and catalog
Part Q, and pull. Goal: sections 2 to 8 of the plan, the tip-off model refitted on game-day
inputs, measured on 2024-25. First confirm the section 1 pulls finished and parse and match
them into the scratch view. Before launching anything, tell me what the workflow will cost in
agents and time, and whether anything in the plan no longer matches the code.

Shape (keep it under 10 agents): a read-only check of the plan against the code and the pulled
data; a cheaper model builds the starters model, the game-day features and the fits as new
modules with tests; a stronger model reviews the code for leaks before any full run and fixes
what it finds; the fits and scores run one at a time; a stronger model recomputes the ladder
from the row files and reruns one version. The rules in the plan bind every agent.

When it is done, give me the ladder table (every cut, against outcomes, the line at that time
and the closing line), what the starters model scored, which fit design won and by how much,
what the reviews found, and a catalog entry drafted for docs/eda_catalog.md. Then stop. Do not
start the live inputs or the page change, and propose the commit without making it.
