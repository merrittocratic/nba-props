# Plan: the season on autopilot

Written 2026-12-23 for a fresh session. Check each fact against the code and the Mini before
relying on it. The models are built; this plan is operations: what has to be true for the Mini
to run the season without Steve watching it. It is separate from the in-game plan
(`docs/plan_ingame_live.md`), whose step 4 is in flight.

## Where things stand (2026-12-23)

Running on the Mini under launchd: capture and in-game lines, the injuries job, the nightly
refresh (03:15), the daily forecast (04:30), the game-day forecast (`prepare` 05:00, `watch`
every 15 minutes), the site build (06:00, 11:25, hourly 13:25 to 22:25), and `livegame` again
since 2026-12-22. On the laptop: a morning light pull (06:15). Evidence seen from the laptop on
2026-12-23: tables through 2026-12-22, a forecast made that morning, the visit counter live on
the landing and NBA pages. Whether every plist is loaded was not read with `launchctl` from the
laptop; the health check's first run should say.

In flight, not part of this plan: the in-game shadow run (Earnest's hand run on 2026-12-22 was
clean; its plist install and the first night's `--check` are owed), and the NFL page's visit
counter (live when the Mini pulls `boxscore-prophet`).

### Ask Steve first: the shadow run's first night

Before anything else in the session, ask Steve for Earnest's report on the in-game shadow run:
whether `com.merritt.nba-props.ingameshadow.plist` is installed, and the output of

    uv run --group model --group torch python -m nbaprops.ingameshadow --check
    tail -50 data/logs/ingameshadow.log

from the morning after its first full night. If he does not have it yet, carry on with items 1
and 2 and ask again before the session ends. When it arrives, read it against the laptop
figures in `docs/plan_ingame_live.md` ("Build step 4: the Mini"): reads per game, gaps between
reads, seconds per pass, rows by model and kind, the share past minute 42, the share of
`no_pregame` rows, and anything in the log that is not a normal pass. Two things were left
unexplained by the hand run of 2026-12-22 and should be looked at there: 90 seconds of wall
time for `--for 120`, and only 12 snapshots in two hours. Record what the night showed in that
plan, under the same heading. No stored forecast is compared with a box score.

## The five items, in order

### 1. A daily health check (build now)

**Status (2026-12-23): done.** Built and pushed (`57e0e7d`), run by hand on the Mini and its
plist installed there by Steve the same day (he reported the hand run as all good; the output
was not seen from the laptop). It writes `data/health/status.json`; Earnest relays it on a WARN
or FAIL and on Monday morning. Item 2 is also done: the rotation rule (`59d7caa`) and the
game-day row for a returning regular (`0b4c3e1`), catalog F9.

**The gap.** Nothing tells Steve when a job breaks. A failed refresh, a stale forecast or a
site that stopped publishing is found by looking at the page.

**What exists to read (no new logging needed for a first version).**

- `data/tidy_long/refresh_info.json` (`status`, `newest_finished_day`, `fail_reasons`,
  `run_at_utc`).
- `data/site_build/forecast_info.json` (`as_of`, `run_at_utc`, `stale`, `warnings`),
  `last_run.json`, `site_info.json` (`built_utc`, `warnings`), `lines_info.json`.
- `data/gameday_live/gameday_last_run.json`, `prepared.json`, `reports_refresh.json`.
- `data/ingame_shadow/` (`passes.jsonl`, `reads.jsonl`, `state.json`; `ingameshadow --check`).
- `data/manifest.csv` (the capture's newest rows by source), `data/logs/*.log`.
- `launchctl print gui/$(id -u)/<label>` for each label in `deploy/launchd/` (loaded or not,
  last exit code). The laptop cannot run this; it must run on the Mini.
- Odds API credits: `nbaprops.budget`.
- Free disk on the Mini.

**Questions to settle first.**

1. **How it reaches Steve.** Nothing in the repo sends a message today. Options: Earnest
   (the OpenClaw agent already messages Steve) reads a status file each morning and reports
   only on a problem; a status line or page under merrittocracy.org (public, so careful what
   it says); a push service (new account, a secret on the Mini). Recommendation: the job writes
   `data/health/status.json` and a short text; Earnest relays it. No new secret.
2. **Quiet when healthy, or a daily "all good"?** Recommendation: quiet, plus one line on
   Mondays so silence is not mistaken for a dead checker.
3. **Who checks the checker.** The laptop's morning pull could bring `status.json` and the
   storyline skill's freshness step already complains about old tables; say whether that is
   enough.

**Build.** `nbaprops.health` (reads only; exit 0 healthy, 1 with FAIL lines; `--json`), a plist
`deploy/launchd/com.merritt.nba-props.health.plist` (about 06:30 local, after the first site
build, and once in the evening for the game-time jobs), tests with made-up status files, a
README section. Each check has a named rule and a threshold written in one table at the top of
the module (for example: refresh ran in the last 26 hours with status OK; forecast `as_of` is
today; the site was built in the last 3 hours between 13:25 and 22:25; `watch` ran in the last
20 minutes; a capture row in the last 20 minutes; shadow passes on a night with games; disk
above 20 GB free; credits above a floor).

**Expected.** First run finds at least one thing nobody knew (a plist not loaded, or a
warning that has been printing for days). It gates nothing.

### 2. The returning-player rule (measure, then Steve decides)

**The gap.** `nbaprops.upcoming.rotation_table` gives a player a forecast row only if he
played in 3 of his team's last 10 games. A regular back from a long absence gets no forecast
for his first two or three games: on 2026-12-12 Stephen Curry, Evan Mobley and Lauri Markkanen
had none (13 of the 177 players who played that night). It shows on the public page and in the
in-game shadow run (`no_pregame` rows).

**Questions to settle first.**

1. The looser rule. Candidate: also in the rotation if his most recent game was for this team
   and he played in the team's last game. Others: 1 of the last 3; 10 or more starts this
   season. Pick two or three to measure.
2. What the ahead model's forecast is worth for such rows. The frozen ahead model already
   has walk-forward predictions for 2024-25; the measurement is its mean miss and range
   coverage on rows the current rule drops and each candidate rule adds, beside the same
   figures for ordinary rows. No refit, no test season.

**Build.** An EDA script on 2024-25 (`eda/`, with the expectation written before the run), a
catalog entry (Part F or a new one), then, with Steve's choice, the change in `upcoming` with
tests. Check what else reads `in_rotation` (the weekly sheet, `absent`'s expected rotation,
`daily`) so the page and the teammate-out scenarios do not shift unnoticed.

**Expected.** Rows added are a small share (under 3% of player-games), with a larger miss on
minutes than ordinary rows (a returning player's minutes are often limited) and ranges that
are too narrow. If so the page should show them with a note, not hide them.

**Rule.** 2024-25 only. Nothing is chosen on 2025-26 or 2026-27.

### 3. Read the early points trial (after 2026-12-27; a readout, not a build)

`snapshots.early_kind` asked US books for points lines every 2 hours from 48 to 30 hours
before tip, 2026-12-11 to 2026-12-27, free when no line exists. It stops by itself
(`EARLY_UNTIL`). After that date: from the Mini's manifest (needs a full pull, not `--light`),
how many hours before tip the first points line appears, by book and by day of week, and what
the trial cost in credits. A catalog entry (step 2 work). Decision for Steve: keep an early
pull, at what hours, or drop it. No new pull without stating its credit cost first.

### 4. Mini disk housekeeping (needs Steve's rule before any delete)

Raw snapshots grow daily (on the laptop copy on 2026-12-23: `data/mini/raw` 13 GB) and nothing
prunes them. The shadow run adds about 15 MB a game. First: measure on the Mini (free space,
growth per day by folder). Then propose a rule, for example "raw snapshots older than N days
are deleted on the Mini only after a dated archive holding them exists in iCloud
(`scripts/archive-to-icloud.sh` runs on the laptop after a pull)". Deleting data is Steve's
call every time the rule changes; the script must list before it deletes and must never touch
`tidy_long`, the models or the report folders. The health check (item 1) reports free space,
so this can wait until that number says so.

### 5. The confirmed starting five (install, measure, then build)

`nbaprops.startfive` (plist `deploy/launchd/com.merritt.nba-props.startfive.plist`, every 5
minutes, free ESPN requests) is built and not installed. Order: install it on the Mini with
Steve's go-ahead; after two weeks read `startfive --check` (how many minutes before tip the
five is up, how often it is right, how often it changes late); catalog entry; then the
game-day forecast's confirmed-five fit (catalog Part R measured it on 2024-25: minutes 4.341
against 4.463 at the last report) as a fourth moment in `gamedaylive`, and the page label for
it. The two-game first look (2026-12-15) had the five up 24 and 27 minutes before tip.

## How to run it

Not one workflow for all five: they do not start at the same time and three of them stop for
Steve.

- **Items 1 and 2 can be built now and are independent.** Propose one workflow for them
  after their questions are settled: an implementer on a cheaper model and a reviewer on the
  stronger model for each (four agents). Item 2 runs model code; one model run at a time on
  the laptop. State the cost in agents and time and what is expected, and wait for Steve's
  go-ahead.
- **Item 3** is a one-session readout after 2026-12-27 and a full pull. No workflow.
- **Item 4** starts with a measurement on the Mini (Earnest or Steve runs it) and a rule
  from Steve.
- **Item 5** starts with an install on the Mini and a two-week wait.

Rules that bind all of it: nothing on the Mini is changed, installed or deleted without
asking Steve first; no commit or push without stating the command, files and message and
getting a yes; launchd only; no secret in a file; no score on 2025-26 or 2026-27 games;
agents never commit; whole-repo `ruff check`, `ruff format --check` and `pytest -q` before
reporting; expectations written before a run, gating nothing.

## Prompt for the autopilot session

Read docs/plan_autopilot.md first, then CLAUDE.md, and pull. Start by asking me for the in-game
shadow run's first-night check output (the plan says what to ask for and what to do with it).
Settle the questions under items
1 and 2 from the code and tell me what you found and recommend (for item 1 I need to choose how
the health check reaches me). Then propose a workflow for items 1 and 2 with its cost in agents
and time and what you expect, and wait for my go-ahead. Tell me where items 3, 4 and 5 stand
and what each is waiting on. Do not change anything on the Mini, commit or push without asking
me first, and compute no score on 2025-26 or 2026-27 games.
