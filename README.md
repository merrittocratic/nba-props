# nba-props

Daily raw snapshots of NBA player prop lines and prediction-market prices, kept
so a model can be graded against them later. Capture only: nothing is cleaned or
joined here.

## Sources

| Source | What | Cost |
|---|---|---|
| The Odds API | `player_points`, `player_rebounds`, `player_assists`, `player_threes`, `player_points_rebounds_assists`, `player_points_rebounds`; regions `us` and `us_dfs` | `/events` free; each event's odds up to 6 markets x 2 regions = 12 credits |
| Kalshi | series `KXNBAPTS`, `KXNBAREB`, `KXNBAAST`, `KXNBA3PT`, `KXNBAPRA`, `KXNBAPR`, `KXNBAPA`, `KXNBARA` (open markets) plus batch order books | free, no auth |
| Polymarket | Gamma `/events/keyset?tag_slug=nba` pages, plus CLOB `/books` for player-prop markets (points, rebounds, assists, threes) tipping off in the window | free, no auth |

## Snapshots

Each game gets three Odds API snapshots, defined in `src/nbaprops/snapshots.py` and
shared by the live capture and the historical backfill:

| Snapshot | When |
|---|---|
| `open` | the first time prop lines are posted (books post them the evening before) |
| `morning` | 11:00 ET on game day; skipped when tip-off is under two hours later (noon games) |
| `close` | one hour before tip-off |

The capture runs every 15 minutes and looks at games tipping off in the next 30 hours
(`--hours-ahead`). For each game it takes the snapshot that is due, if it isn't already
in the manifest. Weekend afternoon games and the Christmas slate need nothing special:
each game's snapshots follow its own tip-off. An `open` check finds nothing until lines
are posted. It costs 0 credits and isn't saved. Each snapshot costs up to 12 credits, so
a 15-game night costs up to 540.

**Intraday snapshots.** Once a game's `open` is in the manifest, the capture also takes a
points-only snapshot (`player_points`, region `us`, 1 credit) every 2 hours until 2 hours
before tip-off, labeled `pts_t28` .. `pts_t02` by the hours left. They follow how one
book's line and price move together through the day (EDA catalog entry A5). That's about
10 a game, roughly 2,100 credits a month in season. They queue after the full
snapshots in each run, so the daily cap can't starve a `close`.

Kalshi and Polymarket are pulled only on runs that took a `morning` or `close`
snapshot (about 30 MB per pull, mostly Polymarket), not on `open`-only runs.

## Credit guard

Before every Odds API request the run checks:

- a daily cap of **810 credits**: three full snapshots on a 15-game night (540, rounded
  up to 600) plus up to 14 intraday snapshots per game (today's spend is summed from
  `data/manifest.csv` plus each response's `x-requests-last`), and
- a floor of **2,000 remaining credits** on the plan (from `x-requests-remaining`). The
  live in-game capture uses the same floor.

If a request could cross either limit, the run logs it, writes a `skipped` manifest
row and stops calling the Odds API. Kalshi and Polymarket are not capped.

## Output

- `data/raw/<source>/<YYYY-MM-DD>/<UTC timestamp>.json`: response bodies byte for byte.
  Files are opened in exclusive-create mode, so nothing is ever overwritten.
- `data/manifest.csv`: one row per request: `source, fetched_at, status, row_count,
  request_cost, request, path`.

`data/` and `.env` are gitignored.

## Running

The package reads the key from the `ODDS_API_KEY` environment variable only. How it
gets there depends on the machine, same as shadow-leaderboard:

**Laptop (dev):** 1Password. `.env.template` holds only the `op://` reference, so it
is committed; `op run` resolves it into the process at launch.

```sh
uv sync
op run --env-file=.env.template -- uv run python -m nbaprops.capture --dry-run   # free calls only, writes nothing
op run --env-file=.env.template -- uv run python -m nbaprops.capture             # real run
```

**Mac Mini (Earnest):** Keychain. `scripts/with-secrets.sh` reads `ODDS_API_KEY` from the
`autopilot` service (account `ODDS_API_KEY`) and execs the command.

```sh
scripts/with-secrets.sh uv run python -m nbaprops.capture --dry-run
scripts/with-secrets.sh uv run python -m nbaprops.capture
```

## Scheduling

**Mac Mini (launchd):** every 15 minutes (`StartInterval` 900); each run takes only the
snapshots due. If you change the plist, `bootout` and install it again. The LaunchAgent is `deploy/launchd/com.merritt.nba-props.capture.plist`. launchd does
not expand `~` or `$HOME`, so install it from the repo root with the paths filled in:

```sh
mkdir -p data/logs   # launchd won't create the log dir
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.capture.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.capture.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.capture.plist
```

Check it with `launchctl print gui/$(id -u)/com.merritt.nba-props.capture`, run it now
with `launchctl kickstart gui/$(id -u)/com.merritt.nba-props.capture`, and unload it with
`launchctl bootout gui/$(id -u)/com.merritt.nba-props.capture`. Output goes to
`data/logs/capture.log`. A run missed while the Mini sleeps fires on wake. Don't use
cron on the Mini: it needs Full Disk Access and can't reliably reach the Keychain.

**Injury report (launchd):** `deploy/launchd/com.merritt.nba-props.injuries.plist` runs
`python -m nbaprops.injuries` at :10 and :40 of every hour (`StartCalendarInterval`). Each run
makes one free request to ESPN's public injuries page (no key, no Odds API credits) and stores
the body under `data/raw/espn_injuries/` only when the list changed; a check that finds the
same list adds a manifest row with status `200 unchanged` and no file. Not installed yet.
Install it the same way:

```sh
mkdir -p data/logs
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.injuries.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.injuries.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.injuries.plist
```

Check it with `launchctl print gui/$(id -u)/com.merritt.nba-props.injuries`, run it now with
`launchctl kickstart gui/$(id -u)/com.merritt.nba-props.injuries`, unload it with
`launchctl bootout gui/$(id -u)/com.merritt.nba-props.injuries`. Output goes to
`data/logs/injuries.log`. After a pull to the laptop, build the table (one row per stored
list and listed player, with `status_asof` in the module for the list as it stood at a moment):

```sh
uv run python -m nbaprops.injuries --data-dir data/mini --tidy data/tidy_long
```

**Live lineups test (launchd; judged 2026-12-11 and unloaded on the Mini 2026-12-13, see
`docs/plan_ingame_live.md`):** `deploy/launchd/com.merritt.nba-props.livegame.plist` starts
`python -m nbaprops.livegame --for 285` at :00, :05, ... :55 (`StartCalendarInterval`). Each
start reads ESPN's scoreboard once (free, no key) and, while a game is in progress, reads each
game's summary about once a minute, storing it under `data/raw/espn_live/` only when it has
new plays; a game that was followed gets one last fetch when it is final. With no game on it
ends after the one request. It is a test of whether the on-floor lineups can be rebuilt during
a game: expect 200 to 500 MB a game night, run it for a few nights, then judge it and thin or
unload it. Install from the repo root on the Mini:

```sh
mkdir -p data/logs
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.livegame.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.livegame.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.livegame.plist
```

Check it with `launchctl print gui/$(id -u)/com.merritt.nba-props.livegame`, run it now with
`launchctl kickstart gui/$(id -u)/com.merritt.nba-props.livegame`, unload it with
`launchctl bootout gui/$(id -u)/com.merritt.nba-props.livegame`. Output goes to
`data/logs/livegame.log`. To judge the captured games (feed lag, substitution lag, plays that
changed, live lineups against the after-the-game ones), and to replay past games with no fetch:

```sh
uv run python -m nbaprops.livegame --check --data-dir data/mini
uv run python -m nbaprops.livegame --replay --tidy-dir data/tidy_long
```

**Starting-five probe (launchd; built 2026-12-16, a measurement):**
`deploy/launchd/com.merritt.nba-props.startfive.plist` starts
`python -m nbaprops.startfive --for 285` at :00, :05, ... :55. Each start reads ESPN's
scoreboard once (free, no key) and, for each game within 100 minutes of its scheduled tip,
reads each team's game roster about every 2 minutes, storing it under
`data/raw/espn_startfive/` only when its players or starters changed (one line per change in
`log.jsonl` there). A followed game that has started gets one read of its box score's
starters. With no game near its tip it ends after the one request. About 100 requests a game,
a second apart; a few small files per team per game. It answers when ESPN posts the five and
how often it is right or changes (first look, 2026-12-15, two games: 24 and 27 minutes before
tip, right for all four teams, one changed 14 minutes before tip). Install from the repo root
on the Mini:

```sh
mkdir -p data/logs
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.startfive.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.startfive.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.startfive.plist
```

Check, run now and unload as for the other jobs (label `com.merritt.nba-props.startfive`).
Output goes to `data/logs/startfive.log`. Read the result (no fetch) on the Mini, or on the
laptop after `scripts/pull-from-mini.sh`:

```sh
uv run python -m nbaprops.startfive --check                       # Mini
uv run python -m nbaprops.startfive --check --data-dir data/mini  # laptop
```

**Live in-game (launchd):** `deploy/launchd/com.merritt.nba-props.live.plist` runs
`python -m nbaprops.live` at :00, :05, ... :55 (`StartCalendarInterval`). Each run lists
games that tipped off in the last 4 hours (free) and takes one `player_points` snapshot
(region `us`, 1 credit) per game in progress, labeled `inplay_MMM` like the historical
in-game backfill. It follows a game to minute 210, or until two checks in a row past minute
90 find no lines. Empty snapshots are saved, since the stop rule reads them from the
manifest; listings with no game on are not, so idle hours leave nothing. Spend goes under
`odds_api_live`, with its own daily cap of 800 (about 30 credits a game, roughly 6K a month
in season), apart from the pregame capture's 810. Install it the same way:

```sh
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.live.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.live.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.live.plist
```

Output goes to `data/logs/live.log`. Check, test-fire and unload it with `launchctl print`,
`kickstart` and `bootout` on `gui/$(id -u)/com.merritt.nba-props.live`.

Prefer the Mac Mini over the laptop: Keychain needs no unlocked 1Password session, and
`data/manifest.csv` accumulates there, which the daily credit cap reads.

**Week-ahead sheet (launchd, not installed, superseded):** the daily forecast below
(`com.merritt.nba-props.daily.plist`, 2026-12-11) replaces this job in purpose; do not install
both. The file is kept for reference. `deploy/launchd/com.merritt.nba-props.weeksheet.plist`
would run `python -m nbaprops.weeksheet` nightly at 04:30 (`StartCalendarInterval`), writing
`data/tidy_long/weeksheet.parquet` and `eda/figures/weeksheet.html`. It is **not installed**, and as
committed it stops on purpose: it passes no as-of option, so the as-of day is today (inside the
closed test seasons), and the run prints STOP and exits 2 before building anything. Do not install
it until Steve has given the test-season go-ahead and a nightly refresh of `data/tidy_long`
(box scores and `features_wide.parquet`) runs before 04:30. Then the install is the same as the
others, from the repo root:

```sh
mkdir -p data/logs
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.weeksheet.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.weeksheet.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.weeksheet.plist
```

Check it with `launchctl print gui/$(id -u)/com.merritt.nba-props.weeksheet`, run it now with
`launchctl kickstart gui/$(id -u)/com.merritt.nba-props.weeksheet`, and unload it with
`launchctl bootout gui/$(id -u)/com.merritt.nba-props.weeksheet`. Output goes to
`data/logs/weeksheet.log`.

**Nightly data refresh (launchd, not installed yet):**
`deploy/launchd/com.merritt.nba-props.refresh.plist` runs `python -m nbaprops.refresh` at 03:15
local time (`StartCalendarInterval`). It brings `data/tidy_long` up to last night's games so the
04:30 forecast reads current rows. Game days are US Eastern whatever the Mini's zone; 03:15 is
after the last West Coast game ends (about 01:30 Eastern at the latest). Each run:

- looks at the days from a week before the newest game in `games.parquet` through yesterday
  (Eastern), fetches from ESPN (free, no key, no Odds API credit, one request at a time with a
  1-second pause) the scoreboard of any day not stored or with a game not over, and the summary
  of each finished game not in the tables. Postponed, cancelled and unfinished games are never
  recorded. Fetches are stored under `data/raw/espn/` with manifest rows, like
  `nbaprops.outcomes`;
- appends the new games to `games`, `box_scores`, `plays` and `stints` (old rows are kept as they
  are), rebuilds `features_wide.parquet` in full (about a minute), and rebuilds `injuries.parquet`
  when the stored injury lists changed;
- writes every table to a temp file and renames it only when all are built and checked, so a
  crash leaves the old files and a reader never sees half a file; a run that finds nothing new
  writes nothing and makes no request;
- prints a check block (latest game day per table, rows added, finished games still missing,
  922 features and an unchanged dictionary, duplicate keys, how many cells of old feature rows
  changed, timings) and saves it to `data/tidy_long/refresh_info.json`. It exits 1 with lines
  starting `FAIL` on a data problem (the newest finished day not in every table, a finished game
  without a box score, a failed request, duplicates, a feature count other than 922 or a changed
  dictionary; the last three stop the write).

By hand: `uv run python -m nbaprops.refresh --dry-run` lists what would be fetched and rebuilt
(no request, nothing written), `--check` prints the check block only, `--full` rebuilds the four
tidy tables from every stored summary (140 s on the laptop).

Memory: on the laptop a nightly run peaked at 11.2 GB (the feature build) and `--full` at
14.1 GB. Check the Mini's memory before installing; with 16 GB it fits but with little to spare
if other heavy jobs run at the same time.

One-time setup on the Mini, before the first run (nothing here has been done):

1. The ESPN files that exist only on the laptop: the 2018-19 to 2022-23 seasons (fetched
   2026-11-30, 2.5 GB) and 2026-10-30 to 2026-12-03 (fetched 2026-11-15 and 2026-12-04, 117 MB),
   all under the laptop's `data/raw/espn/` (2.6 GB, 8,554 files) with their rows in the laptop's
   `data/manifest.csv` (39 MB; the job reads only its `espn` rows). They go outside the repo on
   the Mini, in `~/nba-props-history`, so `pull-from-mini.sh` does not copy them back and git
   never sees them. From the laptop's repo root:

   ```sh
   ssh merrittocracyclaw@Stephens-mac-mini.local 'mkdir -p ~/nba-props-history/raw'
   rsync -a --partial --stats data/raw/espn \
       merrittocracyclaw@Stephens-mac-mini.local:nba-props-history/raw/
   rsync -a data/manifest.csv \
       merrittocracyclaw@Stephens-mac-mini.local:nba-props-history/manifest.csv
   ```

2. `game_lines.parquet` in the Mini's `data/tidy_long/` (3.2 MB; on the laptop it is a link to
   `data/tidy_mini/game_lines.parquet`). Without it the game market group is not built and the
   check fails on the feature count. It is not refreshed nightly (its new rows would need the
   Odds API backfill); the ahead model does not use that group. The refresh never replaces a
   link, so copy the file itself:

   ```sh
   ssh merrittocracyclaw@Stephens-mac-mini.local 'mkdir -p ~/nba-props/data/tidy_long ~/nba-props/data/logs'
   rsync -aL data/tidy_mini/game_lines.parquet \
       merrittocracyclaw@Stephens-mac-mini.local:nba-props/data/tidy_long/game_lines.parquet
   ```

3. A first full build on the Mini, by hand from the repo root (140 s and 14.1 GB on the laptop,
   plus about 1 second per ESPN request for the days missing since the newest stored game):

   ```sh
   uv run python -m nbaprops.refresh --data-dir data --data-dir ~/nba-props-history --full
   ```

   Its check block should read 922 features and OK. (Copying the laptop's
   `features_wide_dictionary.parquet` first makes the build also check the dictionary against the
   laptop's.) The forecast jobs need more in `data/tidy_long` that this job does not make
   (`kept_features_ahead_*.txt`, `walkforward_ahead*.parquet`, `tuned_settings_ahead.json`) and
   the `model` dependency group; the refresh itself needs only the base dependencies.

Then install it from the repo root on the Mini, the same way as the others:

```sh
mkdir -p data/logs
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.refresh.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.refresh.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.refresh.plist
```

Check it with `launchctl print gui/$(id -u)/com.merritt.nba-props.refresh`, run it now with
`launchctl kickstart gui/$(id -u)/com.merritt.nba-props.refresh`, and unload it with
`launchctl bootout gui/$(id -u)/com.merritt.nba-props.refresh`. Output goes to
`data/logs/refresh.log`; `uv run python -m nbaprops.refresh --check --data-dir data --data-dir
~/nba-props-history` reads the state at any time. Note that `pull-from-mini.sh` mirrors the
Mini's `data/`, so after this job runs it also pulls the Mini's `data/tidy_long` (about 0.7 GB,
most of it rewritten nightly) into the laptop's `data/mini/tidy_long`.

**Daily forecast (launchd, not installed yet):** `deploy/launchd/com.merritt.nba-props.daily.plist`
runs `python -m nbaprops.daily` at 04:30 local time (`StartCalendarInterval`), after the 03:15
refresh. It replaces the week-ahead sheet's plist above in purpose. Each run:

- checks that `data/tidy_long` is current: the newest game day in `games.parquet` and
  `features_wide.parquet` against the ESPN scoreboards the refresh stored under `data/` (and
  `refresh_info.json`). If a finished game day is missing, or a day before today cannot be
  confirmed, it prints `FAIL` lines, writes only `data/site_build/last_run.json` and exits 1
  (`--allow-stale` runs anyway and labels the output). It exits 3 while the refresh holds the
  tidy dir's lock;
- builds the ahead model's forecast for every rotation player in the scheduled games of the next
  seven days (`nbaprops.weeksheet.build_sheet`: the schedule from ESPN's public scoreboard, 7 free
  requests; the frozen ahead configuration refitted on every game before today, including
  2025-26 and 2026-27 to date; ranges, chances, flags, role scenarios; `--reasons` adds the
  reasons, five more fits). It passes the test-season guard on purpose (2026-12-11 decision);
- applies the ESPN injury list as the reader page mockup does (built read only from
  `data/raw/espn_injuries`, so it is the 30-minute job's latest list): each player's own entry,
  the teammate-out scenario for teammates of a listed-out player (one more model fit), and the
  two-part shift of `nbaprops.absent.adjust_shift` on every published range. A list last
  confirmed more than 6 hours before the run is still applied and labelled stale;
- writes, each file atomically, `data/site_build/forecast.parquet`, `forecast.json` (one row per
  player and game; every column is listed in the module docstring) and `forecast_info.json`
  (data-through day, the freshness check, what the model was fitted on, counts by day, the
  injury list's time and age, timings and peak memory per stage, warnings), and keeps the first
  forecast of each as-of day in `data/site_build/archive/` (never replaced or deleted).

By hand from the repo root: `uv run --group model python -m nbaprops.daily --tidy-dir
data/tidy_long --injuries-dir data` (add `--as-of DATE`, `--days N`, `--reasons`,
`--allow-stale`). Only the `model` dependency group is needed (no `torch`, no `databricks`).

One-time setup on the Mini, beyond the refresh's (nothing here has been done):

1. The dependency group: `uv sync --group model` (scikit-learn, shap, scipy) in the repo.
2. The frozen model files, which exist only on the laptop's `data/tidy_long` and are not made by
   any job on the Mini (25 MB in all): the ahead model's kept lists
   `kept_features_ahead_{minutes,rate_pts,rate_reb,rate_ast,rate_fg3m}.txt` (24 KB), the tip-off
   kept lists `kept_features_{minutes,rate_pts,rate_reb,rate_ast,rate_fg3m}.txt` (24 KB; the
   teammate-out scenario reads them), `tuned_settings_ahead.json` (12 KB),
   `walkforward_ahead_tuned.parquet` (13 MB; the ranges' out-of-sample rows) and
   `walkforward_ahead.parquet` (13 MB; used only if the tuned file is missing). From the laptop's
   repo root:

   ```sh
   cd data/tidy_long && rsync -a \
       kept_features_ahead_minutes.txt kept_features_ahead_rate_pts.txt \
       kept_features_ahead_rate_reb.txt kept_features_ahead_rate_ast.txt \
       kept_features_ahead_rate_fg3m.txt kept_features_minutes.txt kept_features_rate_pts.txt \
       kept_features_rate_reb.txt kept_features_rate_ast.txt kept_features_rate_fg3m.txt \
       tuned_settings_ahead.json walkforward_ahead_tuned.parquet walkforward_ahead.parquet \
       merrittocracyclaw@Stephens-mac-mini.local:nba-props/data/tidy_long/ && cd ../..
   ```

3. The injuries job (`com.merritt.nba-props.injuries.plist`) running, so `data/raw/espn_injuries`
   holds a current list; without it the forecast says "no injury list applied" and shifts
   nothing.

Memory and time: on the laptop, as-of 2026-12-11 (44 games, 1,154 rows), about 13 minutes and
a peak of 10.7 GB resident (module docstring, "Observed" and "Review"). With 16 GB on the Mini that fits
beside capture and live, but not beside the refresh (11.2 GB): the 03:15 refresh is long done by
04:30, and the two share a lock so they never overlap. Install from the repo root on the Mini,
the same way as the others:

```sh
mkdir -p data/logs
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.daily.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.daily.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.daily.plist
```

Check it with `launchctl print gui/$(id -u)/com.merritt.nba-props.daily`, run it now with
`launchctl kickstart gui/$(id -u)/com.merritt.nba-props.daily`, and unload it with
`launchctl bootout gui/$(id -u)/com.merritt.nba-props.daily`. Output goes to
`data/logs/daily.log`; `data/site_build/last_run.json` says OK or FAIL with the reasons.

**Public pages (launchd, not installed yet):** `deploy/launchd/com.merritt.nba-props.site.plist`
runs `python -m nbaprops.sitepage --build-dir data/site_build --data-dir data` at 06:00, 11:25 and hourly from 13:25 to 22:25
local time (the times assume the Mini's clock is Eastern: after the 04:30 daily forecast, and
after the capture job's 11:00 Eastern morning snapshot). Each run:

- reads the sportsbooks' prop lines for games not yet played (`nbaprops.sitelines`) from the raw
  snapshots the capture job already stored under `data/raw/odds_api`, the last three days of them
  only. No request is made and no Odds API credit is spent. Per game, player and stat: the
  average line, the count of sportsbooks, the friendliest posted line and price on each side
  (a price-shopping aid, catalog Part P), and the opening line. Fantasy apps are left out. It
  writes `data/site_build/lines.parquet`, `lines.json` (no book names) and `lines_info.json`;
- fills the two templates in `site/` from `data/site_build/forecast.parquet` and `lines.json` and
  writes `data/site_build/public/index.html` (the brand landing page) and
  `data/site_build/public/nba/index.html` (the ranges page: one game at a time, picked by day and
  game), plus `data/site_build/site_info.json` (counts, page size, warnings).

After each good build the plist publishes. Publishing is `nbaprops.sitepublish`
(or `--publish-repo DIR` on the sitepage command, which runs it after a good build): it copies
`index.html` and `nba/index.html` into a clone of the site repo
(`merrittocratic/merrittocratic.github.io`, served at merrittocracy.org), commits and pushes with
the git access the Mini already has. It touches no other file there (`CNAME` stays), stops when
the clone has uncommitted changes, and makes no commit when only the build time changed. It shares
the clone with boxscore-prophet's NFL publisher (`scripts/site_publish.sh` there, `nfl/index.html`);
both hold the lock folder `~/merrittocratic.github.io.publish.lock` while they work, and a failed
copy or commit puts this publisher's pages back so the clone is never left dirty. One-time
setup on the Mini: clone the site repo (for example to `~/merrittocratic.github.io`) the same way
the other repos are cloned (the plist expects that path), and make sure the Mini's GitHub token
can write to the site repo. First published by hand from the Mini on 2026-12-12. Base dependencies only. By hand: `uv run python -m nbaprops.sitepage --build-dir data/site_build --data-dir data`
(on the laptop `--data-dir data/mini`; `--now 2026-12-11T22:30:00+00:00` builds as if at that
time). To look at the result: `python3 -m http.server --directory data/site_build/public 8765`
and open `http://127.0.0.1:8765/nba/`.

**GitHub Actions:** `.github/workflows/capture.yml` runs on manual dispatch only
(dry run by default). It reads the key from the repository secret `ODDS_API_KEY`
and uploads `data/` as a 90-day artifact. To schedule it, uncomment the `schedule`
lines. Each runner starts with an empty `data/`, so there the daily cap only applies
within a single run, and snapshots already taken on the Mini are fetched again.

## Historical backfill

`python -m nbaprops.backfill` pulls the same three snapshots for past games from the
Odds API historical endpoints, newest day first, back to 2023-05-03 (the first day with
historical props). Costs:

- each day's event listing: 1 credit
- finding `open`: a binary search on a 15-minute grid with a cheap probe
  (`player_points`, region `us`), 10 credits when lines exist, 0 when not, about 40 per game
- each full snapshot: up to 10 x 6 markets x 2 regions = 120 credits

That's about 400 credits per game, roughly 1.6M for the ~4,000 games since May 2023.
Spend goes under the manifest source `odds_api_hist`, so it never counts against the live
daily cap. It has its own cap, `--daily-cap` (default 500,000 per UTC day), and stops
before the plan drops below `--floor` (default 50,000), which leaves room for the live
capture. It's resumable: snapshots already in the manifest are skipped, so rerun the same
command after a stop. A test day (11 games, 33 snapshots) took about a minute and 1.7 MB,
so the whole backfill is roughly 6 hours and 600 MB under `data/raw/odds_api_hist/`.

```sh
scripts/with-secrets.sh uv run python -m nbaprops.backfill --dry-run   # listings only, 1 credit/day
caffeinate -i scripts/with-secrets.sh uv run python -m nbaprops.backfill \
    >> data/logs/backfill.log 2>&1
```

Use `--start`/`--end` (YYYY-MM-DD) to limit the range. DFS lines (`us_dfs`) appear only
from about the 2024-25 season. The daily cap is this repo's own guard, not an API limit;
raise it with `--daily-cap` when the whole backfill must finish sooner.

`--markets`, `--regions` and `--source` pull other markets at the same three times, each
source with its own resume state and cap. `--alternates` is the shortcut for the
alternate-line ladders (`player_{points,rebounds,assists,threes}_alternate`, region `us`,
source `odds_api_alt_hist`), which start on 2023-12-08 (1-2 books that month, 5-6 from
January 2024). Most books post ladder Over prices only (FanDuel has both sides) and post
them after the main lines, so `open` is often empty. A test day (2025-01-15, 11 games)
cost 1,761 credits, so every game since December 2023 is ~615K.

```sh
caffeinate -i op run --env-file=.env.template -- uv run python -m nbaprops.backfill \
    --alternates >> data/logs/alt.log 2>&1
```

## Intraday backfill

`python -m nbaprops.intraday` pulls the intraday snapshots (see Snapshots) for past games:
`player_points`, region `us`, every 2 hours from 30 hours before tip-off to 2 hours before,
labeled `pts_t28` .. `pts_t02` like the live capture. Each slot is fetched 5 minutes after
it opens, as the 15-minute capture would. Snapshots with no lines (props not posted yet)
and the 404 before an event is listed cost nothing and aren't saved. Each snapshot with
lines costs 10 credits, about 10 a game.

Spend goes under the manifest source `odds_api_intraday_hist`, with its own `--daily-cap`
(default 1,000,000) and the same `--floor` (50,000). Six games run at once (`--workers`).
It's resumable. A test day (2025-01-15, 11 games) saved 104 snapshots for 1,041 credits in
32 seconds and 1.1 MB, so all ~4,080 games since May 2023 are roughly 3.5 hours, 390K
credits and 400 MB. Run it while the 5M plan lasts (through 2026-11-25).

```sh
caffeinate -i op run --env-file=.env.template -- uv run python -m nbaprops.intraday \
    >> data/logs/intraday.log 2>&1
```

The full run (finished 2026-11-02) saved 41,136 snapshots for 4,094 games: ~413K credits,
722 MB.

`--near-tip` fills the last 2 hours, which the 2-hourly slots leave to `close`: every 15
minutes from 2 hours to 15 minutes before tip-off, labeled `pts_m120` .. `pts_m015` by
minutes left. That's when injury and lineup news lands. It goes under its own source,
`odds_api_neartip_hist`, and costs about 80 credits a game (~330K for every game since
May 2023).

```sh
caffeinate -i op run --env-file=.env.template -- uv run python -m nbaprops.intraday \
    --near-tip >> data/logs/neartip.log 2>&1
```

`--near-tip --other-markets` takes the same eight slots for the five non-points markets
(rebounds, assists, threes, points+rebounds, points+rebounds+assists) in one request per
slot, labeled `oth_m120` .. `oth_m015`, under the source `odds_api_neartip_oth_hist`. A
test day (2025-01-15, 11 games) saved all 88 snapshots for 4,401 credits and 4.4 MB: 50
credits a snapshot, 400 a game, so about 1.66M credits and 1.7 GB for every game since
May 2023. That is over the default daily cap, so raise it:

```sh
caffeinate -i op run --env-file=.env.template -- uv run python -m nbaprops.intraday \
    --near-tip --other-markets --daily-cap 1700000 >> data/logs/neartip_oth.log 2>&1
```

The live capture takes no near-tip snapshots (its last pregame snapshot is `close`, one
hour before tip-off), so both near-tip sets are history only.

## In-game backfill

`python -m nbaprops.inplay` pulls historical in-game `player_points` lines (region `us`):
a snapshot every 5 minutes from tip-off, labeled `inplay_000`, `inplay_005`, ... by minutes
after tip. It stops when lines are gone twice in a row after minute 90, or at minute 210.
Snapshots with no lines, and the 404 the API returns once a game has left the feed, cost
nothing and aren't saved. Each snapshot with lines costs 10 credits, about 300 per game.

Spend goes under the manifest source `odds_api_inplay`, with its own `--daily-cap`
(default 2,000,000) and the same `--floor` (50,000). Six games run at once (`--workers`).
It's resumable, like the backfill. A test day (11 games) took 37 seconds and 3.1 MB, so
all ~4,000 games since May 2023 are roughly 4 hours, 1.2M credits and 1.1 GB. Live books
re-price during games and drop out late, and some late lines are stale (still posted after
the player has passed them), so check snapshot times against play-by-play before using them.

```sh
op run --env-file=.env.template -- uv run python -m nbaprops.inplay --dry-run   # listings only
caffeinate -i op run --env-file=.env.template -- uv run python -m nbaprops.inplay \
    --data-dir data/inplay >> data/inplay/inplay.log 2>&1
```

The laptop run writes to `data/inplay/`, not `data/mini/`, because each pull from the Mini
replaces `data/mini/manifest.csv`.

## Game-lines backfill

`python -m nbaprops.gamelines` pulls historical moneyline, spread and total (`h2h`,
`spreads`, `totals`, region `us`) for pace, game-script and blowout features. One
historical `/odds` call returns every game on the board at that moment, so each day takes
a few slate-wide snapshots: `morning` (11:00 ET) and a `close` one hour before each
distinct tip-off time. Each costs 30 credits, plus 1 for the day's listing. A test day
(11 games, 8 snapshots) cost 241 credits, so the whole range since May 2023 is roughly
150-220K. Spend goes under `odds_api_gamelines` (default cap 200,000 a day, floor 50,000),
and it's resumable.

```sh
caffeinate -i op run --env-file=.env.template -- uv run python -m nbaprops.gamelines \
    --data-dir data/gamelines >> data/gamelines/gamelines.log 2>&1
```

ESPN summaries carry DraftKings spread and total in `pickcenter`, but only from 2025-26 on,
so this backfill is the source for earlier seasons.

## Outcomes (actual results)

`python -m nbaprops.outcomes` pulls ESPN's public site API: no key, plain requests, a
0.3 s pause between calls. It fetches one scoreboard per US date, then the game summary
(box score plus play-by-play with UTC `wallclock` times) for each final game, back to
2023-05-03 by default, newest first. Raw responses go to `data/raw/espn/`, about 380 KB
per game, so ~1.5 GB for every game since May 2023. It's resumable, like the backfill.

ESPN's API is unofficial and could change. Two cautions:
- In historical summaries, `injuries` is today's injury list, not the game's. Never
  use it as a feature (it leaks).
- `reason` is filled in for players who played too. Only DNP rows keep it.

## Tidy tables

`python -m nbaprops.tidy` rebuilds parquet tables in `data/tidy/` from the raw files
(about half a second for a two-day sample):

| Table | One row per |
|---|---|
| `games` | ESPN game: tip-off, season, final score |
| `box_scores` | player per game, including DNPs |
| `prop_lines` | snapshot x book x market x player x line, over and under prices side by side |
| `prop_outcomes` | `prop_lines` plus the actual stat, `margin` (actual - line), `result` |
| `game_lines` | slate snapshot x game x book: home spread and prices, total and over/under prices, moneylines, `minutes_before_tip`, `espn_game_id` |

`--data-dir` can be repeated to combine data dirs, e.g.
`--data-dir data/mini --data-dir data/gamelines --out-dir data/tidy_mini`. A slate snapshot
is one game's close and an earlier look at the others, so pick each game's close by
`minutes_before_tip`, not by `kind`.

Joins:
- Odds API events match ESPN games by teams and tip-off within 6 hours (ESPN lists
  scheduled tip-off, the Odds API the actual).
- Players match within that game's box score. Books spell names inconsistently
  ("Irving, Kyrie", "Grant Jerami", "D. Jones Jr.", "Nicolas Claxton", "Danilo
  Galinari"), so `match_name` tries strict rules first and accepts only a unique
  candidate. The rule used is kept in `match_method`.
- `player_status`: `played`, `dnp` (listed, didn't play) or `absent` (not in the box
  score: inactive). DNP and absent lines are `void`, as books grade them.

The run prints a match report (events and players matched, rules used, the most common
absent players) for a quick check after each rebuild. On a two-day sample, 100% of
events and 95.5% of lines matched. The rest were absent players, and box-score points
matched final scores in all 19 games.

## Play-by-play table

`python -m nbaprops.plays` turns the play-by-play inside each ESPN game summary into
`plays.parquet`: one row per play, in game order. It is separate from `nbaprops.tidy`
so it can be rebuilt (about 30 seconds) without re-reading the prop lines.

```sh
uv run python -m nbaprops.plays --data-dir data/mini --data-dir data --out-dir data/tidy_mini
```

| Columns | What they hold |
|---|---|
| `period`, `clock_seconds`, `game_seconds`, `wallclock` | When: time left in the period, game time played, and the UTC time the play happened (lines up with odds snapshots) |
| `category`, `type`, `text` | What: one of 12 categories (shot, free_throw, rebound, turnover, foul, substitution, ...), ESPN's own label, and the description |
| `team`, `home`, `player_id`, `assist_id`, `block_id`, `steal_id`, `sub_out_id` | Who: ESPN athlete ids, which join to `box_scores.espn_player_id`. `player_id` is the shooter, rebounder, fouler, player who lost the ball, or player coming in |
| `made`, `points_attempted`, `x`, `y`, `shot_distance`, `text_distance` | Shots: every shot has a court location. `x` runs 0 to 50 feet across the court, `y` is feet out from the basket; the basket is at (25, 0) |
| `home_score`, `away_score`, `score_value` | Score after the play |

Built 2026-11-29: 2,132,048 plays from all 4,473 games (794,645 shots). The run prints a
check of each player's totals rebuilt from the plays against his box score: every stat
is exact in at least 99.3% of player-games, and the last play carries the final score
in 99.3% of games.

Things to know:
- Rows are ordered by period, then clock, then ESPN's sequence number. The sequence
  number alone is wrong: late corrections are numbered after "End of Game".
- From 2025-26 a missed end-of-period heave counts as a team attempt, not the
  shooter's. The plays still show the shooter; the check leaves those rows out.
- The score on a row that is not a scoring play can be one basket stale (about 0.1% of
  rows). Add up `score_value` by team for a running score.

### Who is on the floor

The same run writes `stints.parquet`: one row per stretch of a game with the same ten
players (a new stint starts at every substitution and every period). `plays.stint`
joins a play to its stint.

| Columns | What they hold |
|---|---|
| `espn_game_id`, `stint`, `period` | Which stint; numbered in game order |
| `start_seconds`, `end_seconds`, `seconds` | Game time played at the start and end, and the length |
| `home_players`, `away_players` | The five ESPN athlete ids on the floor for each team |
| `home_points`, `away_points` | Points each team scored in the stint |
| `guessed` | True where a period's starting five could not be read off the plays |

How the five are worked out is in `nbaprops.lineups`: the first period starts with the
box score's starters, later periods with whoever appears before checking in, and
substitutions update the five from there.

Built 2026-11-29: 139,616 stints, about 31 a game, median length 72 seconds. Both teams
have exactly five players in every stint. Seconds on the floor are within one minute of
box-score minutes for 99.6% of 98,680 player-games (average miss 0.25 minutes; ESPN's
box score rounds to whole minutes). Only 61 stints needed a guess. The 142 player-games
that miss by more than a minute sit in 46 games, the All-Star game among them.

## Stat model (the main model)

Predicts what a player does: minutes, points, rebounds, assists, threes, and the combined
totals. No player-prop line goes in. Two steps:

```sh
uv run --group model python -m nbaprops.wide --tidy-dir data/tidy_long
uv run --group model python -m nbaprops.statmodel --tidy-dir data/tidy_long
```

The first takes about 15 seconds; the second is quicker with `--skip-groups`.

`data/tidy_long/` holds nine seasons. The prop lines only go back to May 2023, but the
stat model needs no prop line, so on 2026-11-30 box scores and play-by-play for 2018-19
through 2022-23 were pulled from ESPN into the laptop's `data/` (no Odds API credits):

```sh
uv run python -m nbaprops.outcomes --start 2018-09-25 --end 2023-05-02 --data-dir data
uv run python -m nbaprops.plays --data-dir data/mini --data-dir data --out-dir data/tidy_long
```

`games.parquet` and `box_scores.parquet` in that folder come from
`nbaprops.tidy.load_box_scores` over the same two data dirs; the prop and game-line
tables are links to `data/tidy_mini/`. Game total and spread are blank before May 2023.

`nbaprops.wide` writes `features_wide.parquet`: 222,030 player-games (every regular-season
and postseason game played since October 2018) and 922 features in 12 groups. Every feature
is listed with its meaning in [docs/feature_dictionary.md](docs/feature_dictionary.md),
which the build regenerates.

| Group | Features | What it holds |
|---|---|---|
| form | 244 | His box-score stats averaged over his previous 3, 5, 10 and 20 games, the season and his career, recency-weighted averages at half-lives of 2, 5, 10 and 20 games, plus spread, peaks and trends |
| rates | 126 | Per-36-minute rates and shooting efficiency, including recency-weighted rates at half-lives of 5 and 15 games |
| role | 21 | Starting, rest, games in the last week, games missed, his tier (star, regular, mid-level, bench) and whether his minutes have just jumped |
| shots | 39 | Where his shots come from (rim, short, mid, corner three, above-the-break three), from the plays table; his self-created share and shot quality |
| on floor | 56 | His share of the team's shots, rebounds and assists while on the floor, from the stints table; rebound chances |
| team | 148 | His team's scoring, pace, ratings and shot mix |
| opponent | 148 | The same for tonight's opponent, including what it allows |
| availability | 22 | Rotation players out tonight, whether he starts, the top playmaker out, and whether tonight's five is the same as the last game's (the last two are late features) |
| teammates out | 58 | What he has done before without the teammates who are out tonight: on/off changes and whole games they missed (`nbaprops.pairs`), and his place in the scoring order tonight |
| context | 7 | Home, postseason, rest for both teams |
| game market | 6 | Closing game total and spread (not a player prop) |
| game flow | 47 | Added 2026-12-02 (catalog Part D): expected pace, garbage time, foul trouble, scoring by quarter, and lineup stability (`nbaprops.gamefeatures`) |

All groups use earlier games only, except availability, teammates out and game market,
which are known shortly before tip-off. Who is out is read from the pre-game dressed list, so a coach's decision not to play counts as available (leak fix, 2026-12-02). A test alters a
game and checks that its own features do not change.

The scores below are from the 707-feature table, before the teammates out group and the
half-life features (catalog B11; not yet run through a model) were added. With the
teammates out group, on the 2024-25 validation season only (test seasons not rescored), the
boosted model's minutes miss went from 4.37 to 4.34 and points from 4.42 to 4.41;
leaving the new group out costs 0.8% on minutes and 0.2% on points.
`python -m nbaprops.statmodel --validation-only` stops before the test seasons, and
`python -m nbaprops.importance` writes permutation importances for every feature
(charts: `eda/20_feature_importance.py`).

`nbaprops.statmodel` trains four model families side by side, split by time: train on
2018-19 through 2023-24 (160,915 player-games), compare on 2024-25, then refit the best
family for each stat on both and score once on 2025-26 onward.

Result (2026-11-30, nine seasons; before the 2026-12-02 leak fixes, current table below).
Average miss on the validation season:

| | Minutes | Points | Rebounds | Assists | Threes |
|---|---|---|---|---|---|
| 10-game average | 5.28 | 4.73 | 1.97 | 1.37 | 0.91 |
| Ridge regression | 4.56 | 4.44 | 1.86 | 1.30 | 0.89 |
| Boosted trees | 4.37 | 4.42 | 1.84 | 1.29 | 0.88 |
| Minutes x rate (boosted) | 4.37 | 4.41 | 1.84 | 1.29 | 0.88 |

Caveat: the test-season figures in this section were produced before the 2026-12-02 leak
fixes, with three of the four leaks in the code. They are optimistic and have not been
re-run; the test seasons were not scored on 2026-12-02.

Against the closing prop line, on the 17,500 to 20,000 test player-games that had one.
The model's prediction is first turned into its own half-point line, so the comparison
is like for like:

| Average miss, test seasons | Points | Rebounds | Assists | Threes | Pts+Reb | Pts+Reb+Ast |
|---|---|---|---|---|---|---|
| Closing line | 4.84 | 1.99 | 1.54 | 1.13 | 5.74 | 6.10 |
| Stat model, every feature | 4.91 | 2.00 | 1.55 | 1.13 | 5.83 | 6.21 |
| Stat model, earlier games only | 4.99 | 2.02 | 1.57 | 1.13 | 5.95 | 6.36 |

- With every feature the model is 1.3% behind the line on points, 0.9% on rebounds, 1.1%
  on assists, level on threes, and 1.6-1.8% on the combined totals. The 10-input model
  in `nbaprops.negbin` was 5% behind on points.
- How points got from 3.5% behind to 1.3%: five extra seasons of training data (3.5% to
  2.8%), then a better range shape (2.8% to 1.3%; see Ranges below). The extra data
  helped ridge regression most (points miss 4.59 to 4.44 on validation), so the families
  are now close: boosted trees lead ridge by under 1% on points, rebounds and assists.
- About 1.7 points of the gap is information from the hour before tip-off. Without the
  availability and game market groups the model is 3.0% behind on points.
- Leaving one group out at a time, only availability moves the score much (minutes 9%
  worse without it, the stats 1-2.4%). Form and role matter a little (under 1%). Shots,
  on floor, team and opponent each change the score by about 0.1% or less, except that
  removing opponent makes threes 0.7% better.
- Ranges: three shapes are compared for each stat on validation (fitted on its first
  half, scored on its second by log loss) and the winner is refitted on all of it:
  negative binomial, skew-normal (location, width and skew depend on the predicted stat
  and predicted minutes), and "similar predictions" (no assumed shape: the results of the
  1,500 validation player-games with the closest prediction). Skew-normal won for
  points, rebounds and both combined totals, negative binomial for assists, similar
  predictions for threes. On test, 9.1-10.5% of results fall below each range's 10%
  point and 80-81% land inside the 80% range. The single negative binomial used at first
  leaned low for points (13.2% below its 10% point), which put the half-point line too
  low and cost 1.5 points of the gap to the closing line.
- Older play-by-play has gaps: in 2018-19 and 2019-20 about 1.5% of stints do not show
  five a side, because ESPN logs who left the floor but not who came on.

Predictions for the test seasons are saved to `statmodel_predictions.parquet` (decimal
prediction, half-point line and the ends of the 80% range for each stat). The whole
range, P(result <= k) for every k, is in `statmodel_ranges.npz`, one array per stat with
rows in the same order.

### Leak audit and the 922-feature table (2026-12-02)

An independent review and a re-audit found four leaks, all fixed (83 features changed;
regression tests in `tests/test_leaks.py`; catalog Part E1). A rebuild is bit-identical.
`nbaprops.gamefeatures` adds 77 features from the remaining Part D entries, and
`nbaprops.rolling` holds the shared rolling helpers. Catalog Part E2 has the expectation
(about 100 new features; 77 came out) and what was observed.

Validation season 2024-25, average miss (minutes / points / rebounds / assists / threes):

| | Minutes | Points | Rebounds | Assists | Threes |
|---|---|---|---|---|---|
| Boosted, 922 features, leaks fixed | 4.367 | 4.407 | 1.839 | 1.292 | 0.876 |
| Minutes x rate, 922 features, leaks fixed | 4.367 | 4.393 | 1.833 | 1.290 | 0.875 |
| Boosted, pruned lists | 4.346 | 4.400 | 1.839 | 1.291 | 0.876 |
| Minutes x rate, pruned lists | 4.346 | 4.383 | 1.828 | 1.286 | 0.873 |

Earlier 845-feature figures (before the leak fixes) are in catalog Part E3. The best family
on validation is boosted trees for minutes and minutes x rate for the four stats.

### Pruning (`nbaprops.prune`)

```sh
uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long
uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long --models minutes
uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long --choose-only
```

Five models are pruned separately: minutes and the four per-36 rate models. The lists go to
`data/tidy_long/kept_features_<model>.txt`. Every removal, with its round and importance,
goes to `prune_removed.parquet`, and the rounds to `prune_rounds.parquet`. `--choose-only`
reapplies the list choice to the saved rounds without refitting. Kept features: minutes
107 of 922, rate_pts 51, rate_reb 35, rate_ast 69, rate_fg3m 483 (catalog Part E5).

Score the models on their pruned lists, on validation only:

```sh
uv run --group model python -m nbaprops.statmodel --tidy-dir data/tidy_long --validation-only --kept
```

Pruning and the family comparison both use the validation season, so the pruned scores are
a little optimistic.

### Importance on the pruned models

```sh
uv run --group model python -m nbaprops.importance --tidy-dir data/tidy_long --kept
uv run --group eda python eda/20_feature_importance.py --kept
```

`nbaprops.importance` covers nine models (five one-step, four rate) and is much faster. With
`--kept` it writes `feature_importance_kept.parquet` and `group_importance_kept.parquet`.
The chart script writes `eda/figures/importance_kept_<model>.html`.

### PyTorch network (experiment)

```sh
uv run --group model --group torch python -m nbaprops.torchmodel --tidy-dir data/tidy_long --features data/tidy_long/kept_features_union.txt --compare-boosted
```

One network for minutes, points, rebounds, assists and threes, with 19 quantiles per target,
trained on the union of the kept lists (585 features). In the second half of 2024-25 it is
behind boosted trees on the miss and the pinball loss for all four stats, and its ranges
hold 77% to 78% inside the 80% range against 79% to 81% for boosted trees (catalog Part E7).
Boosted trees stay the main model; the network is untuned.

### In-game checkpoints (data only)

```sh
uv run --group model python -m nbaprops.ingame --tidy-dir data/tidy_long
```

Writes `data/tidy_long/ingame_checkpoints.parquet`: one row per player per checkpoint (game
minutes 6, 12, 18, 24, 30, 36 and 42), 1,671,684 rows over 11,040 games, with a
reconciliation against the box scores printed on each run. The in-game models below read it
(catalog Part E8).

### In-game models

`ingamemodel` fits the straight-line and pre-game baselines and boosted trees at each
checkpoint (game minutes 6 to 42), with a 19-quantile range per stat. It writes
`ingame_predictions.parquet`, `ingame_scores.parquet` and `ingame_importance.parquet` in
`data/tidy_long/`. It is a heavy fit: run it alone. Pre-game predictions come from
`walkforward_ahead.parquet`; validation is 2025, training through 2024.

```sh
uv run --group model python -m nbaprops.ingamemodel --tidy-dir data/tidy_long
uv run --group model --group torch python -m nbaprops.ingameseq --tidy-dir data/tidy_long   # run after ingamemodel: adds the network columns
uv run --group eda python eda/ingame_scores.py    # rescores the saved predictions (no fit); split tables and the points chart
uv run --group dev --group model --group torch --with optuna pytest -q tests/test_ingamemodel.py tests/test_ingameseq.py
```

`ingameseq` rewrites the predictions and scores files with the network added, and
`ingamemodel` drops the network columns when it reruns, so run them in that order. The
`--tip-off` option of `ingamemodel` (pre-game predictions from `walkforward.parquet`, all
12 groups) is in the code but has not been run. Results and caveats: catalog Part G.

### Possession models

The possession track (catalog Part H) cuts every game into possessions, builds one step per
possession for each player-game, and fits a GRU that reads the steps in order (`possnet`) and
boosted trees given one step at a time (`posstrees`). Season labels are ESPN's (2025 = 2024-25);
nothing after 2025 is read. The sequence files are not in git (about 3.6 GB for 2019 to 2025).
`possnet` is heavy: run one training at a time. Each seed takes 20 to 31 minutes on MPS.

```sh
uv run --group model python -m nbaprops.possessions --tidy-dir data/tidy_long   # possessions table: possessions.parquet and possession_events.parquet
uv run --group eda python eda/22_possessions_first_look.py                       # first look: charts and substitution patterns
uv run --group model --group torch python -m nbaprops.possseq --tidy-dir data/tidy_long   # sequence input, 2019 to 2025
uv run --group model --group torch python -m nbaprops.possseq --tidy-dir data/tidy_long --check   # reconciliation of the 2025 files only
uv run --group model --group torch python -m nbaprops.possnet --tidy-dir data/tidy_long --only gru_s42   # one model at a time: gru_s42, gru_s43, gru_s44, nohist
uv run --group model --group torch python -m nbaprops.possnet --tidy-dir data/tidy_long   # trains whatever is not saved yet, then writes the predictions file
uv run --group model python -m nbaprops.posstrees --tidy-dir data/tidy_long     # step trees; adds steptrees columns to possession_predictions.parquet
uv run --group eda --group model --group torch python eda/possession_scores.py   # scores and chart from the saved predictions, no fit (the script imports possnet)
uv run --group dev --group model --group torch pytest -q tests/test_possessions.py tests/test_possseq.py tests/test_possnet.py tests/test_posstrees.py
```

`possseq` writes one folder per season under `data/tidy_long/possseq/`. `possnet` writes
`data/tidy_long/possnet/<model>/` and `data/tidy_long/possession_predictions.parquet` (2025 only,
27,515 player-games at read minutes 3 to 45). `posstrees` adds its columns to that predictions
file. `eda/possession_scores.py` writes `data/tidy_long/possession_scores.parquet` and
`eda/figures/possession_points_miss.html`. Results and caveats: catalog Part H (H3 to H6).

### Ahead model and tip-off model

Two versions of the stat model, by when the prediction is made:

- **tip-off model**: all 12 groups, including the late groups (availability, teammates out,
  game market), which are known only shortly before the game. For the closing-line
  comparison.
- **ahead model**: no late groups. For anything written a day or more before the game.

```sh
uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long --ahead
```

`--ahead` prunes on a table without the late groups and writes
`kept_features_ahead_<model>.txt` (and `prune_rounds_ahead.parquet`,
`prune_removed_ahead.parquet`). `--tolerance` sets how much worse a cut may make the miss
before it is refused (default 0). The ahead model was tuned on 2026-12-03 (`tuned_settings_ahead.json`, catalog F0).

### Tip-off model refitted on game-day inputs (`starters`, `gameday`, `gamedayfit`)

Catalog Part R (2026-12-14). The tip-off model refitted on inputs known at four times on game
day. The cuts: `eve` (last injury report printed the evening before), `six` (last report 6+
hours before tip), `last` (last report 30+ minutes before tip) and `conf` (the confirmed five, so
the true starting five is known). Three modules, run in this order, all from `data/gameday/`
inputs and outputs (nothing is written under `data/tidy_long` or `data/sameday`):

- `nbaprops.starters`: the chance that each player on a team's candidate roster starts tonight,
  walk-forward by season, one boosted-tree model per cut. Writes `starters_<cut>.parquet` and
  `starters_scores.csv`. `--rescore` makes the score table again from the stored parquet files,
  with no fit.
- `nbaprops.gameday`: the game-day features for 2018-19 to 2024-25 at each cut (the rebuilt late
  groups plus 32 new ones, 112 in all). `appear` (chance of appearing), `features`, then `check`
  (rebuilt features equal the stored ones on true inputs). The game market group is not used.
- `nbaprops.gamedayfit`: the fits, pruning, walk-forward ranges and the ladder. Four designs
  (`percut_six6`, `percut_four`, `anytime_six6`, `anytime_four`), then `winner`, `prune`, `walk`,
  `ranges` and `ladder`. `ladder` only reads the row files, so it is quick; read the key at the top
  of `ladder.md` before quoting it.

```sh
uv run --group model python -m nbaprops.starters --tidy-dir data/tidy_long --view-dir data/sameday/tidy_view --out-dir data/gameday   # about 30 s per full run in the logs
uv run --group model python -m nbaprops.gameday appear   --tidy-dir data/tidy_long             # about 13 s
uv run --group model python -m nbaprops.gameday features --tidy-dir data/tidy_long             # about 1 minute, 5 GB
uv run --group model python -m nbaprops.gameday check    --tidy-dir data/tidy_long             # about 20 s
uv run --group model python -m nbaprops.gamedayfit fit --design percut_six6                    # four cuts, about 39 minutes, 6.4 GB
uv run --group model python -m nbaprops.gamedayfit winner && uv run --group model python -m nbaprops.gamedayfit ladder
```

Add `--smoke` to any of them for a small run in `data/gameday/smoke`. The any-time designs peaked
at 14.9 GB and 12.1 GB: run them alone. Every score is on 2024-25, the season the kept lists were
chosen on; the test seasons are not read.

### Game-day forecast (`gamedayreports`, `gamedaylive`, `sitepage --gameday-dir`)

Catalog Part S (2026-12-14). The tip-off model refitted on game-day inputs, made to run for games
not yet played. It is built and dry-run on the laptop. **Nothing is installed on the Mini and nothing
is published.** For each game it picks one of three fits by the time of the latest NBA injury report:
`eve` (the report was printed before the game's Eastern date), `six` (printed on the game's date and
more than 60 minutes before tip) or `last` (60 minutes or less). A game with no report stays on the
ahead forecast, and no new forecast is made after tip. It uses the report only (no confirmed five yet)
and applies no absence correction or teammate scenarios. A player the report lists Out or Doubtful
has his state in the file and no range on the page.

One-time setup (laptop or Mini):

- `data/gameday/` must hold the 2019-2025 pieces, the walk files and the dictionary (Part R, section
  above), and `data/tidy_long` must be current (`nbaprops.refresh`).
- `data/gameday/reports_view` holds the parsed reports for all seasons. Make it from the NBA's files for
  2025-26 and 2026-27 (the file name changed in 2026 to quarter-hour stamps; the module tries both
  names on the days around the switch):

```sh
uv run python -m nbaprops.gamedayreports pull                # about 45 minutes, resumable, one request per 1.1 s; --season 2026 or 2027, --dry-run
uv run --group pdf python -m nbaprops.gamedayreports parse   # 8,506 files, about 6 minutes, 0.7 GB
uv run --group model python -m nbaprops.gamedayreports match # seconds, 1.2 GB; match rates by season are printed
uv run python -m nbaprops.gamedayreports check               # slots, files, missing, parse errors
uv run --group pdf python -m nbaprops.gamedayreports latest  # read the latest report now (one request)
uv run --group pdf --group model python -m nbaprops.gamedayreports refresh   # nightly: new files only, then parse and match
```

After the first build `refresh` keeps the view current: it asks only for the slots of finished games it
does not hold (and never for a slot before its report can have been printed, 30 minutes past the slot's
cut), parses only the files the view has not read and matches the names again. Checked on the laptop on
2026-12-14 in a scratch copy with the report files of 2026-12-02 and 12-03 removed: 18 files fetched
again and parsed, the view equal to the full build, 26 s and 1.8 GB; a run with nothing new makes no
request (about 1 s for the pull and parse, plus the match). It exits 1 with FAIL lines if the pull
stopped or a new file did not parse. On a new machine copy the report folders (`data/injury_reports_nba*`,
about 0.5 GB) and the six view files from the laptop; the `raw_view` links are made again there.

The pull plans slots from `games.parquet`, so it stops where that table stops (2026-12-03 on the laptop).
It is allowed for seasons 2026 and 2027 only and only from `ak-static.cms.nba.com`. These reports are
inputs to a forecast, never scored.

The two jobs (installed on the Mini on 2026-12-14; the site job does not read their output yet; each needs
`data/logs` to exist). On the Mini `prepare --refresh-reports` took 943 s and peaked at 8.9 GB, and a `watch`
forecast of 11 games took 14 s at 6.6 GB. Seed a new machine first with `scripts/push-gameday-to-mini.sh`:

- `deploy/launchd/com.merritt.nba-props.gameday.plist` runs `gamedaylive prepare --refresh-reports` at
  05:00 local, after the refresh (03:15) and `daily` (04:30). It first brings `reports_view` up to date
  (`gamedayreports refresh`, summary in `data/gameday_live/reports_refresh.json`; if that step has a
  problem it prints WARN, the fit still runs on the view as it is and the job exits 4; it needs the `pdf`
  group). Then it fits the three cuts on data before today: about 19 minutes and
  10.4 GB on the laptop (the Mini has 16 GB, not measured). It holds `.refresh.lock`; if the lock is
  held it exits 3.
- `deploy/launchd/com.merritt.nba-props.gamedaywatch.plist` runs `gamedaylive watch` at minutes 3, 18, 33
  and 48 of every hour. It reads the latest report and re-makes `data/gameday_live/gameday_forecast.parquet`
  and `.json`, `gameday_info.json` and `gameday_last_run.json` only when the report's stamp or a game's
  fit changed. A forecast takes 13 to 17 s and 6.6 to 6.8 GB; an unchanged one 1.4 s. It needs the `pdf`
  group (the live report is a PDF). The watch does not add reports to `reports_view`; the nightly
  `prepare --refresh-reports` does.

Install each the way the other plists are installed, from the repo root:

```sh
mkdir -p data/logs
for job in gameday gamedaywatch; do
  sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
      deploy/launchd/com.merritt.nba-props.$job.plist \
      > ~/Library/LaunchAgents/com.merritt.nba-props.$job.plist
  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.$job.plist
done
```

Check with `launchctl print gui/$(id -u)/com.merritt.nba-props.gameday`, test-fire with `launchctl
kickstart`, unload with `launchctl bootout`. Logs: `data/logs/gameday.log` and `gamedaywatch.log`.

Dry run on the laptop for a past as-of day (no request; the games are test-season games and nothing is
scored). `prepare` first, then `forecast` once per moment; each run rewrites the same four files, so
copy them between runs. Do not run `watch` without `--report-from view`, its default makes a request:

```sh
uv run --group model python -m nbaprops.gamedaylive prepare --as-of 2026-12-03 --out-dir data/gameday_live
uv run --group model python -m nbaprops.gamedaylive forecast --as-of 2026-12-03 --now 2026-12-03T19:30:00Z --report-from view --out-dir data/gameday_live   # six; 2026-12-03T12:00:00Z is eve, 2026-12-04T00:05:00Z is last for two games
```

The page: `nbaprops.sitepage --gameday-dir data/gameday_live` lays the game-day forecast
(`gameday_forecast.parquet`, `gameday_info.json`) over the ahead rows. It is used only when its as_of
equals the ahead forecast's and it was made today (Eastern), not after the build's clock and not marked
stale. Otherwise a warning is written and the ahead forecast is shown alone. Each game's line says which
forecast it shows. Without the option the page is built as before (plus the one line per game). The site
plist (`com.merritt.nba-props.site.plist`) passes the option since 2026-12-15, after the two jobs above ran
a clean scheduled night on the Mini (the 05:00 fit: 846 s, peak 9.16 GB, exit 0). If
the option points at a missing directory or file, the page still builds and a warning is written.

The comparison with the ahead model as the page shows it today is `eda/gameday_vs_absent.py` (245 s,
7.9 GB, reads nothing after 2024-25; results in catalog Part S).

### Walk-forward predictions and simulation

```sh
uv run --group model python -m nbaprops.walkforward --tidy-dir data/tidy_long [--ahead]
uv run --group model python -m nbaprops.simulate --tidy-dir data/tidy_long [--ahead] [--draws 2000]
```

`walkforward` predicts each season from 2020-21 to 2023-24 with models fitted on earlier
seasons only, and 2024-25 with models fitted through 2023-24. It writes
`data/tidy_long/walkforward.parquet` (`walkforward_ahead.parquet` with `--ahead`). These
are predictions for games the model had not seen, which the simulation needs.

`simulate` draws 2,000 versions of each 2024-25 player-game (minutes first, then points,
rebounds, assists and threes given the minutes) and writes the quantiles to
`data/tidy_long/simulated_validation.parquet` (`simulated_validation_ahead.parquet`).
Version A ties the stats together through the shared minutes draw; version B also links
the four rates. Everything it fits comes from the 2020-21 to 2023-24 walk-forward
predictions. It prints its scores beside the current method for combined totals and beside
treating the stats as independent. `statmodel.final_predictions` is unchanged: the two run
side by side (catalog E11).

### Reasons behind one prediction

```sh
uv run --group model python -m nbaprops.reasons --tidy-dir data/tidy_long --player "Stephen Curry" --date 2025-01-09 --stat pts --ahead
```

Splits one prediction into the contribution of each feature group and of the top features
(`--top`, default 6), in units of the stat, measured from the model's average prediction
for the player's previous 20 games. It uses SHAP values, computed when the command runs
and printed; nothing is written to disk. `reasons.explain(...)` returns the same table as a
DataFrame (catalog E12).

```sh
uv run --group model python -m nbaprops.reasons --tidy-dir data/tidy_long --season-table --ahead --jobs 8
```

`--season-table` does the same split for every 2024-25 player-game and all five targets
(about 25 minutes) and writes `data/tidy_long/reasons_groups[_ahead].parquet` (one row per
player-game, stat and feature group) and `reasons_features[_ahead].parquet` (the six
largest features per player-game and stat). Catalog E13.

### Week-ahead predictions

Predictions for games not yet played, for the ahead model (catalog Part F). Run from the repo
root; the heavy ones (forecast, likelihoods, scenarios, reasons, weeksheet) fit models, so run
them one at a time.

```sh
uv run --group model python -m nbaprops.upcoming --tidy-dir data/tidy_long [--as-of DATE] [--days 7] [--out-dir DIR]
uv run --group model python -m nbaprops.forecast --tidy-dir data/tidy_long [--as-of DATE] [--days 7] [--tuned PATH] [--draws 2000] [--out-dir DIR]
uv run --group model python -m nbaprops.likelihoods --tidy-dir data/tidy_long [--forecast-dir DIR] [--version B] [--out-dir DIR]
uv run --group model python -m nbaprops.likelihoods --tidy-dir data/tidy_long --check
uv run --group model python -m nbaprops.scenarios --tidy-dir data/tidy_long --as-of DATE --player "NAME" (--starts | --sits | --teammate-out "NAME")
uv run --group model python -m nbaprops.scenarios --tidy-dir data/tidy_long --check roles
uv run --group model python -m nbaprops.reasons --tidy-dir data/tidy_long --forecast-rows DIR/upcoming.parquet --as-of DATE --out-dir DIR [--forecast-table DIR/forecast.parquet]
uv run --group model python -m nbaprops.weeksheet --tidy-dir data/tidy_long [--as-of DATE] [--days 7] [--out-dir DIR] [--draws 2000] [--jobs 4] [--tuned PATH]
```

- `--as-of` defaults to today. An as-of date after 2025-06-30 (the test seasons) stops each of
  these before anything is built, unless `--allow-after-2025` is given. That flag is for the
  test-season run only, after Steve's go-ahead. Trials use `--as-of 2025-01-06`.
- `upcoming` takes the schedule from `games.parquet` when that reaches far enough, else from
  ESPN's public scoreboard. It warns when the history is more than 2 days old, so a live run
  needs a data refresh first.
- `forecast` uses `tuned_settings_ahead.json` when that file exists, else the fixed settings, and
  prints which. The Databricks ahead tuning is not in yet (catalog F0).
- `likelihoods` reads `forecast_inputs.parquet` and `forecast_info.json` from `--forecast-dir`
  (default: the tidy dir). `--check` scores the chances on 2024-25 and writes
  `likelihood_check_validation.parquet`; the tables and chart come from `eda/likelihood_check.py`.
- `scenarios` prints each scenario beside the plain forecast. Without `--minutes-rule`, "starts"
  uses his own starts and "sits" uses the fitted relation (catalog F4).
- `reasons --forecast-rows` explains the one-step model, not the forecast's number (see the
  module docstring; catalog F5).
- `weeksheet` runs upcoming, forecast, likelihoods, scenarios and reasons in one process, and
  writes `weeksheet.parquet`, `weeksheet.html` (a page with no server and no CDN) and
  `weeksheet_info.json`. Without `--out-dir` the parquet and json go to the tidy dir and the html
  to `eda/figures/`. A 7-day trial took about 9.5 minutes on the laptop (catalog F6). Its launchd
  plist is described under "Scheduling" and is not installed.

### Tuning (Databricks)

`deploy/databricks/` holds an Optuna search that runs one model per serverless task:
`tune.py` (one task), `tune_job.json` (10 tasks: minutes, four rate models, four one-step
models and ridge), `collect.py` (writes `data/tidy_long/tuned_settings.json`) and a README
with the job steps. Trials are judged on an inner split, and 2024-25 is reported once. Results
are not in yet (catalog Part E9). To use the tuned settings:

```sh
uv run --group model python -m nbaprops.statmodel --tidy-dir data/tidy_long --validation-only --kept --tuned data/tidy_long/tuned_settings.json
```

## In-game shadow run (`nbaprops.ingameshadow`)

A shadow run (plan_ingame_live.md, step 6): while games are on, the Mini forecasts every
player's final minutes, points, rebounds, assists and threes from the live game summaries the
capture (`nbaprops.livegame`) already stores, from seven models, and appends the forecasts to
`data/ingame_shadow/`. **Nothing reaches the page, no line is read, no request of any kind is
made** (not ESPN, not the Odds API), **and no score is computed from what it stores without
Steve's say**: the games are 2026-27, a test season. The job never opens a summary tagged `final`,
skips a summary under a live tag that already holds the finished game (ESPN's status, or an
"End Game" play), and stores no outcome column. The counts so far of a game's last reads are close
to its final box score by nature (4 of the 37 captured games have a live snapshot at 0.0 of the
fourth quarter).

How it runs. A separate job from the capture (a failure here cannot stop the capture; it holds
no lock the capture, the refresh or the game-day jobs use, only its own `.ingameshadow.lock`).
launchd starts it every 5 minutes (minutes 2, 7, ...; the capture runs at 0, 5, ...); each start
loops for 295 seconds, a pass every 30 seconds, forecasting the newest snapshot of each game
that it has not forecast yet, and exits 0 at once, before it loads a model, when no game is in
progress (a game is in progress while its newest live snapshot is under 45 minutes old and no
final one is stored; `state.json` keeps each game's newest snapshot time, so a start that falls
between two snapshots still sees the game). One long start-up per 5 minutes (1.2 to 1.7 s) and a pass of 1 to 2 s
(measured on the laptop, 12-game slate) beat a process per pass (3 to 5 s).

Models: `trees` (the published checkpoint trees at the feed's own clock), `trees_refit` (the
refit between checkpoints, ranges fitted on stale rows), `steptrees`, `gru_s42`, `gru_s43`,
`gru_s44` and `gru_mean` (the possession GRUs; the mean is the sorted average of the three
seeds' quantiles). Used as fitted, through 2023-24. Without torch, or with `--no-gru`, only the
tree models run (`--no-gru` keeps the step trees if torch is installed); the log says which
models were dropped and `versions.jsonl` records it. Pre-game inputs come from the most recent
daily forecast (`data/site_build/archive` and `forecast.parquet`) run before the game's tip, the
`<stat>_mean` columns (before the absence shift); a player with no row there is read as
`no_pregame` (his counts are stored, no forecast is made) and the log says so.

What it stores, under `--out-dir` (default `<data-dir>/ingame_shadow`): one parquet part per
read, `<game id>/live_<snapshot stem>.parquet`, written atomically and never rewritten; rows are
(player, model) with the 19 quantiles (5% to 95%) of the final total for each of the five
targets (`final_pts_q05` ... `final_fg3m_q95`; the rest of the game is final minus `so_far_*`),
the counts so far, the feed clock, the snapshot's fetch time (`read_time`), when the forecast was
made, the range table used, `kind` (appeared, listed, no_pregame), `past_scored` (the clock is
past minute 42, outside what was scored), `overtime`, the five pre-game inputs and the daily
forecast they came from (`pre_source`, `pre_as_of`, `pre_run_at`) and a hash of the model files
and of the code. `reads.jsonl`, `passes.jsonl`, `versions.jsonl` and `state.json` sit beside the
parts. Size (13 games of one night, replayed on the laptop): about 15 MB a game and 200 MB a
night, so about 2 to 3 GB for 150 games. Read a game with `pd.read_parquet("data/ingame_shadow/<game id>")`.

Copy to the Mini first (one time, about 49 MB, nothing is overwritten; written, not run unless
Steve says): `scripts/push-ingameshadow-to-mini.sh` lists, `--go` copies
`data/ingame_shadow_models/`. Nothing else comes from the laptop: the code comes by git, the
pre-game inputs from the Mini's own daily forecast, the snapshots from its own capture. The
`model` and `torch` dependency groups must install there (`uv run --group model --group torch
python -c "import torch"`); if torch is ruled out, edit the plist (its header says how) so only the
tree models run, and replay the GRUs on the laptop from the same stored snapshots
(`--replay`). The livegame plist must be loaded for there to be snapshots (it was unloaded on
2026-12-13). Memory of a live pass beside the game-day `watch` is unmeasured on the Mini (laptop:
0.7 to 0.8 GB for all models).

Install, on the Mini, from the repo root:

```sh
mkdir -p data/logs   # launchd won't create the log dir
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.ingameshadow.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.ingameshadow.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.ingameshadow.plist
launchctl print gui/$(id -u)/com.merritt.nba-props.ingameshadow       # verify
launchctl kickstart gui/$(id -u)/com.merritt.nba-props.ingameshadow   # run it now
launchctl bootout gui/$(id -u)/com.merritt.nba-props.ingameshadow     # unload
```

Output goes to `data/logs/ingameshadow.log`. Look at the store with
`uv run python -m nbaprops.ingameshadow --check` (counts, games, reads per game, gaps between
reads, rows by model and kind, snapshots stored but not forecast, the share past minute 42; no
score, no outcome). `--dry-run` prints what would be forecast now and writes nothing.

On the laptop, after `scripts/pull-from-mini.sh`: `--replay --night DATE --tag NAME` runs the same
pass over the stored snapshots of a past night (the ET date of a game's first snapshot; `all` for
every night) on a simulated clock and writes `replay-NAME_<stem>.parquet` parts beside the live
ones, marked `source = replay`; it never touches live parts or `state.json`. `--standin` (laptop
only) fills a missing pre-game input from the earliest archived daily forecast, else a player's
last 2024-25 walk-forward prediction, and labels every row; those rows exercise the code and
time it, they are not pre-game inputs.

## Health check (`nbaprops.health`)

A daily read of the Mini's jobs, so a broken job is found without looking at the page. It reads
only (the status files the jobs already write, the manifest's tail, the logs, `launchctl print`),
makes no request of any kind and changes nothing but `data/health/`. Base dependencies only (the
standard library, and pandas to read the tip times in `gameday_live/schedule.parquet`), so it
needs no dependency group. Every check, what it reads, its rule and its threshold sit in one table
at the top of `src/nbaprops/health.py` (`CHECKS`, `LOG_LIMITS`, `EXPECTED_LOADED`).

What it checks: the nightly refresh ran in the last 26 hours with status OK; the daily forecast's
`as_of` is today (US Eastern, `zoneinfo`, no fixed offset) and not stale; the site was built in the
last 3 hours between 13:25 and 22:25 local, else since 06:00 today (asked from 06:15; before that
since 06:00 yesterday); the game-day fit is for today and the report refresh ok; `watch` ran in the
last 20 minutes (it writes nothing once every game of the day has tipped, so after the last tip
the rule is that it wrote up to that tip); a capture row in the last 20 minutes and
each source alive (Odds API in-play rows are asked for only while a game is in progress; ESPN
injuries, live and starting-five by their logs, since those store a body only on a change); the
in-game shadow run made passes on a night with live snapshots (FAIL only when none; WARN when its
passes handled under half the snapshots); Odds API credits (FAIL under the capture's floor of 2000,
WARN under 3000); free disk (FAIL under 20 GB, WARN under 40 GB); each job's log written recently
and its last run's `failures: N` at 0 (WARN); and every job's LaunchAgent loaded with last exit
code 0 (FAIL; a non-zero exit code is only a WARN for capture, live, injuries, livegame and
startfive, which exit 1 when one request of a run failed and run again within minutes; the label list is the Mini's, so the check is skipped with a note when `launchctl`
is missing, with `--no-launchctl`, or when none of the labels is loaded; `weeksheet` and `pull`
are not expected, and the health job's own exit code is not read since it exits 1 on a FAIL).
A file it cannot read is a FAIL with the reason.

Levels are OK, WARN, FAIL; only FAIL makes the exit code 1. Output, written atomically
(temp file, then rename): `data/health/status.json` (run time, overall `status`, `relay`, one record
per check with name, level, value seen, rule, message, and the `text`) and `data/health/status.txt`.
`relay` is true when there is a FAIL or WARN, or on a Monday's morning run (then `status.txt` is one
line saying all checks passed, with the count); otherwise `status.txt` is one line, `OK <time>`,
and nothing is relayed.

```sh
uv run python -m nbaprops.health                       # the Mini: reads data/, writes data/health/
uv run python -m nbaprops.health --json --no-write     # print status.json, write nothing
# laptop dry run on the pulled copy (no launchctl, nothing written, a chosen clock):
uv run python -m nbaprops.health --data-dir data/mini --no-launchctl --no-write --now 2026-12-23T12:35:00Z
```

Options: `--data-dir` (default `data`), `--out-dir` (default `<data-dir>/health`), `--json`, `--now`
(ISO time, UTC when no offset), `--no-launchctl`, `--no-write`. On the laptop the disk check reads
the laptop's disk and the launchd check does not apply, so read those two as artifacts there.

Install on the Mini (06:30 and 20:30 local; the plist is
`deploy/launchd/com.merritt.nba-props.health.plist`), from the repo root:

```sh
mkdir -p data/logs   # launchd won't create the log dir
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" \
    deploy/launchd/com.merritt.nba-props.health.plist \
    > ~/Library/LaunchAgents/com.merritt.nba-props.health.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.merritt.nba-props.health.plist
launchctl print gui/$(id -u)/com.merritt.nba-props.health       # verify
launchctl kickstart gui/$(id -u)/com.merritt.nba-props.health   # run it now
launchctl bootout gui/$(id -u)/com.merritt.nba-props.health     # unload
```

Output goes to `data/logs/health.log`. How Earnest relays it: a few minutes after each run (06:30
and 20:30 local) read `data/health/status.json`; when `relay` is true, send Steve the contents of
`data/health/status.txt` as it stands; when `relay` is false send nothing. If `status.json` is
missing, or its `run_at_utc` is more than an hour old at that reading, the checker itself did not
run: say so. (Read at any other time of day, a healthy file is up to 14 hours old.) The laptop's light pull
(`scripts/pull-from-mini.sh --light`) also copies `data/health`, and the storyline skill's step 0
says when `data/mini/health/status.json` is missing, older than 26 hours, or reports FAIL.

## Visit counter (Cloudflare Web Analytics)

`sitepage --analytics-token TOKEN` puts Cloudflare Web Analytics' script tag before the closing
body tag of the landing page and the NBA page; without the option the pages carry no counter, so
a laptop build is never counted. It sets no cookie. The token is public (it is in the page
source) and names the site `merrittocracy.org` in the Cloudflare account that holds the question
box's Worker; the numbers (page views, visits, referrers, by path) are in that account's
dashboard under Web Analytics. The site plist passes the token. Ad blockers stop the script, so
the counts run low. Pages built by other repos (the NFL page) need the same tag added there.

## Question box (`site/query-worker`)

A plain-English question box for the NBA page: "who has the best chance of 30 points tonight?",
"what is the range for Anthony Davis?". Built 2026-12-14, **not deployed**; the page has no box until
`sitepage` is given `--ask-url`.

How it answers. The browser sends the question and nothing else to a Cloudflare Worker
(`site/query-worker/src/index.js`). The Worker asks a language model (Groq, `openai/gpt-oss-120b`,
with `openai/gpt-oss-20b` as the overflow when the first one's daily limit is used up; structured output) to fill in a small fixed form: rank or player, which stat, ordered by
what, which names. It checks that form field by field (`src/query.js`), reads the page's own data
(`nba/data.json`, written by `sitepage` beside the page) and answers with rows from that data and
fixed sentences. Nothing the model writes is shown, so it cannot state a number that is not on the
page. No sportsbook is named and no price is shown. A question about what to bet (picks, which
side to take, parlays, a sportsbook) gets one fixed reply before any model is asked; so does anything
the form cannot hold.

A player's table also gives the lowest and highest posted line with the count of books (no
sportsbook named, no price). `ANSWERS_VERSION` in `src/index.js` is part of the answer cache's key:
raise it with any change to the lookup or the wording, or an old answer is served until the next
page build.

A player is found from what the visitor typed, in this order (2026-12-16): a nickname or initials
from the fixed list in `src/nicknames.js` ("Wemby", "Steph", "SGA", "the Greek Freak"; about 125
entries, checked against the players of 2026-27), the full name, a surname or first name that only
one player has, the start of a name ("Steph Curry", "Giann"), and last a misspelling (one wrong
letter from five letters, two from eight). Each step answers only when it points at one player, and
the answer's caption carries his full name and team. Add a nickname to that file in folded form
(lower case, no accents or punctuation, no leading "the") and raise `ANSWERS_VERSION`.

"Is he playing", "who is out for the Celtics" (kind `status`, 2026-12-16): the answer is what the
injury report on the page lists for the named players, or for everyone listed on the named teams or
in the day's games: the NBA report's word and print time in a game with the game-day forecast,
ESPN's list otherwise, "not listed", or that the team had not sent its report, and whether he
missed his team's last games. It never says yes or no, and a fixed note says a player who is not
listed can still sit out. Why a player is hurt and when he returns are still refused.

Betting-flavoured questions (Steve's decision, 2026-12-14): a chance asked in betting words ("what
are the odds he scores 30") is answered as a chance; a named player's line is in his table; and a
question about where our model and the books differ (kind `gap`) is answered with one table, "Largest
differences between our middle estimate and the books' average line", ordered by the size of the
difference with above and below together (the form has no direction for it), at least three rows,
players listed Out left out, and a fixed note (`GAP_NOTE`): the model never sees the line, the line
carries information the model does not have, a large difference is more often our miss than the
books', and it is not a pick. Advice is still refused.

Limits: one visitor 6 questions a minute, the whole site 9 a minute (Cloudflare rate limit
bindings, approximate), a daily count in KV if set up (`DAILY_CAP`, default 190), and the same
question on the same build of the page is answered once. The key is a Worker secret; it is in no
file and not on the Mini.

Provider (checked 2026-12-14): the Llama models of the first draft are no longer self-serve at Groq;
the Worker uses `openai/gpt-oss-120b` and then `openai/gpt-oss-20b`. The free plan allows 100
requests a day for each model (read from the response headers), so about 200 model-answered questions
a day for the whole site with the two in turn (`MODELS`; a model that answers 429 rests for as long as
it asks and the next is tried). Paid upgrades were closed on 2026-12-14 ("temporarily unavailable due
to high demand"); `MODEL_URL`, `MODEL_API_KEY` and `MODELS` point the Worker at another OpenAI-style
provider without a code change. The paid plan's
listed price is $0.17 a million tokens in and $0.36 out, about $0.25 for 1,000 questions (a question
is about 760 tokens in and 100 out). The provider checks the model's output against the form after it
is written and answers 400 on a mismatch, so the form accepts the model's real slips and the Worker
puts them right.

Tried against the real models (`test/live-eval.js`, 2026-12-14). `gpt-oss-120b`: 30 of 30 on the
first set, and 40 of 40 after the model-against-the-line answer was added (the 30 plus ten
betting-flavoured questions: five gap, three chance or line, four advice that must be refused). `gpt-oss-20b`: 18 at first, 25 after the form
and prompt fixes, and the misses then seen were fixed and three of them checked again (all as
expected); its 100 requests ran out before a last full run. Misses seen on the smaller model:
a chance written in the stat field, "none" as the order, a "who will..." question marked as a player
question with no name, and two off-topic questions answered as a top-scorers list (one now refused
before the model; the other, "who is the best player in NBA history", relies on the prompt).

```sh
node --test site/query-worker/test/query.test.js              # the lookup, the form check and the handler, no network
op run --env-file=.env.template -- node site/query-worker/test/live-eval.js   # 30 questions against the real model (a report, about 4 minutes, 28 of the day's 100 requests; ONLY="text|text" runs some)
op run --env-file=.env.template -- node site/query-worker/dev.js DIR/public   # the box on http://localhost:8787/nba/ (build DIR with --ask-url http://localhost:8787/ask)
```

Deploy (once, from `site/query-worker`; needs a Cloudflare account and a Groq key):

```sh
npx wrangler@latest login
npx wrangler@latest secret put GROQ_API_KEY     # paste the key; stored only at Cloudflare
npx wrangler@latest deploy                      # prints https://merrittocracy-ask.<account>.workers.dev
```

Then add `--ask-url <that address>` to the `sitepage` arguments in the site plist. The daily count
needs a KV namespace (`wrangler.toml` says how). Deployed on 2026-12-14 at
`https://merrittocracy-ask.merrittocracy.workers.dev` (`npx wrangler@latest deploy` from this folder;
the key by `op read ... | npx wrangler@latest secret put GROQ_API_KEY`), and the site plist passes that
address as `--ask-url`. Not done: the daily count's KV namespace, and the smaller model has not had a
full run since its last fixes. Local runs read the key through 1Password: `op run --env-file=.env.template -- node ...`.

## Feature table and baseline model

`python -m nbaprops.features` builds `features_close.parquet` in the tidy dir: one row per
player-game-market at the close (316,066 rows), with the sportsbooks' most common closing
line, its no-vig price, the result, and the inputs the EDA catalog
(`docs/eda_catalog.md`) marked "include". Every input is known before tip-off.

```sh
uv run python -m nbaprops.features --tidy-dir data/tidy_mini
uv run --group model python -m nbaprops.baseline            # train and score locally
uv run --group model --group databricks python -m nbaprops.baseline --mlflow   # also log the run to Databricks
```

The baseline asks one question: does anything beat the closing price? It trains through
2024-25 and scores 2025-26 onward (113,098 player-game-markets, 1,398 games).

| Model | Test log loss | Bets it selects (expected return over 2%) |
|---|---|---|
| Market: the no-vig closing price | 0.68745 | none by definition |
| Recalibrated: price, market, postseason flag | 0.68715 | 1,152 bets, all unders, +1.4% (se 2.7%) |
| Boosted trees on all 22 inputs | 0.68744 | 4,859 bets, -2.4% (se 1.9%) |

Result (2026-11-29): nothing beats the close. The boosted model's only input that matters
is the price itself. This is the benchmark later models and features are measured against.

### Negative binomial model

`python -m nbaprops.negbin` models the whole distribution of the stat, one fit per market:
a mean and a dispersion (variance = mean + dispersion x mean squared), fitted together by
maximum likelihood. One fit gives the probability of going over any line, so it prices
the main line and every ladder rung. Same train/test split as the baseline.

```sh
uv run --group model python -m nbaprops.negbin            # add --group databricks and --mlflow to log to Databricks
```

Two versions: *anchored* sees the closing line and price; *features only* never sees the
line. Result (2026-11-29, test seasons):

| | Points | Rebounds | Assists | Threes | Pts+Reb | Pts+Reb+Ast |
|---|---|---|---|---|---|---|
| Average miss, closing line | 4.84 | 1.99 | 1.54 | 1.13 | 5.74 | 6.10 |
| Average miss, features only | 5.09 | 2.04 | 1.56 | 1.12 | 6.07 | 6.50 |
| Log loss at the main line, market | 0.6920 | 0.6882 | 0.6832 | 0.6751 | 0.6926 | 0.6924 |
| Log loss at the main line, anchored | 0.6934 | 0.6885 | 0.6851 | 0.6769 | 0.6935 | 0.6933 |
| Log loss at the main line, features only | 0.7206 | 0.7114 | 0.7056 | 0.6852 | 0.7249 | 0.7300 |

- The line knows about 5% more than our features do for the scoring markets.
- The negative binomial shape fits rebounds, assists and threes and is too skewed for
  points and the combined markets: 47% of results fall below the model's median, and it
  puts the over at 46% where 49% went over.
- At ladder rungs off the main line (Bovada and BetRivers), the anchored model's log loss
  is level with the books' own prices. The rungs it selects (almost all unders) returned
  +1.9% pooled against -3.1% for every under at those rungs. One test period, mostly one
  book, and the model leans under by construction, so this is a lead to retest.

### Skew-normal model and the ladder lead

`python -m nbaprops.skewnormal` refits points and the two combined markets with a
skew-normal shape (the skew is fitted, not tied to the spread), then reruns the ladder
test with three models side by side: the negative binomial, the free skew-normal, and a
*pinned* skew-normal whose price at the main line is set to the market's closing price
with the under lean removed. Pinned, the model can only disagree with a sportsbook about
shape, or because that sportsbook is out of step with the market.

```sh
uv run --group model python -m nbaprops.skewnormal        # add --group databricks and --mlflow to log to Databricks
```

Result (2026-11-29, test seasons, rungs off the main line, bet when expected return > 5%):

| | Bets | Share unders | Return | se |
|---|---|---|---|---|
| Negative binomial | 56,926 | 99% | +1.8% | 1.2% |
| Skew-normal, free | 31,534 | 88% | +3.7% | 1.4% |
| Skew-normal, pinned | 9,482 | 86% | +8.9% | 2.2% |
| Pinned, book's main line = market's line | 2,418 | 100% | +2.7% | 3.9% |
| Pinned, book's main line higher (bets are unders) | 5,705 | 100% | +9.4% | 2.9% |
| Pinned, book's main line lower (bets are overs) | 1,359 | 3% | +17.6% | 5.4% |

- The skew-normal fixes the overall shape (50% of results below its median, 90% below its
  90% point) but the free fit is still wrong by line size, which is why the pinned
  version exists.
- The ladder lead did not go away when the shape was fixed. It is mostly not about shape:
  three quarters of the pinned model's bets are at a sportsbook whose own main line
  differs from the market's most common closing line, and those bets carry the return.
- 95% of the bets are at Bovada. Quotes are from the same closing snapshot as the market
  line (about an hour before tip) and are under 6 minutes old in 99% of cases, so this is
  not a stale-quote artefact. Still one test period and one sportsbook.

`--mlflow` logs parameters, metrics and the fitted model to the Databricks workspace named
in `~/.databrickscfg` (profile `DEFAULT`), experiment `/Shared/nba-props-baseline`.
Training runs on this machine, so it uses no Databricks compute. The tidy tables and the
feature table are also loaded in Unity Catalog under `themerrittocracytest.nba_props`.

## Pulling Mini data to the laptop

The Mini is where data accumulates; models are built on the laptop. `data/` isn't in
git, which is the wrong tool for this volume anyway (the backfill is ~600 MB, and Kalshi
and Polymarket add ~150 MB a day in season). So the laptop pulls with rsync over SSH,
one way, into `data/mini/`:

```sh
scripts/pull-from-mini.sh --dry-run     # list what would be copied
scripts/pull-from-mini.sh               # copy new or changed files
```

`--light` copies only what a storyline data packet reads: `data/tidy_long` without
`features_wide.parquet` (games, box scores, plays, stints, injuries) and `data/site_build`
(our forecast and the books' lines) and `data/health` (the daily health check, once the Mini has
run it). About 0.6 GB the first time, then seconds.

```sh
scripts/pull-from-mini.sh --light       # before a data packet
```

### Morning pull on the laptop

A laptop LaunchAgent (`deploy/launchd/com.merritt.nba-props.pull.plist`, 06:15 local, after the
Mini's refresh, daily forecast and first site build) runs `--light --batch`, so the tables a
data packet reads are current without a hand pull. If the laptop is asleep at 06:15 the job runs
once on wake; away from the home network it fails and logs that, changing nothing. Log:
`data/logs/pull.log`.

It cannot type a password, so it needs an SSH key. One time, on the laptop (the second command
asks for the Mini account's password once):

```sh
ssh-keygen -t ed25519 -N "" -C "nba-props laptop pull" -f ~/.ssh/nba_props_pull
ssh-copy-id -i ~/.ssh/nba_props_pull.pub merrittocracyclaw@Stephens-mac-mini.local
scripts/pull-from-mini.sh --light --batch      # must now run without asking for anything
```

The script uses `~/.ssh/nba_props_pull` whenever that file exists, hand pulls included. The key
has no passphrase (a 06:15 job has nobody to type one), so anyone who can read this laptop
account's files can log in to the Mini as `merrittocracyclaw`; the laptop's disk encryption and
login are what protect it. To withdraw it, delete its line from `~/.ssh/authorized_keys` on the
Mini. Then install the job (the commands are in the plist's header).

It connects as `merrittocracyclaw` (the account Earnest runs under) to
`Stephens-mac-mini.local` and asks for that account's password (plain SSH). It reads
`~/nba-props/data/` in that account's home. If that changes, set `NBA_PROPS_MINI`
(user@host) or `NBA_PROPS_MINI_DIR` (path relative to that home). The pull never deletes or writes
anything on the Mini, and it leaves the laptop's own `data/` (dev runs, probes) alone.
In `data/mini/manifest.csv` the `path` column holds Mini absolute paths. Keep the part
from `raw/` on and look it up under `data/mini/`.

## Backups

`scripts/archive-to-icloud.sh` copies the data that cannot be remade into iCloud Drive, in
`nba-props-archive`, as dated compressed archives: `data/raw` with `data/manifest.csv` (paid Odds
API history and the ESPN files), `data/inplay` (the paid in-play backfill) and `data/mini` (the
Mini's captures as last pulled). It does not move or change anything in `data/`. A set is
archived only when it changed since its newest archive, and older archives are removed only after
the new one is checked. Run it on the laptop after each `scripts/pull-from-mini.sh`. `--dry-run`
says what would happen. The command to restore a set is in the script's header:
`zstd -dc raw-YYYYMMDD-HHMMSS.tar.zst | tar -xf - -C /some/folder`.

## Development

```sh
uv run ruff check . && uv run ruff format --check . && uv run pytest
uv run --group dev ruff check src tests eda deploy
uv run --group dev --group model --group torch --group databricks --with optuna pytest -q   # includes torch and tuning tests (the tuning tests need mlflow, in the databricks group)
```

Tests use recorded, trimmed API responses in `tests/fixtures/` and make no network calls.
