# Handover: the public site for the NBA model (written 2026-12-11)

Paste the "Prompt for the next session" block into a fresh Claude Code session in this repo.
Everything else here is the detail behind it. CLAUDE.md and `docs/project_summary.md` hold the
state of the models; this file holds only the site work and what was left open.

## Prompt for the next session

Read `docs/handover_site.md` first, then CLAUDE.md. We are building the public site for the NBA
model on GitHub Pages at merrittocracy.org. First: check `git status`. The daily forecast step
(`src/nbaprops/daily.py` and the files listed under "Uncommitted and unreviewed" in the handover)
was written by a builder agent and has NOT been reviewed; review it independently before
anything else (results of the existing forecast path must be identical, no torch needed, under
about 10 GB, nothing scored against this season's outcomes), fix what you find, then tell me
what you found and propose the commit. Then walk me through setting up GitHub Pages, and after
that build the lines piece and the page generator. Do not commit, push, install anything on the
Mac Mini or change DNS without asking me first.

## Decisions Steve made on 2026-12-11

- Host: GitHub Pages, domain `merrittocracy.org` (registered at Namecheap, parked; DNS changes
  are Steve's to make). The site gets its own public repo holding generated pages only.
- Page content: what the reader page mockup has (ranges, chances, the sportsbooks' average line,
  model minus line) plus the most favourable posted line and price for each side, with no
  sportsbook named. Label it as a shopping aid, not an edge (catalog Part P).
- Updates twice a day: early morning, and just after the 11:00 AM Eastern line snapshot.
- Games more than about a day out have no lines yet: show "lines not posted yet", and later set
  our early number beside the books' opening line (needs the daily archive the forecast job keeps).
- Earnest (the Mac Mini) needs no Databricks. `databricks-sdk` and `mlflow` are in their own
  `databricks` group now.
- A two-week trial of points-only checks 30 to 48 hours before tip is in the capture code
  (commit 45d6616, ends by itself 2026-12-27 00:00 UTC). It only takes effect once the Mini has
  pulled. After 2026-12-26 read the Mini's manifest for kinds `pts_t30` to `pts_t46` and report
  how often a points line existed that early.
- The Mini has 16 GB of RAM and about 112 GB of free disk.

## Build order and status

1. Nightly data refresh: DONE, committed (f1f6a81), reviewed. `nbaprops.refresh`, plist at 03:15
   local, NOT installed. Peak memory 11.2 GB (14.1 GB for `--full`). One-time Mini setup is in
   README "Nightly data refresh" (2.6 GB of ESPN history exists only on the laptop).
2. Daily forecast: REVIEWED 2026-12-11 (second session), committed (3fdd012). Meant
   to run 04:30. Review result: weekly sheet, injury scenarios, upcoming rows and the full
   feature build are identical on the committed code and on the change; no torch, mlflow or
   databricks needed; nothing scored against 2025-26 or 2026-27 outcomes; 13.3 minutes; peak
   memory 10.74 GB (target was about 10; the peak is in the injury-scenario stage). Two small
   fixes by the reviewer: upcoming.build_rows frees each day's table (upcoming stage 10.56 to
   9.77 GB); absent.run_scenarios never takes range rows from a season after 2024-25.
   Also on 2026-12-11: the site's DNS and certificate are live and "Enforce HTTPS" is
   ticked (plain HTTP answers 301), and the live lineups test was judged (28 games: all ten right in 80.9% of
   snapshots, 9.64 of ten on average, substitutions seen a median 82 s late); unloading the
   livegame plist on the Mini is Steve's call.
3. Lines for upcoming games: BUILT 2026-12-11 (second session), committed 2026-12-12:
   `src/nbaprops/sitelines.py`, `tests/test_sitelines.py`. Reads only the raw snapshots already
   stored (no request, no credit), the last three days of them; per game, player and stat the
   average line, books, friendliest line and price on each side, and the opening line; fantasy
   apps out; book names only in the private parquet. On the pull of 2026-12-11 22:23 UTC: one
   game with lines (that day's only game; the next day's eight had no open snapshot yet), 9
   sportsbooks, 71 rows, 0.4 s. Not reviewed by a second agent.
4. Page generator: BUILT 2026-12-11 (second session), committed 2026-12-12 (Steve looked at the page in a browser; neither piece has had a second-agent review): `src/nbaprops/sitepage.py`,
   `site/nba.template.html`, `site/index.template.html`, `tests/test_sitepage.py`, and the
   plist `deploy/launchd/com.merritt.nba-props.site.plist` (06:00, 11:25 and hourly 13:25 to 22:25 local,
   not installed; it builds, it does not publish). Per Steve: a brand landing page at the root,
   the forecast under `/nba`, and one game at a time picked from a row of that day's games. The
   friendliest-number column, the lines-not-posted note and the early number beside the books'
   opening line (real, from `archive/`; it appears from the second day of forecasts on) are in
   the template; the mockup's two sketch tabs with made-up numbers are left off. Built in
   scratch from the forecast of as-of 2026-12-11: 44 games, 880 player rows, 345 KB. The script
   was exercised in a DOM stand-in only (every day, game, stat and player detail, no error);
   Steve looked at it in a browser on 2026-12-12 (legend reworded by shape, hover text, the
   middle number in each row, "Today" on the first day chip). Not reviewed by a second agent.
5. Publish step: BUILT and committed 2026-12-12: `src/nbaprops/sitepublish.py`,
   `tests/test_sitepublish.py`, and `--publish-repo DIR` on `nbaprops.sitepage`. No deploy key:
   the Mini already pushes to the org's repos, so it uses the site repo clone's own remote.
   First real publish 2026-12-12, by hand from the Mini (refresh --full 153 s and 8.2 GB there,
   daily about 11 minutes and 9.1 GB, 55 games and 8 with lines; the site is live). The Mini's
   token needed the site repo added to its repository access, and a push over ssh needs
   `security unlock-keychain` first. The site plist now passes `--publish-repo`. Still to do,
   needing Steve: pull on the Mini and install the refresh, daily and site plists, then read
   `data/logs/site.log` after the first scheduled publish. DNS is done.
6. Later: game-day and in-game views (need live lineups; the `livegame` test on the Mini was
   judged on 2026-12-11, see item 2, and its plist was unloaded by Steve on 2026-12-13; plans:
   `docs/plan_tipoff_gameday.md` and `docs/plan_ingame_live.md`).
   2026-12-14 note: the game-day view is built in scratch and not installed or published. `nbaprops.sitepage
   --gameday-dir data/gameday_live` overlays `gameday_forecast.parquet` on the ahead rows (used only when
   its as_of matches, it was made the same Eastern day and it is not stale), each game's line says which
   forecast it shows, and a player the NBA report lists Out or Doubtful shows no range. The page script
   has a DOM stand-in test, `tests/sitepage_dom.js`, run by `tests/test_sitepage.py` when node is
   installed (ahead-only, game-day and mixed pages). Not looked at in a real browser. The site plist
   passes `--gameday-dir data/gameday_live` since 2026-12-15, after a clean scheduled night of the gameday
   and gamedaywatch jobs on the Mini (catalog Part S; README, "Game-day forecast").

## Uncommitted and unreviewed (the daily forecast builder's work)

New: `src/nbaprops/daily.py`, `src/nbaprops/quantiles.py`, `tests/test_daily.py`,
`deploy/launchd/com.merritt.nba-props.daily.plist`. Changed: `README.md`,
`eda/reader_page_mockup.py`, `src/nbaprops/absent.py`, `forecast.py`, `simulate.py`,
`torchmodel.py`, `upcoming.py`, `weeksheet.py`, `wide.py`. That is more files than the brief
expected, and the builder had not sent its report when this was written, so nothing about it is
known to work. The brief: one command after the refresh that writes `data/site_build/
forecast.parquet`, `forecast.json`, `forecast_info.json` and a dated archive copy; the model
frozen (no re-tune, no re-prune); no torch import in the forecast path (`simulate` imported
constants from `torchmodel`); peak memory under about 10 GB; nothing scored against 2025-26 or
2026-27 outcomes; tested only in the scratch copy
`/private/tmp/claude-501/s/640951148704/scratchpad/daily_test/` (may be gone after a reboot).
Review points: every changed module's outputs identical to before on a 2024-25 as-of date;
`uv run --isolated --group model python -m nbaprops.daily` works without torch, mlflow or
databricks; full suite in a clean environment; ruff; ASCII; the laptop's `data/tidy_long` not
overwritten.

## The daily forecast builder's report (arrived after the section above was written; still unreviewed)

Its own claims, none checked by the reviewer yet:
- `python -m nbaprops.daily` runs end to end on the scratch copy for as-of 2026-12-11: 44 games,
  1,154 rows, about 13 minutes, peak memory 10.8 GB (over the 10 GB target; it suggests running
  the injury-scenario stage in a child process to get under). Two runs identical.
- The existing path refits the frozen ahead configuration at every run on all player-games
  before the as-of day (225,640 rows, 2018-19 to 2026-27 to date); ranges come from the
  walk-forward file through 2024-25. Nothing re-tuned; nothing scored against outcomes.
- No torch: `QUANTILES`, `MEDIAN`, `pinball_np`, `cdf_at`, `quantile_report` moved to a new
  `quantiles.py`, re-exported by `torchmodel`. Ran under `uv run --isolated --group model`.
- Refactors to check carefully: `weeksheet.main` split into `build_sheet()`; `absent.main` split
  into `run_scenarios()` with helpers moved in from the mockup script; `upcoming.build` and
  `wide.build` changed for memory (`wide.build` now converts to float32 one feature at a time;
  it says a full features rebuild equals the old table on all columns). `wide.py` is also used
  by the refresh and the stat model, so verify that claim independently, and re-measure the
  refresh's peak memory.
- Reasons are off by default (they add about 8 minutes and 3 GB).
- Decisions it left for Steve: the plist runs once a day at 04:30 (the page wants two updates:
  add a second time or let the page build handle the second); an injury list older than 6 hours
  is applied and labelled stale, not dropped; the archive keeps the first run of each day.
- Mini setup it lists: `uv sync --group model`; rsync of the kept lists, `tuned_settings_ahead.json`
  and `walkforward_ahead_tuned.parquet` (25 MB) from the laptop; the injuries job running.
- Its checks: base suite 517 passed, 3 skipped; ruff clean; 91 passed in an isolated dev+model
  environment on the touched modules' tests.

## GitHub Pages: done on 2026-12-11, and what is left

Done by Steve on 2026-12-11: the public repo `merrittocratic/merrittocratic.github.io` exists
(README only), its Pages custom domain is `merrittocracy.org`, and Namecheap's Host Records hold
GitHub's four A records on `@` (185.199.108.153, .109.153, .110.153, .111.153) and a CNAME on
`www` to `merrittocratic.github.io`. The parking records and the SPF TXT record were removed.
Checked from the laptop: the bare domain resolves to GitHub at public resolvers and GitHub
serves the repo for it over HTTP. Still pending when this was written: the `www` CNAME had not
yet appeared at Namecheap's name servers (it was first saved misspelled, then corrected), the
Pages DNS check had not been re-run, no certificate yet, "Enforce HTTPS" not ticked. First
thing next session: `dig +short www.merrittocracy.org` and `curl -I https://merrittocracy.org/`,
then have Steve press "Check again" and tick "Enforce HTTPS". Other repos in the org with Pages
on should then serve under `merrittocracy.org/<repo>` (confirm in GitHub's docs before relying
on it). The original step list follows for reference.


1. Create a public repo in the `merrittocratic` org for the site (generated pages only).
2. Put a first `index.html` in it (the mockup is enough to prove the chain).
3. Repo Settings, Pages: publish from the main branch; set the custom domain to
   `merrittocracy.org`.
4. Namecheap, Advanced DNS (Steve): remove the parking CNAME on `www` and the URL redirect on
   `@`; add GitHub's four A records on `@` and a CNAME on `www` to `merrittocratic.github.io`.
   Take the exact values from GitHub's Pages documentation at the time; leave the SPF TXT record.
5. Wait for DNS, then tick "Enforce HTTPS" in the Pages settings.
6. On the Mini: a deploy key with write access to the site repo only, stored in the Keychain,
   and a publish job that copies the built pages into a clone and pushes (launchd, never cron).
Decided by Steve on 2026-12-11: a brand landing page at the root and the forecast under `/nba`;
later `/nfl`, college football and others each get their own path.

## Other things left open (not site work)

- Injury work (catalog Part O): the sharper who-plays chance is built; the box-score model
  hands out a missing regular's minutes badly. Open: a learned share in place of proportional
  scaling, the chance in gamenet and the chain, the live ESPN list mapped to the report states,
  a schedule of report reads (late evening before, and game-day morning).
- The Mini must `git pull` for the early points trial and to get the refresh code.
- The forecast step needs files that exist only on the laptop (kept lists, tuned settings,
  walk-forward files); the builder was asked to list them with sizes in the README.
