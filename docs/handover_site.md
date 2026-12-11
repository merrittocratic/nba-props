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
2. Daily forecast: BUILT BY AN AGENT, UNREVIEWED, UNCOMMITTED (see below). Meant to run 04:30.
3. Lines for upcoming games: NOT STARTED. From the Mini's captured raw snapshots (no extra Odds
   API calls: every game already gets open, morning and close snapshots for all six markets,
   and points every 2 hours): per player and stat the average line, the count of books, and the
   friendliest posted line and price for the over and for the under; fantasy apps left out.
   Must run twice a day. The full `nbaprops.tidy` rebuild is too heavy for that; parse only the
   recent raw files.
4. Page generator: NOT STARTED. Start from `eda/reader_page_mockup.py` and its template. The
   reviewed design is the private artifact https://claude.ai/artifact/MxEzuzqYmWtsNb5T2e1eMU
   (version of 2026-12-11; its source is NOT in the repo, it was patched from
   `eda/figures/reader_page_mockup.html` in a scratch folder: add the friendliest-number column,
   the lines-not-posted note and the early-number line to the template when building for real).
   Steve had not yet given his review of that version.
5. Site repo and push from the Mini (deploy key in the Mini's Keychain), then DNS.
6. Later: game-day and in-game views (need live lineups; the `livegame` test on the Mini has not
   been judged yet).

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
Open question for Steve: whether the forecast page is the whole site or sits under a path such
as `/nba` with a brand landing page at the root (the NFL and other models may want a home too).

## Other things left open (not site work)

- Injury work (catalog Part O): the sharper who-plays chance is built; the box-score model
  hands out a missing regular's minutes badly. Open: a learned share in place of proportional
  scaling, the chance in gamenet and the chain, the live ESPN list mapped to the report states,
  a schedule of report reads (late evening before, and game-day morning).
- The Mini must `git pull` for the early points trial and to get the refresh code.
- The forecast step needs files that exist only on the laptop (kept lists, tuned settings,
  walk-forward files); the builder was asked to list them with sizes in the README.
