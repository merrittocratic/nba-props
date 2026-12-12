# Handover: an /nfl page on merrittocracy.org

Written 2026-12-12 in the nba-props session that built and published the NBA page. It is for a
fresh session started in `~/boxscore-prophet`. Steve asked for the page this season. Nothing
here has been built. The facts about boxscore-prophet below come from a read-only survey of the
laptop's copy (last fetched 2026-11-30, so behind the Mini); check each one before relying on it.

## What exists already (the site)

- merrittocracy.org is GitHub Pages on the repo `merrittocratic/merrittocratic.github.io`
  (public). It went live on 2026-12-12 with a landing page at the root and the NBA ranges page
  under `/nba`.
- The Mac Mini has a clone at `~/merrittocratic.github.io` (https remote; the Mini's GitHub token
  can write to it since 2026-12-12; commits there are authored with a repo-local identity, a
  GitHub no-reply address, so the Mini's account and host name do not reach the public history).
- nba-props publishes with `nbaprops.sitepublish` (src/nbaprops/sitepublish.py): it stops when
  the clone has uncommitted changes, pulls with `--ff-only`, copies only the two pages it owns
  (`index.html`, `nba/index.html`), makes no commit when only a build time stamp changed, commits
  "Site build <UTC time>" and pushes. `CNAME` and every other file are left alone. It runs from
  launchd after each NBA page build (06:00, 11:25, hourly 13:25 to 22:25 Eastern).
- The NBA page is one self-contained HTML file: a template (`site/nba.template.html`) with a
  marker that the generator replaces with a JSON blob; all rendering is plain JavaScript in the
  page; light and dark colour schemes; no outside requests, no trackers. The landing page
  template is `site/index.template.html`; its NFL card is a non-link that says "Not here yet."

## What boxscore-prophet has (from the survey)

- R, a weekly PPR fantasy model. Per player and week it publishes two calibrated chances:
  P(start) and P(boom), with thresholds by position. Earnest runs it on the Mini through launchd
  (full run Tuesday 23:30, rescores Thursday 15:00, Saturday 15:00, Sunday 08:00, Monday 15:00
  Eastern) by `scripts/earnest_cron.sh`, which commits `output/` and pushes.
- Page-ready files per week in `output/`: `10d_start_board_<season>_w<week>.csv` (position,
  rank, player, team, opponent, start_pct, boom_pct), boom, streamer and movers boards,
  `10b_game_slate_*` (kickoff, weather), `10c_scored_slate_*` (report and practice status,
  override flags), and `10c_scored_detail_*` (team spread, implied total).
- No ranges on fantasy points (the stored intervals are on EPA), no player prop lines, no site
  or HTML code.
- Its own rules, which bind this work: nothing publishes without Steve's explicit yes; no public
  claim of an edge over the market until it is real and reproducible (the consensus ranking
  currently beats the model on RB, WR and TE); R style rules from the global CLAUDE.md; the
  single-writer rule on deployment files; writing files can trigger hooks.

## Suggested shape (to confirm with Steve before building)

- One page at `/nfl/`: pick the week's position or game, see each player's start chance and
  boom chance with his practice and report status, and the game's spread and implied team total
  beside the game. What a "start" and a "boom" mean (the thresholds) is stated on the page.
- Framed as the model's read. No claim to beat the consensus, no picks, no betting-advice
  framing, full player names, every rank names its measure.
- No range bars and no sportsbook player lines until the model stores them honestly.

## Suggested build

1. A page generator in boxscore-prophet (R is fine; it only has to read the week's CSVs, write a
   JSON blob into a template and produce `nfl/index.html`). ASCII only in files; escape other
   characters in the JSON.
2. A publish step with the same rules as `nbaprops.sitepublish`, owning only `nfl/index.html`:
   stop on a dirty clone, `git pull --ff-only`, copy, commit only on a real change, push,
   `GIT_TERMINAL_PROMPT=0`. Either a short script in boxscore-prophet, or teach
   `nbaprops.sitepublish` a `--pages` option and call it (that makes one repo depend on the
   other; the short script is the simpler choice).
3. Both publishers share one clone. Each holds it for under a second, and the NBA one retries an
   hour later if it finds the clone dirty, but a lock (for example `mkdir` of a lock folder next
   to the clone, removed on exit) would make a collision impossible. Decide and say which.
4. Call the generator and the publish step at the end of `scripts/earnest_cron.sh`, so every
   full run and rescore updates the page. launchd only on the Mini, never cron.
5. In nba-props: turn the landing page's NFL card into a link to `/nfl/`
   (`site/index.template.html`) only once the NFL page is live, so the link never 404s.
6. A push from an ssh session on the Mini needs `security unlock-keychain
   ~/Library/Keychains/login.keychain-db` first; launchd jobs do not.

## Timing

It is NFL week 14 or so; the fantasy season has three or four weeks left. A first version this
week is worth more than a complete one in January.

## Prompt for that session

Read ~/nba-props/docs/handover_nfl_page.md, then this repo's CLAUDE.md and HANDOFF.md. Pull
first. We are adding an /nfl page to merrittocracy.org from the weekly start and boom boards.
Check the handover's facts about this repo against the current files, tell me what you expect
the page to show for the current week before building, then propose the page and the publish
step. Do not commit, push, change anything on the Mini or publish without asking me first.
