---
name: storyline-data-packet
description: Given a list of NBA storylines (team or player narratives, e.g. "are the Rockets for real?", "the Warriors are a different team with Curry", "he's on a heater"), build a fact-based data packet that looks BACK at every game so far this season from this repo's box scores, play-by-play and lineups, then AHEAD to the coming game or week with our model's ranges and chances. Use when Steve gives storylines for a Merrittocracy NBA piece (week-ahead article, claim check, X thread) and wants the supporting numbers pulled together.
---

# Storyline Data Packet (NBA)

Turn a short list of narrative claims into a sourced data packet Steve (or
Cousin Claude, his outside writing-help Claude, which has no repo access)
can write from. This is research, not drafting: never write the article
here. Voice and format rules for the eventual piece are in
`~/nfl-draft-model/CONTENT_GUIDE.md`; this skill only feeds it.

A port of the skill of the same name in `~/boxscore-prophet` and
`~/nfl-draft-model`. Same job: test what people are saying against the
data. Two formats matter most here (Steve, 2026-12-02): mainly **"the week
ahead, in ranges"** (a matchup or situation in the coming week: a star
out, a role change, a trade), and occasionally a **claim check** ("tough
matchup", "he's hot", "next man up"). Never a scorecard of how the model
did.

Every storyline gets two halves, in this order: **Looking back** (what
the season so far shows) then **Looking ahead** (the coming game or
week, with our ranges). A pure claim check may have no look-ahead; say so
and skip it.

## Inputs

Steve gives a list of storylines, usually 3 to 5. Default window: looking
back = every regular-season game this season through the latest day in
the tables; looking ahead = the team's next game, or its games in the
next 7 days for a week-ahead piece. Confirm if he names another window.

## Step 0: how fresh the tables are (do this first, say it first)

The numbers come from `data/mini/tidy_long/` (the Mini's nightly refresh,
copied to the laptop by `scripts/pull-from-mini.sh`). A laptop job runs
the light pull each morning at 06:15 when it is installed and the Mini
is reachable; by hand it is `scripts/pull-from-mini.sh --light`, which
needs Steve's SSH login unless the pull key is set up (README, "Morning
pull on the laptop"). `data/tidy_long/` is the older laptop copy; do not
use it for the current season.

```sh
uv run python -m nbaprops.storyline            # first line: season, games, first and latest day
```

Open the packet with that line ("Through games of 2026-12-13, 370
games"). If the latest day is more than a day or two behind the calendar,
run `scripts/pull-from-mini.sh --light --batch` (it never prompts; it
works only with the pull key) and check again; if that fails, stop and
ask Steve to run the pull before building anything: a packet
that silently misses a week of games is worse than no packet. Do not
fetch games yourself and do not run `nbaprops.refresh` on the laptop
copy.

Also read `data/mini/health/status.json` (the Mini's daily health check, brought
by the same pull). Say so in the opening line if the file is missing, older
than 26 hours (`run_at_utc`), or has `status` FAIL (name the FAIL checks from
its `text`): a dead checker or a broken job means the tables may be behind.
That is a note, not a stop: the latest-day test above still decides.

## The helper: `nbaprops.storyline`

One set of definitions for every packet (possessions, ratings, the four
factors, usage, ranks, the qualifier pool). Read its docstring once; use
its functions, do not re-derive a rating by hand.

```sh
uv run python -m nbaprops.storyline --team "Golden State Warriors"
uv run python -m nbaprops.storyline --player "Stephen Curry" --build-dir data/mini/site_build
```

```python
from pathlib import Path
import pandas as pd
from nbaprops import storyline as st

d = Path("data/mini/tidy_long")
games, box = st.load(d)  # this season, regular season, finished games
tg = st.team_games(games, box)  # one row per team and game
season = st.team_season(tg)  # totals, rates, <col>_rank among the 30 teams
last10 = st.team_season(tg.groupby("team").tail(10))  # any subset of rows works
sched = st.schedule(tg, season)  # opponents' net rating, record against .500 teams
pg = st.player_games(games, box, tg)
players, pool = st.player_season(pg, tg)  # ranks among qualifiers; pool = size and rule
st.with_without(tg, pg, player_id, team)  # the team in games he played and games he missed
st.on_off(pd.read_parquet(d / "stints.parquet"), games, box, team)  # per 48 minutes
plays = st.read_plays(d, games)  # shot rows only
st.shot_zones(plays)  # by team; by="player_id"; by="defense" after with_opponent
st.forecast_rows("data/mini/site_build", team=..., player=...)  # our coming ranges and chances
st.line_rows("data/mini/site_build", player=...)  # the books' numbers on the page
prev_games, prev_box = st.load(d, season=2026)  # last season, same functions
```

Team and player names are full names as ESPN writes them (the command
lists the team names when one is misspelt). `season` is the year a season
ends in: 2027 is 2026-27.

For a cut the helper does not have (a split by rest, by opponent tier,
before and after a date, a lineup of five), filter `tg` or `pg` with
pandas and pass the rows back through `team_season`, or compute it from
`stints` / `plays` and say exactly how in the packet's note.

## Process, per storyline

### Part 1: Looking back (season to date)

1. **Name the team, players and games the storyline turns on.** A team
   claim ("the Rockets are for real") still needs a unit or a player to
   ground it (the offense, the defense at the rim, a lead guard).

2. **Pull every game so far, not just the last one.** A short game log
   (opponent, result, score, offensive and defensive rating, pace) plus
   season-to-date totals and ranks across the full stat menu below. Two
   things make a "for real?" claim concrete:
   - **Trend:** is it steady across games, or is one stretch carrying the
     season line? Compare the last 10 with the season, and look at the
     log. Say which.
   - **Who they did it against:** `st.schedule` (opponents' net rating,
     record against .500-or-better teams), and last season's figure for
     the same stat for "back to form" or "step back" claims.

   **Lead with the number a fan knows, then the rate behind it.** "118
   points a game, 3rd" next to "112.1 points per 100 possessions, 16th"
   is the shape: volume from pace against real efficiency. When the raw
   number and the rate disagree, that gap is usually the nugget; when
   they agree, say so in a clause and move on. Rotate stat families
   across bullets: if every bullet leads with net rating, rework it.

   **Stat menu (pull what applies to both the storyline's team and its
   opponent; rank among the 30 teams, or among qualifiers for players):**
   - *Results:* record, home and away, last 10, games decided by 5 or
     fewer, margin, record against .500-or-better teams, rest (second
     night of a back-to-back from `tg.back_to_back`).
   - *Scoring and pace:* points for and against per game, pace,
     offensive, defensive and net rating.
   - *Four factors, both sides:* effective field-goal %, turnover %,
     offensive and defensive rebound %, free-throw rate.
   - *Shot diet and shooting, both sides:* share of shots that are
     threes and three-point %, shots at the rim, mid-range (from
     `shot_zones`), true shooting, assists per made basket.
   - *Defense events:* steals, blocks, opponent turnover %, what
     opponents shoot by zone (`shot_zones(..., by="defense")`).
   - *Players:* games and starts (and games missed), minutes, points,
     rebounds, assists, threes made and attempted, true shooting, usage,
     per-36 rates, plus-minus per game; his game log for streak claims.
   - *With and without:* `with_without` for games he missed; `on_off` for
     minutes inside games he played. Both describe the team around him
     as much as him: say how many games or minutes sit behind each side,
     and do not lean on a side with under about 150 minutes or 5 games.
   - *Availability:* `data/mini/tidy_long/injuries.parquet` (ESPN's list
     over time) and the `dnp_reason` column of the box scores.

3. **Like-for-like comparisons.** Any comparison across seasons, teams
   or players uses the SAME stat, the SAME side (offense, defense or
   net) and a stated pool on both ends. Never pair last season's
   offensive rank with this season's net rank. For a player rank, name
   the pool every time ("5th of 274 qualifiers: at least half his team's
   games and 15 minutes a game"); a partial season gets its game count
   ("2026-27, 24 games"). A per-game figure and a per-possession figure
   are different stats. If the like-for-like number is not pulled, pull
   it before writing the bullet.

4. **Check whether this repo has already tested the claim.** Many stock
   NBA claims were measured in `docs/eda_catalog.md` (search it for the
   topic, for example rest, opponent defense, a teammate out, who
   starts) and summarised in
   `CLAUDE.md`, "Where things stand". A measured answer ("a listed-out
   teammate is worth about +0.6 points to the others on average, on four
   seasons") beats a fresh anecdote. Quote it as a house finding with
   the seasons it was measured on; do not rerun a model for a packet.

5. **If the data contradicts the storyline, say so plainly** and lead
   with what it shows. A corrected nugget is usually a better nugget.
   Shapes this takes; do not reach for one out of habit:
   - *The premise does not hold:* "they can't score without him" when
     the offense is level and the defense is what fell.
   - *It holds, but not for the stated reason:* the win streak is real,
     and it is the schedule (five of seven against bottom-ten offenses)
     or opponents' three-point shooting, not the change everyone credits.
   - *Record against underlying numbers:* a record carried by close
     games, or by what opponents shot from three (which a defense
     controls little); only when this team's numbers show it, never as a
     stock explanation.
   - *Small sample dressed as a trend:* five hot games inside a season
     line that has not moved. Give both and the game counts.
   If the numbers back the storyline with no twist, say that: "the data
   says what you'd think, and here is the number that shows it" is still
   a piece.

### Part 2: Looking ahead (the coming game or week)

6. **The game and its context**, from the forecast rows (`opponent`,
   `venue`, `game_date`, `days_ahead`) and the team's log (rest, second
   night of a back-to-back). This repo publishes no win probability and
   no projected score, and the stored game lines stop at 2026-10-31:
   never state a spread, a total or a chance of winning unless Steve
   supplies one, and then as the market's number.

7. **Profile the opponent** with the same helper and the same menu as
   step 2, both sides of the ball.

8. **Match strengths against weaknesses.** One or two sharp points beat
   a side-by-side table ("the Warriors take 48% of their shots from
   three, 6th; this opponent allows the 2nd-lowest share"). If the game
   is the first real test of the storyline ("first top-five defense
   they have seen"), say so: that is the hook.

9. **Our model's ranges and chances** for the storyline's players, from
   `st.forecast_rows` (`nbaprops.daily`'s file, the ahead model, made
   the morning of `as_of`):
   - Always the range: "22 points in the middle, 12 to 34 as the
     10-to-90 range", never the middle alone.
   - The chances it stores (20+ and 30+ points, 10+ rebounds, 10+
     assists, 3+ threes, double-double, triple-double). For another
     mark, read the `curve_<key>` columns of `forecast.parquet` (the
     chance of k or more for every k; layout in `nbaprops.daily`'s
     docstring).
   - Who the injury list has out and what that did to teammates
     (`injury_out`, `teammates_out`, the `*_shift` columns). The list
     is as of the forecast's run; say the day.
   - Set the range beside his season line from step 2. Where they
     differ, the forecast's own columns usually say why (a teammate
     out, his minutes); say that, do not guess.
   - Say which forecast it is and when it was made ("our ahead model,
     made the morning of 2026-12-14"). On game day the public page may
     show the game-day forecast for the same player; the packet quotes
     the file it read. A player with no row (he has played fewer than 3
     of his team's last 10 games) has no forecast: say that, never fill
     one in.
   - The books' number, if the page has one (`st.line_rows`: the average
     line and how many books), quoted as the market's number beside our
     range. Never as a pick, and never name a sportsbook.

## Hard rules

- **No grading of our forecasts against 2026-27 results.** 2025-26 and
  2026-27 are the model's test seasons (`CLAUDE.md`): they were scored
  once and are not scored again without Steve's say. A packet describes
  what players and teams did (box scores are facts) and what our model
  says about games not yet played. It never reports "our model called
  it", hit rates, or a miss, for this season. If a storyline needs that,
  say it is Steve's call and stop there. Published results on earlier
  seasons (`CLAUDE.md`, the catalog) can be quoted as measured.
- **Nothing that reads as betting advice.** No "value", "edge", "lock",
  "play", no over/under recommendation. A line is the market's number
  and a chance is a chance.
- **Ranges, not point estimates,** for anything our model says. "Our
  model", never "the model" or "my model".
- **Full player names. Every rank names its measure and its pool.**
- **Never quote a number from memory or estimate one.** Run the pull. A
  wrong-direction number reads exactly as confident as a right one.
- **Estimates are labelled.** Possessions, ratings and usage here are
  the standard box-score estimates and will differ a little from
  NBA.com's; say "by our count" once. On/off here is per 48 minutes.
- **No claims about a player's character, effort or intangibles.**
  Coaching and roster decisions are fair game when the numbers back it.
- **This repo has no tracking data** (defender distance, touches, drives,
  shot quality models). If a storyline needs it, say it is not pulled
  and use what is here; never invent a stand-in.
- **Chat output only.** A packet is never a repo file. Write a file only
  if Steve asks in that session, and then in `~/content/draft/`.
- **Self-contained.** No file or line references in the packet; Cousin
  Claude cannot open them. Tag each fact by source: *box score*,
  *play-by-play / lineups*, *our model*, *the books*, *house finding*.
- **First use of a stat a casual fan would not know gets a one-clause
  gloss inline;** later mentions go bare.

### Plain-language glossary (reuse this phrasing, only for terms used)

- **Offensive / defensive rating:** points scored / allowed per 100
  possessions, which takes the speed of the game out of it.
- **Net rating:** the difference between the two; how much a team
  outscores opponents per 100 possessions.
- **Pace:** possessions per 48 minutes.
- **Effective field-goal %:** shooting percentage that counts a three as
  one and a half makes, since it is worth one and a half twos.
- **True shooting %:** points per shooting chance, free throws included;
  one number for how efficiently a player turns shots into points.
- **Turnover %:** the share of a team's possessions that end in a
  turnover.
- **Offensive rebound %:** the share of its own misses a team gets back.
- **Free-throw rate:** free throws attempted for every shot from the
  field; how often a team gets to the line.
- **Usage:** the share of his team's possessions a player finishes (a
  shot, a trip to the line or a turnover) while he is on the floor.
- **Per 36 minutes:** a player's numbers scaled to a starter's night, to
  compare players who play different minutes.
- **On/off:** how the team's scoring margin differs with a player on the
  floor and with him sitting, here per 48 minutes.
- **10-to-90 range:** our model expects the result to land inside it
  about four times in five.

## Output

Chat output, organized by storyline. First line of the packet: the data
through-date and game count (step 0). Each storyline gets two labeled
blocks, **Looking back** then **Looking ahead: <opponent, date>**, each
a short list of sourced bullets, not prose. End each storyline with a
one-line verdict on the question ("for real: the efficiency and the
schedule both back the record" / "the record is ahead of the underlying
numbers") and the one matchup point most worth watching. Close the packet
by naming anything that came back weaker than, or contrary to, the
proposed storylines, and anything asked for that this repo cannot answer.
