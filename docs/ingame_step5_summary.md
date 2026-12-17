# In-game forecasts: summary for the step 5 decision

Written 2026-12-16 for Steve. Step 5 of `docs/plan_ingame_live.md`: what runs live and what the
page shows. Detail and every table: `docs/eda_catalog.md`, Part T (T, T2, T3, T2c, T4, T5, each
with a Review). Nothing here is live, installed or published.

Words used. **Checkpoint**: a game minute (6, 12, ... 42) at which a model forecasts the player's
final total. **Trees**: the boosted-tree checkpoint model (`nbaprops.ingamemodel`). **Possession
GRU**: the network that reads the game possession by possession (`nbaprops.possnet`); **checkpoint
GRU**: the smaller network (`ingameseq`). **Mean miss**: average distance between forecast and
final total. **Pinball**: a score for the whole range, lower is better. **Stored inputs**: lineups
rebuilt after the game (what every earlier score used). **Late**: the feed's own missing
substitutions. **Stale**: the reader forecasts the moment the real clock passes the checkpoint,
with only what the feed has shown (about 25 seconds of game clock behind). **Live line**: the
books' in-play points line, made only from quotes that can be a live price (see step 4).

## What each step found, against what was expected

| Step | Expected | Found |
|---|---|---|
| 1. The feed (37 captured games, 2026-27, feed only) | Same as the first look (80.9%) | All ten on the floor right in 81.3% of snapshots. Plays arrive a median 29 s after their stamp, substitutions 43 s. A wrong lineup lasts a median one snapshot (a minute). As expected. |
| 2a. Trees on live-style inputs (2024-25, 27,515 player-games, no refit) | 1% to 3% worse everywhere | Late substitutions: 0.3% or less on mean miss through minute 30, nothing at quarter breaks. Stale: 0.4% to 1.4% through 30 (minutes 2.2% at 18); at 42, points 4.65% (1.338 to 1.401) and minutes 10.6% (1.280 to 1.415). Smaller than expected early, larger at 42. |
| 2b. Possession GRU on the same feed (three seeds, no refit) | Hurt more than the trees; its minutes lead gone at 30 | Wrong on both. It loses what the trees lose: nothing at quarter breaks, 0.1% to 0.4% late through 30, stale 0.5% to 2.1% through 30 and 5.1% (points) and 11.1% (minutes) at 42 (trees, same measure: 5.4% and 12.8%). Its minutes lead over the trees survives: 1.2% at 30 and 1.7% at 36 on pinball, stored and late alike. |
| 2c. Trees refitted on rows between checkpoints | Gets back half of the stale loss at 42 | Null result. It gets back nothing (stale at 42: minutes 11.4% against 10.6%, points 5.5% against 4.65%) and costs 0.5% to 0.8% at 42 on stored inputs. 93% of the stale loss at 42 is simply forecasting from 25 seconds earlier: no refit can recover it. The trees' too-narrow minutes range at 42 (73% inside 10-90) is fixed by refitting the range alone (80%). A GRU refit was not run for the same reason. |
| 3. Second season (2023-24, 27,489 player-games, fitted on earlier seasons) | Same order of models, each within 1 point of its 2024-25 standing | Same order. Straight line and pre-game rule behind the trees in all 35 cells of both seasons. Both GRUs within about 1 point of their 2024-25 standing everywhere before minute 42; their minutes lead at 30 and 36 (1.1% to 1.8%) and threes lead (about 1%) repeat. No single cell at 42 can be read: one seed there is worth plus or minus 3 to 7 points against the trees. |
| 4. Against in-play points lines (both seasons, players with a live line and a closing line: 8,587 to 16,841 rows a checkpoint in 2024-25) | The line 1% to 3% ahead of us everywhere | Not what the data show, in either direction. Trees' mean miss against the live line, 2024-25: +0.3% and +0.2% at 6 and 12 (level), -1.9% and -1.0% at 18 and 24, -5.7% at 30, -7.1% at 36, -22.0% at 42 (2023-24: +0.6, +0.2, -1.1, -0.5, -6.0, -5.3, -14.9). But the line used is up to a minute older than our forecast. Against the line just after the checkpoint the trees are level or behind through 30 (+2.7, +0.9, +1.8, -0.3 and +0.3 at 6 to 30), 3.5% ahead at 36 and 5.1% ahead at 42 (2023-24: 0.9% ahead at 36, 4.3% behind at 42). The late lead sits in games decided by 21 or more (36: -21.1% there against -4.8% in close games), where the listed line may not be bettable. Both beat the pre-game closing line from minute 6 (trees 4.7% better at 6, 50.7% at 36). After a hot or cold first quarter the line and our median move by about the same amount. |

A correction worth knowing: step 4's first version showed the trees 9%, 16% and 45% ahead of the
line at 30, 36 and 42. About half of that was quotes that are not a live line (one book kept a
pre-game number on show all game in 2024-25). The figures above are after the fix.

Put together: the models hold up on a second season; a live feed costs them almost nothing at a
quarter break and little before the fourth quarter; they are level with the books' live line
through minute 30 on players who have one, and the 4% to 11% a live feed costs at 42 is as large
as any late lead. There is no measured edge over the live line, and none is claimed.

## The choice

**Which model.** The trees. The GRUs are 1% to 2% better on minutes at 30 and 36 and about 1% on
threes, level elsewhere, and their minute-42 result depends on the seed. They need torch at
forecast time and a possession rebuild every read. That gain does not pay for the extra moving
parts. (Whether torch is already installed on the Mini was not checked.)

**When a forecast can be trusted.**

| Moment | Cost of the live feed (trees, mean miss) | Verdict |
|---|---|---|
| Quarter breaks: 12, 24, 36 | 0.00% to 0.02% | As good as the published scores |
| Mid-quarter through minute 30 | 0.4% to 1.4% (minutes up to 2.2%) | Usable, slightly worse |
| Minute 42 and later | 4% to 11% | Not trustworthy as built; nothing after 42 was ever scored |

**Options.**

| Option | What it is | Cost |
|---|---|---|
| A. Study only | Nothing runs live. The work stays as a finding about how books reprice. | None. |
| B. Shadow run | The Mini reads the feed and stores a trees forecast at each quarter break. Nothing on the page. After a few weeks the stored forecasts say what the real feed costs. | Reload the capture job (free ESPN requests, one a minute per game in progress); build a live row builder and a small forecast job with its plist; copy the fitted trees to the Mini (111 MB file). Memory expected to be small, not measured. |
| C. Page shows in-game ranges at quarter breaks | As B, plus a section of the page: ranges after the first quarter, half-time and the third quarter, labelled with the moment they were made. No comparison with in-play lines, no picks. | B, plus a page build at each break (the site job publishes hourly now; breaks do not fall on the hour, so a publish trigger is needed), page wording, and a rule for what to show from minute 36 on (blowouts). |
| D. Continuous in-game page | Reruns every minute or two, mid-quarter and fourth quarter included. | C, plus frequent publishes, the 4% to 11% late loss, and ranges at 42 that need refitting on stale rows. |

**The Mini (16 GB).** The 05:00 game-day fit peaks at about 9 GB and holds `.refresh.lock`; games
are in the evening, so the two do not overlap. During games the Mini already runs the captures
every 5 and 15 minutes and the game-day `watch` at 6.6 GB for about 14 seconds up to four times an hour.
A trees forecast from a stored model should need far less than that, but it has not been measured
on the Mini. Refitting the trees (about 7 minutes, 5 GB on the laptop) would be a weekly or
monthly job outside game hours, not a nightly one.

**Recommendation.** Trees, option B now and C after it: forecasts at the three quarter breaks
only, stored in shadow for two to three weeks of games, then on the page if the stored forecasts
look like the simulated ones. Not D. Keep step 4 as a writing finding ("the live line and a
box-score model are level until the game is decided") and off the page. This is Steve's decision;
nothing is built, installed or changed on the Mini until he says so.

## What is still not known

- The feed: one source (ESPN), nine nights, one snapshot a minute. The simulated feed is slightly
  harsher than the real one (all ten right 79.6% against 81.3%). One seed of simulated delays.
- No in-game forecast has been made from a real live snapshot. Every score is a replay.
- Who is in the game: every in-game score uses the list of players who appeared. A live reader
  does not know at minute 12 who will appear later. Not tested for the trees or the possession GRU.
- Text of plays changes after publication (a median 72 plays a game). Not simulated.
- The trees see personal fouls, the margin and who is on the floor. They do not see an injury
  during the game, an ejection, or a coach's decision; the books do.
- Minute 42: seed noise for the GRUs, few rows with a live line (8,587 and 4,359), and the two
  timing bounds disagree in sign in 2023-24. Why the refit is worse at 42 is a guess; no control
  fit was run.
- The live line is a rule (three filters), not knowledge of what could be bet. The 2-minute stamp
  cut was not varied. Only players with a line are compared (31% to 61% of rows in 2024-25).
- Neither season is a clean test: the ahead model's kept lists were chosen with 2023-24 as
  training rows and 2024-25 as the score. The test seasons (2025-26 on) were not read.
- Memory and run time of a live forecast on the Mini; whether torch is there.
- The whole-repo lint and test run was left to the session (several agents were editing at once).
