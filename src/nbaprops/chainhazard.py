"""Entry point: python -m nbaprops.chain --tidy-dir data/tidy_long --hazard-only [--seed 43]
(steps 1 to 3 are played again without writing their files; the step 5 settings are read from
their file and the step 4 share settings chosen again, as --reuse-step5 does).

A fitted hazard model for substitutions in the Markov chain (2026-12-06; catalog I6), the
fallback the chain plan offered if the simple rule of step 5 (nbaprops.chainsubs) was poor. It
was poor on ranges and on lineup churn (catalog I4, I5). This module is a second rule with the
same interface as chainsubs.SubRule, so steps 5 and 6 can run with either; the simple rule and
every existing output are unchanged.

The model. At every decision point (after each possession, the chain's dead ball, and at each
period break; lineups taken at start_stint, plan finding 3), for each team:
  1. does the team change its five: a logistic regression on the time cell of the next
     possession (dead balls) or the period being entered (breaks), the ending just played and
     whether the team had the ball, a blowout flag (period 4, margin 13 or more) with its band
     and whether the team leads, the minutes in the current stretch of the five on the floor
     (longest, shortest, mean), their minutes ahead of the pattern, the most minutes a bench
     player is behind his, and the pattern gap (best bench player's pattern share now minus
     the worst on the floor), the last two also crossed with the break flag. Moves are bursty
     and tied to dead balls and breaks (finding 4): the team-level step carries that, so
     several players can go at once.
  2. how many players change, given a change: the counted share of 1 to 5 by period break and
     blowout (training seasons), capped at the bench available.
  3. who comes off and who comes on: two logistic regressions over the players (on the floor;
     on the bench and available), fitted on the decision points where the team changed, on
     his pattern share now (each player's on-floor share in this game minute from his earlier
     games, scaled to his predicted minutes, the team's then scaled to five, as step 5), his
     minutes in the current stretch on or off (and its log), not on yet this game, minutes
     behind his pattern so far, predicted minutes not yet played, his rank on the team (by
     predicted minutes, five groups), rank crossed with the time cell, the break flag and its
     crossings, and blowout crossings (top five, rank 9 or deeper, leads, margin band). The k
     highest of logit plus a Gumbel draw go off and come on (a draw without replacement in
     proportion to the odds), so there are always five on the floor.
  4. the starting five: a logistic regression on the pattern share at the tip and the rank;
     the five highest of logit plus a Gumbel draw.
Fouls are not in the model: the chain does not draw who commits a foul and the possessions
table names only the fouled player, so foul trouble cannot be a feature. It is fitted with plain
numpy (Newton steps with step halving, L2 penalty 1 on standardised columns), no scikit-learn.
Fitting rows: the real possessions of 2020-21 to 2023-24 on the appeared roster (players with a
walk-forward row; patterns from earlier games only, scaled to the walk-forward predicted
minutes; seconds so far, pattern seconds so far and stretches kept exactly as the rule keeps
them in a simulated game). No setting is chosen: the step 5 pattern settings (N 5, K 10) are
read from chain_subs_grid.csv. As a check of the fit, the four parts fitted on 2020-21 to
2022-23 are scored by log loss on 2023-24.
In the chain: the rule draws availability exactly as SubRule does (same generator, same draws),
so both rules see the same players and, with the same team inputs, play the same games; the
moves draw from default_rng([seed, 7]). From a point in the game (chainwhole) the stretches so
far come from the real stints; minutes so far are also the pattern minutes so far, as in I5.

Runs (python -m nbaprops.chain --hazard-only): the step 5 comparison, simple and hazard rule on
both rosters, seed 42, 400 games per matchup, scored on the 26,331 walk-forward rows of the
1,231 games of 2024-25 like chainsubs (minutes against the ahead model and the 240 scaling,
and the --check table of minutes and lineups); then the whole chain (chainwhole) with the
hazard rule: the lead run (earlier-games roster, honest team inputs) and the appeared roster,
and the in-game runs at minutes 12, 24, 36. Outputs in --tidy-dir: chain_hazard_scores.csv,
chain_hazard_check.csv, chain_hazard_fit.csv (coefficients and the count table),
chain_hazard_rows.parquet, chain_hazard_whole_{scores,joint,chances,ingame,check}.csv and
chain_hazard_whole_rows.parquet; --seed 43 adds _s43 (chain_hazard_whole_s43_*).

Development look (2023-24 only, before this expectation; parts fitted on 2020-21 to 2022-23,
50 games per matchup): the first fit diverged (plain Newton on the rare break columns: the
team model never changed a five at a break); step halving fixed it. Nothing else was changed
after the look. Held-out log loss on 2023-24, model / constant: team 0.258 / 0.313, off 0.514 /
0.604, on 0.472 / 0.568, start 0.217 / 0.691. Minutes on 2023-24, simple / hazard rule: earlier
roster mean miss 5.080 / 5.256, pinball 1.987 / 1.995, inside 10-90 63% / 80%; appeared roster
4.618 / 4.697, 1.795 / 1.761, 60% / 81%; new five 13.3% / 9.1% of team possessions (real 8.3%),
runs 7.2 / 9.8 (10.1), new five at breaks 64% / 84% (77%).

Expected (written 2026-12-06 before any 2024-25 run). Minutes, earlier-games roster (the lead):
mean miss of the median 5.10 to 5.20 (2% to 4% behind the simple rule's 4.994, 8% to 11% behind
the ahead model's 4.702), pinball 1.92 to 1.97 (level with the simple rule's 1.946 within 1%,
still about 9% to 11% behind the ahead model's 1.766), inside 10-90 78% to 82% (simple 69%,
ahead model 84%), 76% to 80% for players predicted under 28 minutes (simple 56% on the appeared
roster), bias +0.3 to +0.5. Appeared roster: mean miss 4.57 to 4.62 (1% to 2% behind the simple
rule's 4.524 and the 240 scaling's 4.505), pinball 1.71 to 1.73 (1% to 2% ahead of the simple
rule's 1.748 and of the ahead model, still 2% to 3% behind the 240 scaling's 1.683), inside 10-90
79% to 83%. --check: a new five in 8.5% to 9.5% of team possessions (real 8.5%, simple 13.7%),
runs of one five 9.5 to 10.5 possessions (9.9), a new five at 80% to 86% of period breaks (80%),
sd of minutes 11.0 to 11.6 (real 10.85), top five in simulated blowouts 27.5 to 29 minutes (real
27.7). Whole chain, lead run: single stats 0.3% to 1% worse than the simple rule's on the median
point (pts 4.65 to 4.68 against 4.633), pinball level to 1% better (wider ranges), points inside
10-90 81% to 83% (79%), the combined totals 76% to 79% (73%, 71%) with pinball 1% to 2% better.
Player with the game total: correlation +0.16 to +0.18 (simple +0.165, real +0.177), joint minus
product +0.022 to +0.028 (real +0.027), the joint chance still about 0.8% better than the
product. Teammates: correlation of points -0.01 to -0.03 (simple 0.000, real -0.030): wider
minutes that compete for the same five. In-game minutes pinball at 12 / 24 / 36: 1.52 to 1.56 /
1.22 to 1.27 / 0.98 to 1.05 (simple 1.569 / 1.290 / 1.078, trees 1.515 / 1.162 / 0.916), inside
10-90 70% to 80% (simple 61% / 58% / 51%), still behind the trees after minute 12; in-game
points about as with the simple rule. Seed 43 moves the minutes measures by 0.01 or less.

Observed (2026-12-06; seed 42, 400 games per matchup; --hazard-only 53 minutes wall and 13.7 GB
at its peak (steps 1 to 3 and the fitting rows took about 11 minutes in the development run;
the step 5 runs and the whole chain share the rest, not timed apart); every existing chain_*
file byte for byte unchanged; the simple rule rerun here repeats its I4 numbers exactly; both
rules play the same games on each roster). The fit
(2020-21 to 2023-24): 1,876,740 team decision points, 9.47% with a change; log loss per row,
model / constant: team 0.259 / 0.313, off 0.509 / 0.600, on 0.477 / 0.568, start 0.228 / 0.691.
Minutes, all 26,331 rows (mean miss of the median, of the mean, root mean square, pinball,
inside 10-90, bias):
  simple rule, earlier-games roster:  4.994, 5.040, 6.684, 1.946, 69%, -0.09
  hazard rule, earlier-games roster:  5.162, 5.155, 6.840, 1.966, 85%, +0.32
  simple rule, appeared roster:       4.524, 4.526, 5.880, 1.748, 64%, -0.19
  hazard rule, appeared roster:       4.606, 4.591, 6.000, 1.733, 85%, -0.04
  ahead model (version A):            4.702, 4.733, 6.216, 1.766, 84%, +0.04
  ahead model scaled to 240:          4.505, 4.507, 5.884, 1.683, 82%, -0.13
Predicted under 28 minutes, inside 10-90: hazard 83% / 84% (earlier / appeared), simple 60% / 56%.
Final margin 20 or more (6,246 rows), mean miss of the median: hazard 5.223 / 4.509, simple 4.902 /
4.216; under 20: hazard 5.143 / 4.636, simple 5.022 / 4.620 (appeared pinball there 1.743 against
1.782). Predicted 28 or more, appeared: hazard 3.993 (bias -0.07), simple 4.030 (-0.76).
--check (real / simple earlier / hazard earlier / simple appeared / hazard appeared): sd of
minutes 10.85 / 10.49 / 11.63 / 9.85 / 11.25; 36 or more 11.7% / 10.8% / 12.9% / 8.5% / 11.1%;
under 10 15.3% / 13.2% / 16.9% / 12.7% / 16.6%; top five in games decided by 20 or more 27.7 /
28.0 / 29.0 / 27.8 / 28.9, other games 31.4 / 30.8 / 30.8 / 30.7 / 30.8; a new five in 8.5% /
13.4% / 9.1% / 13.7% / 9.0% of team possessions; runs of one five 9.9 / 7.1 / 9.8 / 6.9 / 9.9; a
new five at 80% / 65% / 83% / 65% / 83% of period breaks.
Whole chain with the hazard rule, lead run (earlier-games roster, honest team inputs) against the
simple rule's (I5), mean miss of the median / pinball / inside 10-90: pts 4.636 / 1.725 / 82%
(simple 4.633 / 1.729 / 79%), reb 1.912 / 0.714 / 86% (1.902 / 0.712 / 83%), ast 1.321 / 0.491 /
90% (1.324 / 0.493 / 88%), fg3m 0.843 / 0.312 / 92% (0.840 / 0.312 / 92%), pts+reb 5.649 / 2.108 /
81% (5.613 / 2.111 / 73%), pts+reb+ast 6.195 / 2.314 / 80% (6.158 / 2.322 / 71%); version A pts
4.471 / 1.656 / 84%. Appeared roster: pts 4.475 / 1.650 / 83% (simple 4.484 / 1.660 / 79%).
Teammates (lead): correlation of points -0.027 against a real -0.028 measured around the chain's
own forecasts (simple 0.000 against -0.030; around the ahead model's forecasts the real one is
-0.015); the pair's pinball 2.930, the same with one player's games shifted 2.930, version A
drawn independently 2.871; both clear their mark, log loss joint 0.5570 against product 0.5545
(joint minus product -0.0040, real covariance -0.0052). Player with the game total (lead):
+0.166 against +0.177; joint 0.5882 against product 0.5921 (0.7% better), joint minus product
+0.0252 against a real +0.0268; appeared 0.5760 against 0.5807. Double-double (lead): mean chance
7.91% (simple 7.21%, real 8.53%), log loss 0.1978 (simple 0.1992, likelihoods 0.1908);
triple-double 0.23%, 0.0240. In-game (25,722 rows), pinball at 12 / 24 / 36: minutes 1.572 /
1.309 / 0.999 (simple 1.569 / 1.290 / 1.078, trees 1.515 / 1.162 / 0.916, gru_ens 1.506 / 1.153
/ 0.890), inside 10-90 84% / 84% / 84% (simple 61% / 58% / 51%); points 1.451 / 1.162 / 0.779
(simple 1.451 / 1.161 / 0.794, trees rounded 1.432 / 1.129 / 0.761). Seed 43 (same fit): minutes
mean miss within 0.003, pinball within 0.0012, the check table within 0.013; whole chain within
0.006 (miss) and 0.002 (pinball); in-game minutes pinball within 0.0008; the game-total joint
0.8% better than the product; teammates -0.026 against -0.029.
Against expectation: (1) the point loss was as expected on both rosters (earlier 3.4% behind the
simple rule, 9.8% behind the ahead model; appeared 1.8% behind the simple rule, 2.2% behind the
240 scaling, 2.0% ahead of the ahead model), and pinball as expected on the earlier roster (1.0%
worse) and a little worse than expected on the appeared one (0.9% better than the simple rule,
expected 1% to 2%). (2) The ranges came out wider than expected, 85% inside 10-90 on both
rosters (expected 78% to 83%), a little wider than the ahead model's 84%: the gain in coverage
is bought with a worse point, so pinball barely moves. (3) Churn as expected: 9.1% against a real
8.5%, runs 9.8 against 9.9, breaks 83% against 80%. (4) Blowouts are where it loses most (6.5%
and 7.0% behind the simple rule in games decided by 20 or more, against 2.4% and 0.3% elsewhere):
its top five play 29.0 minutes in simulated blowouts against a real 27.7 (simple 28.0, with its
override); the fitted blowout terms pull the stars less than the override does. The sd of
minutes (11.63, real 10.85) is above the expected 11.0 to 11.6. (5) In the whole chain the single
stats move by 0.6% or less, as expected, but the wider combined-total ranges (80% to 81% inside
10-90 against 71% to 73%) do not buy the 1% to 2% pinball gain I expected (0.1% and 0.3%). (6)
Teammates: the chain's correlation is no longer zero (-0.027; the real one is -0.028 around the
chain's own forecasts, which includes the chain's own share errors, and -0.015 around the ahead
model's, so the size is not shown to be right), and the pair's pinball still equals the shifted
control and the joint chance is still behind the product (0.45%), so the teammate result of I5
stands. The game-total gain is unchanged (0.7%,
+0.025 against a real +0.027). Double-doubles move toward real (7.9% against 8.5%) and log loss
improves 0.7%, still behind the likelihoods. (7) In-game minutes miss the expectation at 12 and
24: level with the simple rule at 12 (expected 1.52 to 1.56) and 1.5% worse at 24 (expected 1.22
to 1.27); only at 36 is it 7.3% better (0.999, in the expected range), still 9.1% behind the
trees. It is not noise (seed 43 within 0.0008); the review below gives the likely cause.
Where it loses: the minutes point forecast on both rosters (to the simple rule, the ahead model
on the honest roster and the 240 scaling), blowouts, pinball on the earlier-games roster, in-game
minutes at minute 24, and every in-game target against the trees. Where it wins: churn, range
coverage (both rosters, every split), the top players' minutes on the appeared roster,
double-doubles, in-game minutes pinball at 36 (ranges, not the point). Fouls are still not in it.
Review (2026-12-06): a rerun of the untouched code at seed 42 (52 minutes, 13.7 GB) reproduced
the ten chain_hazard_* seed-42 files byte for byte and left every other chain_* file unchanged
(so did a rerun of --check --reuse-step5, the default path of the changed chainwhole); the
minutes numbers recomputed from chain_hazard_rows.parquet match. No leak found (the fit reads
2020-21 to 2023-24 only; a simulated game uses only its own state; the in-game start reads stints
begun before the checkpoint). A test now plays one game through real_rows/design and through
HazardRule: same state after each possession, same model columns. One scoring fix, no change to
the model. (a) Run length was not like for like (also in I4 and I5): the real 9.9 counts each
team's first five of a game as a run start, the rules' counters do not. Counted the rules' way
the real run is 10.4, so the hazard rule's 9.8 to 9.9 is about 5% short, not level, and the
simple rule's 6.9 to 7.1 a third short; chain_hazard_check.csv has a new row for it (RUNS_LIKE;
the step 5 half rerun for seeds 42 and 43, the other rows and files the same). (b) Teammates:
the real -0.028 is around the chain's own forecasts; around the ahead model's it is -0.015,
about half the chain's -0.027, and the scored results say the correlation adds nothing (text
above corrected). (c) Blowouts: mean against mean the hazard rule is 3.3% and 3.2% behind in
games decided by 20 or more, half the median gap; the rest is the top five (hazard median 3.1 /
2.3 minutes high for them in real blowouts, simple 2.4 / 1.4; in other games 0.5 / 0.4 low
against 1.2 / 1.0 low). In simulated blowouts its top five play too much because the team part
has no term for who is on the floor: on 2023-24 (fitted on the seasons before), at period-4 dead
balls with a margin of 20 to 24 and four or five of the top five on, it gives a change 6.9% of the
time against a real 12.5% (25 or more: 6.6% against 11.3%), and 6.4% against 4.6% with at most one
on. Not changed (a design change after the 2024-25 run). (d) In-game the point is worse than the
simple rule's: median miss at 12 / 24 / 36 hazard 4.200 / 3.529 / 2.730, simple 4.046 / 3.291 /
2.718, pre-game rule 4.236 / 3.449 / 2.940, trees 4.036 / 3.096 / 2.467; pinball holds up only
through the ranges. Likely cause, a mismatch between fit and use: chainwhole.start_rule sets
tgt = sec (I5's choice for the simple rule), so minutes behind the pattern start at zero, where
the fit saw the true figure and uses it (coming on: -0.076 per minute behind, so a player behind
stays behind; predicted minutes left +0.017, the other way). With the reset a player who has
played more than usual is pulled back to his pre-game minutes. On 2023-24 real moves the reset
costs the on part 0.4%, 1.1%, 1.1% of log loss after minutes 12, 24, 36 and 6% at the half-time
break. Not shown to be the whole cause and not changed (the reset was the stated design before
the run): prime() setting the true pattern seconds is the first thing to try. (e) Seed 43: the
hazard rule's minutes misses move by 0.0032 or less. (f) --hazard-only chooses the step 4 share
settings again on the training seasons (same values); only the step 5 settings come from a file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chain
from nbaprops import chainplayers as cp
from nbaprops import chainsubs as cs
from nbaprops import chainteams as ct

RANK_EDGES = [1.5, 4.5, 6.5, 8.5]  # rank groups by predicted minutes: 0-1, 2-4, 5-6, 7-8, 9+
N_RANK = len(RANK_EDGES) + 1
T = len(chain.TIME_CELLS)
E = len(chain.ENDINGS)
RIDGE = 1.0  # L2 penalty on the standardised coefficients (millions of rows: barely matters)
Q_CLIP = 0.01  # the pattern share is clipped to 0.01..0.99 before its logit
ST_CAP = 30.0  # minutes in a stretch, capped
HAZARD_STREAM = 7  # the rule's own generator: default_rng([seed, 7]); the chain's is untouched

PLAYER_COLS = (["intercept", "logit pattern", "stretch minutes", "log1p stretch", "never on",
                "minutes behind pattern", "predicted minutes left"]
               + [f"rank group {r}" for r in range(1, N_RANK)]
               + [f"top five x {c}" for c in chain.TIME_CELLS]
               + ["period break", "break x logit pattern", "break x stretch",
                  "logit pattern x log1p stretch", "blowout x top five", "blowout x rank 9+",
                  "blowout x leads x top five", "blowout 20-24 x top five",
                  "blowout 25+ x top five"])  # fmt: skip
TEAM_COLS = (["intercept"] + [f"dead ball x {c}" for c in chain.TIME_CELLS]
             + ["break into P2", "break into P3", "break into P4", "break into OT"]
             + [f"dead ball x {e} x {o}" for e in chain.ENDINGS for o in ("defense", "offense")]
             + ["blowout", "blowout 20-24", "blowout 25+", "blowout x leads",
                "five: longest stretch", "five: log1p shortest stretch", "five: mean stretch",
                "five: minutes ahead of pattern", "bench: most minutes behind pattern",
                "pattern gap (best bench - worst on)", "break x pattern gap",
                "break x longest stretch"])  # fmt: skip
START_COLS = ["intercept", "logit pattern at tip"] + [f"rank group {r}" for r in range(1, N_RANK)]


# --------------------------------------------------------------------------- features


def logit_q(q) -> np.ndarray:
    q = np.clip(np.asarray(q, np.float32), Q_CLIP, 1 - Q_CLIP)
    return np.log(q / (1 - q))


def rank_group(rank) -> np.ndarray:
    return np.searchsorted(RANK_EDGES, np.asarray(rank)).astype(np.int8)


def player_x(lq, st, behind, never, left, rg, brk, tc, blow, band, lead) -> np.ndarray:
    """(..., len(PLAYER_COLS)) features of players at a decision point (all inputs broadcast to
    one shape): lq logit of his pattern share now (team scaled to five), st minutes in his
    current stretch on or off, behind minutes behind his pattern so far, never not on yet this
    game, left predicted minutes not yet played, rg rank group; brk, tc, blow, band, lead for
    the team at that point (period break, time cell, blowout, its band, his team leads)."""
    lq, st, behind, never, left, rg, brk, tc, blow, band, lead = np.broadcast_arrays(
        lq, st, behind, never, left, rg, brk, tc, blow, band, lead
    )
    f = np.float32
    st = np.minimum(st, ST_CAP).astype(f)
    lst = np.log1p(st)
    top = (rg <= 1).astype(f)
    blow = blow.astype(f)
    brk = brk.astype(f)
    cols = [np.ones(lq.shape, f), lq, st, lst, never.astype(f), np.clip(behind, -12, 12),
            np.clip(left, -10, 40)]  # fmt: skip
    cols += [(rg == r).astype(f) for r in range(1, N_RANK)]
    cols += [top * (tc == c) for c in range(T)]
    cols += [brk, brk * lq, brk * st, lq * lst]
    cols += [blow * top, blow * (rg == N_RANK - 1), blow * lead * top, blow * (band == 1) * top,
             blow * (band == 2) * top]  # fmt: skip
    return np.stack(cols, axis=-1).astype(f)


def team_x(brk, tc, period, end, offense, blow, band, lead, st5, ahead, bench_behind,
           gap) -> np.ndarray:  # fmt: skip
    """(n, len(TEAM_COLS)) features of a team at a decision point: period break, time cell and
    period of the next possession, the ending just played and whether the team had the ball,
    blowout (period 4, margin 13 or more), its band and whether the team leads; st5 (n, 5)
    minutes in stretch of the five on the floor, ahead their minutes ahead of the pattern
    (summed, positive part), bench_behind the most minutes a bench player is behind his
    pattern, gap the best bench logit pattern minus the worst one on the floor."""
    f = np.float32
    n = len(brk)
    b, d = brk.astype(f), 1 - brk.astype(f)
    st5 = np.minimum(st5, ST_CAP)
    cols = [np.ones(n, f)] + [d * (tc == c) for c in range(T)]
    cols += [b * (period == 2), b * (period == 3), b * (period == 4), b * (period >= 5)]
    cols += [d * (end == e) * (offense == o) for e in range(E) for o in (0, 1)]
    bl = blow.astype(f)
    cols += [bl, bl * (band == 1), bl * (band == 2), bl * lead]
    gap = np.clip(gap, -10, 10)
    mx = st5.max(axis=1)
    cols += [mx, np.log1p(st5.min(axis=1)), st5.mean(axis=1), np.clip(ahead, 0, 30),
             np.clip(bench_behind, 0, 20), gap, b * gap, b * mx]  # fmt: skip
    return np.stack([np.asarray(c, f) for c in cols], axis=-1)


def start_x(lq0, rg) -> np.ndarray:
    lq0, rg = np.broadcast_arrays(lq0, rg)
    f = np.float32
    cols = [np.ones(lq0.shape, f), lq0] + [(rg == r).astype(f) for r in range(1, N_RANK)]
    return np.stack(cols, axis=-1).astype(f)


def blow_parts(period, margin):
    """margin from the team's side: blowout flag, band (0 = 13-19, 1 = 20-24, 2 = 25+), leads."""
    am = np.abs(margin)
    blow = (np.asarray(period) == 4) & (am >= cs.BLOW_MARGIN)
    return blow, np.searchsorted(cs.BLOW_EDGES, am), (np.asarray(margin) > 0)


# --------------------------------------------------------------------------- logistic fit


@dataclass
class Logit:
    """A logistic regression on standardised columns: p = sigmoid(((X - mu) / sd) @ beta)."""

    mu: np.ndarray
    sd: np.ndarray
    beta: np.ndarray
    n: int
    loglik: float
    loglik0: float  # a constant only

    def eta(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mu) / self.sd) @ self.beta

    def prob(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.eta(x), -30, 30)))


def fit_logit(x: np.ndarray, y: np.ndarray, lam: float = RIDGE, iters: int = 50) -> Logit:
    """Newton steps with an L2 penalty lam on every coefficient but the intercept (column 0)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    mu[0], sd[0] = 0.0, 1.0
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = (x - mu) / sd
    k = z.shape[1]
    pen = np.full(k, lam)
    pen[0] = 0.0
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    b = np.zeros(k)
    b[0] = np.log(ybar / (1 - ybar))

    def objective(beta):
        e = z @ beta
        return float((y * e - np.logaddexp(0.0, e)).sum() - 0.5 * (pen * beta * beta).sum())

    obj = objective(b)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ b, -30, 30)))
        w = p * (1 - p)
        h = z.T @ (z * w[:, None]) + np.diag(pen)
        g = z.T @ (y - p) - pen * b
        step = np.linalg.solve(h, g)
        # step halving: plain Newton can overshoot and run away on columns that are rare
        # or nearly collinear (the period-break columns), so a step must not lower the
        # penalised log likelihood
        for _ in range(40):
            new = objective(b + step)
            if new >= obj - 1e-9:
                break
            step = step / 2
        b, obj = b + step, new
        if np.abs(step).max() < 1e-7:
            break
    p = np.clip(1.0 / (1.0 + np.exp(-np.clip(z @ b, -30, 30))), 1e-12, 1 - 1e-12)
    ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    ll0 = float((y * np.log(ybar) + (1 - y) * np.log(1 - ybar)).sum())
    return Logit(mu, sd, b, len(y), ll, ll0)


@dataclass
class HazardModel:
    team: Logit  # the team changes its five at this dead ball or period break
    off: Logit  # given a change: this player on the floor is one who comes off
    on: Logit  # given a change: this bench player is one who comes on
    start: Logit  # this player is in the starting five
    n_change: np.ndarray  # (break, blowout, 5) chance of 1..5 players changed, given a change


# --------------------------------------------------------------------------- real sequences


def possessions(tidy: Path, games: pd.DataFrame, seasons) -> pd.DataFrame:
    """Every possession (all endings, the period's last included) of the games of the seasons,
    sorted by game and possession, with both fives (lineups at start_stint)."""
    cols = ["espn_game_id", "season", "possession", "period", "start_seconds", "offense_home",
            "ending", "length", "margin_start", "offense_players", "defense_players"]  # fmt: skip
    p = pd.read_parquet(tidy / "possessions.parquet", columns=cols,
                        filters=[("season", "in", list(seasons))])  # fmt: skip
    p["espn_game_id"] = p.espn_game_id.astype(str)
    p = p[p.espn_game_id.isin(set(games.espn_game_id))]
    return p.sort_values(["espn_game_id", "possession"], kind="stable").reset_index(drop=True)


def slot_of(ro: cs.Roster, keys: np.ndarray) -> np.ndarray:
    pos = pd.Index(ro.slots.index).get_indexer(keys)
    return np.where(pos >= 0, ro.slots.to_numpy()[np.maximum(pos, 0)], -1)


def real_rows(p: pd.DataFrame, sel: pd.DataFrame, ro: cs.Roster) -> dict:
    """The fitting rows from real possessions on the appeared roster ro of the games sel: the
    state after each possession (seconds on the floor so far, pattern seconds so far, minutes
    in the current stretch), exactly as HazardRule keeps it, and what happened next."""
    gid = p.espn_game_id.to_numpy().astype(str)
    g = pd.Index(sel.espn_game_id).get_indexer(gid)
    n, S = len(p), ro.Q.shape[2]
    per = p.period.to_numpy(int)
    clock0 = np.clip(p.start_seconds.to_numpy(float) - chain.period_start_seconds(per), 0, None)
    length = np.clip(p.length.to_numpy(float), 0, None)
    oh = p.offense_home.to_numpy(bool)
    on = np.zeros((n, 2, S), bool)
    for s in (0, 1):
        lists = np.where(oh == (s == 0), p.offense_players.to_numpy(), p.defense_players.to_numpy())
        lens = np.fromiter((len(x) for x in lists), int, n)
        r = np.repeat(np.arange(n), lens)
        pid = np.concatenate(lists).astype(str)
        sl = slot_of(ro, pid + "|" + gid[r] + "|" + str(s))
        ok = sl >= 0
        on[r[ok], s, sl[ok]] = True
    full = (on.sum(axis=2) == 5).all(axis=1)
    minute = cs.minute_of(per, clock0)
    q5 = cs.to_five(ro.Q[g, :, :, minute])
    first = np.r_[True, gid[1:] != gid[:-1]]
    gs = np.maximum.accumulate(np.where(first, np.arange(n), 0))

    def game_cumsum(x):
        c = np.cumsum(x, axis=0, dtype=np.float64)
        base = np.where((gs > 0)[:, None, None], c[np.maximum(gs - 1, 0)], 0.0)
        return (c - base).astype(np.float32)

    w = length[:, None, None]
    sec = game_cumsum(on * w)
    tgt = game_cumsum(q5 * w)
    tend = np.cumsum(length)
    changed = np.zeros_like(on)
    changed[1:] = on[1:] != on[:-1]
    changed[first] = True
    last = np.maximum.accumulate(np.where(changed, (tend - length)[:, None, None], -np.inf), axis=0)
    stretch = (tend[:, None, None] - last).astype(np.float32)
    end = pd.Categorical(
        p.ending.astype(str).where(p.ending.astype(str).isin(chain.ENDINGS), chain.RARE_ENDING),
        chain.ENDINGS,
    ).codes
    i = np.flatnonzero(~first[1:] & full[:-1] & full[1:])
    j = i + 1
    margin = p.margin_start.to_numpy(float)
    mh = np.where(oh[j], margin[j], -margin[j])
    brk = per[j] != per[i]
    nclock = np.where(brk, 0.0, clock0[j])
    return {"g": g, "i": i, "j": j, "on": on, "sec": sec, "tgt": tgt, "stretch": stretch,
            "q5": q5, "brk": brk, "period": per[j],
            "tc": chain.time_cell(per[j], chain.period_length(per[j]) - nclock),
            "end": end[i].astype(int), "ball": np.where(oh[i], 0, 1), "mh": mh,
            "first": np.flatnonzero(first & full)}  # fmt: skip


def decision_inputs(on5, onmask, avail, sec, tgt, stretch, q, pred, rank):
    """Per team at decision points (k rows, S slots): the player inputs and the team summaries.
    on5 (k, S) on the floor, avail (k, S) on the roster and available, sec and tgt seconds,
    stretch seconds, q pattern share now (team to five), pred predicted minutes, rank."""
    del onmask
    lq = logit_q(q)
    st = stretch / 60.0
    behind = (tgt - sec) / 60.0
    never = sec <= 0
    left = pred - sec / 60.0
    rg = rank_group(rank)
    bench = avail & ~on5
    big = np.float32(1e9)
    ahead = np.where(on5, np.maximum(-behind, 0), 0).sum(axis=1)
    bb = np.where(bench, np.maximum(behind, 0), 0).max(axis=1, initial=0.0)
    best = np.where(bench, lq, -big).max(axis=1, initial=-big)
    worst = np.where(on5, lq, big).min(axis=1, initial=big)
    gap = np.where(bench.any(axis=1), best - worst, -10.0)
    return {"lq": lq, "st": st, "behind": behind, "never": never, "left": left, "rg": rg,
            "bench": bench, "ahead": ahead, "bench_behind": bb, "gap": gap}  # fmt: skip


def season_blocks(tidy: Path, games: pd.DataFrame, x: dict, n_last: int, k: float,
                  seasons=ct.TRAIN_SEASONS) -> dict:  # fmt: skip
    """Design matrices per season from its real possessions (appeared roster: the walk-forward
    rows of each game; patterns from earlier games, scaled to the walk-forward predicted
    minutes, as chainsubs builds them)."""
    blocks = {}
    for season in seasons:
        sel = games[games.season == season].reset_index(drop=True)
        mem = x["wf"][x["wf"].espn_game_id.isin(set(sel.espn_game_id))]
        ro = cs.build_roster(mem[["espn_game_id", "side", "pid", "pred_minutes"]], sel, x["hist"],
                             n_last, k, x["shape"])  # fmt: skip
        p = possessions(tidy, sel, [season])
        blocks[season] = design(real_rows(p, sel, ro), ro)
        del p
    return blocks


def fit_model(blocks: dict, seasons=ct.TRAIN_SEASONS, check_season: int | None = None):
    """Fit the four parts on the blocks of the seasons. check_season: also give the log loss
    of each part on that season's block (for a model fitted on the seasons before it)."""
    fit_on = [blocks[s] for s in seasons]
    cat = {key: np.concatenate([b[key] for b in fit_on]) for key in fit_on[0]}
    model = HazardModel(
        team=fit_logit(cat["xt"], cat["yt"]),
        off=fit_logit(cat["xo"], cat["yo"]),
        on=fit_logit(cat["xb"], cat["yb"]),
        start=fit_logit(cat["xs"], cat["ys"]),
        n_change=n_change_table(cat["kc"], cat["kb"], cat["kblow"]),
    )
    notes = {"team decision points": len(cat["yt"]), "team change share": float(cat["yt"].mean()),
             "player rows, on the floor at a change": len(cat["yo"]),
             "player rows, bench at a change": len(cat["yb"]),
             "starting rows": len(cat["ys"])}  # fmt: skip
    for part in ("team", "off", "on", "start"):
        lg = getattr(model, part)
        notes[f"{part}: log loss per row, fitted / constant"] = (
            -lg.loglik / lg.n,
            -lg.loglik0 / lg.n,
        )
    if check_season:
        b = blocks[check_season]
        for part, xs, ys in (("team", "xt", "yt"), ("off", "xo", "yo"), ("on", "xb", "yb"),
                             ("start", "xs", "ys")):  # fmt: skip
            pr = np.clip(getattr(model, part).prob(b[xs]), 1e-12, 1 - 1e-12)
            yb = b[ys]
            base = np.clip(cat[ys].mean(), 1e-12, 1 - 1e-12)
            notes[f"{part}: log loss on {check_season}, model / constant"] = (
                float(-(yb * np.log(pr) + (1 - yb) * np.log(1 - pr)).mean()),
                float(-(yb * np.log(base) + (1 - yb) * np.log(1 - base)).mean()),
            )
    return model, notes


def design(r: dict, ro: cs.Roster) -> dict:
    """Design matrices from real_rows: team (every decision point and side), the choice rows
    (players on the floor and on the bench where the team changed), the starting rows."""
    i, j, g = r["i"], r["j"], r["g"]
    S = ro.Q.shape[2]
    pred = ro.Q.sum(axis=3)  # the pattern sums to the predicted minutes (capped at 48)
    out = {k: [] for k in ("xt", "yt", "xo", "yo", "xb", "yb", "kc", "kb", "kblow")}
    for s in (0, 1):
        on5, nxt = r["on"][i, s], r["on"][j, s]
        avail = ro.valid[g[i], s]
        rank = np.broadcast_to(np.arange(S), on5.shape)  # all appeared: rank = slot
        d = decision_inputs(on5, None, avail, r["sec"][i, s], r["tgt"][i, s],
                            r["stretch"][i, s], r["q5"][j, s], pred[g[i], s], rank)  # fmt: skip
        st5 = d["st"][on5].reshape(-1, 5)
        margin = r["mh"] if s == 0 else -r["mh"]
        blow, band, lead = blow_parts(r["period"], margin)
        xt = team_x(r["brk"], r["tc"], r["period"], r["end"], (r["ball"] == s).astype(int), blow,
                    band, lead, st5, d["ahead"], d["bench_behind"], d["gap"])  # fmt: skip
        went = on5 & ~nxt
        came = d["bench"] & nxt
        ch = went.any(axis=1)
        out["xt"].append(xt)
        out["yt"].append(ch.astype(np.float32))
        out["kc"].append(went.sum(axis=1)[ch])
        out["kb"].append(r["brk"][ch])
        out["kblow"].append(blow[ch])
        c = np.flatnonzero(ch)
        px = player_x(d["lq"][c], d["st"][c], d["behind"][c], d["never"][c], d["left"][c],
                      d["rg"][c], r["brk"][c, None], r["tc"][c, None], blow[c, None],
                      band[c, None], lead[c, None])  # fmt: skip
        mo, mb = on5[c], d["bench"][c]
        out["xo"].append(px[mo])
        out["yo"].append(went[c][mo].astype(np.float32))
        out["xb"].append(px[mb])
        out["yb"].append(came[c][mb].astype(np.float32))
    xs, ys = [], []
    f0 = r["first"]
    for s in (0, 1):
        v = ro.valid[g[f0], s]
        xx = start_x(logit_q(r["q5"][f0, s]), rank_group(np.arange(S)))
        xs.append(xx[v])
        ys.append(r["on"][f0, s][v].astype(np.float32))
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["xs"], out["ys"] = np.concatenate(xs), np.concatenate(ys)
    return out


def n_change_table(k, brk, blow) -> np.ndarray:
    t = np.ones((2, 2, 5))
    np.add.at(t, (brk.astype(int), blow.astype(int), np.clip(k, 1, 5) - 1), 1.0)
    return t / t.sum(axis=2, keepdims=True)


# --------------------------------------------------------------------------- the rule


def top_k(score: np.ndarray, k: np.ndarray) -> np.ndarray:
    """(rows, m) bool: the k highest scores of each row (-inf never chosen)."""
    order = np.argsort(-score, axis=1, kind="stable")
    take = np.arange(score.shape[1])[None, :] < k[:, None]
    out = np.zeros(score.shape, bool)
    np.put_along_axis(out, order, take, axis=1)
    return out & np.isfinite(score)


def gumbel(rng, shape) -> np.ndarray:
    u = np.clip(rng.random(shape), 1e-12, 1 - 1e-12)
    return -np.log(-np.log(u))


class HazardRule:
    """The hazard callback for chain.simulate, interchangeable with chainsubs.SubRule: five a
    side on the floor, seconds (sec) and pattern seconds (tgt) per slot, the score, the lineup,
    availability (on) and the same move counts (stats). Availability is drawn exactly as
    SubRule draws it (same generator, same draws), so both rules see the same players in each
    simulated game; the moves draw from a generator of their own."""

    def __init__(self, sims, ro: cs.Roster, model: HazardModel, seed):
        self.sims, self.ro, self.m = sims, ro, model
        n = len(ro.Q) * sims
        S = ro.Q.shape[2]
        rng5 = np.random.default_rng([seed, 5])
        rng5.standard_normal((n, 2, S))  # SubRule's game factor draws: consumed, not used
        self.on = np.repeat(ro.valid, sims, axis=0) & (
            rng5.random((n, 2, S)) < np.repeat(ro.avail, sims, axis=0)
        )
        short = self.on.sum(axis=2) < 5
        top = np.repeat(ro.valid, sims, axis=0) & (np.arange(S) < 5)
        self.on |= short[:, :, None] & top
        self.rank = np.clip(np.cumsum(self.on, axis=2) - 1, 0, cs.MAX_RANK - 1).astype(np.int8)
        self.rng = np.random.default_rng([seed, HAZARD_STREAM])
        self.pred = ro.Q.sum(axis=3).astype(np.float32)  # (games, 2, slots)
        self.sec = np.zeros((n, 2, S), np.float32)
        self.tgt = np.zeros((n, 2, S), np.float32)
        self.stretch = np.zeros((n, 2, S), np.float32)
        self.score = np.zeros((n, 2), np.int32)
        self.lineup = np.zeros((n, 2, 5), np.int16)
        self.stats = {"team possessions": 0, "new fives": 0, "period starts": 0,
                      "period breaks": 0, "new fives at period starts": 0}  # fmt: skip
        self.fresh(np.arange(n))

    def q_now(self, idx, period, clock) -> np.ndarray:
        g = idx // self.sims
        return cs.to_five(self.ro.Q[g, :, :, cs.minute_of(period, clock)] * self.on[idx])

    def fresh(self, idx) -> None:
        """The starting five a side: the five highest of the start logit plus a Gumbel draw."""
        q = self.q_now(idx, np.ones(len(idx), int), np.zeros(len(idx)))
        x = start_x(logit_q(q), rank_group(self.rank[idx]))
        key = self.m.start.eta(x) + gumbel(self.rng, q.shape)
        key = np.where(self.on[idx], key, -np.inf)
        self.lineup[idx] = np.sort(np.argsort(-key, axis=2, kind="stable")[:, :, :5], axis=2)

    def decide(self, idx, s, period, clock, brk, ball, end, stat="new fives", count=None) -> None:
        """Side s of games idx at a dead ball (brk False) or period break: does the team change
        its five, how many players, who comes off, who comes on."""
        k = len(idx)
        if k == 0:
            return
        g = idx // self.sims
        rows = np.arange(k)[:, None]
        q = self.q_now(idx, period, clock)[:, s]
        lu = self.lineup[idx, s].astype(int)
        on5 = np.zeros(q.shape, bool)
        on5[rows, lu] = True
        avail = self.on[idx, s]
        d = decision_inputs(on5, None, avail, self.sec[idx, s], self.tgt[idx, s],
                            self.stretch[idx, s], q, self.pred[g, s],
                            self.rank[idx, s])  # fmt: skip
        tc = chain.time_cell(period, chain.period_length(period) - np.asarray(clock, float))
        mh = self.score[idx, 0] - self.score[idx, 1]
        blow, band, lead = blow_parts(period, mh if s == 0 else -mh)
        brk_a = np.broadcast_to(np.asarray(brk, bool), (k,))
        st5 = np.take_along_axis(d["st"], lu, axis=1)
        xt = team_x(brk_a, tc, np.asarray(period), np.asarray(end), (np.asarray(ball) == s)
                    .astype(int), blow, band, lead, st5, d["ahead"], d["bench_behind"],
                    d["gap"])  # fmt: skip
        change = (self.rng.random(k) < self.m.team.prob(xt)) & d["bench"].any(axis=1)
        c = np.flatnonzero(change)
        if len(c):
            pk = self.m.n_change[brk_a[c].astype(int), blow[c].astype(int)]
            n_out = chain.draw(pk, self.rng.random(len(c))) + 1
            n_out = np.minimum(n_out, d["bench"][c].sum(axis=1))
            px = player_x(d["lq"][c], d["st"][c], d["behind"][c], d["never"][c], d["left"][c],
                          d["rg"][c], brk_a[c, None], tc[c, None], blow[c, None], band[c, None],
                          lead[c, None])  # fmt: skip
            off_key = np.where(on5[c], self.m.off.eta(px), -np.inf)
            on_key = np.where(d["bench"][c], self.m.on.eta(px), -np.inf)
            off_key = off_key + gumbel(self.rng, off_key.shape)
            on_key = on_key + gumbel(self.rng, on_key.shape)
            go, come = top_k(off_key, n_out), top_k(on_key, n_out)
            new = (on5[c] & ~go) | come
            lu_new = np.sort(np.argsort(~new, axis=1, kind="stable")[:, :5], axis=1)
            ic = idx[c]
            moved = go | come
            st = self.stretch[ic, s]
            st[moved] = 0.0
            self.stretch[ic, s] = st
            self.lineup[ic, s] = lu_new.astype(np.int16)
            counted = np.ones(len(c), bool) if count is None else np.asarray(count)[c]
            self.stats[stat] += int(counted.sum())

    def swap(self, idx, s, n_out, period, clock, stat="new fives", count=None) -> None:
        """chainwhole.start_rule's hook (a period break): the break decision for side s."""
        del n_out
        k = len(idx)
        self.decide(idx, s, np.asarray(period), np.asarray(clock, float), True,
                    np.zeros(k, int), np.full(k, chain.END_PERIOD), stat, count)  # fmt: skip

    def prime(self, tidy: Path, held: pd.DataFrame, minute: int) -> None:
        """In-game start (before chainwhole.start_rule): each slot's minutes in his current
        stretch at the checkpoint, from the real stints so far."""
        st = real_stretch(tidy, held, self.ro, minute)
        self.stretch[:] = np.repeat(st, self.sims, axis=0)

    def __call__(self, idx, period, clock, side, end, pts, length):
        g = idx // self.sims
        q = cs.to_five(self.ro.Q[g, :, :, cs.minute_of(period, clock)] * self.on[idx])
        ln = length.astype(np.float32)
        self.sec[idx[:, None, None], np.arange(2)[None, :, None], self.lineup[idx]] += ln[
            :, None, None
        ]
        self.tgt[idx] += q * ln[:, None, None]
        self.stretch[idx] += ln[:, None, None]
        self.stats["team possessions"] += 2 * len(idx)
        self.score[idx, side] += pts
        c1 = clock + length
        plen = chain.period_length(period)
        over = (c1 >= plen - 1e-9) | (end == chain.END_PERIOD)
        br = idx[over]
        goes_on = (period[over] < chain.REGULATION) | (self.score[br, 0] == self.score[br, 1])
        self.stats["period starts"] += 2 * len(br)
        self.stats["period breaks"] += 2 * int(goes_on.sum())
        for s in (0, 1):
            self.decide(br, s, period[over] + 1, np.zeros(len(br)), True, side[over], end[over],
                        "new fives at period starts", goes_on)  # fmt: skip
        go = ~over
        for s in (0, 1):
            self.decide(idx[go], s, period[go], c1[go], False, side[go], end[go])


def real_stretch(tidy: Path, held: pd.DataFrame, ro: cs.Roster, minute: int) -> np.ndarray:
    """(games, 2, slots) seconds each roster player has been in his current stretch on or off
    the floor at game second 60 * minute, from the real stints (the whole time so far if his
    status never changed; a player off the roster is skipped)."""
    t = 60.0 * minute
    s = pd.read_parquet(tidy / "stints.parquet",
                        columns=["espn_game_id", "start_seconds", "home_players", "away_players"],
                        filters=[("espn_game_id", "in", list(held.espn_game_id))])  # fmt: skip
    s["espn_game_id"] = s.espn_game_id.astype(str)
    s = s[s.start_seconds < t].sort_values(["espn_game_id", "start_seconds"], kind="stable")
    G, S = len(ro.Q), ro.Q.shape[2]
    out = np.full((G, 2, S), t, np.float32)
    gpos = pd.Index(held.espn_game_id)
    for gid, grp in s.groupby("espn_game_id", sort=False):
        gi = gpos.get_loc(gid)
        start = grp.start_seconds.to_numpy(float)
        for side, col in ((0, "home_players"), (1, "away_players")):
            status = np.zeros((len(grp), S), bool)
            for r, lst in enumerate(grp[col].to_numpy()):
                if not isinstance(lst, (list, np.ndarray)):
                    continue
                sl = slot_of(ro, np.array([f"{pid}|{gid}|{side}" for pid in lst], dtype=object))
                status[r, sl[sl >= 0]] = True
            ch = np.zeros(status.shape, bool)
            ch[1:] = status[1:] != status[:-1]
            ch[0] = status[0]  # on from the tip: a stretch that starts at 0
            when = np.where(ch, start[:, None], -np.inf).max(axis=0)
            out[gi, side] = np.where(np.isfinite(when), t - np.maximum(when, 0.0), t)
    return out


# --------------------------------------------------------------------------- the runs


@dataclass
class Result:
    scores: pd.DataFrame
    rows: pd.DataFrame
    check: pd.DataFrame
    coef: pd.DataFrame
    notes: dict
    whole: object | None  # chainwhole.Result with the hazard rule


def coef_table(model: HazardModel) -> pd.DataFrame:
    out = []
    for part, cols in (("team", TEAM_COLS), ("off", PLAYER_COLS), ("on", PLAYER_COLS),
                       ("start", START_COLS)):  # fmt: skip
        lg = getattr(model, part)
        b = lg.beta / lg.sd  # per unit of the raw column
        for c, v, z in zip(cols, b, lg.beta, strict=True):
            out.append({"part": part, "column": c, "coefficient per unit": float(v),
                        "coefficient per sd": float(z)})  # fmt: skip
    for brk in (0, 1):
        for blow in (0, 1):
            for kk in range(5):
                out.append(
                    {
                        "part": "players changed",
                        "column": f"break {brk}, blowout {blow}, {kk + 1} players",
                        "coefficient per unit": float(model.n_change[brk, blow, kk]),
                        "coefficient per sd": np.nan,
                    }
                )
    return pd.DataFrame(out)


def play_rule(kind, tables, res3, held, ro, x, rs, model, sims, seed):
    if kind == "simple":
        rule = cs.SubRule(sims, ro, x["tabs"], rs, seed, True)
    else:
        rule = HazardRule(sims, ro, model, seed)
    offset, pace = cs.team_inputs(res3, held, sims)
    sim = chain.simulate(tables, len(held) * sims, seed, offset=offset, pace=pace,
                         by_score=res3.ctx["effect"], on_possession=rule)  # fmt: skip
    return rule, sim


def real_runs_changes_only(pf: pd.DataFrame) -> float:
    """The real run of one five counted as the rules count theirs: team possessions over new
    fives. chainsubs.real_moves also counts the first five of each team-game (and a five it
    cannot read) as the start of a run, which the rules' counters do not, so its figure is
    about 5% shorter than this one and is not like for like with a rule's."""
    c, _ = cs.changes(pf)
    return float(c.size / max(int((c > 0).sum()), 1))


RUNS_LIKE = "run of one five, counted as the rules count (possessions)"


def moves_of(st: dict) -> dict:
    mid = st["team possessions"] - st["period starts"]
    return {"new five, share of team possessions (not period starts)": st["new fives"] / mid,
            "run of one five (possessions)": st["team possessions"]
            / max(st["new fives"] + st["new fives at period starts"], 1),
            "new five at a period start, share": st["new fives at period starts"]
            / max(st["period breaks"], 1)}  # fmt: skip


def run(res2: ct.Result, res3, tidy: Path, sims: int = ct.SIMS, seed: int = ct.SEED,
        whole: bool = True) -> Result:  # fmt: skip
    from nbaprops import chainwhole as cw

    ctx = res2.ctx
    games, held, tables, pf = ctx["games"], ctx["held"], ctx["tables"], ctx["pf"]
    x = cs.inputs(ctx, tidy)
    ss = cw.settings_from_files(tidy)
    rs = {c: ss[c] for c in ("gamma", "alpha", "delta", "tau", "sigma")}
    n5, k5 = int(ss["n_last"]), float(ss["k"])
    blocks = season_blocks(tidy, games, x, n5, k5, ct.TRAIN_SEASONS)
    # a check of the fit itself: parts fitted on 2020-21 to 2022-23, log loss on 2023-24
    _, check_notes = fit_model(blocks, ct.TRAIN_SEASONS[:-1], ct.TRAIN_SEASONS[-1])
    model, notes = fit_model(blocks, ct.TRAIN_SEASONS)
    del blocks
    notes.update({k: v for k, v in check_notes.items() if " on " in k})
    notes["step 5 settings (from chain_subs_grid.csv)"] = ss
    notes["seed"] = seed

    rows = x["wf"][x["wf"].espn_game_id.isin(set(held.espn_game_id))].copy()
    rows = rows.reset_index(drop=True)
    rows["g"] = pd.Index(held.espn_game_id).get_indexer(rows.espn_game_id)
    margin = (held.home_score - held.away_score).abs().to_numpy()
    rows["blowout"] = margin[rows.g] >= cp.BLOWOUT
    appeared = cs.build_roster(rows[["espn_game_id", "side", "pid", "pred_minutes"]], held,
                               x["hist"], n5, k5, x["shape"])  # fmt: skip
    earlier = cs.build_roster(cs.earlier_roster(held, games, x["wf"]), held, x["hist"], n5, k5,
                              x["shape"], x["appear"])  # fmt: skip
    plan = (("simple rule, earlier-games roster", earlier, "simple"),
            ("hazard rule, earlier-games roster", earlier, "hazard"),
            ("simple rule, appeared roster", appeared, "simple"),
            ("hazard rule, appeared roster", appeared, "hazard"))  # fmt: skip
    draws, masks, sim_margin, moves, totals = {}, {}, {}, {}, {}
    for name, ro, kind in plan:
        rule, sim = play_rule(kind, tables, res3, held, ro, x, rs, model, sims, seed)
        draws[name], masks[name] = cs.draws_for(rows, ro, rule, sims)
        hm = (sim.home_points - sim.away_points).abs().to_numpy().reshape(len(held), sims)
        sim_margin[name] = hm[rows.g.to_numpy()]
        totals[name] = int((sim.home_points + sim.away_points).sum())
        moves[name] = moves_of(rule.stats)
        del rule, sim
    notes["the two rules play the same games (sums of simulated points, by roster)"] = {
        "earlier": totals[plan[0][0]] == totals[plan[1][0]],
        "appeared": totals[plan[2][0]] == totals[plan[3][0]],
    }

    y = rows.minutes.to_numpy(float)
    ahead = pd.read_parquet(tidy / "simulated_validation_ahead.parquet")
    ahead = ahead[ahead.model == "A"]
    ahead.index = ahead.espn_player_id.astype(str) + "|" + ahead.espn_game_id.astype(str)
    qn = [f"minutes_q{round(100 * q):02d}" for q in ct.QUANTILES]
    qa = ahead.reindex(rows.pid + "|" + rows.espn_game_id)[qn].to_numpy(float)
    team_sum = rows.groupby(["espn_game_id", "side"]).pred_minutes.transform("sum").to_numpy()
    f240 = 240.0 / np.maximum(team_sum, 1e-9)
    pm = rows.pred_minutes.to_numpy()
    methods = {name: cs.summarise(d, masks[name]) for name, d in draws.items()}
    methods["ahead model"] = (pm, qa, pm)
    methods["ahead model scaled to 240"] = (pm * f240, qa * f240[:, None], pm * f240)
    splits = {
        "all": np.ones(len(rows), bool),
        "final margin 20 or more": rows.blowout.to_numpy(),
        "final margin under 20": ~rows.blowout.to_numpy(),
        "predicted 28 minutes or more": pm >= 28,
        "predicted under 28 minutes": pm < 28,
    }
    common = np.logical_and.reduce([np.isfinite(q).all(axis=1) for _, q, _ in methods.values()])
    out = []
    for name, (point, q, mean) in methods.items():
        for sp, mask in splits.items():
            ok = mask & common
            r = cp.score_rows(point[ok], q[ok], y[ok], mean[ok])
            out.append({"method": name, "split": sp, "rows": int(ok.sum()), **r})
    scores = pd.DataFrame(out)
    for name, (point, q, mean) in methods.items():
        tag = name.replace(" ", "_").replace(",", "").replace("-", "_")
        rows[f"{tag}_median"], rows[f"{tag}_mean"] = point, mean
        rows[f"{tag}_q10"], rows[f"{tag}_q90"] = q[:, 1], q[:, 17]
    top5 = rows.groupby(["espn_game_id", "side"]).pred_minutes.rank(
        ascending=False, method="first").to_numpy() <= 5  # fmt: skip
    pf_held = pf[pf.season == ct.HELD].reset_index(drop=True)
    real = cs.real_moves(pf_held)
    check = cs.check_table(rows, draws, masks, sim_margin, moves, real, top5)
    # the rules' run length does not count a game's first five as a new one; the real figure
    # above does. This row has the real one counted the rules' way (review, 2026-12-06)
    check.loc[RUNS_LIKE] = check.loc["run of one five (possessions)"]
    check.loc[RUNS_LIKE, "real 2024-25"] = real_runs_changes_only(pf_held)
    del draws, masks

    res6 = None
    if whole:
        res6 = cw.run(
            res2,
            res3,
            tidy,
            sims,
            ss,
            None,
            make_rule=lambda ro, n, sd: HazardRule(n, ro, model, sd),
            seed=seed,
        )
    return Result(scores, rows, check, coef_table(model), notes, res6)


def report(res: Result, tidy: Path, real_games: pd.Series | None = None) -> None:
    from nbaprops import chainwhole as cw

    seed = res.notes.get("seed", ct.SEED)
    tag = "" if seed == ct.SEED else f"_s{seed}"
    print("\nhazard rule for substitutions (catalog I6)")
    for k, v in res.notes.items():
        print(f"{k}: {v}")
    print("\nfitted coefficients (per sd of the column)")
    print(res.coef.to_string(float_format="{:.4f}".format))
    cols = ["rows", "mean miss", "mean miss, mean point", "mean miss, median point",
            "root mean square miss, mean point", "pinball", "inside 10-90", "bias"]  # fmt: skip
    for split in res.scores.split.unique():
        print(f"\nminutes, simple and hazard rule, {split}")
        t = res.scores[res.scores.split == split].set_index("method")[cols]
        print(t.to_string(float_format="{:.3f}".format))
    print("\nminutes and lineups: real 2024-25 against both rules")
    print(res.check.to_string(float_format="{:.3f}".format))
    res.scores.to_csv(tidy / f"chain_hazard_scores{tag}.csv", index=False)
    res.check.to_csv(tidy / f"chain_hazard_check{tag}.csv")
    res.coef.to_csv(tidy / f"chain_hazard_fit{tag}.csv", index=False)
    res.rows.drop(columns=["g"]).to_parquet(tidy / f"chain_hazard_rows{tag}.parquet", index=False)
    if res.whole is not None:
        cw.report(res.whole, tidy, real_games, prefix=f"chain_hazard_whole{tag}")
