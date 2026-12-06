"""Entry point: python -m nbaprops.chain --tidy-dir data/tidy_long --check (step 6 runs on top
of steps 2 to 5; --reuse-step5 skips steps 4 and 5 and takes their settings from their files).

Step 6 of the Markov chain work (2026-12-05): the whole chain, scored where it should earn its
place. Steps 2 to 5 together: the step 3 team chain (players + score, net inputs), the step 5
rule putting five a side on the floor, and the step 4 credit drawing who gets each stat from
the five the rule has on the floor. One simulated game gives every player's minutes, points,
rebounds, assists and threes at once, together with the game total, so outcomes that move
together come out of the same game.

Pre-game runs (2024-25, 400 games per matchup, seed 42):
  whole chain, earlier-games roster (the lead, the honest pre-game chain): the step 5
    earlier-games roster (players from the team's earlier games, each available with his
    counted chance) and team inputs built from the same roster in every simulated game: the
    net on-floor rates (step 3) of the players available in that game, weighted by predicted
    minutes, as of the game's date (a player who did not play this game takes his rates from
    his earlier games). So an absence changes the team, and nothing knows who appeared.
  whole chain, earlier-games roster, step 3 team inputs: the same roster with the step 3 team
    inputs (weighted over the players who appeared); its minutes repeat step 5 exactly.
  whole chain, appeared roster: the players who appeared (knows who played), step 3 inputs.
Shares and rates of a player at a game are sums over his earlier games (last N plus season to
date, chainsubs.History on the step 4 and step 3 counts), so a roster player who sat out still
has them; the step 4 and step 5 settings are reused, nothing is re-tuned.

Scored per player-game on the walk-forward rows of the 1,231 games (26,331), on the simulated
games where the player was available (as step 5):
  single stats (pts, reb, ast, fg3m) and combined totals (pts+reb, pts+reb+ast): mean miss of
    the chain's median and, like for like, of every method's mean and median, root mean square,
    pinball over 19 quantiles, inside 10-90, bias. Yardsticks on the same rows: the ahead model
    (walk-forward prediction; for a combined total the sum) with the ranges of nbaprops.simulate
    statmodel, version A and version B.
  two teammates (pairs among each team's five highest predicted minutes): the chain's simulated
    correlation of their points against the real one, measured as the correlation across pairs
    of their standardised misses (real minus the chain's mean, over the chain's sd), in five
    bins of the chain's correlation; the ahead model's misses for comparison; the pair's points
    together (mean miss, pinball, inside 10-90) from the chain, from the same simulated games
    (both available) with one player's shifted by one (same ranges, no correlation) and from
    version A's ranges drawn independently; and the chance both clear their mark (the ahead
    prediction rounded down to x.5) from the chain's joint draws against the product of its
    own single chances on the same games (log loss, Brier), with joint minus product beside
    the real covariance of the two events around those single chances.
  a player's points with the game total (the same five per team): the same correlation check,
    and the chance he clears his mark and the game clears the chain's median total (x.5).
  double-double and triple-double chances against nbaprops.likelihoods (version B, on the
    same rows of likelihood_check_validation.parquet): mean chance against the real rate, log
    loss (chances clipped to 0.001 to 0.999), Brier; and the whole ladder of marks the same way.
From a point in the game (appeared roster, step 3 inputs, as the in-game models also know who
appeared): the chain starts at the real state after minute 12, 24 and 36 (each a period break:
the real score, the side with the ball by the period rule, the real five at the end of the
period, each player's real minutes and stats so far, his minutes so far also taken as his
target so far, so the rule does not make up minutes he missed), the rule makes its period-break
changes and the chain plays the rest. Scored on the final totals (so far
plus the rest) of the rows the in-game files share with the walk rows: median miss, pinball,
inside 10-90 (plain, not the randomised cover of eda/possession_scores.py), against the saved
pre-game rule, straight line, checkpoint trees, checkpoint network, the two averaged (ck_ens),
step trees, possession GRU (gru_s42) and the GRU seeds averaged (gru_ens).
--check adds chain_check_whole.csv: the game columns of the lead run beside the real season,
and a player table (means, spreads, tails, double-doubles, minutes, teammate correlation,
lineup churn), every row weighted the same. Outputs in --tidy-dir: chain_whole_scores.csv,
chain_whole_joint.csv, chain_whole_chances.csv, chain_whole_ingame.csv,
chain_whole_rows.parquet, chain_check_whole.csv.

Expected (written 2026-12-05 before the first run; catalog I5). Yardsticks computed before
writing this, on the 26,331 rows: ahead model mean miss on its mean / version A median, pts
4.497 / 4.471, reb 1.877 / 1.849, ast 1.312 / 1.265, fg3m 0.884 / 0.825, pts+reb 5.425 / 5.396,
pts+reb+ast 5.895 / 5.864; pinball (A) 1.656, 0.683, 0.468, 0.305, 2.003, 2.179 (statmodel and B
within 0.007); inside 10-90 (A) 84%, 88%, 91%, 94%, 83%, 83%. Double-double: likelihoods mean
chance 8.13% against a real 8.53%, log loss 0.1908, Brier 0.0555 (base rate 0.0780);
triple-double 0.46% against 0.57%, log loss 0.0217, Brier 0.00484. In-game, pinball of the
final total on 25,722 rows (pre-game rule / checkpoint trees / gru_ens): points at 12 1.452 /
1.435 / 1.431, at 24 1.164 / 1.133 / 1.126, at 36 0.822 / 0.767 / 0.757; minutes at 12 1.591 /
1.515 / 1.506, at 24 1.296 / 1.162 / 1.153, at 36 1.087 / 0.916 / 0.890.
Chain, earlier-games roster, honest inputs: single stats 4% to 7% behind the ahead model, median
against median: pts about 4.70, reb 1.95, ast 1.33, fg3m 0.86 (its minutes are 6.2% behind, and
step 4 showed its rates 1% to 2% behind even with real minutes); combined totals the same,
pts+reb about 5.70, pts+reb+ast 6.15; pinball 5% to 9% behind; inside 10-90 a little low on
points (78% to 82%), level elsewhere. Step 3 team inputs on the same roster within 0.3% of the
honest ones on single stats (team inputs move a player little); its minutes repeat step 5
exactly. Appeared roster: level with the ahead model to 1.5% ahead on points (it knows who
played). Teammates: the chain's mean correlation of two of a team's top five's points -0.02 to
+0.03 (shares split a fixed team total, shared pace and blowout benching push the other way);
the real correlation of standardised misses in the same range; across the five bins the real
correlation rises with the chain's but less steeply. The pair's points together: the chain
within 0.3% of the shifted chain on pinball (small correlations), 4% to 7% behind version A
drawn independently, as for single stats. Both clear their mark: the chain's joint chance
within 0.5% of the product on log loss. Player with game total: the chain's mean correlation
+0.15 to +0.25 for the top five; the real one in the same range; the joint chance 0.5% to 2%
better than the product on log loss. Double-double: the chain's mean chance 6.5% to 7.5%
(short tails, step 4), Brier 0.057 to 0.060, log loss 0.195 to 0.21, behind the likelihoods;
triple-double 0.2% to 0.35%, log loss 0.023 to 0.027, behind. In-game: points between the
pre-game rule and the trees: at 12 1.46 to 1.49, at 24 1.16 to 1.19, at 36 0.79 to 0.82;
minutes ahead of the pre-game rule but behind the trees: at 12 1.55 to 1.60, at 24 1.20 to
1.26, at 36 0.96 to 1.04; rebounds, assists and threes between the pre-game rule and the
trees. --check: player means within 2% of real, sd of points 8.0 to 8.5 (real 8.8), 30-point
games 2.5% to 3.0% (3.8%), double-doubles 6.5% to 7.5% (8.5%); the lead run's games a little
wider than step 3's (per-game team inputs vary with who is available): margin sd 15.5 to 16.0,
total sd about 19.

Design change after a look at 2024-25 (disclosed): the first in-game version also set each
player's target minutes so far from his pattern, so the rule's "minutes behind target" made up
what he had missed. A development run on 2024-25 (20 games per matchup) gave minutes median miss
4.50 at minute 24, worse than the pre-game rule (3.45): the catch-up throws away what the minutes
so far say. The target so far is now the minutes so far (no catch-up); nothing else changed and
no setting was chosen on 2024-25.

Observed (2026-12-05; seed 42, 400 games per matchup; the whole --check 58 minutes and 8.9 GB at
its peak, step 6 about 17 minutes; the step 1 to 5 files are byte for byte unchanged; with the
step 3 team inputs on the earlier-games roster the minutes equal step 5's exactly (max
difference 0.0), and those runs' games equal step 3's). The appeared roster's honest team inputs
with everyone available differ from step 3's by at most 0.021 (log offsets): 35 players who
appeared but had no possession take their earlier rates here and the league's in step 3. The
lead run's team inputs vary little with who is available (sd 0.007 within a matchup), so its
games are step 3's within noise (margin sd 15.51, total sd 18.79, overtime 3.4%).
Pre-game, all 26,331 rows (lead / step 3 inputs / appeared roster / ahead model / version A):
mean miss of the median point, then pinball, then inside 10-90:
  pts          4.633 / 4.640 / 4.484 / 4.458 / 4.471;  1.729 / 1.730 / 1.660 / 1.649 / 1.656;
               79% / 78% / 79% / 86% / 84%
  reb          1.902 / 1.902 / 1.841 / 1.852 / 1.849;  0.712 / 0.712 / 0.685 / 0.684 / 0.683;
               83% / 83% / 84% / 89% / 88%
  ast          1.324 / 1.326 / 1.295 / 1.267 / 1.265;  0.493 / 0.493 / 0.478 / 0.469 / 0.468;
               88% / 88% / 89% / 91% / 91%
  fg3m         0.840 / 0.839 / 0.829 / 0.823 / 0.825;  0.312 / 0.312 / 0.306 / 0.305 / 0.305;
               92% / 92% / 92% / 94% / 94%
  pts+reb      5.613 / 5.611 / 5.382 / 5.409 / 5.396;  2.111 / 2.112 / 2.007 / 2.002 / 2.003;
               73% / 73% / 74% / 85% / 83%
  pts+reb+ast  6.158 / 6.155 / 5.870 / 5.882 / 5.864;  2.322 / 2.322 / 2.196 / 2.180 / 2.179;
               71% / 71% / 71% / 84% / 83%
Mean point (lead / appeared / ahead): pts 4.710 / 4.539 / 4.497, reb 1.953 / 1.884 / 1.877, ast
1.381 / 1.344 / 1.312, fg3m 0.902 / 0.889 / 0.884, pts+reb 5.693 / 5.428 / 5.425, pts+reb+ast
6.242 / 5.921 / 5.895. Version B's pinball equals A's to 0.001. Minutes: lead 4.992 / 1.945 / 69%
(with the step 3 inputs 4.994 / 1.946, step 5's exactly), appeared 4.524 / 1.748 / 64%.
Median bias of points -0.34; mean
points per player-game 10.84 against 10.64.
Teammates (24,620 pairs of a team's top five; 24,524 with both available in 20 or more simulated
games, 24,338 with a correlation), chain's mean simulated correlation of points against the
real correlation of the
standardised misses: lead 0.000 against -0.030 (bins by the chain's: -0.104 / -0.038 / -0.001 /
+0.038 / +0.105 against -0.042 / -0.023 / -0.049 / -0.030 / -0.007); appeared -0.084 against
-0.067 (bins -0.164 to -0.004 against -0.087 to -0.044). The ahead model's misses: -0.015. The
pair's points together (mean miss of the median, pinball, inside 10-90): lead 7.916, 2.949, 77%;
lead with one player's games shifted 7.915, 2.949, 77%; version A drawn independently 7.702,
2.871, 81%; appeared 7.540, 2.803, 76% (shifted 7.552, 2.800). Both clear their mark (real 23.4%):
lead joint log loss 0.5580, Brier 0.1807; product of its single chances 0.5561, 0.1803; version
A product 0.5478, 0.1804; appeared joint 0.5390, product 0.5339. Joint minus product against the
real covariance of the two events: lead -0.0003 against -0.0056, appeared -0.0114 against -0.0103.
Player with the game total (12,310 top-five rows): lead +0.165 against a real +0.177 (bins
+0.078 / +0.133 / +0.165 / +0.198 / +0.253 against +0.122 / +0.140 / +0.193 / +0.185 / +0.250);
appeared +0.174 against +0.179; ahead model misses +0.174. He clears his mark and the game its
median total (real 26.2%): lead joint log loss 0.5879, Brier 0.1962; product 0.5927, 0.1975;
appeared joint 0.5761 against product 0.5816. Joint minus product against the real covariance:
lead +0.0250 against +0.0268, appeared +0.0256 against +0.0255.
Chances against nbaprops.likelihoods (version B), lead / likelihoods: double-double mean 7.21%
/ 8.13% (real 8.53%), log loss 0.1992 / 0.1908, Brier 0.0568 / 0.0555; triple-double 0.22% /
0.46% (real 0.57%), 0.0240 / 0.0217, 0.0052 / 0.0048. Ladder Brier, lead / appeared /
likelihoods: pts 0.0680 / 0.0659 / 0.0660, reb 0.0832 / 0.0810 / 0.0807, ast 0.0497 / 0.0489 /
0.0478, fg3m 0.0972 / 0.0955 / 0.0951, pts+reb 0.0729 / 0.0706 / 0.0709, pts+reb+ast 0.0656 /
0.0636 / 0.0634; appeared double-double 0.0565, triple-double 0.0051.
In-game, 25,722 rows, pinball of the final total at 12 / 24 / 36 (chain; pre-game rule; trees;
gru_ens), then with every model's quantiles rounded to whole numbers:
  pts      1.451 / 1.161 / 0.794; 1.452 / 1.164 / 0.822; 1.435 / 1.133 / 0.767; 1.431 / 1.126 /
           0.757. Rounded: chain the same; pre-game 1.449 / 1.161 / 0.815; trees 1.432 / 1.129 /
           0.761; gru_ens 1.428 / 1.122 / 0.752
  minutes  1.569 / 1.290 / 1.078; 1.591 / 1.296 / 1.087; 1.515 / 1.162 / 0.916; 1.506 / 1.153 /
           0.890 (inside 10-90: chain 61% / 58% / 51%, the others 77% to 82%)
  reb      0.590 / 0.466 / 0.318; 0.599 / 0.473 / 0.330; 0.592 / 0.460 / 0.311; 0.588 / 0.458 /
           0.309. Rounded: trees 0.586 / 0.455 / 0.306, gru_ens 0.582 / 0.450 / 0.302
  ast      0.407 / 0.314 / 0.198; 0.409 / 0.317 / 0.208; 0.405 / 0.311 / 0.197; 0.405 / 0.311 /
           0.196. Rounded: trees 0.399 / 0.305 / 0.192, gru_ens 0.398 / 0.305 / 0.191
  fg3m     0.259 / 0.198 / 0.118; 0.267 / 0.206 / 0.126; 0.266 / 0.204 / 0.121; 0.264 / 0.201 /
           0.119. Rounded: trees 0.259 / 0.197 / 0.117, gru_ens 0.258 / 0.196 / 0.116
--check, players (real / lead / appeared): points per player-game 10.64 / 10.84 / 10.69, reb
4.13 / 4.28 / 4.23, ast 2.48 / 2.54 / 2.50, fg3m 1.27 / 1.29 / 1.27, minutes 22.57 / 22.80 /
22.52; sd of points 8.80 / 8.08 / 7.82; 30-point games 3.8% / 2.8% / 2.4%; 10-assist games 2.4%
/ 1.4% / 1.2%; double-doubles 8.5% / 7.2% / 6.5%; triple-doubles 0.6% / 0.2% / 0.2%; a new five
in 13.4% / 13.7% of team possessions, runs of 7.1 / 6.9 possessions (real 8.5%, 9.9).
Against expectation: (1) single stats lose to the ahead model as expected but by a little less:
the lead chain is 3.6% (pts), 2.9% (reb), 4.7% (ast) and 1.8% (fg3m) behind version A median
against median (4.7%, 4.0%, 5.3%, 2.0% mean against mean; pinball 4.4%, 4.2%, 5.3%, 2.3%), and
the combined totals 4.0% and 5.0% (pinball 5.4% and 6.6%). Its ranges are too narrow on points
(79% inside 10-90) and much too narrow on the combined totals (73%, 71% against 83%): the step 4
and step 5 short tails stack. (2) Honest team inputs change nothing measurable (within 0.2%):
the players available move a team's rates by about 0.7% between simulated games. (3) The
appeared roster is not ahead of the ahead model on single stats (0.3% behind on points median
against median, 2.4% on assists, level on rebounds and the combined totals), against the 1.5%
gain I expected: knowing who played is worth about 4% on minutes but the credit gives back 1%
to 2% (step 4). (4) Teammates: the chain adds nothing. On the honest roster it gives two teammates'
points no correlation (0.000) where the real misses have -0.030, and its pair-by-pair spread
(bins -0.10 to +0.11) is hardly seen in reality (-0.04 to -0.01). Its joint ranges for the pair
are level on pinball with the same games with the correlation removed, and its joint chance
that both clear is 0.3% worse on log loss than the product of its own single chances.
Version A drawn independently is better than both (2.6% ahead of the chain on the pair's
pinball). On the appeared roster the chain's correlation (-0.084) is near the real one measured
around the chain's own forecasts (-0.067) and moves the right way across bins, but that measure
includes the chain's own share errors, which push two teammates opposite ways (around the ahead
model's forecasts the real one is -0.015); its joint chance is 1.0% worse than the product,
because the product of its single chances already runs low (21.8% against a real 23.3%). (5) The
player with the game total is where the chain earns something: its correlation (+0.165) is
close to the real one (+0.177) and rises with the real one across bins (more steeply), and its
joint chance beats the product of its own single chances by 0.8% on log loss (0.6% on Brier),
1.0% on the appeared roster; the joint is 0.025 above the product on average against a real
covariance of 0.027, so the gain is the right size.
(6) Double-doubles and triple-doubles are understated, as
expected: 7.2% against 8.5% (log loss 4.4% behind the likelihoods), 0.22% against 0.57% (10.6%
behind). On the ladder of marks the lead chain is behind the likelihoods on every series (Brier
2.2% to 4.0%); the appeared chain is level on points and the combined totals (0.0659 against
0.0660, 0.0706 against 0.0709), behind on assists. (7) In-game, points are level with the
pre-game rule at 12 and 24 (finding 6's test: at half-time the chain does not beat the pre-game
rule, 1.161 against 1.161 rounded) and 2.6% ahead of it at 36; 1.3%, 2.8% and 4.3% behind the
trees (rounded) and up to 5.6% behind gru_ens. Minutes are only just ahead of the pre-game rule
(1.4%, 0.5%, 0.8%) and far behind the trees (3.6%, 11.0%, 17.7%) and gru_ens (up to 21%), with
ranges far too narrow (51% to 61% inside 10-90): substitution is still the weak part, as the
plan's finding 2 said. Threes looked ahead of every model (0.259 against 0.264 at 12) but that
is the whole-number quantiles: rounded, gru_ens is level at 12 and 1.0% and 1.7% ahead at 24 and
36. Rebounds and assists sit between the pre-game rule and the trees before rounding (rebounds at
12 level with the trees) and 0.7% to 3.9% behind the trees after. (8) --check as expected
except the lead run's games: its team inputs barely vary, so its margin (15.5) and total
(18.8) spreads are step 3's.
Where the chain loses: on every single stat and combined total pre-game (1.8% to 6.6%), on
ranges (too narrow), on two teammates together (no better than treating them as independent,
and behind version A drawn independently), on
double-doubles and triple-doubles, and in-game against the trees and the possession network on
every target, by far on minutes. Where it earns something: the player with the game total, and
in-game points at minute 36 against the pre-game rule.
Review (2026-12-06): a rerun of the untouched code reproduced every chain_* file byte for byte.
Three fixes to the teammate and game-total scoring (chainjoint): the product of single chances
and the game-total chance are counted on the same simulated games as the joint chance (both
players available), the pair's no-correlation control shifts one player's games within those
games, and each joint event reports joint minus product beside the real covariance. Before
them the lead chain looked 0.9% and 1.0% worse than independence on teammates; most of that
was the two sides being counted on different games. No other number changed. Leak check: a
2024-25 game's rosters, patterns, shares and team rates are identical with every later game
removed (first, middle and last date). Seed 43: pre-game misses within 0.008, pinball within
0.002, in-game pinball within 0.001; the game-total joint chance 0.9% (lead) and 1.0%
(appeared) better than the product, its log loss itself moving 0.004 with the seed (the mark is
the chain's median total).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chain
from nbaprops import chainjoint as cj
from nbaprops import chainplayers as cp
from nbaprops import chainscore as c3
from nbaprops import chainsubs as cs
from nbaprops import chainteams as ct

CHECKPOINTS = (12, 24, 36)
CHUNK = 20000  # simulated games per block when building team inputs
LEAD = "whole chain, earlier-games roster"


# --------------------------------------------------------------------------- inputs at a date


def share_history(cr: cp.Credits, games: pd.DataFrame, index: pd.Index) -> cs.History:
    """The step 4 counts (prior_frame's columns) per player-game, for sums before any date."""
    cols = ([f"o{t}" for t in range(len(cp.TYPES))] + [f"h{t}" for t in range(len(cp.TYPES))]
            + ["m0", "m1", "a0", "a1"])  # fmt: skip
    df = pd.DataFrame(np.column_stack([cr.opps, cr.hits, cr.made, cr.assisted]), columns=cols)
    df["pid"] = index.to_numpy()[cr.pid].astype(str)
    df["date"] = games.date.to_numpy()[cr.game]
    df["season"] = games.season.to_numpy()[cr.game]
    return cs.History(df, cols)


def rate_history(ctx: dict, effect: chain.ScoreEffect) -> cs.History:
    """The step 3 net on-floor sums per player-game (o_*, d_*), for sums before any date."""
    pf = c3.net_frame(ctx["pf"], ctx["tables"], effect)
    pg = ct.player_games(pf, ctx["games"])
    return cs.History(pg, [f"o_{c}" for c in ct.SUMS] + [f"d_{c}" for c in ct.SUMS])


def members_of(ro: cs.Roster, members: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """The roster's players with their slot, game index, side, date, season, predicted minutes."""
    key = ro.slots.index.to_series().str.split("|", expand=True)
    m = pd.DataFrame({"pid": key[0].to_numpy(), "espn_game_id": key[1].to_numpy(),
                      "side": key[2].astype(int).to_numpy(),
                      "slot": ro.slots.to_numpy()})  # fmt: skip
    m = m.merge(
        members[["espn_game_id", "side", "pid", "pred_minutes"]].drop_duplicates(
            ["espn_game_id", "side", "pid"]
        ),
        on=["espn_game_id", "side", "pid"],
        how="left",
    )
    m = m.merge(sel[["espn_game_id", "date", "season"]], on="espn_game_id")
    m["g"] = pd.Index(sel.espn_game_id).get_indexer(m.espn_game_id)
    return m


@dataclass
class Inputs:
    """Per roster: shares W (games, 2 slots + 1, types) and assisted rates PA on the step 4
    slot space (side * slots + slot; the last is the dump), and the players' net rates R
    (games, 2, slots, 12: off five, def five, pace off, pace def) and weights (predicted
    minutes; 0 for an empty slot)."""

    W: np.ndarray
    PA: np.ndarray
    R: np.ndarray
    wgt: np.ndarray
    n_slots: int


def roster_inputs(m: pd.DataFrame, n_games: int, n_slots: int, sh: cs.History, rh: cs.History,
                  shares_set: tuple, counts: cp.Counts, st: ct.Settings, net: dict,
                  mean_len: float) -> Inputs:  # fmt: skip
    n_last4, k4, k_ast = shares_set
    s = sh.asof(m.pid, m.date, m.season, n_last4)[:, :-1]
    cols4 = ([f"o{t}" for t in range(len(cp.TYPES))] + [f"h{t}" for t in range(len(cp.TYPES))]
             + ["m0", "m1", "a0", "a1"])  # fmt: skip
    prior = pd.DataFrame(s, columns=cols4)
    S, PA = cp.shares(prior, k4), cp.assisted_rate(prior, k_ast, counts.league_ast)
    flat = m.side.to_numpy() * n_slots + m.slot.to_numpy()
    W = np.zeros((n_games, 2 * n_slots + 1, len(cp.TYPES)))
    A = np.zeros((n_games, 2 * n_slots + 1, 2))
    W[m.g.to_numpy(), flat], A[m.g.to_numpy(), flat] = S, PA
    r = rh.asof(m.pid, m.date, m.season, st.n_last)[:, :-1]
    cols3 = [f"o_{c}" for c in ct.SUMS] + [f"d_{c}" for c in ct.SUMS]
    prior3 = pd.DataFrame(r, columns=cols3)
    lg = net["league"].loc[m.espn_game_id, [f"lg{i}" for i in range(ct.NS)]].to_numpy()
    lg_r = net["league"].loc[m.espn_game_id, "lg_r"].to_numpy()
    ro = ct.rate_offsets(prior3, lg, lg_r, st.k_player, st.kp_player, mean_len)
    R = np.zeros((n_games, 2, n_slots, 2 * ct.NS + 2))
    R[m.g.to_numpy(), m.side.to_numpy(), m.slot.to_numpy()] = np.column_stack(
        [ro["off"], ro["def"], ro["poff"], ro["pdef"]])  # fmt: skip
    wgt = np.zeros((n_games, 2, n_slots))
    wgt[m.g.to_numpy(), m.side.to_numpy(), m.slot.to_numpy()] = m.pred_minutes.fillna(0.0).clip(
        lower=0.0)  # fmt: skip
    return Inputs(W, A, R, wgt, n_slots)


def team_inputs(inp: Inputs, on: np.ndarray, sims: int, held: pd.DataFrame, net: dict):
    """Per simulated game: the offsets (n, 2, endings) and pace (n, 2) of ct.game_offsets with
    each side's rates the predicted-minutes average over its players available in that game."""
    n = on.shape[0]
    home = net["home"]
    lg = np.log(net["league"].loc[held.espn_game_id, [f"lg{i}" for i in range(ct.NS)]].to_numpy())
    lg_r = np.log(net["league"].loc[held.espn_game_id, "lg_r"].to_numpy())
    off = np.zeros((n, 2, len(chain.ENDINGS)))
    pace = np.ones((n, 2))
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        g = np.arange(a, b) // sims
        w = on[a:b, :, : inp.n_slots] * inp.wgt[g]
        tot = w.sum(axis=2)
        avg = np.einsum("csj,csjk->csk", w, inp.R[g]) / np.maximum(tot, 1e-9)[:, :, None]
        for s in (0, 1):
            o = 1 - s
            five = (avg[:, s, : ct.NS] + avg[:, o, ct.NS : 2 * ct.NS] + home.off[s] + lg[g]
                    - np.log(home.s_table))  # fmt: skip
            off[a:b, s][:, ct.SHARE] = five
            pace[a:b, s] = np.exp(avg[:, s, 2 * ct.NS] + avg[:, o, 2 * ct.NS + 1] + lg_r[g]
                                  + home.pace[s])  # fmt: skip
    return off, pace


# --------------------------------------------------------------------------- the callback


class WholeGame(cp.Credit):
    """The step 6 callback: the step 4 credit drawn from the five the step 5 rule has on the
    floor at the start of the possession, then the rule makes its moves."""

    def __init__(self, rule: cs.SubRule, inp: Inputs, counts, oreb_prob, sims, seed):
        super().__init__(len(inp.W) * sims, inp.W, inp.PA, counts, seed)
        self.rule, self.oreb_prob, self.sims, self.S = rule, oreb_prob, sims, inp.n_slots

    def __call__(self, idx, period, clock, side, end, pts, length):
        g = idx // self.sims
        lu = self.rule.lineup[idx].astype(int)
        h5, a5 = lu[:, 0], lu[:, 1] + self.S
        home = (side == 0)[:, None]
        off5, def5 = np.where(home, h5, a5), np.where(home, a5, h5)
        n_oreb = chain.draw(self.oreb_prob[g, side, end], self.rng.random(len(idx)))
        self.credit(idx, g, off5, def5, end, pts, n_oreb)
        self.rule(idx, period, clock, side, end, pts, length)


# --------------------------------------------------------------------------- in-game start


def real_state(tidy: Path, held: pd.DataFrame, minute: int, sims: int):
    """The chain's state after minute (a period break) for every held game, repeated sims
    times; the real fives at the end of the period (stints) and the so-far table."""
    k = minute // 12
    ck = pd.read_parquet(
        tidy / "ingame_checkpoints.parquet",
        columns=[
            "espn_game_id",
            "espn_player_id",
            "season",
            "checkpoint",
            "home",
            "team_score",
            "opp_score",
            "min",
            "pts",
            "reb",
            "ast",
            "fg3m",
        ],
        filters=[("season", "==", ct.HELD), ("checkpoint", "==", minute)],
    )
    ck = ck.astype({"espn_game_id": str, "espn_player_id": str})
    ck = ck[ck.espn_game_id.isin(set(held.espn_game_id))]
    sc = ck.groupby(["espn_game_id", "home"]).team_score.first().unstack()
    sc = sc.reindex(held.espn_game_id)
    score = np.column_stack([sc[True].fillna(0).to_numpy(int), sc[False].fillna(0).to_numpy(int)])
    p = pd.read_parquet(tidy / "possessions.parquet",
                        columns=["espn_game_id", "season", "possession", "offense_home"],
                        filters=[("season", "==", ct.HELD)])  # fmt: skip
    p = p[p.espn_game_id.isin(set(held.espn_game_id))].sort_values(["espn_game_id", "possession"])
    tip = p.groupby("espn_game_id").offense_home.first().reindex(held.espn_game_id)
    tip = tip.fillna(True).to_numpy(bool)
    nxt = k + 1
    home_ball = ~tip if nxt <= 3 else tip.copy()
    state = {"period": np.full(len(held), nxt), "clock": np.zeros(len(held)), "tip": tip,
             "home_ball": home_ball, "score": score,
             "start": np.full(len(held), chain.STARTS.index("period_start"))}  # fmt: skip
    state = {key: np.repeat(v, sims, axis=0) for key, v in state.items()}
    s = pd.read_parquet(tidy / "stints.parquet",
                        columns=["espn_game_id", "start_seconds", "home_players", "away_players"],
                        filters=[("espn_game_id", "in", list(held.espn_game_id))])  # fmt: skip
    s["espn_game_id"] = s.espn_game_id.astype(str)
    t = 720.0 * k
    s = s[s.start_seconds < t].sort_values(["espn_game_id", "start_seconds"], kind="stable")
    last = s.groupby("espn_game_id").tail(1).set_index("espn_game_id").reindex(held.espn_game_id)
    return state, last, ck


def start_rule(rule: cs.SubRule, ro: cs.Roster, held: pd.DataFrame, last: pd.DataFrame,
               ck: pd.DataFrame, minute: int, sims: int, score: np.ndarray) -> None:  # fmt: skip
    """Put the rule in the real state: score, seconds so far (also taken as the target so far),
    the real five at the end of the period (a player off the roster replaced by the highest
    target), then the period-break changes."""
    G, S = len(held), ro.Q.shape[2]
    n = G * sims
    sec0 = np.zeros((G, 2, S), np.float32)
    key = ck.espn_player_id + "|" + ck.espn_game_id
    for side, home in ((0, True), (1, False)):
        j = ro.slots.reindex(key + "|" + str(side))
        ok = j.notna().to_numpy() & (ck.home.to_numpy() == home)
        g = pd.Index(held.espn_game_id).get_indexer(ck.espn_game_id[ok])
        sec0[g, side, j[ok].to_numpy().astype(int)] = 60.0 * ck["min"].to_numpy(float)[ok]
    rule.sec[:] = np.repeat(sec0, sims, axis=0)
    rule.score[:] = score
    # target seconds so far = seconds so far: the rule tracks its target from here on and does
    # not make up minutes a player missed against his pre-game pattern (a first version that
    # did lost what the minutes so far say; catalog I5)
    rule.tgt[:] = rule.sec
    five = np.full((G, 2, 5), -1)
    for side, col in ((0, "home_players"), (1, "away_players")):
        for g in range(G):
            lst = last[col].iloc[g]
            if not isinstance(lst, (list, np.ndarray)):
                continue
            gid = held.espn_game_id.iloc[g]
            got = [ro.slots.get(f"{pid}|{gid}|{side}") for pid in list(lst)[:5]]
            got = [int(x) for x in got if x is not None and not pd.isna(x)]
            five[g, side, : len(got)] = got
    q0 = cs.to_five(ro.Q[:, :, :, min(minute, cs.MINUTES - 1)])
    for g, side in zip(*np.nonzero((five < 0).any(axis=2)), strict=True):
        have = set(five[g, side][five[g, side] >= 0].tolist())
        order = [j for j in np.argsort(-q0[g, side], kind="stable") if ro.valid[g, side, j]
                 and j not in have]  # fmt: skip
        fill = iter(order)
        for i in range(5):
            if five[g, side, i] < 0:
                five[g, side, i] = next(fill)
    rule.lineup[:] = np.sort(np.repeat(five, sims, axis=0), axis=2).astype(np.int16)
    idx = np.arange(n)
    per = np.full(n, minute // 12 + 1)
    for side in (0, 1):
        rule.swap(idx, side, np.full(n, 5), per, np.zeros(n), "new fives at period starts")
    rule.stats["period breaks"] += 2 * n
    rule.stats["period starts"] += 2 * n


# --------------------------------------------------------------------------- scoring helpers


def walk_stats(tidy: Path, held: pd.DataFrame, wf_side: pd.DataFrame) -> pd.DataFrame:
    """The walk-forward rows of the held games with their side, real stats and predictions."""
    cols = ["espn_game_id", "espn_player_id", "season", *cp.SCORED,
            *[f"pred_{s}" for s in cp.SCORED]]  # fmt: skip
    wf = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet", columns=cols)
    wf = wf[wf.season <= ct.HELD].rename(columns={"espn_player_id": "pid"})
    wf = wf.astype({"pid": str, "espn_game_id": str})
    rows = wf_side[wf_side.espn_game_id.isin(set(held.espn_game_id))][
        ["espn_game_id", "pid", "side", "minutes", "pred_minutes"]
    ]
    rows = rows.merge(wf.drop(columns="season"), on=["espn_game_id", "pid"], how="left")
    rows = rows.reset_index(drop=True)
    rows["g"] = pd.Index(held.espn_game_id).get_indexer(rows.espn_game_id)
    for c in ("pts+reb", "pts+reb+ast"):
        rows[c] = sum(rows[s] for s in c.split("+"))
        rows[f"pred_{c}"] = sum(rows[f"pred_{s}"] for s in c.split("+"))
    margin = (held.home_score - held.away_score).abs().to_numpy()
    rows["blowout"] = margin[rows.g] >= cp.BLOWOUT
    rank = rows.groupby(["g", "side"]).pred_minutes.rank(ascending=False, method="first")
    rows["top5"] = rank.to_numpy() <= cj.TOP
    return rows


def draws_of(rows: pd.DataFrame, ro: cs.Roster, cb: WholeGame, sims: int, so_far=None):
    """(rows, sims) draws of every series and of minutes, and availability; a row off the
    roster scores 0 and counts as available. so_far: per row stats already in (in-game)."""
    sl = ro.slots.reindex(rows.pid + "|" + rows.espn_game_id + "|" + rows.side.astype(str))
    sl = sl.fillna(-1).to_numpy().astype(int)
    G, S = len(ro.Q), ro.Q.shape[2]
    acc = cb.acc.reshape(G, sims, 2 * S + 1, len(cp.STATS))
    g, s, ok = rows.g.to_numpy(), rows.side.to_numpy(), sl >= 0
    flat = s * S + np.maximum(sl, 0)
    out = {}
    for name, i in cj.STAT_IX.items():
        x = acc[g, :, flat, i].astype(np.float32)
        if so_far is not None:
            x = x + so_far[name][:, None]
        out[name] = np.where(ok[:, None], x, 0.0).astype(np.float32)
    out["pts+reb"] = out["pts"] + out["reb"]
    out["pts+reb+ast"] = out["pts+reb"] + out["ast"]
    sec = cb.rule.sec.reshape(G, sims, 2, S)[g, :, s, np.maximum(sl, 0)]
    out["minutes"] = np.where(ok[:, None], sec / 60.0, 0.0).astype(np.float32)
    on = cb.rule.on.reshape(G, sims, 2, -1)[g, :, s, np.maximum(sl, 0)]
    return out, np.where(ok[:, None], on, True)


# --------------------------------------------------------------------------- the runs


@dataclass
class Result:
    scores: pd.DataFrame
    joint: pd.DataFrame
    chances: pd.DataFrame
    ingame: pd.DataFrame
    rows: pd.DataFrame
    check: pd.DataFrame
    games: dict  # name -> simulate() table of the pre-game runs (for the game columns)
    notes: dict


def settings_from_files(tidy: Path) -> dict:
    """Step 5 settings as chainsubs chose them, read back from chain_subs_grid.csv."""
    g = pd.read_csv(tidy / "chain_subs_grid.csv")
    pat = g[(g.grid == "pattern") & (g.n_last > 0)].sort_values("squared error").iloc[0]
    rule = g[g.grid == "rule"].sort_values("pinball").iloc[0]
    return {"n_last": int(pat.n_last), "k": float(pat.k), "gamma": cs.GAMMA,
            **{c: float(rule[c]) for c in ("alpha", "delta", "tau", "sigma")}}  # fmt: skip


def run(res2: ct.Result, res3, tidy: Path, sims: int = ct.SIMS, subs_settings: dict | None = None,
        shares_set: tuple | None = None, make_rule=None,
        seed: int = ct.SEED) -> Result:  # fmt: skip
    """make_rule(roster, sims, seed): another substitution rule in place of the step 5 rule
    (nbaprops.chainhazard); then the run with the step 3 team inputs on the earlier-games roster
    (whose only use is to repeat step 5) is left out. Without it nothing changes."""
    ctx, st = res2.ctx, res2.settings
    games, held, tables = ctx["games"], ctx["held"], ctx["tables"]
    notes = {}
    # step 5 pieces and settings
    x = cs.inputs(ctx, tidy)
    ss = subs_settings if subs_settings is not None else settings_from_files(tidy)
    rs = {c: ss[c] for c in ("gamma", "alpha", "delta", "tau", "sigma")}
    n5, k5 = int(ss["n_last"]), float(ss["k"])
    # step 4 pieces and settings
    p = cp.load_credit(tidy, games.espn_game_id)
    index = pd.Index(pd.unique(np.concatenate([np.concatenate(p.offense_players.to_numpy()),
                                               np.concatenate(p.defense_players.to_numpy())])
                               ).astype(str))  # fmt: skip
    cr = cp.credits(p, games, index)
    counts = cp.count_tables(p[p.season < ct.HELD])
    if shares_set is None:
        n4, k4, kast, _ = cp.choose(cr, games, counts.league_ast)
        shares_set = (n4, k4, kast)
    held_codes = pd.Index(games.espn_game_id).get_indexer(held.espn_game_id)
    oreb_prob = cp.tilt(counts.oreb, cp.oreb_factors(p, games, st.n_last,
                                                     counts.oreb_rate)[held_codes])  # fmt: skip
    del p
    sh = share_history(cr, games, index)
    net = res3.ctx["net"]
    rh = rate_history(ctx, res3.ctx["effect"])
    notes["settings: step 5 (pattern, rule)"] = ss
    notes["settings: step 4 shares (N, K by kind, assisted K)"] = (
        shares_set[0], [float(v) for v in shares_set[1]], shares_set[2])  # fmt: skip

    wf = x["wf"]
    rows = walk_stats(tidy, held, wf)
    rows["real_total"] = (held.home_score + held.away_score).to_numpy()[rows.g]
    appeared_m = rows[["espn_game_id", "side", "pid", "pred_minutes"]]
    earlier_m = cs.earlier_roster(held, games, wf)
    rosters = {
        "earlier": (cs.build_roster(earlier_m, held, x["hist"], n5, k5, x["shape"], x["appear"]),
                    earlier_m),
        "appeared": (cs.build_roster(appeared_m, held, x["hist"], n5, k5, x["shape"]),
                     appeared_m),
    }  # fmt: skip
    inps = {}
    for name, (ro, mem) in rosters.items():
        m = members_of(ro, mem, held)
        inps[name] = roster_inputs(m, len(held), ro.Q.shape[2], sh, rh, shares_set, counts, st,
                                   net, ctx["mean_len"])  # fmt: skip
    step3_off, step3_pace = cs.team_inputs(res3, held, sims)
    # the honest team inputs with everyone who appeared available give back step 3's
    ro_a = rosters["appeared"][0]
    o1, p1 = team_inputs(inps["appeared"], ro_a.valid, 1, held, net)
    notes["appeared roster, all available: team inputs against step 3 (max abs diff, "
          "offsets / pace)"] = (float(np.abs(o1 - step3_off[::sims]).max()),
                                float(np.abs(p1 - step3_pace[::sims]).max()))  # fmt: skip
    ranges = cj.ahead_ranges(tidy, rows)

    # pre-game runs
    plan = ((LEAD, "earlier", True), ("whole chain, earlier-games roster, step 3 team inputs",
                                      "earlier", False),
            ("whole chain, appeared roster", "appeared", False))  # fmt: skip
    if make_rule is not None:
        plan = (plan[0], plan[2])

    def new_rule(ro):
        if make_rule is not None:
            return make_rule(ro, sims, seed)
        return cs.SubRule(sims, ro, x["tabs"], rs, seed, True)

    runs, out_games, joint, sums, events, chances, checks = {}, {}, [], [], [], [], {}
    step5_min = None
    for name, rkey, honest in plan:
        ro, _ = rosters[rkey]
        inp = inps[rkey]
        rule = new_rule(ro)
        if honest:
            off, pace = team_inputs(inp, rule.on, sims, held, net)
        else:
            off, pace = step3_off, step3_pace
        cb = WholeGame(rule, inp, counts, oreb_prob, sims, seed)
        sim = chain.simulate(tables, len(held) * sims, seed, offset=off, pace=pace,
                             by_score=res3.ctx["effect"], on_possession=cb)  # fmt: skip
        d, mask = draws_of(rows, ro, cb, sims)
        out_games[name] = sim
        totals = (sim.home_points + sim.away_points).to_numpy().reshape(len(held), sims)
        corr_t, su, ev, jn, rho = cj.joint_scores(rows, d, mask, totals, ranges, sims, seed)
        joint.append(corr_t.assign(run=name))
        sums.append(su.assign(run=name))
        events.append(ev.assign(run=name))
        notes[f"{name}: pairs"] = jn
        chances.append(cj.likelihood_scores(tidy, rows, d, mask).assign(run=name))
        checks[name] = cj.player_check(rows, d, mask, rule.stats, float(np.nanmean(rho)))
        runs[name] = (d, mask)
        if name == LEAD:
            med, q, mean = {}, {}, {}
            for s in [*cj.SERIES, "minutes"]:
                med[s], q[s], mean[s] = cs.summarise(d[s], mask)
                tag = s.replace("+", "_")
                rows[f"chain_{tag}_median"], rows[f"chain_{tag}_mean"] = med[s], mean[s]
                rows[f"chain_{tag}_q10"], rows[f"chain_{tag}_q90"] = q[s][:, 1], q[s][:, 17]
            off3 = step3_off.reshape(len(held), sims, 2, -1)[:, 0]
            notes["lead run: team input offsets, sd across simulated games of one matchup"] = (
                float(off.reshape(len(held), sims, 2, -1).std(axis=1).mean()))  # fmt: skip
            notes["lead run: mean team offsets against step 3 (made two .. free throws)"] = (
                (off.reshape(len(held), sims, 2, -1).mean(axis=1) - off3)[..., ct.SHARE]
                .mean(axis=(0, 1)).round(4).tolist())  # fmt: skip
        if name.endswith("step 3 team inputs"):
            step5_min = d["minutes"]
        del cb, rule, sim
        # keep only what is scored below; drop the combined series to save memory
    if step5_min is not None:
        try:
            s5 = pd.read_parquet(
                tidy / "chain_subs_rows.parquet",
                columns=["espn_game_id", "pid", "earlier_games_roster_mean"],
            )
            s5 = s5.set_index(s5.espn_game_id + "|" + s5.pid).earlier_games_roster_mean
            mine = cs.summarise(step5_min, runs[plan[1][0]][1])[2]
            ref = s5.reindex(rows.espn_game_id + "|" + rows.pid).to_numpy()
            notes["step 3 inputs on the earlier-games roster: minutes equal step 5 (max diff)"] = (
                float(np.nanmax(np.abs(mine - ref))))  # fmt: skip
        except (FileNotFoundError, KeyError):
            notes["step 3 inputs on the earlier-games roster: minutes equal step 5"] = "no file"
    scores = cj.single_scores(rows, runs, ranges)
    del runs

    # the real teammate correlation of points (top five), for the check table
    i, j = cj.pairs_of(rows)
    y = rows.pts.to_numpy(float)
    pr = rows.pred_pts.to_numpy(float)
    real_pairs = float(np.corrcoef(y[i] - pr[i], y[j] - pr[j])[0, 1])
    check = pd.DataFrame({"real 2024-25": cj.real_check(rows, real_pairs), **checks})

    # in-game runs (appeared roster, step 3 inputs)
    ig = []
    ro, _ = rosters["appeared"]
    for minute in CHECKPOINTS:
        state, last, ck = real_state(tidy, held, minute, sims)
        rule = new_rule(ro)
        if hasattr(rule, "prime"):  # the hazard rule: minutes in each stretch so far
            rule.prime(tidy, held, minute)
        start_rule(rule, ro, held, last, ck, minute, sims, state["score"])
        cb = WholeGame(rule, inps["appeared"], counts, oreb_prob, sims, seed)
        chain.simulate(tables, len(held) * sims, seed, offset=step3_off, pace=step3_pace,
                       by_score=res3.ctx["effect"], on_possession=cb, state=state)  # fmt: skip
        so = ck.set_index(ck.espn_game_id + "|" + ck.espn_player_id)
        so = so[~so.index.duplicated()].reindex(rows.espn_game_id + "|" + rows.pid)
        so_far = {s: so[s].fillna(0.0).to_numpy(np.float32) for s in cj.STAT_IX}
        d, mask = draws_of(rows, ro, cb, sims, so_far)
        ig.append(cj.ingame_scores(tidy, rows, d, minute))
        del cb, rule, d
    ingame = pd.concat(ig, ignore_index=True)
    notes["rows scored"] = len(rows)
    notes["rows on the earlier-games roster"] = int(
        rosters["earlier"][0].slots.reindex(rows.pid + "|" + rows.espn_game_id + "|"
                                            + rows.side.astype(str)).notna().sum())  # fmt: skip
    return Result(scores, pd.concat(joint + [s.assign(table="pair sums") for s in sums]
                                    + [e.assign(table="events") for e in events],
                                    ignore_index=True),
                  pd.concat(chances, ignore_index=True), ingame, rows, check, out_games,
                  notes)  # fmt: skip


def game_columns(res: Result) -> pd.DataFrame:
    return pd.DataFrame({k: chain.summary(v) for k, v in res.games.items()})


def report(
    res: Result, tidy: Path, real_games: pd.Series | None = None, prefix: str | None = None
) -> None:
    """prefix: write <prefix>_scores.csv, _joint, _chances, _ingame, _check.csv and
    _rows.parquet instead of the step 6 names (the hazard rule's runs)."""
    print("\nstep 6: the whole chain (steps 2 to 5 together)")
    for k, v in res.notes.items():
        print(f"{k}: {v}")
    cols = ["rows", "mean miss", "mean miss, mean point", "mean miss, median point",
            "root mean square miss, mean point", "pinball", "inside 10-90", "bias"]  # fmt: skip
    for s in [*cj.SERIES, "minutes"]:
        t = res.scores[(res.scores.series == s) & (res.scores.split == "all")]
        print(f"\nstep 6, pre-game, {s}, all rows")
        print(t.set_index("method")[cols].to_string(float_format="{:.3f}".format))
    t = res.scores[(res.scores.series == "pts") & (res.scores.split != "all")]
    print("\nstep 6, pre-game, pts, by final margin")
    print(t.set_index(["split", "method"])[cols].to_string(float_format="{:.3f}".format))
    j = res.joint
    print("\nstep 6, correlations (chain's simulated against the real one of standardised misses)")
    c = j[j.table.isna()][["run", "what", "bin", "n", "chain correlation", "real correlation"]]
    print(c.to_string(index=False, float_format="{:+.3f}".format))
    print("\nstep 6, two teammates' points together (top five pairs)")
    s = j[j.table == "pair sums"][
        [
            "run",
            "method",
            "rows",
            "mean miss, mean point",
            "mean miss, median point",
            "pinball",
            "inside 10-90",
        ]
    ]
    print(s.to_string(index=False, float_format="{:.3f}".format))
    print("\nstep 6, joint chances")
    e = j[j.table == "events"][["run", "event", "method", "rows", "mean chance", "real rate",
                                "log loss", "Brier", "chain: joint minus product",
                                "real: covariance around the single chances"]]  # fmt: skip
    print(e.to_string(index=False, float_format="{:.4f}".format))
    print("\nstep 6, chances against nbaprops.likelihoods")
    print(res.chances.to_string(index=False, float_format="{:.4f}".format))
    print("\nstep 6, from a point in the game (final totals)")
    for t in cj.IG_TARGETS:
        w = res.ingame[res.ingame.target == t].pivot(index="model", columns="minute",
                                                     values=["median miss", "pinball",
                                                             "pinball, quantiles rounded",
                                                             "inside 10-90"])  # fmt: skip
        print(f"\n{t}")
        print(w.to_string(float_format="{:.3f}".format))
    check = res.check.copy()
    if real_games is not None:
        gc = game_columns(res)
        gc.insert(0, "real 2024-25", real_games.reindex(gc.index))
        check = pd.concat([gc, check])
    print("\n--check, whole chain: games (lead run first) and players, real against the chain")
    print(check.to_string(float_format="{:.3f}".format))
    pre = "chain_whole" if prefix is None else prefix
    res.scores.to_csv(tidy / f"{pre}_scores.csv", index=False)
    res.joint.to_csv(tidy / f"{pre}_joint.csv", index=False)
    res.chances.to_csv(tidy / f"{pre}_chances.csv", index=False)
    res.ingame.to_csv(tidy / f"{pre}_ingame.csv", index=False)
    check.to_csv(tidy / ("chain_check_whole.csv" if prefix is None else f"{pre}_check.csv"))
    res.rows.drop(columns=["g"]).to_parquet(tidy / f"{pre}_rows.parquet", index=False)
