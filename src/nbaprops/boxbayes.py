"""Entry point: python -m nbaprops.boxbayes STAGE --fold {dev,main} [--seed S] [--draws N]
  fit     the MCMC (NUTS) and the fast approximation (ADVI) on the fold's fit seasons
          (needs the `bayes` dependency group: uv run --group model --group bayes ...)
  run     draw and score the held season on both rosters (needs the `model` group only)
  report  print the saved tables

A Bayesian box-score model fitted by Markov chain Monte Carlo (2026-12-06; catalog Part L). It is
the MCMC experiment on Steve's list: player per-36 rates fitted jointly, so a player with few
games borrows from players like him and every rate has its own uncertainty. Shaped by Parts I to
K: the ahead model's walk-forward forecasts (walkforward_ahead_tuned.parquet: predicted minutes
and per-36 rates, each season predicted by a model that had not seen it) are the best single-stat
forecast we have, and the chain lost 2% to 7% by rebuilding stat lines from scratch. So this
model is CENTRED on the ahead model: its forecasts are inputs, and the Bayesian part models only
what the ahead model lacks, the structure of a team and the uncertainty of each player's rate.
Nothing here sees a betting line.

Folds. main: fitted on 2020-21 to 2023-24, scored on 2024-25 (the 26,331 rows of the 1,231 games
of catalog I4 to I6 and J1). dev: fitted on 2020-21 to 2022-23, scored on 2023-24; every
development look was made on dev. Nothing after 2024-25 is read.

Libraries, and why.
  numpyro (on JAX) for the MCMC, in a new dependency group `bayes` so the base install and CI are
  unaffected. NumPyro writes a model as a plain Python function ("this number is drawn from that
  distribution") and runs the No-U-Turn Sampler (NUTS) on it, compiled by JAX, with several
  chains at once. PyMC would do the same job; numpyro was chosen because it is lighter to install
  (no C compiler step), it is fast on a laptop CPU, and the model code stays short. JAX is the
  numerical library under it (numpy-like arrays with automatic derivatives, which NUTS needs).
  NUTS, in plain words: MCMC wanders through the space of all the model's unknowns so that the
  time it spends in each place is proportional to how believable that place is (the posterior).
  NUTS moves by simulating a ball rolling over that landscape, guided by derivatives, which lets
  it take long, well-aimed steps through thousands of unknowns at once. The output is a set of
  draws: each draw is one complete, believable set of every unknown. The checks: R-hat (several
  independent chains should agree; 1.00 is perfect, above 1.01 is a warning), the effective
  sample size (how many independent draws the correlated chain is worth), and divergences (places
  where the simulated ball flew off, a sign that a region was not explored properly).
  The fast approximation is ADVI (automatic differentiation variational inference, numpyro's
  SVI with an AutoNormal guide): instead of wandering, it fits one normal distribution to each
  unknown, independently, by optimisation. It is quick but known to understate spreads; it is
  scored beside NUTS so Steve can see what full MCMC buys.
  numpy, pandas and scipy do everything else (the drawing of games and the scoring), so `run`
  does not need JAX.

Who plays (an explicit input; every number names its roster).
  earlier-games roster (the lead): chainsubs.earlier_roster, the team's players of its last five
    games and of its earlier games this season; this game's prediction where he has a row, else
    his latest earlier prediction (rates too). Each is available in a draw with a counted chance
    for which of the team's last five games he appeared in AND his latest EARLIER predicted
    minutes (under 10, 10 to 20, 20 to 28, 28 and over; counted on the fit seasons, each cell
    shrunk with 20 pseudo-counts to chainsubs' chance for its row; not this game's prediction,
    which exists only for players who appeared: band_minutes), independently, at least five a
    side. Who
    plays is drawn, not known. A scored row counts only the draws where its player was
    available (as the chain did). Held rows of players not on this roster (new to the team) are
    drawn as version A, unscaled, and are not in the team sums.
  appeared roster: the players who appeared (the walk-forward rows). It knows who played, and the
    number who appear has correlation +0.63 with the size of the final margin (catalog J1
    Review), so it also knows something about blowouts.

The model, top down, one game at a time.
  1. Minutes. Each available player's minutes are drawn as version A draws them (simulate's
     empirical range around his predicted minutes), shifted by his minutes effect (below), and
     then every team's minutes are scaled, draw by draw, to 240 (whole numbers, at most 60 a
     player). Overtime is ignored: team minutes are 240 in every draw (real teams average 241.5;
     about 5% of games go to overtime, and those team-games are the misses of "team minutes").
     A limit (review): the cap is 60, not 48, and what it cuts is not handed on, so with five
     or six available a player can be drawn over 48 minutes (about 1% of player-draws on the
     earlier-games roster) and a team under 240 (0.5% of team-draws more than 5 short).
  2. Team totals. Each team's points, rebounds, assists and threes, before the game and without a
     line. Points: gamesim's blend, 9 to 10 + 0.59 to 0.61 x chainteams' plain regression + 0.31
     to 0.32 x the available players' predicted points per 240 predicted minutes (refitted on
     the fold's fit seasons; the regression is out of season there). On the appeared roster the
     players' term knows who appeared; on the earlier-games roster it is computed in each draw
     from the players available in that draw. Rebounds, assists, threes: least squares on the
     available players' expected total per 240 minutes, the opponents' expected total of the
     same stat, and chainteams' regression for both teams (fit seasons). Each total's range is
     the 1,000 quantiles of its fit-season residuals; the eight totals of a game (two teams, four
     stats) are tied by a Gaussian copula fitted on the fit seasons' residuals (points with
     threes +0.52, with assists +0.57 within a team; home points with away points +0.31, home
     rebounds with away points -0.35 on dev).
  3. Shares. Each team total is split among the available players by Dirichlet-multinomial
     shares: a player's weight is his drawn minutes x the ahead model's per-36 rate x simulate's
     minutes-surprise link x exp(his effect); the shares are Gamma(kappa x weight / sum of
     weights) variates normalised to 1 (a Dirichlet), and the total is dealt out by a multinomial
     draw. So the players' points add up to the team's points in every draw and teammates compete
     by construction; kappa (one per stat, fitted by MCMC) says how far a night's share strays
     from the weights (small kappa: much). Within a player, the shares of different stats are
     drawn independently given minutes and the team totals (B's copula, points with threes +0.56,
     is not carried; the combined totals scored here, points + rebounds (+ assists), have copula
     links of 0.02 to 0.12 only).
  The player effects (the hierarchical, partially pooled part).
     rate part: for each stat, a player's rate is the ahead model's x exp(cell + u + v):
       cell  a group effect for (career games before the game: under 10, 10 to 30, 31 to 100,
             101 and more) x (predicted-minutes tier: bench, rotation, starters), the cells drawn
             around 0 with a spread s_cell that is itself fitted (12 cells);
       u     the player's own lasting effect, drawn around his role's mean (role: the largest of
             his standardised predicted rebounds, assists and threes per 36: big, playmaker,
             shooter) with spread tau_u;
       v     the player's effect in one season, around 0 with spread tau_v.
       A player with few games has little data, so his u stays near his role's mean and his v
       near 0: he borrows from the players like him, and the spread of what is left to learn is
       his posterior's width, which is drawn (a thin player's range is wider).
     minutes part: the same structure for a shift in minutes (against the prediction scaled to
       the team's real minutes).
  Fitted on sufficient statistics. Row-level NUTS (one row per player-game, 109,000 rows) ran
  over 15 minutes for 600 iterations of one stat without finishing, so the likelihood is written
  on sums per (player, season, cell): about 4,200 to 5,300 sums per stat. Given the effects, a sum
  of a player's counts is taken as negative binomial with the mean and variance of a sum of
  simulate's per-game negative binomials (mean = sum of expected counts x exp(effect); variance =
  mean + sum over games of alpha x expected count squared x exp(2 effect)); alpha is simulate's
  per-tier spread, fixed, not refitted. Minutes: the mean miss of a player-season-cell is normal
  with standard error from the per-tier sd of one game's miss (fixed: about 6.4, 6.2, 5.2). The
  share concentration kappa is fitted on the team-games of the fit seasons (one row per
  team-game, the real counts given the real minutes, weights at the effects' posterior means).
  Priors (weakly informative, on the log-rate scale): role means Normal(0, 0.2), spreads
  Half-normal(0.2), s_cell Half-normal(0.1), log kappa Normal(4, 2) kept between 0 and 10 (see
  dm_model for why it is bounded); minutes on the minutes scale
  (Normal(0, 2), Half-normal(2)). NUTS: 4 chains x (1,500 warmup + 1,500 draws), target
  acceptance 0.95, seed 42 (kappa: 4 x (500 + 500)). ADVI: 10,000 Adam steps at 0.02, 1,000 draws
  from the fitted guide.

A held-season game sees only what was known before it. The fit is made once, on the fit
seasons. For a held-season game each player's effect has a prior from that fit (his u posterior,
normal, plus a new season's v with spread tau_v; a player not in the fit gets his role's mean
and tau_u), and it is then updated by every one of HIS held-season games before this game's
tip-off (the same likelihood, game by game, on a grid of 241 values: exact for this one number
given the hyperparameters, which are held at their posterior means). Nothing from the game itself
or later games enters. Cost: seconds; no refit through the season. What it does not do: re-learn
the hyperparameters (spreads, cell effects, kappa) during the held season, or carry their
uncertainty: a forecast has the spread of the player's own effect only, so it is not a full
posterior predictive.

Versions drawn (all on both rosters; same random numbers across versions on a roster):
  A        version A of nbaprops.simulate (the ahead model's ranges). On the appeared roster its
           draws equal gamesim's A draw for draw (same blocks and seeds).
  S        the yardstick: A's minutes draws scaled per draw so each team's available players sum
           to 240, counts drawn given the scaled minutes with the same random numbers as A.
  P        S plus the player effects (minutes and rates from the posterior), counts bottom up
           (negative binomial given minutes, simulate's alpha): what the effects alone add.
  BB       the box-score model: P's minutes, the team totals, the shares (NUTS posterior).
  BB fast  BB with the ADVI posterior in place of NUTS.
Yardsticks read from saved files on the same rows: gamesim's A, B, G (appeared roster), the
chain with the hazard rule (both rosters, 2024-25 only).

Scores (held season; quantiles by simulate.summarise's rule; inside 10-90 by
chainplayers.score_rows' inclusive rule except the margin, which uses possjoint.cover80_signed's
signed rule, copied here as cover80_signed so this module needs no torch):
  single stats and pts+reb, pts+reb+ast: mean miss of the median, mean miss of the mean, pinball
  over 19 quantiles, inside 10-90, mean width 10-90; the same split by career games before the
  game (fewer than 10, 10 to 30, more than 30); team coherence: each team's sum of its players'
  points against the team's points, team minutes, the game total and margin from the players'
  sums; a what-if (teammates of a regular out); joint outcomes as a short check (fixed marks,
  chainjoint.fixed_mark_events; correlations with misses clipped at 4 sd).
Outputs in --tidy-dir: boxbayes_<fold>_fit.json, boxbayes_<fold>_players.parquet (fit), and
boxbayes_<fold>[_s<seed>]_{scores,few,teams,joint,fixed,widths,whatif,yardsticks}.csv,
_rows.parquet, _notes.json (run).

Expected for 2024-25 (written 2026-12-06 after the dev look on 2023-24, before any main run;
catalog L2 has the dev numbers): appeared roster, BB 0.2% to 0.6% better than S on points
(pinball 0.5% to 1%), level within 0.5% on the other stats, S about 1% better than A on points
and 4% to 5% on minutes; earlier-games roster, A, S and BB within 0.5% of each other on the four
stats and S and BB 1% to 2.5% worse than A on minutes; team points from the players' sums BB
9.3 to 9.7, S 9.8 to 10.3, A 11 to 14; fewer than 10 career games, BB 0% to 2% better than S
(appeared), level (earlier); NUTS level with ADVI within 0.2%.

Observed, 2024-25 (catalog L2 has the full tables; numbers after the review of 2026-12-06,
which bounded the concentration's prior and banded the availability chance by the latest earlier
prediction). Mean miss of the median on points:
  earlier-games roster (the only one usable before a game): A 4.467, S 4.488, BB 4.470, BB fast
    4.470, the chain (hazard rule) 4.636; minutes A 4.697, BB 4.820 (2.6% behind A); rebounds
    and assists 0.2% to 0.4% behind A. So BB is level with A on points and behind on minutes.
  appeared roster: A 4.470, S 4.390, P 4.401, BB 4.359 (0.7% ahead of S, 2.5% ahead of A). This
    roster knows who played: the rescaling gain is all from that (S on the drawn roster is
    behind A), and it sits where an unusual number of players appeared.
  Team points from the players' sums: BB 9.18 (earlier) and 9.10 (appeared) against A's 11.4
  and 14.1, with 81% to 82% inside 10-90; this is the team forecast's own score, dealt out.
  Fewer than 10 career games (621 rows): BB 3.8% ahead of S on the appeared roster; 1.3% on the
  earlier-games roster with a bootstrap interval of -3.3% to +0.6%, and nothing on dev.
  ADVI level with NUTS within 0.2%. The player effects alone (P) add nothing; what BB adds is
  the team totals and shares.

Outside availability chance (2026-12-11): `run --avail-file F --avail-col C --tag T` replaces
the earlier-games roster's counted chance with column C of F (nbaprops.injhist's
injhist_avail_<fold>.parquet), joined on (espn_game_id, side, pid): a player can sit on both
teams' rosters after a trade, so the side counts, and the keys must be unique. The chance is
clipped to [0.001, 0.999]; members with no match keep the counted chance (both counts in
_notes.json). Everything else is unchanged: same rows, same random numbers (so a row with a
very low chance can be left with no draw; injavail scores only the rows every run has). Outputs
are named boxbayes_<fold>_ia_<T>_* and carry every row's quantiles (_q.parquet); `--tag` alone
keeps the counted chance (`--tag default`, the baseline). Without these options `run` writes
exactly what it wrote before. `injavail --fold F` scores the tagged runs side by side
(boxbayes_injavail_<fold>.csv, _splits.csv, _teams.csv, _notes.json).
  Expectation (written 2026-12-11 before any run): On 2024-25, earlier-games roster, version
  BB: points mean miss moves from 4.470 toward the appeared roster's 4.359 by about a quarter of
  the gap with the day-ahead report (about 4.44), a third with the evening-before report (about
  4.43), and most of it near tip (about 4.38); history-only trees about 4.46. Minutes mean miss
  from 4.820 to about 4.75, 4.72 and 4.50. The gain sits in games where a 20+ minute teammate is
  expected out, and the teammates' points bias there moves toward zero; second nights of
  back-to-backs gain nothing from the day-ahead report. Team points from the players' sums
  barely change (the team forecast does not see the report). Ranges stay honest (inside 10-90
  within 2 points of the default).
  Observed (2026-12-11; dev looked at first, then main scored once with nothing chosen on it;
  boxbayes_injavail_<fold>*.csv): the join matches every roster row both ways on both folds;
  `--avail-col current` reproduces the default earlier-games scores exactly (same chance to the
  last digit, every output equal). On 2024-25, BB, points mean miss 4.470: history-only trees
  4.475, day-ahead 4.457, evening before 4.444, near tip 4.416 (appeared 4.359): 12%, 23% and
  49% of the gap, about half what was expected. Minutes 4.820: 4.844, 4.817, 4.808, 4.810, not
  the expected 4.75 to 4.50 (appeared 4.479). By tier the minutes gain below 28 predicted
  minutes is undone by the 28-and-over tier (4.18 to 4.34 day-ahead, 4.73 near tip): with fewer
  players drawn, the 240 minutes go to the regulars too. Dev (2023-24) is weaker: points 4.400,
  4.409, 4.410, 4.406, 4.386 (appeared 4.319). Where the day-ahead report turns out a 20+
  minute teammate with a counted chance of 0.5 or more (2,008 rows), BB points mean miss 4.830
  to 4.690 and the teammates' bias (actual - mean) goes from +1.25 to -0.33 points and from
  +2.55 to -0.58 minutes: it overshoots, partly because players new to the roster (drawn as A,
  outside the 240) play 6.8 minutes a side in those team-games against 1.9 elsewhere. The
  broader "teammate expected out" split (any 20+ minute teammate under 0.2) is mostly long
  absences the counted chance already had. Second nights of back-to-backs: points 4.574 to
  4.552 day-ahead, history-only 4.560 (most of it is history, not the report). Team points from
  the players' sums: 9.18 to 9.16, 9.16, 9.11. Inside 10-90 within 2 points of the default
  everywhere (minutes 85.8% to 84.0% near tip). Fixed-mark joint log loss 0.3866 to 0.3856,
  0.3851, 0.3837.

Repeats: every draw of `run` uses numpy Generators seeded by [seed, block start, stream]; the
main run was made twice at seed 42 in review and every output was identical. The fit uses fixed
PRNG keys from --seed (4 chains in parallel on CPU devices, float64); a refit of both folds in
review gave the same effects and diagnostics to the last digit. A second MCMC seed (43) agrees
on the effects, and on the share concentrations now that the prior is bounded (rebounds 572
against 576 on dev; unbounded, one chain ran off to 4 x 10^13, a numerical failure and not a
weakly identified parameter: catalog L1, Review). A second scoring seed (43) moves single-stat
mean misses by 0.32% or less."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special
from scipy import stats as sst

from nbaprops import chainjoint as cj
from nbaprops import chainplayers as cp
from nbaprops import chainsubs as cs
from nbaprops import chainteams as ct
from nbaprops import gamesim as gs
from nbaprops import simulate as sm
from nbaprops.ingamemodel import cdf_at
from nbaprops.statmodel import STATS

SEED = 42
DRAWS = 2000
BLOCK = gs.BLOCK  # games per drawing block (30), as gamesim, so version A repeats gamesim's A
FOLDS = {
    "main": ((2021, 2022, 2023, 2024), 2025),  # fit 2020-21 to 2023-24, score 2024-25
    "dev": ((2021, 2022, 2023), 2024),  # fit 2020-21 to 2022-23, score 2023-24
}
CHANNELS = ["minutes", *STATS]
SERIES = ["minutes", *STATS, "pts+reb", "pts+reb+ast"]
QUANTILES = ct.QUANTILES
MEDIAN = cp.MEDIAN
TEAM_MINUTES = 240.0
EXP_EDGES = np.array([10, 31, 101])  # career games before the game: <10, 10-30, 31-100, 101+
N_EXP = len(EXP_EDGES) + 1
N_TIER = len(sm.TIER_CUTS) + 1
N_CELLS = N_EXP * N_TIER  # (experience band, predicted-minutes tier) cells
FEW_SPLITS = (
    ("fewer than 10 career games", 0, 10),
    ("10 to 30", 10, 31),
    ("more than 30", 31, 10**6),
)
ROLES = ("big", "playmaker", "shooter")
ROLE_STATS = ("reb", "ast", "fg3m")  # role = the largest of these per-36 rates, standardised
RATE_MIN_MINUTES = 1.0  # rows with fewer minutes carry no rate information
THETA_GRID = np.linspace(-1.2, 1.2, 241)  # log rate multiplier
DELTA_GRID = np.linspace(-15.0, 15.0, 241)  # minutes shift
TEAM_GRID = gs.TEAM_GRID
MIN_FIVE = 5  # at least five available a side on the earlier-games roster (as chainsubs)
NUTS_WARMUP = 1500
NUTS_SAMPLES = 1500
NUTS_CHAINS = 4
KAPPA_LOG_PRIOR = (4.0, 2.0)  # log share concentration: Normal(4, 2) ...
KAPPA_LOG_RANGE = (0.0, 10.0)  # ... kept between 0 and 10 (concentration 1 to 22,026)
TARGET_ACCEPT = 0.95  # smaller steps than numpyro's 0.8: fewer divergences in the funnels
DM_WARMUP = DM_SAMPLES = 500  # the share concentration is one number per stat
SVI_STEPS = 10000
SVI_LR = 0.02
VERSIONS = ("A", "S", "P", "BB", "BB fast")
VERSION_NAMES = {
    "A": "A: ahead model, simulate version A draws",
    "S": "S: A with team minutes scaled to 240 per draw (yardstick)",
    "P": "P: S plus the player effects (MCMC posterior), counts bottom up",
    "BB": "BB: the box-score model (P minutes, team totals split by shares; MCMC)",
    "BB fast": "BB fast: BB with the fast approximation (ADVI) in place of MCMC",
}
ROSTERS = ("earlier", "appeared")
BIG = np.int64(4 * 10**9)  # key = player code * BIG + seconds
ROSTER_NAMES = {"earlier": "earlier-games roster", "appeared": "appeared roster"}
Z_CLIP = 4.0


def prefix(fold: str) -> str:
    return f"boxbayes_{fold}"


# --------------------------------------------------------------------------- data


def secs(x) -> np.ndarray:
    """Seconds since 1970 of tip-off times (any unit, any time zone)."""
    return pd.DatetimeIndex(pd.Series(x)).as_unit("s").asi8


class Career:
    """Games played (box score, minutes over 0, any game type, from 2018-19 on) before a
    moment, per player: the "few games" measure and the experience band."""

    def __init__(self, tidy: Path, held: int):
        cols = ["espn_game_id", "espn_player_id", "minutes", "did_not_play"]
        b = pd.read_parquet(tidy / "box_scores.parquet", columns=cols)
        g = pd.read_parquet(tidy / "games.parquet", columns=["espn_game_id", "tip_utc", "season"])
        g = g[g.season <= held].drop(columns="season")  # nothing after the held season is kept
        b = b.astype({"espn_game_id": str, "espn_player_id": str})
        g = g.astype({"espn_game_id": str})
        b = b[(b.minutes.fillna(0) > 0) & ~b.did_not_play.fillna(False).astype(bool)]
        b = b.merge(g, on="espn_game_id")
        self.pindex = pd.Index(pd.unique(b.espn_player_id))
        code = self.pindex.get_indexer(b.espn_player_id).astype(np.int64)
        key = np.sort(code * BIG + secs(b.tip_utc))
        self.key = key
        self.first = np.searchsorted(key, np.arange(len(self.pindex), dtype=np.int64) * BIG)

    def before(self, pid, tip) -> np.ndarray:
        c = self.pindex.get_indexer(pd.Index(pid).astype(str))
        cc = np.maximum(c, 0).astype(np.int64)
        j = np.searchsorted(self.key, cc * BIG + secs(tip), side="left")
        return np.where(c >= 0, j - self.first[cc], 0)


def exp_band(career: np.ndarray) -> np.ndarray:
    return np.searchsorted(EXP_EDGES, career, side="right")


def cell_of(career, pred_minutes) -> np.ndarray:
    return exp_band(np.asarray(career)) * N_TIER + sm.tier_of(np.asarray(pred_minutes, float))


@dataclass
class RoleScale:
    mean: np.ndarray
    sd: np.ndarray

    def z(self, df: pd.DataFrame) -> np.ndarray:
        x = np.log(df[[f"pred_rate36_{s}" for s in ROLE_STATS]].to_numpy(float).clip(0) + 0.5)
        return (x - self.mean) / self.sd

    def role(self, df: pd.DataFrame) -> np.ndarray:
        return self.z(df).argmax(axis=1)


def role_scale(fit_rows: pd.DataFrame) -> RoleScale:
    x = np.log(fit_rows[[f"pred_rate36_{s}" for s in ROLE_STATS]].to_numpy(float).clip(0) + 0.5)
    return RoleScale(x.mean(axis=0), x.std(axis=0))


def load_rows(tidy: Path, held: int) -> pd.DataFrame:
    """Walk-forward ahead rows (tuned file) to the held season, with career games before the
    game, experience band, tier, cell, the team's actual minutes and the prediction scaled
    to them (minutes model), and the Eastern date."""
    wf = gs.load_rows(tidy)
    wf = wf[wf.season <= held].copy()
    wf["pid"] = wf.espn_player_id
    wf["date"] = wf.tip_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    wf["career"] = Career(tidy, held).before(wf.pid, wf.tip_utc)
    wf["pred_minutes"] = wf.pred_minutes.clip(lower=0.0)
    wf["tier"] = sm.tier_of(wf.pred_minutes.to_numpy(float))
    wf["cell"] = cell_of(wf.career, wf.pred_minutes)
    key = [wf.espn_game_id, wf.team]
    wf["team_min"] = wf.groupby(key).minutes.transform("sum")
    wf["team_pred"] = wf.groupby(key).pred_minutes.transform("sum")
    wf["pm_scaled"] = wf.pred_minutes * wf.team_min / wf.team_pred.clip(lower=1.0)
    return wf.sort_values(["tip_utc", "espn_game_id", "pid"], kind="stable").reset_index(drop=True)


def expected_counts(rows: pd.DataFrame, params: sm.Params, j: int, minutes=None) -> np.ndarray:
    """Expected count of stat j given minutes: the ahead model's per-36 rate times minutes,
    with simulate's minutes-surprise link (short nights are cold nights)."""
    m = rows.minutes.to_numpy(float) if minutes is None else minutes
    pm = rows.pred_minutes.to_numpy(float)
    rate = rows[f"pred_rate36_{STATS[j]}"].to_numpy(float).clip(0)
    return rate * m / 36.0 * np.exp(params.beta[j] * sm.surprise(m, pm))


# --------------------------------------------------------------------------- the Bayesian models


def _np():
    """numpyro and jax, imported only when a fit runs (the bayes dependency group)."""
    os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={NUTS_CHAINS}")
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    jax.config.update("jax_enable_x64", True)
    return jax, jnp, numpyro, dist


def rate_model(Y, E, Q, alpha, cell, pidx, psidx, prole, n_p, n_ps):
    """One stat, on sufficient statistics (see the docstring, "the rate part"): Y the count
    summed over a player-season's games in one cell, E the ahead model's expected count given
    the real minutes summed alike, Q the sums of squared expected counts by tier. Given the
    effect, the sum is negative binomial with the mean and variance of a sum of simulate's
    per-game negative binomials (alpha fixed at simulate's per-tier spread). Non-centred: each
    effect is a standard normal times its spread, which NUTS samples well."""
    jax, jnp, numpyro, dist = _np()
    mu_role = numpyro.sample("mu_role", dist.Normal(0.0, 0.2).expand([len(ROLES)]))
    s_cell = numpyro.sample("s_cell", dist.HalfNormal(0.1))
    z_cell = numpyro.sample("z_cell", dist.Normal(0.0, 1.0).expand([N_CELLS]))
    tau_u = numpyro.sample("tau_u", dist.HalfNormal(0.2))
    tau_v = numpyro.sample("tau_v", dist.HalfNormal(0.2))
    zu = numpyro.sample("zu", dist.Normal(0.0, 1.0).expand([n_p]))
    zv = numpyro.sample("zv", dist.Normal(0.0, 1.0).expand([n_ps]))
    lm = s_cell * z_cell[cell] + mu_role[prole[pidx]] + tau_u * zu[pidx] + tau_v * zv[psidx]
    conc = E**2 / (Q @ alpha)
    numpyro.sample("y", dist.NegativeBinomial2(E * jnp.exp(lm), conc), obs=Y)


def minutes_model(rbar, se, cell, pidx, psidx, prole, n_p, n_ps):
    """Minutes, on sufficient statistics: the mean miss (minutes less the prediction scaled
    to the team's real minutes) over a player-season's games in one cell, normal around the
    player's shift with standard error from the per-tier spread of a single game's miss."""
    jax, jnp, numpyro, dist = _np()
    mu_role = numpyro.sample("mu_role", dist.Normal(0.0, 2.0).expand([len(ROLES)]))
    s_cell = numpyro.sample("s_cell", dist.HalfNormal(2.0))
    z_cell = numpyro.sample("z_cell", dist.Normal(0.0, 1.0).expand([N_CELLS]))
    tau_u = numpyro.sample("tau_u", dist.HalfNormal(2.0))
    tau_v = numpyro.sample("tau_v", dist.HalfNormal(2.0))
    zu = numpyro.sample("zu", dist.Normal(0.0, 1.0).expand([n_p]))
    zv = numpyro.sample("zv", dist.Normal(0.0, 1.0).expand([n_ps]))
    loc = s_cell * z_cell[cell] + mu_role[prole[pidx]] + tau_u * zu[pidx] + tau_v * zv[psidx]
    numpyro.sample("r", dist.Normal(loc, se), obs=rbar)


def dm_model(y, w, total):
    """Dirichlet-multinomial shares of a team's count: one concentration per stat. Its log
    has a Normal(4, 2) prior kept between 0 and 10 (review, 2026-12-06). Unbounded, one chain
    of four at MCMC seed 43 left for 4 x 10^13 and stayed: out there the differences of
    log-gamma values below lose their digits in float64, so the likelihood is noise and the
    chain cannot find its way back. Between the bounds the arithmetic is sound; the posterior
    (about 70 to 580, sd 1% to 10%) sits far inside them."""
    jax, jnp, numpyro, dist = _np()
    log_kappa = numpyro.sample(
        "log_kappa",
        dist.TruncatedNormal(*KAPPA_LOG_PRIOR, low=KAPPA_LOG_RANGE[0], high=KAPPA_LOG_RANGE[1]),
    )
    k = jnp.exp(log_kappa)
    on = w > 0
    a = jnp.where(on, k * w, 1.0)
    gl = jax.scipy.special.gammaln
    part = jnp.where(on, gl(y + a) - gl(a), 0.0)
    numpyro.factor("dm", (gl(k) - gl(total + k) + part.sum(axis=1)).sum())


@dataclass
class FitData:
    """Arrays for one model (sufficient statistics), its players and their roles."""

    kwargs: dict
    players: pd.Index
    prole: np.ndarray
    n_rows: int  # player-games behind the sums
    n_games: np.ndarray  # games behind each sum
    sigma: np.ndarray | None = None  # minutes: per-tier sd of one game's miss


def player_index(rows: pd.DataFrame, rs: RoleScale):
    """Codes of players and player-seasons, and each player's role (largest standardised
    rebounds, assists or threes rate, averaged over his fit rows)."""
    pidx, players = pd.factorize(rows.pid)
    psidx, _ = pd.factorize(rows.pid + "|" + rows.season.astype(str))
    z = rs.z(rows)
    zp = np.zeros((len(players), len(ROLE_STATS)))
    np.add.at(zp, pidx, z)
    return pidx, psidx, pd.Index(players), zp.argmax(axis=1)


def aggregate(r: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """Sums per (player, season, cell): the sufficient statistics."""
    return r.groupby(["pid", "season", "cell"], sort=True).agg(**cols).reset_index()


def rate_data(fit_rows: pd.DataFrame, params: sm.Params, j: int, rs: RoleScale) -> FitData:
    r = fit_rows[fit_rows.minutes >= RATE_MIN_MINUTES].reset_index(drop=True)
    e = np.clip(expected_counts(r, params, j), 1e-3, None)
    r = r.assign(
        e=e,
        y=r[STATS[j]].to_numpy(float),
        **{f"q{t}": np.where(r.tier.to_numpy() == t, e**2, 0.0) for t in range(N_TIER)},
    )
    a = aggregate(
        r,
        {
            "Y": ("y", "sum"),
            "E": ("e", "sum"),
            "n": ("y", "size"),
            **{f"q{t}": (f"q{t}", "sum") for t in range(N_TIER)},
        },
    )
    _, _, players, prole = player_index(r, rs)
    pidx = players.get_indexer(a.pid)
    psidx, _ = pd.factorize(a.pid + "|" + a.season.astype(str))
    kw = {
        "Y": a.Y.to_numpy(float),
        "E": a.E.to_numpy(float),
        "Q": a[[f"q{t}" for t in range(N_TIER)]].to_numpy(float),
        "alpha": params.alpha[:, j].astype(float),
        "cell": a.cell.to_numpy(),
        "pidx": pidx,
        "psidx": psidx,
        "prole": prole,
        "n_p": len(players),
        "n_ps": int(psidx.max()) + 1,
    }
    return FitData(kw, players, prole, len(r), a.n.to_numpy())


def minute_sigma(fit_rows: pd.DataFrame) -> np.ndarray:
    """sd of one game's minutes miss (against the prediction scaled to the team's real
    minutes) per predicted-minutes tier, fit rows."""
    res = (fit_rows.minutes - fit_rows.pm_scaled).to_numpy(float)
    t = fit_rows.tier.to_numpy()
    return np.array([res[t == k].std() for k in range(N_TIER)])


def minutes_data(fit_rows: pd.DataFrame, rs: RoleScale) -> FitData:
    r = fit_rows.reset_index(drop=True)
    sig = minute_sigma(r)
    r = r.assign(res=(r.minutes - r.pm_scaled).to_numpy(float), v=sig[r.tier.to_numpy()] ** 2)
    a = aggregate(r, {"S": ("res", "sum"), "V": ("v", "sum"), "n": ("res", "size")})
    _, _, players, prole = player_index(r, rs)
    pidx = players.get_indexer(a.pid)
    psidx, _ = pd.factorize(a.pid + "|" + a.season.astype(str))
    kw = {
        "rbar": (a.S / a.n).to_numpy(float),
        "se": (np.sqrt(a.V) / a.n).to_numpy(float),
        "cell": a.cell.to_numpy(),
        "pidx": pidx,
        "psidx": psidx,
        "prole": prole,
        "n_p": len(players),
        "n_ps": int(psidx.max()) + 1,
    }
    return FitData(kw, players, prole, len(r), a.n.to_numpy(), sig)


def run_nuts(model, kw: dict, seed: int, warmup: int, samples: int, chains: int):
    jax, jnp, numpyro, dist = _np()
    from numpyro.diagnostics import summary
    from numpyro.infer import MCMC, NUTS

    numpyro.set_host_device_count(chains)
    t0 = time.time()
    mc = MCMC(
        NUTS(model, target_accept_prob=TARGET_ACCEPT),
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method="parallel",
        progress_bar=False,
    )
    mc.run(
        jax.random.PRNGKey(seed),
        extra_fields=("diverging", "num_steps"),
        **{k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in kw.items()},
    )
    grouped = jax.block_until_ready(mc.get_samples(group_by_chain=True))
    secs = time.time() - t0
    sm_ = summary(grouped)
    rhat = max(float(np.nanmax(v["r_hat"])) for v in sm_.values())
    ess = min(float(np.nanmin(v["n_eff"])) for v in sm_.values())
    ex = mc.get_extra_fields(group_by_chain=True)
    diag = {
        "seconds": round(secs, 1),
        "chains": chains,
        "warmup": warmup,
        "samples": samples,
        "divergences": int(np.asarray(ex["diverging"]).sum()),
        "largest R-hat (all parameters)": round(rhat, 4),
        "smallest effective sample size (all parameters)": round(ess, 1),
        "mean leapfrog steps": round(float(np.asarray(ex["num_steps"]).mean()), 1),
        "hyper R-hat": {
            k: np.round(np.atleast_1d(sm_[k]["r_hat"]), 4).tolist()
            for k in sm_
            if k in ("mu_role", "s_cell", "tau_u", "tau_v", "alpha", "sigma", "nu", "log_kappa")
        },
        "hyper ESS": {
            k: np.round(np.atleast_1d(sm_[k]["n_eff"]), 1).tolist()
            for k in sm_
            if k in ("mu_role", "s_cell", "tau_u", "tau_v", "alpha", "sigma", "nu", "log_kappa")
        },
    }
    flat = {k: np.asarray(v).reshape(-1, *np.asarray(v).shape[2:]) for k, v in grouped.items()}
    return flat, diag


def run_svi(model, kw: dict, seed: int, steps: int = SVI_STEPS, n_draws: int = 1000):
    """The fast approximation: ADVI with a mean-field normal guide (numpyro AutoNormal),
    then draws from the fitted guide."""
    jax, jnp, numpyro, dist = _np()
    from numpyro.infer import SVI, Predictive, Trace_ELBO
    from numpyro.infer.autoguide import AutoNormal

    t0 = time.time()
    args = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
    guide = AutoNormal(model)
    svi = SVI(model, guide, numpyro.optim.Adam(SVI_LR), Trace_ELBO())
    res = svi.run(jax.random.PRNGKey(seed), steps, progress_bar=False, **args)
    jax.block_until_ready(res.params)
    pred = Predictive(guide, params=res.params, num_samples=n_draws)
    draws = pred(jax.random.PRNGKey(seed + 1), **args)
    flat = {k: np.asarray(v) for k, v in draws.items()}
    losses = np.asarray(res.losses)
    diag = {
        "seconds": round(time.time() - t0, 1),
        "steps": steps,
        "final loss (mean of last 200 steps)": float(losses[-200:].mean()),
        "loss change over the last 1000 steps": float(
            losses[-200:].mean() - losses[-1200:-1000].mean()
        ),
    }
    return flat, diag


@dataclass
class Posterior:
    """What the scoring needs from one fit (NUTS or ADVI) of one channel: posterior means of
    the hyperparameters (and their sds, reported), each fit player's effect u (mean, sd)."""

    hyper: dict  # name -> mean (list) ; name + " sd" -> sd
    players: pd.DataFrame  # pid, role, u_mean, u_sd, n_rows

    def cell_effect(self) -> np.ndarray:
        return np.asarray(self.hyper["cell"], float)


def summarise_draws(flat: dict, fd: FitData) -> Posterior:
    hyper = {}
    for k in ("mu_role", "s_cell", "tau_u", "tau_v"):
        if k in flat:
            v = np.asarray(flat[k], float)
            hyper[k] = np.atleast_1d(v.mean(axis=0)).tolist()
            hyper[k + " sd"] = np.atleast_1d(v.std(axis=0)).tolist()
    cell = np.asarray(flat["s_cell"])[:, None] * np.asarray(flat["z_cell"])
    hyper["cell"] = cell.mean(axis=0).tolist()
    hyper["cell sd"] = cell.std(axis=0).tolist()
    u = np.asarray(flat["mu_role"])[:, fd.prole] + np.asarray(flat["tau_u"])[:, None] * np.asarray(
        flat["zu"]
    )
    n_rows = np.bincount(fd.kwargs["pidx"], weights=fd.n_games, minlength=len(fd.players))
    players = pd.DataFrame(
        {
            "pid": fd.players.astype(str),
            "role": fd.prole,
            "u_mean": u.mean(axis=0),
            "u_sd": u.std(axis=0),
            "n_rows": n_rows,
        }
    )
    return Posterior(hyper, players)


def dm_data(fit_rows: pd.DataFrame, params: sm.Params, j: int, post: Posterior):
    """Per team-game of the fit rows: counts, weights (expected count given the real minutes
    times the player's effect at its posterior mean), the team total."""
    r = fit_rows.copy()
    e = np.clip(expected_counts(r, params, j), 0.0, None)
    u = post.players.set_index("pid").u_mean.reindex(r.pid).fillna(0.0).to_numpy()
    w = e * np.exp(post.cell_effect()[r.cell.to_numpy()] + u)
    w = np.where(r.minutes.to_numpy() > 0, np.maximum(w, 1e-4), 0.0)
    key, _ = pd.factorize(r.espn_game_id + "|" + r.team)
    slot = r.groupby(key).cumcount().to_numpy()
    n_tg, n_s = int(key.max()) + 1, int(slot.max()) + 1
    Y, W = np.zeros((n_tg, n_s)), np.zeros((n_tg, n_s))
    Y[key, slot], W[key, slot] = r[STATS[j]].to_numpy(float), w
    W = W / W.sum(axis=1, keepdims=True)
    return {"y": Y, "w": W, "total": Y.sum(axis=1)}


def fit_fold(
    tidy: Path,
    fold: str,
    seed: int = SEED,
    warmup: int = NUTS_WARMUP,
    samples: int = NUTS_SAMPLES,
    chains: int = NUTS_CHAINS,
    svi: bool = True,
    channels=tuple(CHANNELS),
) -> dict:
    """NUTS (and ADVI) for every channel on the fold's fit seasons; writes
    boxbayes_<fold>_fit.json and boxbayes_<fold>_players.parquet."""
    fit_seasons, held = FOLDS[fold]
    wf = load_rows(tidy, held)
    fit_rows = wf[wf.season.isin(fit_seasons)].reset_index(drop=True)
    params = sm.fit_params(fit_rows)
    rs = role_scale(fit_rows)
    out = {
        "fold": fold,
        "fit seasons": list(fit_seasons),
        "held season": held,
        "seed": seed,
        "role scale": {"mean": rs.mean.tolist(), "sd": rs.sd.tolist()},
        "fit rows": len(fit_rows),
        "channels": {},
    }
    players = []
    for ch in channels:
        if ch == "minutes":
            fd, model = minutes_data(fit_rows, rs), minutes_model
        else:
            fd, model = rate_data(fit_rows, params, STATS.index(ch), rs), rate_model
        fixed = (
            {"sigma": fd.sigma.tolist()}
            if ch == "minutes"
            else {"alpha": params.alpha[:, STATS.index(ch)].tolist()}
        )
        res = {
            "player-games": fd.n_rows,
            "sums (player, season, cell)": len(fd.n_games),
            "players": len(fd.players),
            "player-seasons": fd.kwargs["n_ps"],
            "fixed": fixed,
        }
        flat, diag = run_nuts(model, fd.kwargs, seed, warmup, samples, chains)
        post = summarise_draws(flat, fd)
        post.hyper.update(fixed)
        res["nuts"] = {"diagnostics": diag, "hyper": post.hyper}
        players.append(post.players.assign(channel=ch, method="nuts"))
        posts = {"nuts": post}
        print(
            f"{fold} {ch} NUTS {diag['seconds']} s, divergences {diag['divergences']}, "
            f"largest R-hat {diag['largest R-hat (all parameters)']}, smallest ESS "
            f"{diag['smallest effective sample size (all parameters)']}",
            flush=True,
        )
        del flat
        if svi:
            flat_s, diag_s = run_svi(model, fd.kwargs, seed)
            post_s = summarise_draws(flat_s, fd)
            post_s.hyper.update(fixed)
            res["fast"] = {"diagnostics": diag_s, "hyper": post_s.hyper}
            players.append(post_s.players.assign(channel=ch, method="fast"))
            posts["fast"] = post_s
            print(f"{fold} {ch} ADVI {diag_s['seconds']} s", flush=True)
        if ch != "minutes":
            j = STATS.index(ch)
            for meth, p in posts.items():
                dd = dm_data(fit_rows, params, j, p)
                if meth == "nuts":
                    fl, dg = run_nuts(dm_model, dd, seed, DM_WARMUP, DM_SAMPLES, chains)
                else:
                    fl, dg = run_svi(dm_model, dd, seed)
                k = np.exp(np.asarray(fl["log_kappa"], float))
                res[meth]["kappa"] = float(k.mean())
                res[meth]["kappa sd"] = float(k.std())
                res[meth]["kappa diagnostics"] = dg
                print(
                    f"{fold} {ch} shares ({meth}): concentration {k.mean():.1f}, {dg['seconds']} s",
                    flush=True,
                )
        out["channels"][ch] = res
    tag = prefix(fold) + ("" if seed == SEED else f"_fitseed{seed}")
    pd.concat(players, ignore_index=True).to_parquet(tidy / f"{tag}_players.parquet", index=False)
    (tidy / f"{tag}_fit.json").write_text(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------- in-season posterior


def nb_loglik_grid(y, e, alpha, cell_eff, grid) -> np.ndarray:
    """(n, G) log likelihood of counts y with mean e x exp(cell + theta) at every theta."""
    mu = np.clip(e[:, None] * np.exp(cell_eff[:, None] + grid[None, :]), 1e-9, None)
    r = 1.0 / alpha[:, None]
    return (
        special.gammaln(y[:, None] + r)
        - special.gammaln(r)
        - special.gammaln(y[:, None] + 1)
        + r * np.log(r / (r + mu))
        + y[:, None] * np.log(mu / (r + mu))
    )


def normal_loglik_grid(res, sigma, cell_eff, grid) -> np.ndarray:
    x = (res[:, None] - cell_eff[:, None] - grid[None, :]) / sigma[:, None]
    return -0.5 * x**2 - np.log(sigma[:, None])


@dataclass
class InSeason:
    """A channel's posterior over each player's held-season effect, at any date, from his
    earlier games of the held season only: prior (his fit posterior, or his role's) times the
    likelihood of every earlier held-season game, on a grid (exact for this one number)."""

    grid: np.ndarray
    keys: np.ndarray  # sorted player code * BIG + time
    cum: np.ndarray  # (n + 1, G) running sums of the log likelihood in that order
    pcode: pd.Index
    first: np.ndarray
    post: Posterior
    tau_v: float
    cell_eff: np.ndarray


def in_season(
    held_rows: pd.DataFrame, post: Posterior, channel: str, params: sm.Params, grid: np.ndarray
) -> InSeason:
    h = held_rows.copy()
    h["t"] = secs(h.tip_utc)
    pcode = pd.Index(pd.unique(h.pid))
    h["c"] = pcode.get_indexer(h.pid)
    h = h.sort_values(["c", "t"], kind="stable").reset_index(drop=True)
    cell_eff = post.cell_effect()
    ce = cell_eff[h.cell.to_numpy()]
    hy = post.hyper
    if channel == "minutes":
        ll = normal_loglik_grid(
            (h.minutes - h.pm_scaled).to_numpy(float),
            np.asarray(hy["sigma"])[h.tier.to_numpy()],
            ce,
            grid,
        )
    else:
        j = STATS.index(channel)
        e = np.clip(expected_counts(h, params, j), 1e-3, None)
        ll = nb_loglik_grid(
            h[channel].to_numpy(float), e, np.asarray(hy["alpha"])[h.tier.to_numpy()], ce, grid
        )
        ll[h.minutes.to_numpy() < RATE_MIN_MINUTES] = 0.0
    cum = np.vstack([np.zeros(len(grid)), np.cumsum(ll, axis=0)])
    keys = h.c.to_numpy().astype(np.int64) * BIG + h.t.to_numpy()
    first = np.searchsorted(h.c.to_numpy(), np.arange(len(pcode)))
    return InSeason(grid, keys, cum, pcode, first, post, float(hy["tau_v"][0]), cell_eff)


def prior_of(ins: InSeason, pid, role) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of a player's held-season effect before any held-season game: his fit
    posterior plus a new season's part (tau_v), or his role's prior if he was not fitted."""
    p = ins.post.players.set_index("pid")
    pid = pd.Index(pid).astype(str)
    m = p.u_mean.reindex(pid).to_numpy()
    s = p.u_sd.reindex(pid).to_numpy()
    hy = ins.post.hyper
    mu_role = np.asarray(hy["mu_role"])[np.asarray(role)]
    tau_u = hy["tau_u"][0]
    new = ~np.isfinite(m)
    m = np.where(new, mu_role, m)
    s = np.where(new, tau_u, s)
    return m, np.sqrt(s**2 + ins.tau_v**2)


def grid_posterior(ins: InSeason, pid, tip, role) -> np.ndarray:
    """(n, G) posterior over the effect at each (player, tip-off): earlier games only."""
    c = ins.pcode.get_indexer(pd.Index(pid).astype(str))
    t = secs(tip)
    known = c >= 0
    cc = np.maximum(c, 0)
    j = np.searchsorted(ins.keys, cc.astype(np.int64) * BIG + t, side="left")
    lo = ins.first[cc]
    ll = np.where(known[:, None], ins.cum[j] - ins.cum[lo], 0.0)
    m, s = prior_of(ins, pid, role)
    lp = -0.5 * ((ins.grid[None, :] - m[:, None]) / s[:, None]) ** 2 + ll
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def grid_draws(p: np.ndarray, grid: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Draws (n, N) from grid posteriors p (n, G) at uniforms u (n, N), spread evenly
    within a grid step."""
    cdf = np.cumsum(p, axis=1)
    cdf[:, -1] = 1.0
    step = grid[1] - grid[0]
    out = np.empty(u.shape)
    for i in range(len(p)):
        k = np.searchsorted(cdf[i], u[i], side="right")
        k = np.minimum(k, len(grid) - 1)
        lo = np.where(k > 0, cdf[i][np.maximum(k - 1, 0)], 0.0)
        frac = (u[i] - lo) / np.maximum(p[i][k], 1e-300)
        out[i] = grid[k] + (np.clip(frac, 0, 1) - 0.5) * step
    return out


# --------------------------------------------------------------------------- team totals


@dataclass
class TeamTotals:
    """Each team's total of each stat before the game (no line): points from gamesim's blend,
    rebounds, assists and threes from least squares on the players' expected totals per 240
    minutes (own and opponents') and chainteams' regression; ranges from fit-season
    residuals; a Gaussian copula ties the eight totals of a game."""

    coef: dict  # stat -> coefficients
    grid: dict  # stat -> (TEAM_GRID,) residual quantiles
    corr: np.ndarray  # (8, 8): home pts, reb, ast, fg3m, then away
    pts_fit: gs.TeamFit


def team_frame(rows: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per team-game of `games` (positions g): players' expected totals per 240 predicted
    minutes for each stat (s240_<stat>; points is gamesim's pp240) and real totals."""
    r = gs.attach_games(rows, games)
    agg = {"pm": ("pred_minutes", "sum")}
    for s in STATS:
        agg[f"p_{s}"] = (f"pred_{s}", "sum")
        agg[f"y_{s}"] = (s, "sum")
    t = r.groupby(["g", "side"]).agg(**agg).reset_index()
    for s in STATS:
        t[f"s240_{s}"] = t[f"p_{s}"] * 240.0 / t.pm.clip(lower=1.0)
    return t


def team_design(s: str, own: np.ndarray, opp: np.ndarray, reg_own, reg_opp) -> np.ndarray:
    return np.column_stack([np.ones(len(own)), own, opp, reg_own, reg_opp])


def fit_team_totals(tidy: Path, wf: pd.DataFrame, fit_seasons, held) -> tuple:
    games, tp = gs.team_inputs(tidy, wf, tuple(fit_seasons), held)
    pfit = gs.fit_team(tp, fit_seasons)
    tf = team_frame(wf[wf.season.isin(fit_seasons)], games)
    reg = np.stack([games.reg_home.to_numpy(), games.reg_away.to_numpy()], axis=1)
    tf["reg"] = reg[tf.g, tf.side]
    tf["reg_opp"] = reg[tf.g, 1 - tf.side]
    tf = tf[np.isfinite(tf.reg) & np.isfinite(tf.reg_opp)]
    opp = tf.set_index(["g", "side"])
    coef, grid, resid = {}, {}, {}
    tp = tp.assign(point=gs.team_point(pfit, tp))
    for s in STATS:
        if s == "pts":
            grid[s] = pfit.resid_grid
            m = tp.season.isin(fit_seasons)
            resid[s] = pd.Series(
                (tp.score - tp.point)[m].to_numpy(),
                index=pd.MultiIndex.from_arrays([tp.g[m], tp.side[m]]),
            )
            continue
        o = opp[f"s240_{s}"].reindex(list(zip(tf.g, 1 - tf.side, strict=True))).to_numpy()
        x = team_design(s, tf[f"s240_{s}"].to_numpy(), o, tf.reg.to_numpy(), tf.reg_opp.to_numpy())
        y = tf[f"y_{s}"].to_numpy(float)
        ok = np.isfinite(x).all(axis=1)
        b = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
        rr = y[ok] - x[ok] @ b
        coef[s] = b
        grid[s] = np.quantile(rr, (np.arange(TEAM_GRID) + 0.5) / TEAM_GRID)
        resid[s] = pd.Series(rr, index=pd.MultiIndex.from_arrays([tf.g[ok], tf.side[ok]]))
    # copula: normal scores of each total's residual (mid-rank), per game, home and away
    z = {}
    for s in STATS:
        srt = np.sort(resid[s].to_numpy())
        u = np.searchsorted(srt, resid[s], "left") + np.searchsorted(srt, resid[s], "right")
        z[s] = pd.Series(
            special.ndtri(np.clip(u / 2.0 / len(srt), 1e-4, 1 - 1e-4)), index=resid[s].index
        )
    zz = pd.DataFrame(z).dropna()
    h = zz.xs(0, level=1)
    a = zz.xs(1, level=1)
    both = h.add_suffix("_h").join(a.add_suffix("_a"), how="inner")
    c = np.corrcoef(both.to_numpy(), rowvar=False)
    k = len(STATS)
    sym = c.copy()  # home and away blocks made alike (the order of the two sides is arbitrary)
    blk = (c[:k, :k] + c[k:, k:]) / 2
    cross = (c[:k, k:] + c[k:, :k].T) / 2
    cross = (cross + cross.T) / 2
    sym[:k, :k], sym[k:, k:], sym[:k, k:], sym[k:, :k] = blk, blk, cross, cross.T
    sym = gs.nearest_corr(sym)[0]
    return games, tp, TeamTotals(coef, grid, sym, pfit)


def team_points_point(tt: TeamTotals, reg, pp240) -> np.ndarray:
    return tt.pts_fit.coef[0] + tt.pts_fit.coef[1] * reg + tt.pts_fit.coef[2] * pp240


# --------------------------------------------------------------------------- rosters


@dataclass
class Roster:
    """Every player a held game may use, padded (G, 2, S): predicted minutes, rates, chance
    of being available, the scored row (index into held rows, -1 if none), effect draws'
    inputs (pid, role, cell). Slots in order of predicted minutes (highest first)."""

    name: str
    pm: np.ndarray  # (G, 2, S)
    rate: np.ndarray  # (G, 2, S, 4)
    avail: np.ndarray  # (G, 2, S) chance
    valid: np.ndarray  # (G, 2, S)
    scored: np.ndarray  # (G, 2, S) held-row index or -1
    tier: np.ndarray
    cell: np.ndarray
    members: pd.DataFrame  # one row per member: g, side, slot, pid, role, tip_utc, row
    off_roster: np.ndarray  # held rows not on the roster (drawn as A, unscaled)


def to_roster(name: str, mem: pd.DataFrame, n_games: int, held_rows: pd.DataFrame) -> Roster:
    mem = mem.sort_values(
        ["g", "side", "pred_minutes", "pid"], ascending=[True, True, False, True], kind="stable"
    ).reset_index(drop=True)
    mem["slot"] = mem.groupby(["g", "side"]).cumcount()
    n_s = int(mem.slot.max()) + 1
    shp = (n_games, 2, n_s)
    g, s, sl = mem.g.to_numpy(), mem.side.to_numpy(), mem.slot.to_numpy()
    pm, avail, tier, cell = np.zeros(shp), np.zeros(shp), np.zeros(shp, int), np.zeros(shp, int)
    valid, scored = np.zeros(shp, bool), np.full(shp, -1)
    rate = np.zeros((*shp, len(STATS)))
    pm[g, s, sl] = mem.pred_minutes.to_numpy(float)
    rate[g, s, sl] = mem[[f"pred_rate36_{t}" for t in STATS]].to_numpy(float).clip(0)
    avail[g, s, sl] = mem.avail.to_numpy(float)
    valid[g, s, sl] = True
    scored[g, s, sl] = mem.row.to_numpy()
    tier[g, s, sl] = sm.tier_of(mem.pred_minutes.to_numpy(float))
    cell[g, s, sl] = mem.cell.to_numpy()
    on = set(mem.row[mem.row >= 0])
    off = np.array([i for i in range(len(held_rows)) if i not in on], int)
    return Roster(name, pm, rate, avail, valid, scored, tier, cell, mem, off)


def appeared_roster(held_rows: pd.DataFrame, n_games: int) -> Roster:
    m = held_rows.assign(avail=1.0, row=np.arange(len(held_rows)))
    return to_roster("appeared", m, n_games, held_rows)


def earlier_members(
    held_games: pd.DataFrame,
    games: pd.DataFrame,
    wf: pd.DataFrame,
    appear: np.ndarray,
    held_rows: pd.DataFrame,
    career: Career,
    rs: RoleScale,
) -> pd.DataFrame:
    """chainsubs' earlier-games roster (the team's players of its last five games and of its
    earlier games this season, each available with the counted chance for which of the last
    five he appeared in), with this game's prediction where he has a row, else his latest
    earlier one (rates too)."""
    w = wf.rename(columns={})
    r = cs.earlier_roster(held_games, games, w)
    r = r.merge(held_games[["espn_game_id", "date", "home_team", "away_team"]], on="espn_game_id")
    r["g"] = pd.Index(held_games.espn_game_id).get_indexer(r.espn_game_id)
    pos = pd.Series(np.arange(len(held_rows)), index=held_rows.espn_game_id + "|" + held_rows.pid)
    r["row"] = pos.reindex(r.espn_game_id + "|" + r.pid).fillna(-1).astype(int).to_numpy()
    rate_cols = [f"pred_rate36_{s}" for s in STATS]
    cur = held_rows.set_index(held_rows.espn_game_id + "|" + held_rows.pid)
    last = wf[["pid", "tip_utc", "pred_minutes", *rate_cols]].rename(
        columns={"pred_minutes": "last_pm", **{c: "last_" + c for c in rate_cols}}
    )
    tip = held_games.set_index("espn_game_id").date
    r["tip_utc"] = (
        held_rows.groupby("espn_game_id").tip_utc.first().reindex(r.espn_game_id).to_numpy()
    )
    miss = r.tip_utc.isna()
    if miss.any():  # no held row in that game (cannot happen for scored games): use the date
        r.loc[miss, "tip_utc"] = pd.to_datetime(
            tip.reindex(r.espn_game_id[miss]).to_numpy()
        ).tz_localize("UTC")
    r = pd.merge_asof(
        r.sort_values("tip_utc"),
        last.sort_values("tip_utc"),
        on="tip_utc",
        by="pid",
        allow_exact_matches=False,
    )
    key = r.espn_game_id + "|" + r.pid
    has = r.row.to_numpy() >= 0
    for c in rate_cols:
        r[c] = np.where(has, cur[c].reindex(key).to_numpy(), r["last_" + c].to_numpy())
    r["pred_minutes"] = np.where(has, cur.pred_minutes.reindex(key).to_numpy(), r.pred_minutes)
    r = r[np.isfinite(r[rate_cols]).all(axis=1)].copy()
    r["band_pm"] = band_minutes(r, games, wf)
    r["avail"] = appear[r.bits.to_numpy(), pm_band(r.band_pm.to_numpy(float))]
    r["career"] = career.before(r.pid, r.tip_utc)
    r["cell"] = cell_of(r.career, r.pred_minutes)
    r["role"] = rs.role(r)
    return r


APPEAR_PM_EDGES = np.array([10.0, 20.0, 28.0])  # predicted-minutes bands of the appearance chance


def band_minutes(r: pd.DataFrame, games: pd.DataFrame, wf: pd.DataFrame) -> np.ndarray:
    """The predicted minutes that band a roster member's chance of appearing: his latest
    prediction from a game on an EARLIER date, for everyone (review, 2026-12-06). The roster's
    own pred_minutes is this game's prediction where he has a row, and a row exists only if he
    appeared, so banding by it told the chance a little about who played (those who appeared
    got 0.798 on average against 0.792 this way, 2024-25). A member with no earlier prediction
    keeps the roster's value. r: espn_game_id, pid, pred_minutes."""
    date = games.set_index("espn_game_id").date.reindex(r.espn_game_id).to_numpy()
    x = pd.DataFrame({"pid": r.pid.to_numpy(), "date": date, "i": np.arange(len(r))})
    last = wf[["pid", "date", "pred_minutes"]].rename(columns={"pred_minutes": "last"})
    x = pd.merge_asof(
        x.sort_values("date", kind="stable"),
        last.sort_values("date", kind="stable"),
        on="date",
        by="pid",
        allow_exact_matches=False,
    ).sort_values("i")
    return np.where(x["last"].notna(), x["last"], r.pred_minutes.to_numpy(float)).astype(float)


def pm_band(pm: np.ndarray) -> np.ndarray:
    return np.searchsorted(APPEAR_PM_EDGES, pm, side="right")


def appear_table(tr: pd.DataFrame) -> np.ndarray:
    """(32, bands) chance a roster player appears, by which of the team's last five games he
    appeared in (chainsubs' cells) AND his predicted minutes (design change after the dev
    look, see the docstring): each cell shrunk with chainsubs' 20 pseudo-counts toward its
    row of chainsubs.appear_table. Counted on earlier_roster rows of fit-season games, whose
    pred_minutes the caller sets to band_minutes (the latest earlier prediction)."""
    base = cs.appear_table(tr)
    bits, band = tr.bits.to_numpy(), pm_band(tr.pred_minutes.to_numpy(float))
    nb = len(APPEAR_PM_EDGES) + 1
    n = np.zeros((len(base), nb))
    a = np.zeros((len(base), nb))
    np.add.at(n, (bits, band), 1.0)
    np.add.at(a, (bits, band), tr.appeared.to_numpy(float))
    return (a + cs.PRIOR_APPEAR * base[:, None]) / (n + cs.PRIOR_APPEAR)


AVAIL_CLIP = (0.001, 0.999)  # an outside availability chance is kept inside this range
AVAIL_KEY = ["espn_game_id", "side", "pid"]


def load_avail(path: Path, col: str) -> pd.DataFrame:
    """An outside availability chance (e.g. injhist_avail_<fold>.parquet): espn_game_id, side,
    pid and the named column, renamed avail_new. Keys must be unique on (game, side, player):
    a player can sit on both teams' earlier-games rosters after a trade, so the side counts."""
    a = pd.read_parquet(path, columns=[*AVAIL_KEY, col])
    a = a.astype({"espn_game_id": str, "pid": str, "side": int}).rename(columns={col: "avail_new"})
    dup = int(a.duplicated(AVAIL_KEY).sum())
    if dup:
        raise ValueError(f"{path}: {dup} duplicate (espn_game_id, side, pid) keys")
    return a


def override_avail(mem: pd.DataFrame, src: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The earlier-games roster with its availability chance replaced by src.avail_new (joined
    on game, side and player; clipped to AVAIL_CLIP). Members with no match, or a missing value,
    keep the counted chance. Returns the roster (same rows, same order) and counts."""
    if mem.duplicated(AVAIL_KEY).any():
        raise ValueError("earlier-games roster has duplicate (espn_game_id, side, pid) keys")
    key = mem[AVAIL_KEY].astype({"espn_game_id": str, "pid": str, "side": int})
    j = key.merge(src, on=AVAIL_KEY, how="left", validate="one_to_one")
    raw = j.avail_new.to_numpy(float)
    hit = np.isfinite(raw)
    old = mem.avail.to_numpy(float)
    new = np.where(hit, np.clip(raw, *AVAIL_CLIP), old)
    out = mem.copy()
    out["avail_counted"] = old
    out["avail"] = new
    d = np.abs(raw[hit] - old[hit]) if hit.any() else np.zeros(1)
    clipped = (raw[hit] < AVAIL_CLIP[0]) | (raw[hit] > AVAIL_CLIP[1])
    notes = {
        "roster rows": len(mem),
        "matched": int(hit.sum()),
        "unmatched (kept the counted chance)": int((~hit).sum()),
        "source rows not on the roster": len(src) - int(hit.sum()),
        "clipped to [0.001, 0.999]": int(clipped.sum()),
        "largest |source - counted| on matched rows (before clipping)": float(d.max()),
        "mean |source - counted| on matched rows": float(d.mean()),
        "mean counted chance": float(old.mean()),
        "mean chance used": float(new.mean()),
    }  # fmt: skip
    return out, notes


# --------------------------------------------------------------------------- drawing


def counts_at_minutes(params: sm.Params, pm_ref, tier, rate, minutes: np.ndarray, z) -> np.ndarray:
    """simulate.draw's counts with the minutes given (whole numbers, 0..MAX_MINUTES) and the
    surprise read against pm_ref: the count is the smallest k with cdf(k) >= Phi(z), from a
    table of the cdf at every whole number of minutes, as gamesim.draw_given."""
    n, n_draws = minutes.shape
    u = special.ndtr(z)
    mvals = np.arange(sm.MAX_MINUTES + 1, dtype=float)
    mi = minutes.astype(int)
    counts = np.empty((n, len(STATS), n_draws), dtype=np.int32)
    for j, stat in enumerate(STATS):
        km = gs.K_MAX[stat]
        s = sm.surprise(mvals[None, :], pm_ref[:, None])
        mu = rate[:, j][:, None] * mvals[None, :] / 36 * np.exp(params.beta[j] * s)
        for a in range(0, n, gs.ROW_CHUNK):
            sl = slice(a, min(n, a + gs.ROW_CHUNK))
            cdf = gs.nb_cdf_table(mu[sl], params.alpha[tier[sl], j][:, None], km)
            c = cdf[np.arange(sl.stop - sl.start)[:, None], mi[sl]]
            cnt = (u[sl, :, j][:, :, None] > c).sum(axis=2)
            over = cnt > km
            if over.any():
                ri, di = np.nonzero(over)
                m_ = minutes[sl][ri, di].astype(float)
                mu_ = (
                    rate[sl][ri, j]
                    * m_
                    / 36
                    * np.exp(params.beta[j] * sm.surprise(m_, pm_ref[sl][ri]))
                )
                r_, p_ = sm.nb_shape(mu_, params.alpha[tier[sl][ri], j])
                cnt[ri, di] = sst.nbinom.ppf(u[sl, :, j][ri, di], r_, p_)
            counts[sl, j, :] = cnt
    return counts


def scale_team(m: np.ndarray, team: np.ndarray, n_teams: int, total: float = TEAM_MINUTES):
    """Minutes (n, N) scaled per team and draw so each team's sum is `total`; whole numbers."""
    s = np.zeros((n_teams, m.shape[1]))
    np.add.at(s, team, m)
    f = total / np.maximum(s, 1e-9)
    return np.clip(np.rint(m * f[team]), 0, sm.MAX_MINUTES)


def dm_split(
    w: np.ndarray,
    total: np.ndarray,
    team: np.ndarray,
    slot: np.ndarray,
    kappa: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Split each team's total (teams, N) among its players (n, N) by Dirichlet-multinomial
    shares: Gamma(kappa x w / sum w) variates normalised to shares, then the total dealt out
    by sequential binomials over the team's players (a multinomial draw). A player with zero
    weight (not available, or no minutes) gets nothing. Returns counts and what was left
    unassigned (0 unless a team has a total and no player with weight)."""
    n_teams = total.shape[0]
    wsum = np.zeros((n_teams, w.shape[1]))
    np.add.at(wsum, team, w)
    shape = kappa * w / np.maximum(wsum[team], 1e-12)
    gam = rng.gamma(np.maximum(shape, 1e-12)) * (w > 0)
    gsum = np.zeros_like(wsum)
    np.add.at(gsum, team, gam)
    p = gam / np.maximum(gsum[team], 1e-300)
    rem = np.rint(total).astype(np.int64)
    prem = np.ones_like(wsum)
    counts = np.zeros(w.shape, np.int32)
    for i in np.lexsort((slot, team)):
        tm = team[i]
        q = np.clip(p[i] / np.maximum(prem[tm], 1e-12), 0.0, 1.0)
        q = np.where(gsum[tm] > 0, q, 0.0)
        y = rng.binomial(rem[tm], q)
        counts[i] = y
        rem[tm] -= y
        prem[tm] -= p[i]
    return counts, int(rem.sum())


@dataclass
class Model:
    """Everything a fold's drawing needs."""

    params: sm.Params
    tt: TeamTotals
    ins: dict  # method -> channel -> InSeason
    fit: dict  # the fit json
    kappa: dict  # method -> (4,)
    alpha: dict  # method -> (3, 4) negative binomial spread given minutes and effects


def draw_block(
    v: str,
    mdl: Model,
    ro: Roster,
    g0: int,
    g1: int,
    held_rows: pd.DataFrame,
    reg: np.ndarray,
    n_draws: int,
    seed: int,
    cache: dict,
) -> dict:
    """Draws of one block of games for version v on roster ro. Random numbers per block: the
    players' own [seed, first member] in simulate.draw's order (so A on the appeared roster is
    gamesim's A), availability [.., 4], effects [.., 5], counts [.., 2], team totals [.., 1],
    shares [.., 3]: every version on a roster shares them (common random numbers)."""
    mem = cache["mem"]
    sel = np.flatnonzero((mem.g.to_numpy() >= g0) & (mem.g.to_numpy() < g1))
    r0 = int(sel[0])
    b = mem.iloc[sel]
    n = len(b)
    gl, side, slot = b.g.to_numpy() - g0, b.side.to_numpy(), b.slot.to_numpy()
    gb = g1 - g0
    team = gl * 2 + side
    pm = b.pred_minutes.to_numpy(float)
    rate = b[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float).clip(0)
    tier = sm.tier_of(pm)
    if "noise" not in cache or cache["noise_r0"] != r0:
        u_min, e = gs.base_noise(n, n_draws, np.random.default_rng([seed, r0]))
        rng4 = np.random.default_rng([seed, r0, 4])
        av = rng4.random((n, n_draws)) < b.avail.to_numpy(float)[:, None]
        # at least five a side: the most likely missing players are made available
        for tm in np.unique(team):
            idx = np.flatnonzero(team == tm)
            short = av[idx].sum(axis=0) < MIN_FIVE
            if short.any():
                order = idx[np.argsort(-b.avail.to_numpy()[idx], kind="stable")]
                for d in np.flatnonzero(short):
                    k = 0
                    while av[idx, d].sum() < MIN_FIVE and k < len(order):
                        av[order[k], d] = True
                        k += 1
        cache.update(noise=(u_min, e, av), noise_r0=r0, eff={})
    u_min, e, av = cache["noise"]
    out = {"rows": sel, "avail": av}
    bins = np.searchsorted(mdl.params.bin_edges, pm, side="right")
    kk = np.minimum((u_min * sm.GRID).astype(int), sm.GRID - 1)
    if v == "A":
        m, c = gs.draw_given(mdl.params, pm, rate, u_min, e)
        out["minutes"], out["counts"] = np.where(av, m, 0), np.where(av[:, None], c, 0)
        return out
    pm_av = np.zeros(gb * 2)
    np.add.at(pm_av, team, pm * b.avail.to_numpy())  # expected available predicted minutes
    pm_ref = pm * TEAM_MINUTES / np.maximum(pm_av[team], 1.0)
    if v == "S":
        raw = (
            np.clip(
                np.rint(pm[:, None] + mdl.params.resid_grid[bins[:, None], kk]), 0, sm.MAX_MINUTES
            )
            * av
        )
        m = scale_team(raw, team, gb * 2)
        c = counts_at_minutes(mdl.params, pm_ref, tier, rate, m, e)
        out["minutes"], out["counts"] = m, np.where(av[:, None], c, 0)
        return out
    meth = "fast" if v == "BB fast" else "nuts"
    if meth not in cache["eff"]:
        rng5 = np.random.default_rng([seed, r0, 5])
        eff = {}
        for ch in CHANNELS:
            ins = mdl.ins[meth][ch]
            p = grid_posterior(ins, b.pid, b.tip_utc, b.role.to_numpy())
            d = grid_draws(p, ins.grid, rng5.random((n, n_draws)))
            eff[ch] = d + ins.cell_eff[b.cell.to_numpy()][:, None]
        cache["eff"][meth] = eff
    eff = cache["eff"][meth]
    raw = (
        np.clip(
            np.rint(pm[:, None] + eff["minutes"] + mdl.params.resid_grid[bins[:, None], kk]),
            0,
            sm.MAX_MINUTES,
        )
        * av
    )
    m = scale_team(raw, team, gb * 2)
    out["minutes"] = m
    s_ = sm.surprise(m, pm_ref[:, None])
    lam = np.stack(
        [
            rate[:, j][:, None] * m / 36 * np.exp(mdl.params.beta[j] * s_ + eff[st])
            for j, st in enumerate(STATS)
        ],
        axis=1,
    )  # fmt: skip  (n, 4, N)
    if v == "P":
        rng2 = np.random.default_rng([seed, r0, 2])
        a = mdl.alpha[meth][tier]  # (n, 4)
        shape = 1.0 / a[:, :, None]
        g_ = rng2.gamma(np.broadcast_to(shape, lam.shape), np.maximum(lam, 1e-12) / shape)
        out["counts"] = np.where(av[:, None], rng2.poisson(g_), 0).astype(np.int32)
        return out
    # BB: team totals, then shares
    rng1 = np.random.default_rng([seed, r0, 1])
    k = len(STATS)
    L = np.linalg.cholesky(mdl.tt.corr)
    zt = rng1.standard_normal((gb, n_draws, 2 * k)) @ L.T
    ut = special.ndtr(zt)
    totals = np.zeros((gb, 2, k, n_draws))
    avf = av.astype(float)
    pmsum = np.zeros((gb * 2, n_draws))
    np.add.at(pmsum, team, pm[:, None] * avf)
    for j, st in enumerate(STATS):
        ps = np.zeros((gb * 2, n_draws))
        np.add.at(ps, team, (rate[:, j] * pm / 36)[:, None] * avf)
        s240 = (ps * TEAM_MINUTES / np.maximum(pmsum, 1.0)).reshape(gb, 2, n_draws)
        for sd in (0, 1):
            if st == "pts":
                point = team_points_point(mdl.tt, reg[g0:g1, sd][:, None], s240[:, sd])
            else:
                x = mdl.tt.coef[st]
                point = (
                    x[0]
                    + x[1] * s240[:, sd]
                    + x[2] * s240[:, 1 - sd]
                    + x[3] * reg[g0:g1, sd][:, None]
                    + x[4] * reg[g0:g1, 1 - sd][:, None]
                )
            q = np.minimum((ut[:, :, sd * k + j] * TEAM_GRID).astype(int), TEAM_GRID - 1)
            totals[:, sd, j] = np.maximum(0.0, np.rint(point + mdl.tt.grid[st][q]))
    rng3 = np.random.default_rng([seed, r0, 3])
    counts = np.zeros((n, k, n_draws), np.int32)
    out["left"] = 0
    for j in range(k):
        counts[:, j], left = dm_split(
            lam[:, j] * av,
            totals[:, :, j].reshape(gb * 2, n_draws),
            team,
            slot,
            mdl.kappa[meth][j],
            rng3,
        )
        out["left"] += left
    out["counts"] = counts
    out["totals"] = totals
    return out


# --------------------------------------------------------------------------- setting up a fold


@dataclass
class Fold:
    name: str
    fit_seasons: tuple
    held: int
    games: pd.DataFrame  # the held season's games (chainteams': regular season, four periods)
    rows: pd.DataFrame  # the held season's walk-forward rows of those games (gamesim's order)
    reg: np.ndarray  # (G, 2) chainteams' plain regression points
    rosters: dict
    model: Model
    notes: dict


def build(tidy: Path, fold: str, rosters=ROSTERS, avail: pd.DataFrame | None = None) -> Fold:
    """Everything fitted on the fold's fit seasons (the MCMC fit read from its files), the
    held season's games, rows and rosters. avail (load_avail): an outside chance that replaces
    the earlier-games roster's counted one (override_avail)."""
    fit_seasons, held = FOLDS[fold]
    fitj = json.loads((tidy / f"{prefix(fold)}_fit.json").read_text())
    players = pd.read_parquet(tidy / f"{prefix(fold)}_players.parquet")
    wf = load_rows(tidy, held)
    fit_rows = wf[wf.season.isin(fit_seasons)].reset_index(drop=True)
    params = sm.fit_params(fit_rows)
    rs = RoleScale(np.asarray(fitj["role scale"]["mean"]), np.asarray(fitj["role scale"]["sd"]))
    wf["role"] = rs.role(wf)
    games, tp, tt = fit_team_totals(tidy, wf, fit_seasons, held)
    hg = games[games.season == held].reset_index(drop=True)
    held_all = wf[wf.season == held].reset_index(drop=True)
    rows = gs.attach_games(held_all, hg)
    for s in ("pts+reb", "pts+reb+ast"):
        rows[s] = sum(rows[p] for p in s.split("+"))
    rows["real_total"] = (hg.home_score + hg.away_score).to_numpy()[rows.g]
    top5 = None
    if fold == "main" and (tidy / "chain_hazard_whole_rows.parquet").exists():
        top5 = pd.read_parquet(
            tidy / "chain_hazard_whole_rows.parquet", columns=["espn_game_id", "pid", "top5"]
        )
        top5 = top5.astype({"espn_game_id": str, "pid": str})
        key = top5.set_index(top5.espn_game_id + "|" + top5.pid).top5
        rows["top5"] = key.reindex(rows.espn_game_id + "|" + rows.pid).fillna(False).to_numpy(bool)
    else:
        rows["top5"] = rows["rank"].to_numpy() < cj.TOP
    reg = np.stack([hg.reg_home.to_numpy(float), hg.reg_away.to_numpy(float)], axis=1)
    fit_reg = tp[tp.season.isin(fit_seasons)].reg
    n_missing_reg = int((~np.isfinite(reg)).sum())
    reg = np.where(np.isfinite(reg), reg, float(fit_reg.mean()))
    ins, kappa, alpha = {}, {}, {}
    for meth in ("nuts", "fast"):
        ins[meth] = {}
        for ch in CHANNELS:
            hy = fitj["channels"][ch][meth]["hyper"]
            pl = players[(players.channel == ch) & (players.method == meth)]
            post = Posterior(hy, pl.reset_index(drop=True))
            grid = DELTA_GRID if ch == "minutes" else THETA_GRID
            ins[meth][ch] = in_season(held_all, post, ch, params, grid)
        kappa[meth] = np.array([fitj["channels"][s][meth]["kappa"] for s in STATS])
        alpha[meth] = params.alpha
    model = Model(params, tt, ins, fitj, kappa, alpha)
    career = Career(tidy, held)
    ro = {}
    avail_notes = None
    if "appeared" in rosters:
        ro["appeared"] = appeared_roster(rows, len(hg))
    if "earlier" in rosters:
        wf2 = wf.assign(side=0)
        tr = games[games.season.isin(fit_seasons)].reset_index(drop=True)
        er = cs.earlier_roster(tr, games, wf2)
        appear = appear_table(er.assign(pred_minutes=band_minutes(er, games, wf2)))
        mem = earlier_members(hg, games, wf2, appear, rows, career, rs)
        if avail is not None:
            mem, avail_notes = override_avail(mem, avail)
        ro["earlier"] = to_roster("earlier", mem, len(hg), rows)
    notes = {
        "fold": fold,
        "fit seasons": list(fit_seasons),
        "held season": held,
        "held games": len(hg),
        "held rows": len(rows),
        "held games with no regression point (fit mean used)": n_missing_reg,
        "team blend (intercept, regression, players per 240)": np.round(
            tt.pts_fit.coef, 3
        ).tolist(),
        "team totals, other stats (1, own per 240, opponents' per 240, own regression, "
        "opponents' regression)": {s: np.round(c, 3).tolist() for s, c in tt.coef.items()},
        "team totals copula (home pts, reb, ast, fg3m with away)": np.round(
            tt.corr[:4, 4:], 3
        ).tolist(),
        "team totals copula within a team": np.round(tt.corr[:4, :4], 3).tolist(),
        "DM concentration (nuts)": np.round(kappa["nuts"], 2).tolist(),
        "DM concentration (fast)": np.round(kappa["fast"], 2).tolist(),
    }
    for k, r in ro.items():
        notes[f"{ROSTER_NAMES[k]}: players a side"] = round(float(r.valid.sum(axis=2).mean()), 2)
        notes[f"{ROSTER_NAMES[k]}: expected available a side"] = round(
            float(r.avail.sum(axis=2).mean()), 2
        )
        notes[f"{ROSTER_NAMES[k]}: held rows off the roster (drawn as A)"] = len(r.off_roster)
    if avail_notes is not None:
        notes["earlier-games roster: outside availability chance"] = avail_notes
    return Fold(fold, fit_seasons, held, hg, rows, reg, ro, model, notes)


# --------------------------------------------------------------------------- drawing a roster


def masked_quantiles(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """19 quantiles per row over the masked draws, simulate.summarise's rule (inverted cdf);
    nan for a row with no draw."""
    xs = np.where(mask, x, np.inf).astype(float)
    xs.sort(axis=1)
    n = mask.sum(axis=1)
    idx = np.ceil(QUANTILES[None, :] * n[:, None]).astype(int) - 1  # numpy's inverted_cdf
    idx = np.clip(idx, 0, np.maximum(n - 1, 0)[:, None])
    q = np.take_along_axis(xs, idx, axis=1)
    q[n == 0] = np.nan
    return q


def masked_mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = mask.sum(axis=1)
    return np.where(n > 0, np.where(mask, x, 0).sum(axis=1) / np.maximum(n, 1), np.nan)


@dataclass
class Acc:
    """Per version: quantiles and means of every held row, the top-five rows' points draws,
    team sums and game draws."""

    q: dict
    mean: dict
    n: np.ndarray
    top_pts: np.ndarray  # (n_top, N) int16
    top_mask: np.ndarray
    team_pts: np.ndarray  # (G, 2, N) float32 sum of players' points
    team_min: np.ndarray  # (G, 2, N)
    theta_sd: dict  # channel -> (n_rows,) sd of the effect draws (P, BB)


def new_acc(n_rows: int, n_top: int, n_games: int, n_draws: int) -> Acc:
    return Acc(
        {s: np.full((n_rows, len(QUANTILES)), np.nan) for s in SERIES},
        {s: np.full(n_rows, np.nan) for s in SERIES},
        np.zeros(n_rows, int),
        np.zeros((n_top, n_draws), np.int16),
        np.zeros((n_top, n_draws), bool),
        np.zeros((n_games, 2, n_draws), np.float32),
        np.zeros((n_games, 2, n_draws), np.float32),
        {c: np.full(n_rows, np.nan) for c in CHANNELS},
    )


def series_of(minutes, counts, s: str):
    if s == "minutes":
        return minutes
    return sum(counts[:, STATS.index(p)] for p in s.split("+"))


def run_roster(fd: Fold, rname: str, versions, n_draws: int, seed: int) -> dict:
    ro = fd.rosters[rname]
    rows = fd.rows
    mem = ro.members
    top_rows = np.flatnonzero(rows.top5.to_numpy())
    top_pos = np.full(len(rows), -1)
    top_pos[top_rows] = np.arange(len(top_rows))
    acc = {v: new_acc(len(rows), len(top_rows), len(fd.games), n_draws) for v in versions}
    t0 = time.time()
    left = {v: 0 for v in versions}
    for g0 in range(0, len(fd.games), BLOCK):
        g1 = min(len(fd.games), g0 + BLOCK)
        cache = {"mem": mem}
        for v in versions:
            d = draw_block(v, fd.model, ro, g0, g1, rows, fd.reg, n_draws, seed, cache)
            left[v] += d.get("left", 0)
            sel = d["rows"]
            b = mem.iloc[sel]
            av = d["avail"]
            team = (b.g.to_numpy() - g0) * 2 + b.side.to_numpy()
            a = acc[v]
            tp = np.zeros(((g1 - g0) * 2, n_draws))
            np.add.at(tp, team, d["counts"][:, 0].astype(float))
            a.team_pts[g0:g1] = tp.reshape(g1 - g0, 2, n_draws)
            tmn = np.zeros(((g1 - g0) * 2, n_draws))
            np.add.at(tmn, team, d["minutes"].astype(float))
            a.team_min[g0:g1] = tmn.reshape(g1 - g0, 2, n_draws)
            hr = b.row.to_numpy()
            sc = np.flatnonzero(hr >= 0)
            ri = hr[sc]
            mk = av[sc]
            for s in SERIES:
                x = series_of(d["minutes"][sc], d["counts"][sc], s)
                a.q[s][ri] = masked_quantiles(x, mk)
                a.mean[s][ri] = masked_mean(x, mk)
            a.n[ri] = mk.sum(axis=1)
            tp_i = top_pos[ri]
            ok = tp_i >= 0
            a.top_pts[tp_i[ok]] = d["counts"][sc[ok], 0]
            a.top_mask[tp_i[ok]] = mk[ok]
            if "eff" in cache and v in ("P", "BB", "BB fast"):
                meth = "fast" if v == "BB fast" else "nuts"
                for ch in CHANNELS:
                    a.theta_sd[ch][ri] = cache["eff"][meth][ch][sc].std(axis=1)
    # held rows not on the roster: version A's own draws, unscaled, always available
    off = ro.off_roster
    if len(off):
        r = rows.iloc[off]
        pm = r.pred_minutes.to_numpy(float)
        rate = r[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float).clip(0)
        u_min, e = gs.base_noise(len(off), n_draws, np.random.default_rng([seed, 10**7]))
        m, c = gs.draw_given(fd.model.params, pm, rate, u_min, e)
        ones = np.ones(m.shape, bool)
        for v in versions:
            a = acc[v]
            for s in SERIES:
                x = series_of(m, c, s)
                a.q[s][off] = masked_quantiles(x, ones)
                a.mean[s][off] = masked_mean(x, ones)
            a.n[off] = n_draws
            tp_i = top_pos[off]
            ok = tp_i >= 0
            a.top_pts[tp_i[ok]] = c[ok, 0]
            a.top_mask[tp_i[ok]] = True
    return {"acc": acc, "seconds": round(time.time() - t0, 1), "left in DM split": left}


# --------------------------------------------------------------------------- scoring


def cover80_signed(actual, quantiles, seed: int = SEED) -> float:
    """possjoint.cover80_signed, copied so this module needs no torch: share inside the
    10%-90% range with a randomised position, for a whole number that can be negative."""
    y = np.asarray(actual, float)
    below, above = cdf_at(quantiles, y - 0.5), cdf_at(quantiles, y + 0.5)
    pos = below + np.random.default_rng(seed).uniform(size=len(y)) * (above - below)
    return float(((pos >= 0.1) & (pos < 0.9)).mean())


SCORE_COLS = ["mean miss, median point", "mean miss, mean point", "pinball", "inside 10-90"]


def single_scores(rows: pd.DataFrame, acc: Acc, tag: dict, mask=None) -> list[dict]:
    out = []
    for s in SERIES:
        q, mn = acc.q[s], acc.mean[s]
        ok = np.isfinite(q).all(axis=1) & (np.ones(len(q), bool) if mask is None else mask)
        y = rows[s].to_numpy(float)
        r = cp.score_rows(q[ok, MEDIAN], q[ok], y[ok], mn[ok])
        out.append(
            {
                **tag,
                "series": s,
                "rows": int(ok.sum()),
                **{k: r[k] for k in SCORE_COLS},
                "mean width 10-90": float((q[ok, 17] - q[ok, 1]).mean()),
            }
        )
    return out


def team_scores(fd: Fold, acc: Acc, tag: dict) -> list[dict]:
    g = fd.games
    rows = fd.rows
    real_min = np.zeros((len(g), 2))
    np.add.at(real_min, (rows.g.to_numpy(), rows.side.to_numpy()), rows.minutes.to_numpy(float))
    # games where a side has no held rows (the All-Star game, 211-186 in 2023-24) are left out
    has = np.zeros((len(g), 2), int)
    np.add.at(has, (rows.g.to_numpy(), rows.side.to_numpy()), 1)
    keep = (has > 0).all(axis=1)
    g = g[keep]
    real_min = real_min[keep]
    tp = acc.team_pts[keep].astype(float)
    tmin = acc.team_min[keep]
    y = {
        "team points (sum of players)": (
            np.concatenate([tp[:, 0], tp[:, 1]]),
            np.concatenate([g.home_score, g.away_score]),
        ),
        "team minutes (sum of players)": (
            np.concatenate([tmin[:, 0], tmin[:, 1]]),
            np.concatenate([real_min[:, 0], real_min[:, 1]]),
        ),
        "game total (sum of players)": (tp[:, 0] + tp[:, 1], (g.home_score + g.away_score)),
        "margin (sum of players)": (tp[:, 0] - tp[:, 1], (g.home_score - g.away_score)),
    }
    out = []
    for k, (x, yy) in y.items():
        yy = np.asarray(yy, float)
        q = np.quantile(x, QUANTILES, axis=1, method="inverted_cdf").T
        r = cp.score_rows(q[:, MEDIAN], q, yy, x.mean(axis=1))
        row = {
            **tag,
            "what": k,
            "rows": len(yy),
            **{c: r[c] for c in SCORE_COLS},
            "sd across draws, mean": float(x.std(axis=1).mean()),
        }
        if k.startswith("margin"):
            row["inside 10-90"] = cover80_signed(yy, q)
            row["inside rule"] = "signed (possjoint.cover80_signed)"
            p = np.clip((x > 0).mean(axis=1), 1e-3, 1 - 1e-3)
            w = (yy > 0).astype(float)
            row["win log loss"] = float(-(w * np.log(p) + (1 - w) * np.log(1 - p)).mean())
        else:
            row["inside rule"] = "inclusive (chainplayers.score_rows)"
        out.append(row)
    return out


def clipped_corr(xa, xb, ma, mb, ya, yb):
    """Mean simulated correlation of two series over draws where both are present, and the
    real correlation of the results standardised by each row's draws, clipped at +-4 sd."""
    m = ma & mb
    sim = cj.masked_corr(xa.astype(float), xb.astype(float), m)
    za, zb = [], []
    for x, mk, y in ((xa, ma, ya), (xb, mb, yb)):
        mean, sd, _ = cj.masked_moments(x.astype(float), mk)
        z = (y - mean) / np.where(sd > 0, sd, np.nan)
        za.append(np.clip(z, -Z_CLIP, Z_CLIP)) if not len(za) else zb.append(
            np.clip(z, -Z_CLIP, Z_CLIP)
        )
    za, zb = za[0], zb[0]
    ok = np.isfinite(sim) & np.isfinite(za) & np.isfinite(zb)
    return float(np.nanmean(sim[ok])), float(np.corrcoef(za[ok], zb[ok])[0, 1]), int(ok.sum())


def joint_scores(fd: Fold, acc: Acc, tag: dict) -> tuple[list[dict], pd.DataFrame]:
    rows = fd.rows
    top = rows[rows.top5].reset_index(drop=True)
    gtot = acc.team_pts[:, 0].astype(float) + acc.team_pts[:, 1]
    fx = cj.fixed_mark_events(top, acc.top_pts.astype(float), acc.top_mask, gtot)
    fx = fx.assign(**tag)
    out = []
    g = top.g.to_numpy()
    T = gtot[g]
    y = top.pts.to_numpy(float)
    sim, real, n = clipped_corr(
        acc.top_pts, T, acc.top_mask, np.ones(T.shape, bool), y, top.real_total.to_numpy(float)
    )
    out.append(
        {
            **tag,
            "what": "player's points with the game total (top five)",
            "pairs": n,
            "simulated correlation": sim,
            "real correlation, misses clipped at 4 sd": real,
        }
    )
    i, j = cj.pairs_of(top)
    sim, real, n = clipped_corr(
        acc.top_pts[i], acc.top_pts[j], acc.top_mask[i], acc.top_mask[j], y[i], y[j]
    )
    out.append(
        {
            **tag,
            "what": "two teammates' points (top five)",
            "pairs": n,
            "simulated correlation": sim,
            "real correlation, misses clipped at 4 sd": real,
        }
    )
    return out, fx


def regulars_out(fd: Fold) -> pd.DataFrame:
    """Team-games of the held season where a regular (in four or more of the team's last five
    games) who is among the team's three highest predicted minutes on the earlier-games roster
    did not appear. One row per such team-game: g, side, the player."""
    mem = fd.rosters["earlier"].members
    bits = mem.bits.to_numpy()
    pop = np.array([bin(int(x)).count("1") for x in bits])
    m = mem.assign(regular=pop >= 4)
    m["rk"] = m.groupby(["g", "side"]).pred_minutes.rank(ascending=False, method="first")
    out = m[(m.rk <= 3) & m.regular & (m.row < 0)]
    return out[["g", "side", "pid", "pred_minutes"]]


def whatif_scores(fd: Fold, accs: dict, out_games: pd.DataFrame) -> list[dict]:
    """Teammates of a regular who is out: do the forecasts move toward what happened?"""
    rows = fd.rows
    key = set(zip(out_games.g, out_games.side, strict=True))
    tm = np.array([(g, s) in key for g, s in zip(rows.g, rows.side, strict=True)])
    res = []
    for (rname, v), a in accs.items():
        for s in ("minutes", "pts", "reb", "ast"):
            y = rows[s].to_numpy(float)
            for nm, msk in (("teammates of a regular who is out", tm), ("other rows", ~tm)):
                q, mn = a.q[s], a.mean[s]
                ok = msk & np.isfinite(q).all(axis=1)
                res.append(
                    {
                        "roster": ROSTER_NAMES[rname],
                        "version": v,
                        "series": s,
                        "rows": nm,
                        "n": int(ok.sum()),
                        "mean forecast": float(mn[ok].mean()),
                        "mean result": float(y[ok].mean()),
                        "bias (forecast - result)": float((mn[ok] - y[ok]).mean()),
                        "mean miss, median point": float(np.abs(q[ok, MEDIAN] - y[ok]).mean()),
                        "pinball": ct.pinball(y[ok], q[ok]),
                    }
                )
    return res


def yardsticks(tidy: Path, fold: str) -> pd.DataFrame:
    """Saved scores on the same rows: gamesim's A, B, G (and stored simulate A), and for
    2024-25 the chain (hazard rule, Steve's pre-game choice)."""
    out = []
    f = tidy / ("gamesim_scores.csv" if fold == "main" else "gamesim_dev_scores.csv")
    if f.exists():
        g = pd.read_csv(f)
        for _, r in g.iterrows():
            out.append(
                {
                    "roster": "appeared roster",
                    "version": f"gamesim {r.version}",
                    "series": r.series,
                    "rows": r.rows,
                    **{c: r.get(c, np.nan) for c in SCORE_COLS},
                }
            )
    f = tidy / "chain_hazard_whole_scores.csv"
    if fold == "main" and f.exists():
        c = pd.read_csv(f)
        c = c[(c.split == "all") & c.method.str.startswith("whole chain")]
        for _, r in c.iterrows():
            ro = "earlier-games roster" if "earlier" in r.method else "appeared roster"
            out.append(
                {
                    "roster": ro,
                    "version": f"chain, hazard rule ({r.method})",
                    "series": r.series,
                    "rows": r.rows,
                    **{k: r.get(k, np.nan) for k in SCORE_COLS},
                }
            )
    return pd.DataFrame(out)


def run(
    tidy: Path,
    fold: str,
    seed: int = SEED,
    n_draws: int = DRAWS,
    versions=VERSIONS,
    rosters=ROSTERS,
    avail: pd.DataFrame | None = None,
    keep_q: bool = False,
) -> dict:
    """Draw and score the held season. avail: an outside availability chance for the
    earlier-games roster (load_avail); keep_q: also return every row's 19 quantiles, mean and
    number of draws for each roster, version and series (res["q"], for injavail_tables)."""
    t0 = time.time()
    fd = build(tidy, fold, rosters if "earlier" in rosters else (*rosters, "earlier"), avail)
    fd.notes["build seconds"] = round(time.time() - t0, 1)
    rows = fd.rows
    few = {
        nm: (rows.career.to_numpy() >= lo) & (rows.career.to_numpy() < hi)
        for nm, lo, hi in FEW_SPLITS
    }
    singles, fewt, teams, joint, fixed, widths = [], [], [], [], [], []
    accs = {}
    for rname in rosters:
        res = run_roster(fd, rname, versions, n_draws, seed)
        fd.notes[f"{ROSTER_NAMES[rname]}: draw and summary seconds"] = res["seconds"]
        fd.notes[f"{ROSTER_NAMES[rname]}: counts left unassigned by the share split"] = res[
            "left in DM split"
        ]
        for v, a in res["acc"].items():
            tag = {"roster": ROSTER_NAMES[rname], "version": v}
            singles += single_scores(rows, a, tag)
            for nm, msk in few.items():
                fewt += [
                    {**r, "career games before the game": nm}
                    for r in single_scores(rows, a, tag, msk)
                ]
            teams += team_scores(fd, a, tag)
            jt, fx = joint_scores(fd, a, tag)
            joint += jt
            fixed.append(fx)
            for nm, msk in few.items():
                widths.append(
                    {
                        **tag,
                        "career games before the game": nm,
                        "rows": int(msk.sum()),
                        **{
                            f"sd of the {c} effect draws": float(np.nanmean(a.theta_sd[c][msk]))
                            for c in CHANNELS
                        },
                    }
                )
            accs[(rname, v)] = a
    out_games = regulars_out(fd)
    fd.notes["team-games with a top-three regular out"] = len(
        out_games.drop_duplicates(["g", "side"])
    )
    whatif = whatif_scores(fd, accs, out_games)
    rows_out = rows[
        ["espn_game_id", "espn_player_id", "team", "side", "rank", "career", "pred_minutes", "top5"]
    ].copy()
    for (rname, v), a in accs.items():
        for s in ("minutes", "pts", "pts+reb+ast"):
            for i, c in ((1, "q10"), (MEDIAN, "median"), (17, "q90")):
                rows_out[f"{rname}|{v}|{s}|{c}"] = a.q[s][:, i]
            rows_out[f"{rname}|{v}|{s}|mean"] = a.mean[s]
    fd.notes["total seconds"] = round(time.time() - t0, 1)
    extra = {}
    if keep_q:
        cols = {c: rows[c].to_numpy() for c in Q_ID_COLS}
        for s in SERIES:
            cols[f"actual|{s}"] = rows[s].to_numpy(float)
        for (rname, v), a in accs.items():
            for s in SERIES:
                for i in range(len(QUANTILES)):
                    cols[f"{rname}|{v}|{s}|q{i:02d}"] = a.q[s][:, i].astype(np.float32)
                cols[f"{rname}|{v}|{s}|mean"] = a.mean[s]
            cols[f"{rname}|{v}|n"] = a.n
        extra["q"] = pd.DataFrame(cols)
    return {
        **extra,
        "scores": pd.DataFrame(singles),
        "few": pd.DataFrame(fewt),
        "teams": pd.DataFrame(teams),
        "joint": pd.DataFrame(joint),
        "fixed": pd.concat(fixed, ignore_index=True),
        "widths": pd.DataFrame(widths),
        "whatif": pd.DataFrame(whatif),
        "yardsticks": yardsticks(tidy, fold),
        "rows": rows_out,
        "notes": fd.notes,
    }


def run_name(fold: str, seed: int, tag: str | None = None) -> str:
    """Output name stem: boxbayes_<fold>[_s<seed>][_ia_<tag>] (ia: an availability run)."""
    return prefix(fold) + ("" if seed == SEED else f"_s{seed}") + (f"_ia_{tag}" if tag else "")


def write(res: dict, tidy: Path, fold: str, seed: int, tag: str | None = None) -> None:
    name = run_name(fold, seed, tag)
    for k in ("scores", "few", "teams", "joint", "fixed", "widths", "whatif", "yardsticks"):
        res[k].to_csv(tidy / f"{name}_{k}.csv", index=False)
    res["rows"].to_parquet(tidy / f"{name}_rows.parquet", index=False)
    if "q" in res:
        res["q"].to_parquet(tidy / f"{name}_q.parquet", index=False)
    (tidy / f"{name}_notes.json").write_text(json.dumps(res["notes"], indent=1, default=str))


def report(res: dict) -> None:
    fmt = "{:.4f}".format
    for k, v in res["notes"].items():
        print(f"{k}: {v}")
    cols = ["roster", "version", "series", "rows", *SCORE_COLS, "mean width 10-90"]
    print("\nsingle stats and combined totals")
    print(res["scores"][cols].to_string(index=False, float_format=fmt))
    print("\nyardsticks (saved files, same rows)")
    if len(res["yardsticks"]):
        print(res["yardsticks"].to_string(index=False, float_format=fmt))
    print("\nfew games")
    f = res["few"]
    print(
        f[
            ["roster", "version", "career games before the game", "series", "rows", *SCORE_COLS]
        ].to_string(index=False, float_format=fmt)
    )
    print("\nteams")
    print(res["teams"].to_string(index=False, float_format=fmt))
    print("\ncorrelations")
    print(res["joint"].to_string(index=False, float_format=fmt))
    fx = res["fixed"]
    print("\nfixed marks, all 15 pooled")
    print(
        fx[fx["player mark"].isna()]
        .drop(columns=["player mark", "total mark"])
        .to_string(index=False, float_format=fmt)
    )
    print("\nwhat-if: teammates of a regular who is out")
    w = res["whatif"]
    print(w.to_string(index=False, float_format=fmt))
    print("\neffect widths by career games")
    print(res["widths"].to_string(index=False, float_format=fmt))


# --------------------------------------------------------------------------- availability runs

Q_ID_COLS = ["espn_game_id", "espn_player_id", "pid", "team", "side", "g", "pred_minutes", "tier"]
INJ_TAGS = ("default", "current", "trees_history", "trees", "trees_eve", "trees_near")
INJ_VERSIONS = ("A", "S", "P", "BB")
SPLIT_CHANCE = "trees"  # the day-ahead chance (5:30 PM report) that defines "expected out"
SPLIT_OUT_MINUTES = 20.0  # a teammate whose latest earlier prediction is at least this ...
SPLIT_OUT_BELOW = 0.2  # ... with a day-ahead chance below this is "expected out"
TIER_LABELS = ("predicted under 15 minutes", "predicted 15 to 28", "predicted 28 and over")


def injavail_flags(q: pd.DataFrame, av: pd.DataFrame) -> pd.DataFrame:
    """Split labels for every held row: predicted-minutes tier (this game's prediction,
    simulate's tiers), whether a teammate on the earlier-games roster with a latest earlier
    prediction of 20+ minutes has a day-ahead chance (SPLIT_CHANCE) under 0.2, and the team's
    second night of a back-to-back (injhist's b2b). av: the injhist_avail file."""
    av = av.astype({"espn_game_id": str, "pid": str, "side": int})
    tkey = av.espn_game_id + "|" + av.side.astype(str)
    out_rows = av[(av.band_pm >= SPLIT_OUT_MINUTES) & (av[SPLIT_CHANCE] < SPLIT_OUT_BELOW)]
    out_team = set(out_rows.espn_game_id + "|" + out_rows.side.astype(str))
    out_self = set(out_rows.espn_game_id + "|" + out_rows.side.astype(str) + "|" + out_rows.pid)
    b2b = av.groupby(tkey).b2b.max()
    k = q.espn_game_id.astype(str) + "|" + q.side.astype(int).astype(str)
    has = k.isin(set(tkey)).to_numpy()
    me = (k + "|" + q.pid.astype(str)).isin(out_self).to_numpy()
    tm = k.isin(out_team).to_numpy()
    expected = np.select(
        [~has, me, tm],
        [
            "team not on the roster file",
            "the expected-out player himself (appeared)",
            "teammate of a 20+ minute player expected out",
        ],
        "no 20+ minute teammate expected out",
    )
    bb_ = b2b.reindex(k).to_numpy()
    back = np.where(
        np.isnan(bb_.astype(float)),
        "team not on the roster file",
        np.where(bb_ == 1, "second night of a back-to-back", "not a second night"),
    )
    tier = np.array(TIER_LABELS)[sm.tier_of(q.pred_minutes.to_numpy(float))]
    out = {"tier": tier, "expected out": expected, "back-to-back": back}
    # added after the dev look: most "expected out" teammates are long absences the counted
    # chance already has low (dev: 3,413 of 3,843 such roster rows have a counted chance under
    # 0.2), so these splits keep only the players the report turns out (counted 0.5 or more)
    for col, nm in ((SPLIT_CHANCE, "turned out by the day-ahead report"),
                    ("trees_near", "turned out by the near-tip report")):  # fmt: skip
        if col not in av or "current" not in av:
            continue
        o = av[(av.band_pm >= SPLIT_OUT_MINUTES) & (av[col] < SPLIT_OUT_BELOW)
               & (av.current >= 0.5)]  # fmt: skip
        ot = set(o.espn_game_id + "|" + o.side.astype(str))
        os_ = set(o.espn_game_id + "|" + o.side.astype(str) + "|" + o.pid)
        me = (k + "|" + q.pid.astype(str)).isin(os_).to_numpy()
        tm = k.isin(ot).to_numpy()
        out[nm] = np.select(
            [~has, me, tm],
            [
                "team not on the roster file",
                "the player himself (appeared)",
                "teammate of a 20+ minute player the report turns out",
            ],
            "no such teammate",
        )
    return pd.DataFrame(out)


def _row_scores(y: np.ndarray, qq: np.ndarray, mn: np.ndarray) -> dict:
    r = cp.score_rows(qq[:, MEDIAN], qq, y, mn)
    return {
        "rows": len(y),
        **{c: r[c] for c in SCORE_COLS},
        "mean width 10-90": float((qq[:, 17] - qq[:, 1]).mean()) if len(y) else np.nan,
        "bias, actual - median": float((y - qq[:, MEDIAN]).mean()) if len(y) else np.nan,
        "bias, actual - mean": float((y - mn).mean()) if len(y) else np.nan,
    }


def injavail_tables(tidy: Path, fold: str, tags=INJ_TAGS, seed: int = SEED) -> dict:
    """Score the availability runs side by side on the same rows: for each version and series,
    the rows every run (and the appeared roster of the default-tagged run) has a forecast for.
    Writes boxbayes_injavail_<fold>[_s<seed>]{,_splits,_teams}.csv and _notes.json."""
    qs, notes = {}, {"fold": fold, "split chance": SPLIT_CHANCE, "runs": {}}
    for t in tags:
        f = tidy / f"{run_name(fold, seed, t)}_q.parquet"
        if f.exists():
            qs[t] = pd.read_parquet(f)
    if "default" not in qs:
        raise FileNotFoundError("the default-tagged run (--tag default) is needed")
    base = qs["default"]
    for t, q in qs.items():
        if not q[["espn_game_id", "espn_player_id"]].equals(
            base[["espn_game_id", "espn_player_id"]]
        ):
            raise ValueError(f"{t}: held rows differ from the default run")  # fmt: skip
    av = pd.read_parquet(tidy / f"injhist_avail_{fold}.parquet")
    flags = injavail_flags(base, av)
    srcs = [(t, "earlier") for t in qs] + [("default", "appeared")]
    srcs = [(t, r) for t, r in srcs if f"{r}|BB|n" in qs[t]]
    singles, splits = [], []
    for v in INJ_VERSIONS:
        for s in SERIES:
            qcols = [f"q{i:02d}" for i in range(len(QUANTILES))]
            arr = {
                (t, r): (
                    qs[t][[f"{r}|{v}|{s}|{c}" for c in qcols]].to_numpy(float),
                    qs[t][f"{r}|{v}|{s}|mean"].to_numpy(float),
                )
                for t, r in srcs
                if f"{r}|{v}|{s}|mean" in qs[t]
            }
            ok = np.ones(len(base), bool)
            for qq, _ in arr.values():
                ok &= np.isfinite(qq).all(axis=1)
            y = base[f"actual|{s}"].to_numpy(float)
            for (t, r), (qq, mn) in arr.items():
                lab = {"availability": t, "roster": ROSTER_NAMES[r], "version": v, "series": s}
                no_draw = int((~np.isfinite(qq).all(axis=1)).sum())
                singles.append(
                    {**lab, **_row_scores(y[ok], qq[ok], mn[ok]), "rows with no draw": no_draw}
                )
                if s not in ("minutes", "pts"):
                    continue
                for split in flags.columns:
                    for g in sorted(set(flags[split])):
                        m = ok & (flags[split].to_numpy() == g)
                        splits.append(
                            {**lab, "split": split, "group": g, **_row_scores(y[m], qq[m], mn[m])}
                        )
            notes.setdefault("rows dropped (no draw in some run)", {})[f"{v}|{s}"] = int(
                (~ok).sum()
            )
    teams = []
    for t in qs:
        name = run_name(fold, seed, t)
        tm = pd.read_csv(tidy / f"{name}_teams.csv")
        fx = pd.read_csv(tidy / f"{name}_fixed.csv")
        fx = fx[fx["player mark"].isna()]
        for _, r in tm.iterrows():
            if r.roster == ROSTER_NAMES["appeared"] and t != "default":
                continue
            teams.append({"availability": t, **r.to_dict()})
        for _, r in fx.iterrows():
            if r.roster == ROSTER_NAMES["appeared"] and t != "default":
                continue
            teams.append(
                {
                    "availability": t,
                    "roster": r.roster,
                    "version": r.version,
                    "what": f"fixed marks, all pooled: {r.method}",
                    "rows": r.rows,
                    "log loss": r["log loss"],
                    "Brier": r.Brier,
                }
            )
        nf = tidy / f"{name}_notes.json"
        nj = json.loads(nf.read_text())
        notes["runs"][t] = {
            k: nj[k]
            for k in (
                "earlier-games roster: outside availability chance",
                "earlier-games roster: expected available a side",
                "earlier-games roster: draw and summary seconds",
            )
            if k in nj
        }
    notes["split counts (held rows)"] = {c: flags[c].value_counts().to_dict() for c in flags}
    stem = "boxbayes_injavail_" + fold + ("" if seed == SEED else f"_s{seed}")
    out = {
        "scores": pd.DataFrame(singles),
        "splits": pd.DataFrame(splits),
        "teams": pd.DataFrame(teams),
    }
    out["scores"].to_csv(tidy / f"{stem}.csv", index=False)
    out["splits"].to_csv(tidy / f"{stem}_splits.csv", index=False)
    out["teams"].to_csv(tidy / f"{stem}_teams.csv", index=False)
    (tidy / f"{stem}_notes.json").write_text(json.dumps(notes, indent=1, default=str))
    out["notes"] = notes
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m nbaprops.boxbayes",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("stage", choices=["fit", "run", "report", "injavail"])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--fold", choices=list(FOLDS), default="dev")
    ap.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="fit: the MCMC seed (not 42: files tagged _fitseed<seed>, a check of "
        "the chains only); run: the seed of the scoring draws (not 42: _s<seed>)",
    )
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--warmup", type=int, default=NUTS_WARMUP)
    ap.add_argument("--samples", type=int, default=NUTS_SAMPLES)
    ap.add_argument("--channels", nargs="*", default=CHANNELS)
    ap.add_argument("--versions", nargs="*", default=list(VERSIONS))
    ap.add_argument("--rosters", nargs="*", default=list(ROSTERS))
    ap.add_argument(
        "--avail-file",
        type=Path,
        default=None,
        help="run: an outside availability chance for the earlier-games roster "
        "(e.g. data/tidy_long/injhist_avail_dev.parquet); needs --avail-col and --tag",
    )
    ap.add_argument("--avail-col", default=None, help="run: the column of --avail-file to use")
    ap.add_argument(
        "--tag",
        default=None,
        help="run: outputs named boxbayes_<fold>[_s<seed>]_ia_<tag>_*, with every row's "
        "quantiles (_q.parquet); without --avail-file the counted chance is kept "
        "(use --tag default for the side-by-side table's baseline)",
    )
    ap.add_argument("--tags", nargs="*", default=list(INJ_TAGS), help="injavail: runs to compare")
    args = ap.parse_args(argv)
    if args.avail_file is not None and not (args.avail_col and args.tag):
        ap.error("--avail-file needs --avail-col and --tag")
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_\-]+", args.tag):
        ap.error("--tag: letters, digits, _ and - only")
    if args.stage == "injavail":
        res = injavail_tables(args.tidy_dir, args.fold, tuple(args.tags), args.seed)
        print(json.dumps(res["notes"], indent=1, default=str))
        return 0
    if args.stage == "fit":
        fit_fold(
            args.tidy_dir,
            args.fold,
            args.seed,
            args.warmup,
            args.samples,
            channels=tuple(args.channels),
        )
        return 0
    if args.stage == "run":
        avail = None if args.avail_file is None else load_avail(args.avail_file, args.avail_col)
        res = run(
            args.tidy_dir,
            args.fold,
            args.seed,
            args.draws,
            tuple(args.versions),
            tuple(args.rosters),
            avail=avail,
            keep_q=args.tag is not None,
        )
        write(res, args.tidy_dir, args.fold, args.seed, args.tag)
        report(res)
        return 0
    tag = run_name(args.fold, args.seed, args.tag)
    res = {
        k: pd.read_csv(args.tidy_dir / f"{tag}_{k}.csv")
        for k in ("scores", "few", "teams", "joint", "fixed", "widths", "whatif", "yardsticks")
    }
    res["notes"] = json.loads((args.tidy_dir / f"{tag}_notes.json").read_text())
    report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
