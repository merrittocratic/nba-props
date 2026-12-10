"""Entry point: python -m nbaprops.gamesim --tidy-dir data/tidy_long [--seed 43] [--draws 2000]
[--dev]

Two cheap alternatives to the Markov chain for outcomes that move together before a game
(2026-12-06; catalog Part J). Both KEEP the ahead model's forecast for every player (the
walk-forward predictions of walkforward_ahead_tuned.parquet, drawn as nbaprops.simulate's
versions A and B draw them) and add only the dependence between players and with the game.
The chain (catalog I5, I6) lost on single stats because it rebuilds each stat line from
possessions; it earned its place on one joint outcome, a player's points with the game total.

What is drawn. One game at a time, every player of both teams together, and the two teams'
points with them:
  - a player's five numbers are simulate.draw's own: a minutes uniform (through version A's
    minutes grid) and four normal scores (through B's copula, then a negative binomial count
    given the drawn minutes). draw_given is simulate.draw with these numbers handed in; it reads
    counts from a cdf table and gives exactly simulate.draw's draws (tests), 12 times faster.
  - a team's points: its own pre-game forecast and range (below), drawn at a uniform.
Linking moves only these numbers, never a player's range: each number keeps its own law, so
every player's minutes, stats and combined totals are drawn from the same distribution as in
the version wrapped.

The team points forecast (no betting line). The sum of the ahead model's player forecasts is
not a usable team forecast: on the walk fold the team sum of predicted points misses a team's
points by 13.4 to 14.0 (a constant misses by 10.0) and the game total by 21 to 22, because the
summed predicted minutes vary with sd 25 around 240 (rows exist for every player who appeared,
garbage-time players included). Scaled to 240 minutes ("players per 240") it is about as good
as a constant. So a team's points are drawn from a forecast of their own: least squares of the
team's points on chainteams' plain regression (its relative design and settings; for a walk
season fitted on the other walk seasons, for 2024-25 on all four, which reproduces chainteams'
yardstick exactly) and the players per 240, fitted on the walk fold; the range is the walk
fold's residuals (1,000 quantiles, drawn like minutes). Walk fold: points = 10.07 + 0.592
regression + 0.321 players per 240 (development look, 2023-24: game total mean miss 15.24 with
the regression alone, 14.88 with the blend). The players per 240 come from the rows of players
who appeared, the same knowledge A and B have. A game's total is the sum of its two teams'
draws. Its score is reported beside the chain's (players version, 14.39 mean miss) and the
closing total (14.14, a yardstick only, never an input).

Normal scores on the walk fold (seasons 2020-21 to 2023-24, regular-season games that reached
four periods, the games chainteams uses). For every walk row, the normal score of its real
minutes under A's minutes range and of each real stat under its negative binomial given the
real minutes (as simulate.fit_params scores the copula), randomised within ties; for every
team-game the normal score of its real points under its range. These are the "misses" both
versions use.

G, game-linked draws (a Gaussian copula over the whole game). Per game, one correlation
matrix over the two teams' points scores and five scores per player (2 + 5n); entries:
  - the two teams' points: their walk-fold correlation (+0.29: the shared game, pace and
    scoring; the part not shared is each team's own, which moves the margin);
  - a player's score (channel, tier) with his team's points and with the opponents';
  - two players' scores, by teammates or opponents, channel pair and tier pair (tiers are
    simulate's bench / rotation / starters by predicted minutes): 15 x 15 tables each;
  - within a player: B's copula for the stats, minutes unlinked to them (as in A and B).
Every table is a pooled correlation of the walk-fold normal scores, standardised within
(channel, tier). Read as factors: the opponents' table is the game factor (both teams'
starters' minutes move together, +0.28: blowouts; points +0.02), the teammates' table less the
opponents' is the team part, positive for minutes (bench +0.17) and negative for the stats
(the teammate term: starters' points -0.07 against each other once the opponents' part is
taken out; players compete for shots, rebounds and assists; minutes sum to about 240). The
matrix is made positive definite when needed (eigenvalues clipped at 1e-6, diagonal back to 1;
the number of games and the largest change of an entry are printed). Drawn as x = x0 + (L - L0)
eps: eps the raw numbers the wrapped version takes from its random stream, x0 the scores it
makes from them, L and L0 the Cholesky factors of the game's matrix and of the matrix with no
links. With no links L equals L0 entry for entry, so G is B exactly, same seed (tests); with
links every score is still exactly standard normal (unit diagonal). G wraps B.
Design change after the development look (disclosed): G was first built as separate factors
per channel (a team-points loading, game and team factors and a teammate term for each of
minutes, points, rebounds, assists and threes on its own). On 2023-24 it put a +0.007
correlation between two teammates' points against a real -0.017: the links between one
player's minutes and a teammate's points rate (-0.05 on the walk fold) were missing. The whole
game matrix above replaced it (2023-24: -0.018). Nothing was chosen on 2024-25.

R, resampled real misses. For each 2024-25 game and each draw, one whole walk-fold game is
drawn (with replacement) and its vector of normal scores is applied to today's forecasts: the
two teams' points scores to today's team forecast, and each player's five scores to the player
of today's team with the same rank by predicted minutes (home to home, away to away). No shape
is assumed for the dependence; within a player the real joint scores replace B's copula.
Rosters of different sizes: a player ranked beyond the past team's size (or beyond 20) has no
counterpart and is drawn as in B (his own numbers, independent of the game); a past player
beyond today's roster is not used. "Similar game" rules, each run: none; the same third of
predicted game total (equal-count thirds of the pool's forecast totals); the same third of
predicted |margin|. The lead rule was chosen on the development look: the total band (best on
the pair's points and the team sums of players' points, 2023-24). Players' normal scores carry
the walk fold's calibration with them (the walk fold's points scores have mean -0.07), so R's
single stats are not A's exactly; they are scored like the rest.

Who plays. The walk-forward file has rows only for players who appeared. Every version here
knows who played, as A and B do, so the comparison with them is fair. The chain's lead run
used an earlier-games roster and did not know; its appeared-roster run did. Both are shown and
named.

Scored on 2024-25 (the 26,331 walk-forward rows of the 1,231 games of catalog I4 to I6; the
"top five" and the pairs are the chain's), beside versions A and B drawn here on the same
blocks (identical to simulate.draw), the stored nbaprops.simulate A and B (walkforward_ahead,
not the tuned file; as in I5), the chain (hazard rule chain_hazard_whole_*, simple rule
chain_whole_*, earlier-games and appeared rosters) and nbaprops.likelihoods:
  - single stats and combined totals: mean miss of the median and of the mean, pinball over 19
    quantiles, inside 10-90 (quantiles by simulate.summarise's rule);
  - a player's points with the game total, two teammates (chainjoint.joint_scores, the chain's
    measures: correlation of the draws against the real one of standardised misses; the pair's
    points against the same draws with one player's shifted and against A drawn independently;
    both clear their mark, and he clears his mark with the game over its median, joint against
    the product of single chances on the same draws, and joint minus product against the real
    covariance around those single chances);
  - the team forecast drawn with the players (team points, game total, margin, win chance),
    and each team's sum of its players' points against its real points;
  - opponents' points, teammates' and opponents' minutes, a player's points with his team's and
    with the opponents' points;
  - double-doubles, triple-doubles and the ladder against nbaprops.likelihoods;
  - fixed marks (added in review): a player's points over 9.5, 14.5, 19.5, 24.5 and 29.5 with
    the game total over 215.5, 225.5 and 235.5 (chainjoint.fixed_mark_events), joint against
    product. The marks depend on no forecast, so these are the same events for every version.
A and B draw the teams' points from the same numbers as G (unlinked), so A's game-total
events are the product of single chances. seed 42; --seed 43 writes _s43 files. Outputs in
--tidy-dir: gamesim[_s43]_{scores,joint,teams,extra,chances,fixed,links_team,links_pairs}.csv and
gamesim[_s43]_rows.parquet; --dev writes gamesim_dev_* (fit 2020-21 to 2022-23, score 2023-24).

Development look (2023-24 only, fitted on 2020-21 to 2022-23, 1,000 draws, before the
expectation). G: teammates' points -0.018 against a real -0.017; player's points with the game
total +0.167 against +0.176; joint minus product +0.027 against a real covariance of +0.027;
but the joint chance is 0.07% worse than the product on log loss (the single chances are off in
level: product 22.9%, real 24.1%, joint 25.6%). R: the same correlations within 0.01; joint
0.4% to 0.6% worse than the product; single stats 0.3% better than A on points and minutes
pinball. The sum of a team's players' points is too WIDE under independence (A 88% inside
10-90), not too narrow: its centre (the summed forecasts) is the problem. G 87%, R 83% to 84%.

Expected (written 2026-12-06 before any 2024-25 run; catalog J1, J2):
  - G: single stats and combined totals equal B's within Monte Carlo noise (pinball within
    0.2%, inside 10-90 within half a point); A and B drawn here on the tuned predictions within
    1% of the stored A and B (points mean miss of the median 4.45 to 4.48, pinball 1.65 to
    1.66). Teammates' points: simulated -0.015 to -0.025 against a real (around A's ranges)
    -0.015 to -0.025; the pair's pinball within 0.1% of the shifted control and 0% to 0.2%
    ahead of A drawn independently; both clear: joint within 0.2% of the product. Player with
    the game total: +0.15 to +0.18 against a real +0.17 to +0.18; joint minus product +0.024 to
    +0.030 against a real +0.025 to +0.029; joint log loss within 0.3% of the product (not the
    chain's 0.7% to 0.8% gain over its own product), but below the chain's own (0.588) in
    absolute terms, 0.575 to 0.585, because A's single chances are better than the chain's.
    Opponents' points +0.01 to +0.03; teammates' minutes +0.18 to +0.22 and opponents' +0.14 to
    +0.18 against real +0.24 to +0.26 and +0.19 to +0.21 (understated by a fifth).
    Double-double and triple-double chances: as B (log loss within 0.5% of the likelihoods).
  - Team forecast: game total mean miss 14.3 to 14.6 (chain players 14.39, regression 14.55),
    pinball 5.30 to 5.40, inside 10-90 78% to 82%; team points 9.1 to 9.3; margin 11.0 to 11.3.
  - Team sums of players' points: independent too wide (86% to 89% inside 10-90); G 1 point
    narrower and 0.3% to 0.6% better on pinball; R 82% to 85%, 3% to 5% better (mostly the
    walk fold's calibration, not the dependence); all with a mean miss of 13 to 14, far behind
    the team forecast (about 9.2).
  - R (total band): single stats 0% to 0.5% better than A on pinball; teammates -0.015 to
    -0.025; player with the game total +0.17 to +0.20 (a little above the real one); joint
    minus product +0.026 to +0.030; joint 0.2% to 0.6% worse than the product; the pair's
    pinball best of all versions by 0.2% to 0.4%. The none and margin-band rules within 0.3%
    of the total band on every measure.
  - Against the chain: G and R ahead on every single stat and combined total (2% to 7%, as A
    is), on teammates and on double-doubles; on the player with the game total their dependence
    is as right as the chain's but they do not beat their own product as the chain does.
  - Seed 43: pinball within 0.002, correlations within 0.005, joint log loss within 0.002.
  - Cost: about 5 minutes per seed at 2,000 draws, 6 to 9 GB at the peak.

Observed (2026-12-06, 2024-25, 26,331 rows, 1,231 games, 2,000 draws; seed 42, seed 43 beside;
289 s and 288 s, 7.8 GB peak resident; 45 game matrices made positive definite, largest entry
change 0.021). Full tables in catalog J1 and J2.
  - G's single stats equal B's (pinball differs by 0.04% or less); A and B here against the
    stored files: points mean miss of the median 4.470 against 4.471, pinball 1.655 against
    1.656. R: pinball 0.3% to 0.4% better than A on points and minutes, level on the rest.
  - Player with the game total: G +0.166, R +0.183 to +0.185 against a real +0.179 to +0.183;
    joint minus product +0.027 (G), +0.028 (R) against a real +0.028. Joint log loss against
    the product: G 0.85% better, R 0.5% to 0.6% better (the chain 0.7% to 0.8%).
  - Teammates' points: real -0.010 around A's ranges (-0.015 around the ahead model's points);
    G -0.019, R -0.010 to -0.016. Pair pinball: R none 0.25% ahead of A drawn independently,
    G 0.11%, both mostly level with their own shifted control.
  - Team forecast: game total 14.40, team points 9.10, margin 10.99, win log loss 0.601.
  - Against expectation: G and R beat their own product on the joint chance (expected level,
    and R worse); the real teammate dependence was weaker (-0.010) and teammates' minutes
    0.21, not 0.25; R's team-sum gain 2.2% to 2.6%, not 3% to 5%; the chain's appeared-roster
    run is level with A on points and 1.7% ahead on minutes pinball.

Review (2026-12-06; catalog J1 and J2, Review). A rerun of the untouched code at seed 42 repeated
all eight files byte for byte (285 s); after the one addition below, seeds 42 and 43 and the
development look (1,000 draws) repeated them again. No leak: every fitted number is from the walk
fold; the regression inside the team forecast is out of season there; the blend's three
coefficients are in-sample on the walk fold, which narrows its residuals by 0.2% (sd 11.56 against
11.59 with each season left out; 2024-25: 11.41). No code defect. Added: the fixed-marks table
(gamesim[_s43|_dev]_fixed.csv). What the review found:
  - The gain of the joint chance over the product is mostly level, not dependence. At the median
    marks the single chances ran low in 2024-25 (he clears his mark 45.7% against a real 48.6%,
    the game its median 50.0% against 52.0%), so adding +0.027 to every row helps. With the single
    chances levelled to their real rates (a diagnostic), G's joint is 0.27% better than its
    product (R 0.27% to 0.30%), not 0.85%; recalibrated on the same rows, joint and product score
    the same (0.5930, 0.5928); a constant at the real rate scores 0.5931, G's joint 0.5948.
  - Fixed marks, 15 events pooled, the same events for every version: 2024-25 log loss A's
    product 0.3878, G joint 0.3860 (0.45% better than its product), R none 0.3859, R total band
    0.3864; seed 43 the same gains. On 2023-24 (development look) the joint is 0.28% (G) to 0.33%
    (R) WORSE than the product: there the single chances ran high (their product, 22.3%, was
    already above the real rate of the joint event, 22.0%; in 2024-25 18.9% against 21.2%).
    So the sign of the gain follows the level of the single chances from season to season. The
    chain is not in this table (its draws were not kept; chainjoint.fixed_mark_events is ready
    for its next run), so "G matches the chain" holds for the size of the dependence (correlation
    and joint minus product against the real covariance), not yet for log loss on the same events.
  - Matrix repair (45 games): inside a player's own block an entry moves by 0.005 at most (his
    minutes with his own stats 0.002), the two teams' pair 0.010, so in those games a range is B's
    to within noise, not exactly.
  - Team minutes do not add up. The sum of a team's drawn minutes has sd 20 across draws in A,
    26 in G, 24 in R (real 6, overtime only): the positive link between teammates' minutes that
    G fits (+0.19) is mostly every forecast of a team being too high together when more players
    appear. Scaling a team's predicted minutes to 240 cuts the ahead point's mean miss on minutes
    from 4.73 to 4.51 and on points from 4.50 to 4.40 in 2024-25 (walk fold 4.85 to 4.60, 4.48
    to 4.40); the chain's appeared-roster run has 4.59 and 4.53. Not built (a design change), and it
    needs the list of who plays: the number of rows in a game has correlation +0.63 with the
    final margin's size, so every "appeared" number here knows something about blowouts.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special
from scipy import stats as sst

from nbaprops import chain
from nbaprops import chainjoint as cj
from nbaprops import chainplayers as cp
from nbaprops import chainteams as ct
from nbaprops import simulate as sm
from nbaprops.statmodel import STATS

SEED = 42
DRAWS = 2000
HELD = 2025  # 2024-25: drawn and scored only
WALK = (2021, 2022, 2023, 2024)  # the walk fold: everything is fitted here
DEV_FIT = (2021, 2022, 2023)  # development look: fitted here ...
DEV_HELD = 2024  # ... and looked at here (inside the walk fold)
CHANNELS = ["minutes", *STATS]  # one normal score per channel and player-game
N_TIERS = len(sm.TIER_CUTS) + 1
TIER_NAMES = ["bench (under 15)", "rotation (15 to 28)", "starters (28 and over)"]
TEAM_GRID = 1000  # quantiles of the team-points residuals kept for drawing
BLOCK = 30  # games per drawing block
REG_SETTINGS = (20, 3000.0, 1000.0)  # chainteams' last N, K, K pace (chosen there, catalog I1)
RMAX = 20  # ranks kept per team in the resampling pool
N_BANDS = 3  # "similar game" bands (equal-count on the pool)
RULES = ("none", "total band", "margin band")
SERIES = ["minutes", *STATS, "pts+reb", "pts+reb+ast"]
QUANTILES = sm.QUANTILES


# --------------------------------------------------------------------------- data


def load_rows(tidy: Path) -> pd.DataFrame:
    """Walk-forward ahead rows (the tuned file), seasons to HELD; ids as strings."""
    wf = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet")
    wf = wf[wf.season <= HELD].copy()
    wf["espn_game_id"] = wf.espn_game_id.astype(str)
    wf["espn_player_id"] = wf.espn_player_id.astype(str)
    return wf.reset_index(drop=True)


def attach_games(wf: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The rows of `games` (one row per game, in order) sorted by game, side (0 home, 1
    away) and predicted minutes (highest first); adds g (position in games), side, tier
    (simulate's predicted-minutes tier), rank within the team (0 = most predicted minutes)
    and the team's number of rows."""
    rows = wf[wf.espn_game_id.isin(set(games.espn_game_id))].copy()
    rows["g"] = pd.Index(games.espn_game_id).get_indexer(rows.espn_game_id)
    home = games.home_team.to_numpy()[rows.g.to_numpy()]
    rows["side"] = np.where(rows.team.to_numpy() == home, 0, 1)
    rows = rows.sort_values(["g", "side", "pred_minutes", "espn_player_id"],
                            ascending=[True, True, False, True], kind="stable")  # fmt: skip
    rows = rows.reset_index(drop=True)
    rows["tier"] = sm.tier_of(rows.pred_minutes.to_numpy(float))
    rows["rank"] = rows.groupby(["g", "side"]).cumcount()
    rows["n_team"] = rows.groupby(["g", "side"]).pred_minutes.transform("size")
    return rows


def team_starts(rows: pd.DataFrame) -> np.ndarray:
    """First row of each (game, side) block of rows sorted by game and side."""
    key = rows.g.to_numpy() * 2 + rows.side.to_numpy()
    return np.flatnonzero(np.r_[True, key[1:] != key[:-1]])


# --------------------------------------------------------------------------- team points


@dataclass
class TeamFit:
    """The team-points forecast: chainteams' plain regression on team rates (no line)
    blended with the players' predicted points scaled to 240 minutes; residual quantiles
    for the range."""

    coef: np.ndarray  # intercept, regression, players per 240
    resid_grid: np.ndarray  # (TEAM_GRID,) quantiles of the blend's residuals
    resid: np.ndarray  # the fitted residuals (normal scores of real results are read here)


def team_inputs(tidy: Path, wf: pd.DataFrame, walk=WALK, held: int = HELD):
    """chainteams' regular-season games (reached four periods), seasons to `held`. Per game
    the plain regression's points (chainteams.regression, relative design, its settings):
    for a season of `walk` fitted on the other seasons of `walk`, for `held` fitted on all
    of `walk` (with the defaults this is the chainteams yardstick exactly). Per team-game
    the players' predicted points per 240 predicted minutes (walk-forward rows: the players
    who appeared). Returns (games, team-games: g, side, reg, pp240, score, season)."""
    p, games = ct.load(tidy)
    p, games = p[p.season <= held], games[games.season <= held].reset_index(drop=True)
    tables = chain.fit(p[p.season < held])
    pf = ct.possession_frame(p, tables)
    pf["season"] = pf.espn_game_id.map(games.set_index("espn_game_id").season)
    mean_len = float(pf.exp[pf.season < held].mean())
    home = ct.home_court(pf[pf.season < held])
    tg = ct.team_games(pf, games)
    league = ct.league_recent(games, tg, home.s_table)
    n_last, k, kp = REG_SETTINGS
    rates = ct.team_rates(tg, league, n_last, k, kp, mean_len)
    x = ct.regression_features(rates, tg, games, league, home, drift=False)
    lg = league.loc[games.espn_game_id, "lg_pts"].to_numpy()
    y = games[["home_score", "away_score"]].to_numpy(float) - lg[:, None]
    season = games.season.to_numpy()
    pred = np.full((len(games), 2), np.nan)
    for s in [*walk, held]:
        train = np.isin(season, walk) & (season != s)
        beta = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        pred[season == s] = x[season == s] @ beta + lg[season == s, None]
    games = games.assign(reg_home=pred[:, 0], reg_away=pred[:, 1])
    rows = attach_games(wf, games)
    t = rows.groupby(["g", "side"]).agg(pp=("pred_pts", "sum"), pm=("pred_minutes", "sum"))
    t = t.reset_index()
    t["pp240"] = t.pp * 240.0 / t.pm.clip(lower=1.0)
    g, home_side = t.g.to_numpy(), t.side.to_numpy() == 0
    t["reg"] = np.where(home_side, games.reg_home.to_numpy()[g], games.reg_away.to_numpy()[g])
    t["score"] = np.where(home_side, games.home_score.to_numpy()[g],
                          games.away_score.to_numpy()[g]).astype(float)  # fmt: skip
    t["season"] = season[g]
    t = t[np.isfinite(t.reg)].reset_index(drop=True)
    return games, t


def team_design(t: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(t)), t.reg.to_numpy(float), t.pp240.to_numpy(float)])


def fit_team(t: pd.DataFrame, seasons) -> TeamFit:
    """Least squares of a team's points on the regression and the players per 240, on the
    team-games of `seasons` (their regression points are out of season, see team_inputs)."""
    m = t.season.isin(seasons).to_numpy()
    xd, y = team_design(t[m]), t.score.to_numpy(float)[m]
    coef = np.linalg.lstsq(xd, y, rcond=None)[0]
    resid = y - xd @ coef
    return TeamFit(coef, np.quantile(resid, (np.arange(TEAM_GRID) + 0.5) / TEAM_GRID), resid)


def team_point(fit: TeamFit, t: pd.DataFrame) -> np.ndarray:
    return team_design(t) @ fit.coef


def team_scores(fit: TeamFit, t: pd.DataFrame) -> np.ndarray:
    """Normal score of each team-game's real points under its range (mid-rank of the
    residual among the fitted residuals)."""
    r = t.score.to_numpy(float) - team_point(fit, t)
    srt = np.sort(fit.resid)
    u = (np.searchsorted(srt, r, "left") + np.searchsorted(srt, r, "right")) / 2.0 / len(srt)
    return special.ndtri(np.clip(u, 0.5 / len(srt), 1 - 0.5 / len(srt)))


def team_draw(fit: TeamFit, point: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Team points at uniforms u (G, N) around point (G,): the same grid rule as minutes."""
    k = np.minimum((u * TEAM_GRID).astype(int), TEAM_GRID - 1)
    return point[:, None] + fit.resid_grid[k]


# --------------------------------------------------------------------------- player scores


def player_scores(params: sm.Params, rows: pd.DataFrame, seed: int = SEED) -> np.ndarray:
    """(n, 5) normal scores of each row's real minutes and four stats under version A:
    minutes against the grid of the row's minute bin (what A draws from), each stat against
    its negative binomial given the REAL minutes (as simulate.fit_params scores the copula).
    Randomised within ties (whole numbers); every row, also rows under 4 minutes."""
    rng = np.random.default_rng([seed, 7])
    n = len(rows)
    v = rng.random((n, len(CHANNELS)))
    pm = rows.pred_minutes.to_numpy(float)
    m = rows.minutes.to_numpy(float)
    u = np.empty((n, len(CHANNELS)))
    b = np.searchsorted(params.bin_edges, pm, side="right")
    for a in range(0, n, 5000):
        sl = slice(a, a + 5000)
        vals = np.clip(np.rint(pm[sl, None] + params.resid_grid[b[sl]]), 0, sm.MAX_MINUTES)
        lo = (vals < m[sl, None]).mean(axis=1)
        hi = (vals <= m[sl, None]).mean(axis=1)
        u[sl, 0] = lo + v[sl, 0] * (hi - lo)
    tier = sm.tier_of(pm)
    s = sm.surprise(m, pm)
    for j, stat in enumerate(STATS):
        y = rows[stat].to_numpy(float)
        mu = rows[f"pred_rate36_{stat}"].to_numpy(float) * m / 36 * np.exp(params.beta[j] * s)
        r, p = sm.nb_shape(mu, params.alpha[tier, j])
        hi = sst.nbinom.cdf(y, r, p)
        lo = np.where(y > 0, sst.nbinom.cdf(y - 1, r, p), 0.0)
        u[:, 1 + j] = lo + v[:, 1 + j] * (hi - lo)
    return special.ndtri(np.clip(u, 1e-6, 1 - 1e-6))


# --------------------------------------------------------------------------- drawing engine

K_MAX = {"pts": 160, "reb": 70, "ast": 60, "fg3m": 40}  # count tables; beyond: scipy
ROW_CHUNK = 16


def nb_cdf_table(mu: np.ndarray, alpha: np.ndarray, k_max: int) -> np.ndarray:
    """cdf at 0..k_max of the negative binomial with mean mu and variance mu + alpha mu^2
    (simulate.nb_shape), for every entry of mu; the pmf by its recursion, summed."""
    mu = np.clip(mu, 1e-9, None)
    r = 1.0 / alpha
    p = r / (r + mu)
    pmf = np.empty((*mu.shape, k_max + 1))
    pmf[..., 0] = np.exp(r * np.log(p))
    q = 1.0 - p
    for k in range(k_max):
        pmf[..., k + 1] = pmf[..., k] * (k + r) / (k + 1) * q
    return np.cumsum(pmf, axis=-1)


def draw_given(params: sm.Params, pred_minutes: np.ndarray, rate36: np.ndarray,
               u_min: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """simulate.draw with its random numbers given: u_min (n, N) uniforms for minutes, z
    (n, N, 4) normal scores for the stats. A count is the smallest k with cdf(k) >= u, read
    from a table of the cdf at every whole number of minutes (scipy's nbinom.ppf beyond the
    table), so the draws equal simulate.draw's for the same numbers (tests). 12 times faster.
    Returns minutes (n, N) and counts (n, 4, N)."""
    n, n_draws = u_min.shape
    b = np.searchsorted(params.bin_edges, pred_minutes, side="right")
    k = np.minimum((u_min * sm.GRID).astype(int), sm.GRID - 1)
    minutes = np.clip(np.rint(pred_minutes[:, None] + params.resid_grid[b[:, None], k]), 0,
                      sm.MAX_MINUTES)  # fmt: skip
    u = special.ndtr(z)
    tier = sm.tier_of(pred_minutes)
    mvals = np.arange(sm.MAX_MINUTES + 1, dtype=float)
    mi = minutes.astype(int)
    counts = np.empty((n, len(STATS), n_draws), dtype=np.int32)
    for j, stat in enumerate(STATS):
        km = K_MAX[stat]
        s = sm.surprise(mvals[None, :], pred_minutes[:, None])
        mu = rate36[:, j][:, None] * mvals[None, :] / 36 * np.exp(params.beta[j] * s)
        for a in range(0, n, ROW_CHUNK):
            sl = slice(a, min(n, a + ROW_CHUNK))
            cdf = nb_cdf_table(mu[sl], params.alpha[tier[sl], j][:, None], km)
            c = cdf[np.arange(sl.stop - sl.start)[:, None], mi[sl]]  # (r, N, km + 1)
            uu = u[sl, :, j]
            cnt = (uu[:, :, None] > c).sum(axis=2)
            over = cnt > km
            if over.any():
                ri, di = np.nonzero(over)
                m_ = minutes[sl][ri, di]
                pm_ = pred_minutes[sl][ri]
                mu_ = rate36[sl][ri, j] * m_ / 36 * np.exp(params.beta[j] * sm.surprise(m_, pm_))
                r_, p_ = sm.nb_shape(mu_, params.alpha[tier[sl][ri], j])
                cnt[ri, di] = sst.nbinom.ppf(uu[ri, di], r_, p_)
            counts[sl, j, :] = cnt
    return minutes, counts


def base_noise(n: int, n_draws: int, rng: np.random.Generator):
    """The random numbers simulate.draw takes from rng, in its order: minutes uniforms
    (n, N), then the stats' normal scores (n, N, 4) before any copula."""
    return rng.random((n, n_draws)), rng.standard_normal((n, n_draws, len(STATS)))


# --------------------------------------------------------------------------- G: the links

NK = len(CHANNELS) * N_TIERS  # (channel, tier) cells, index c * N_TIERS + k


@dataclass
class Links:
    """Version G's links: correlations of the normal scores of a game, pooled by kind. A
    player's five scores are his minutes and four stats (player_scores); a team's is its
    points under the team-points range (team_scores). Cells are (channel, tier), index
    c * 3 + k, tiers bench / rotation / starters by predicted minutes (simulate's)."""

    r_ha: float  # the two teams' points scores
    team: np.ndarray  # (2, 15): a player's cell with [his team's, the opponents'] points
    pair: np.ndarray  # (2, 15, 15): two players' cells, [teammates, opponents]

    @classmethod
    def zero(cls, r_ha: float = 0.0) -> Links:
        return cls(r_ha, np.zeros((2, NK)), np.zeros((2, NK, NK)))

    def scaled(self, f: float) -> Links:
        """Every link times f (the teams' correlation kept): f=0 gives no links."""
        return Links(self.r_ha, self.team * f, self.pair * f)

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        cells = [(ch, TIER_NAMES[k]) for ch in CHANNELS for k in range(N_TIERS)]
        team = pd.DataFrame({"channel": [c for c, _ in cells], "tier": [t for _, t in cells],
                             "with his team's points": self.team[0],
                             "with the opponents' points": self.team[1]})  # fmt: skip
        out = []
        for a, (ca, ta) in enumerate(cells):
            for b, (cb, tb) in enumerate(cells):
                if b < a:
                    continue
                out.append(
                    {
                        "channel a": ca,
                        "tier a": ta,
                        "channel b": cb,
                        "tier b": tb,
                        "teammates": self.pair[0, a, b],
                        "opponents": self.pair[1, a, b],
                    }
                )
        return team, pd.DataFrame(out)


def game_pairs(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Positions (i, j), i < j, of every pair of rows in the same game (rows sorted by g)."""
    g = rows.g.to_numpy()
    if len(g) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    ii, jj = [], []
    for s, e in zip(starts, ends, strict=True):
        a, b = np.triu_indices(e - s, 1)
        ii.append(a + s)
        jj.append(b + s)
    return np.concatenate(ii), np.concatenate(jj)


def fit_links(rows: pd.DataFrame, x: np.ndarray, tlat: np.ndarray) -> Links:
    """Correlations on the walk rows: x (n, 5) the players' normal scores, tlat (games, 2)
    the teams' points scores (nan where missing). Each player score is standardised within
    its (channel, tier) cell; then the correlation of every cell with his team's and the
    opponents' points score, and of every pair of cells between two teammates and between two
    opponents (both orders, so the tables are symmetric). Rows of games without both team
    scores are left out."""
    g, side, tier = rows.g.to_numpy(), rows.side.to_numpy(), rows.tier.to_numpy()
    okg = np.isfinite(tlat).all(axis=1)
    r_ha = float(np.corrcoef(tlat[okg, 0], tlat[okg, 1])[0, 1])
    ts = (tlat - np.nanmean(tlat)) / np.nanstd(tlat)
    ok = okg[g]
    xs = np.zeros_like(x)
    for k in range(N_TIERS):
        m = ok & (tier == k)
        xs[m] = (x[m] - x[m].mean(axis=0)) / x[m].std(axis=0)
    cell = np.arange(len(CHANNELS))[None, :] * N_TIERS + tier[:, None]  # (n, 5)
    links = Links.zero(r_ha)
    for w, sd in ((0, side), (1, 1 - side)):
        t = ts[g, sd]
        s = np.bincount(cell[ok].ravel(), (xs[ok] * t[ok, None]).ravel(), NK)
        c = np.bincount(cell[ok].ravel(), None, NK)
        links.team[w] = s / np.maximum(c, 1)
    i, j = game_pairs(rows)
    keep = ok[i] & ok[j]
    i, j = i[keep], j[keep]
    for w, sel in ((0, side[i] == side[j]), (1, side[i] != side[j])):
        a, b = i[sel], j[sel]
        s = np.zeros(NK * NK)
        c = np.zeros(NK * NK)
        for p, q in ((a, b), (b, a)):
            for ch in range(len(CHANNELS)):
                for ch2 in range(len(CHANNELS)):
                    idx = cell[p, ch] * NK + cell[q, ch2]
                    s += np.bincount(idx, xs[p, ch] * xs[q, ch2], NK * NK)
                    c += np.bincount(idx, None, NK * NK)
        links.pair[w] = (s / np.maximum(c, 1)).reshape(NK, NK)
    return links


def game_corr(links: Links, corr: np.ndarray, side: np.ndarray, tier: np.ndarray) -> np.ndarray:
    """The correlation matrix of one game's scores: the two teams' points (positions 0, 1),
    then five per player (2 + 5 p + c). Within a player: version B's copula for the stats,
    minutes unlinked to them (as in A and B). With Links.zero it is exactly the matrix of the
    scores versions A and B draw."""
    n = len(side)
    d = 2 + 5 * n
    s = np.zeros((d, d))
    s[0, 0] = s[1, 1] = 1.0
    s[0, 1] = s[1, 0] = links.r_ha
    cell = np.arange(len(CHANNELS))[None, :] * N_TIERS + tier[:, None]  # (n, 5)
    flat = cell.ravel()
    pos = 2 + np.arange(5 * n)
    same = side[:, None] == side[None, :]
    mates = links.pair[0][flat[:, None], flat[None, :]]
    opps = links.pair[1][flat[:, None], flat[None, :]]
    big_same = np.repeat(np.repeat(same, 5, axis=0), 5, axis=1)
    block = np.where(big_same, mates, opps)
    player = np.repeat(np.arange(n), 5)
    own = player[:, None] == player[None, :]
    within = np.zeros((5, 5))
    within[0, 0] = 1.0
    within[1:, 1:] = corr
    block = np.where(own, np.tile(within, (n, n)), block)
    s[np.ix_(pos, pos)] = block
    sd = np.repeat(side, 5)
    t_own = links.team[0][flat]
    t_opp = links.team[1][flat]
    s[0, pos] = s[pos, 0] = np.where(sd == 0, t_own, t_opp)
    s[1, pos] = s[pos, 1] = np.where(sd == 1, t_own, t_opp)
    return s


def nearest_corr(s: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, float]:
    """s itself if positive definite; else its eigenvalues clipped at floor and the diagonal
    put back to 1. Returns the matrix and the largest change of an entry."""
    w, v = np.linalg.eigh(s)
    if w.min() >= floor:
        return s, 0.0
    a = v @ np.diag(np.clip(w, floor, None)) @ v.T
    dd = np.sqrt(np.diag(a))
    a = a / np.outer(dd, dd)
    return a, float(np.abs(a - s).max())


def link_block(links, corr, blk, u_min, e, z, tt, ab, stats: dict):
    """G for one block of games: given the players' own numbers (u_min, e raw normals, z
    = e through B's copula) and the teams' points scores tt (G, N, 2) made from ab (G, N, 2)
    raw normals, draw every game's scores from its correlation matrix S (game_corr, made
    positive definite) as x = x0 + (L - L0) eps: eps the raw numbers, x0 the scores A/B use
    (L0 eps up to rounding), L and L0 the Cholesky factors of S and of the matrix with no
    links. With no links L equals L0 exactly and nothing changes. Returns u_min, z, tt."""
    g_all, side_all, tier_all = blk.g.to_numpy(), blk.side.to_numpy(), blk.tier.to_numpy()
    zero = Links.zero(links.r_ha)
    u_out, z_out, t_out = u_min.copy(), z.copy(), tt.copy()
    e_min = special.ndtri(u_min)
    for gg in range(tt.shape[0]):
        r = np.flatnonzero(g_all == gg)
        if len(r) == 0:
            continue
        sd, tr = side_all[r], tier_all[r]
        s, change = nearest_corr(game_corr(links, corr, sd, tr))
        stats["games"] += 1
        stats["games made positive definite"] += change > 0
        stats["largest change of an entry"] = max(stats["largest change of an entry"], change)
        lmat = np.linalg.cholesky(s)
        l0 = np.linalg.cholesky(game_corr(zero, corr, sd, tr))
        dl = lmat - l0
        if not dl.any():
            continue
        own = np.concatenate([e_min[r][:, None, :], e[r].transpose(0, 2, 1)], axis=1)
        eps = np.concatenate([ab[gg].T, own.reshape(5 * len(r), -1)])
        delta = dl @ eps  # (2 + 5n, N)
        t_out[gg] = tt[gg] + delta[:2].T
        dp = delta[2:].reshape(len(r), 5, -1)
        x_min = e_min[r] + dp[:, 0]
        u_out[r] = np.clip(u_min[r] + (special.ndtr(x_min) - special.ndtr(e_min[r])), 0.0,
                           np.nextafter(1.0, 0.0))  # fmt: skip
        z_out[r] = z[r] + dp[:, 1:].transpose(0, 2, 1)
    return u_out, z_out, t_out


# --------------------------------------------------------------------------- R: the pool


@dataclass
class Pool:
    """Walk-fold games for version R: each game's whole vector of normal scores, the two
    teams' points scores and the players' five scores by side and rank (nan: no player)."""

    t: np.ndarray  # (P, 2)
    x: np.ndarray  # (P, 2, RMAX, 5)
    total: np.ndarray  # (P,) predicted game total (the team-points forecast, both teams)
    margin: np.ndarray  # (P,) predicted |home - away|


def build_pool(rows: pd.DataFrame, x: np.ndarray, tlat: np.ndarray, point: np.ndarray) -> Pool:
    """rows/x of the walk seasons (g positions in the games table), tlat and point (games, 2)."""
    okg = np.isfinite(tlat).all(axis=1) & np.isfinite(point).all(axis=1)
    have = np.zeros((len(tlat), 2), bool)
    have[rows.g.to_numpy(), rows.side.to_numpy()] = True
    gl = np.flatnonzero(okg & have.all(axis=1))
    pos = np.full(len(tlat), -1)
    pos[gl] = np.arange(len(gl))
    px = np.full((len(gl), 2, RMAX, len(CHANNELS)), np.nan)
    p = pos[rows.g.to_numpy()]
    m = (p >= 0) & (rows["rank"].to_numpy() < RMAX)
    px[p[m], rows.side.to_numpy()[m], rows["rank"].to_numpy()[m]] = x[m]
    return Pool(tlat[gl], px, point[gl].sum(axis=1), np.abs(point[gl, 0] - point[gl, 1]))


def band_members(pool: Pool, rule: str, total: np.ndarray, margin: np.ndarray):
    """For each held game the pool games it may draw from: all ("none") or those in the same
    equal-count band (N_BANDS on the pool) of predicted total or of predicted |margin|."""
    if rule == "none":
        allg = np.arange(len(pool.t))
        return [allg], np.zeros(len(total), int)
    v, h = (pool.total, total) if rule == "total band" else (pool.margin, margin)
    edges = np.quantile(v, np.linspace(0, 1, N_BANDS + 1)[1:-1])
    pb = np.searchsorted(edges, v, side="right")
    return [np.flatnonzero(pb == b) for b in range(N_BANDS)], np.searchsorted(edges, h, "right")


# --------------------------------------------------------------------------- drawing


@dataclass
class Held:
    """The games drawn and scored: rows sorted by game (g = position in games), side, rank."""

    games: pd.DataFrame
    rows: pd.DataFrame
    point: np.ndarray  # (G, 2) team-points forecast, home and away


def draw_version(version: str, held: Held, params: sm.Params, links: Links, tfit: TeamFit,
                 pool: Pool | None, n_draws: int, seed: int) -> dict:  # fmt: skip
    """Draws of every held row and team. version: "A", "B", "G" (links over B) or "R <rule>"
    (resampled real scores; rows without a counterpart drawn as B). Blocks of BLOCK games;
    block random numbers: players' own [seed, first row] in simulate.draw's order, links
    [seed, first row, 1] (the teams' points scores first, so A, B and G share the teams'
    draws), pool picks [seed, first row, 2]. Returns int16 (n, N) per channel and team points
    float32 (G, 2, N)."""
    rows, n = held.rows, len(held.rows)
    pm = rows.pred_minutes.to_numpy(float)
    rate = rows[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    out = {c: np.empty((n, n_draws), np.int16) for c in CHANNELS}
    team = np.empty((len(held.games), 2, n_draws), np.float32)
    g_all = rows.g.to_numpy()
    chol_b = np.linalg.cholesky(params.corr)
    stats = {"games": 0, "games made positive definite": 0, "largest change of an entry": 0.0}
    if version.startswith("R"):
        members, band = band_members(pool, version[2:], held.point.sum(axis=1),
                                     np.abs(held.point[:, 0] - held.point[:, 1]))  # fmt: skip
    for g0 in range(0, len(held.games), BLOCK):
        g1 = min(len(held.games), g0 + BLOCK)
        r0, r1 = np.searchsorted(g_all, [g0, g1])
        blk = rows.iloc[r0:r1].assign(g=g_all[r0:r1] - g0)
        nb, gb = r1 - r0, g1 - g0
        u_min, e = base_noise(nb, n_draws, np.random.default_rng([seed, r0]))
        z = e if version == "A" else e @ chol_b.T
        rng = np.random.default_rng([seed, r0, 1])
        a, b = rng.standard_normal((gb, n_draws)), rng.standard_normal((gb, n_draws))
        tt = np.stack([a, links.r_ha * a + np.sqrt(1 - links.r_ha**2) * b], axis=2)
        if version == "G":
            u_min, z, tt = link_block(links, params.corr, blk, u_min, e, z, tt,
                                      np.stack([a, b], axis=2), stats)  # fmt: skip
        elif version.startswith("R"):
            pick_u = np.random.default_rng([seed, r0, 2]).random((gb, n_draws))
            hb = band[g0:g1]
            pick = np.empty((gb, n_draws), int)
            for h in range(gb):
                mem = members[hb[h]]
                pick[h] = mem[np.minimum((pick_u[h] * len(mem)).astype(int), len(mem) - 1)]
            tt = pool.t[pick]  # (gb, N, 2)
            rk = blk["rank"].to_numpy()
            rk_ok = rk < RMAX
            xs = pool.x[
                pick[blk.g.to_numpy()],
                blk.side.to_numpy()[:, None],
                np.minimum(rk, RMAX - 1)[:, None],
            ]  # fmt: skip  (nb, N, 5)
            xs[~rk_ok] = np.nan
            has = np.isfinite(xs[..., 0])
            u_min = np.where(has, special.ndtr(np.nan_to_num(xs[..., 0])), u_min)
            z = np.where(has[..., None], np.nan_to_num(xs[..., 1:]), z)
        mins, counts = draw_given(params, pm[r0:r1], rate[r0:r1], u_min, z)
        out["minutes"][r0:r1] = mins
        for j, s in enumerate(STATS):
            out[s][r0:r1] = counts[:, j, :]
        for sd in (0, 1):
            team[g0:g1, sd] = team_draw(tfit, held.point[g0:g1, sd], special.ndtr(tt[..., sd]))
    out["team"] = team
    out["link notes"] = stats
    return out


# --------------------------------------------------------------------------- scoring


def qs(d: np.ndarray) -> np.ndarray:
    """19 quantiles per row, simulate.summarise's rule (inverted cdf)."""
    return np.quantile(d, QUANTILES, axis=1, method="inverted_cdf").T


def series_draws(d: dict, s: str) -> np.ndarray:
    if s in d:
        return d[s]
    return sum(d[p].astype(np.int32) for p in s.split("+"))


def single_scores(rows: pd.DataFrame, d: dict, name: str) -> tuple[pd.DataFrame, dict]:
    """Mean miss of the median and of the mean, pinball, inside 10-90 per series."""
    out, qd = [], {}
    for s in SERIES:
        x = series_draws(d, s)
        q = qs(x)
        qd[s] = q
        y = rows[s].to_numpy(float)
        r = cp.score_rows(q[:, cp.MEDIAN], q, y, x.mean(axis=1))
        out.append({"version": name, "series": s, "rows": len(y), **r})
    return pd.DataFrame(out), qd


def pair_corr(xa, xb, ya, yb):
    """Mean over pairs of the simulated correlation of (xa, xb) draws, and the real
    correlation across pairs of the results standardised by each side's draws."""
    xa, xb = xa.astype(np.float32), xb.astype(np.float32)
    ma, sa = xa.mean(axis=1), xa.std(axis=1)
    mb, sb = xb.mean(axis=1), xb.std(axis=1)
    cov = (xa * xb).mean(axis=1) - ma * mb
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / (sa * sb)
        za, zb = (ya - ma) / sa, (yb - mb) / sb
    ok = np.isfinite(r) & np.isfinite(za) & np.isfinite(zb)
    return float(r[ok].mean()), float(np.corrcoef(za[ok], zb[ok])[0, 1]), int(ok.sum())


def team_scores_table(held: Held, d: dict, name: str) -> pd.DataFrame:
    """The team-points forecast drawn with the players (team points, total, margin), and
    each team's sum of its players' points against the team's real points."""
    games = held.games
    y = {"team points": np.concatenate([games.home_score, games.away_score]).astype(float),
         "game total": (games.home_score + games.away_score).to_numpy(float),
         "margin": (games.home_score - games.away_score).to_numpy(float)}  # fmt: skip
    t = d["team"].astype(float)
    x = {"team points": np.concatenate([t[:, 0], t[:, 1]]), "game total": t[:, 0] + t[:, 1],
         "margin": t[:, 0] - t[:, 1]}  # fmt: skip
    out = []
    for k in y:
        q = np.quantile(x[k], QUANTILES, axis=1).T
        r = cp.score_rows(np.median(x[k], axis=1), q, y[k], x[k].mean(axis=1))
        out.append({"version": name, "what": f"team forecast: {k}", "rows": len(y[k]), **r})
    win = (y["margin"] > 0).astype(float)
    p = np.clip((x["margin"] > 0).mean(axis=1), 1e-3, 1 - 1e-3)
    out[-1]["win log loss"] = float(-(win * np.log(p) + (1 - win) * np.log(1 - p)).mean())
    starts = team_starts(held.rows)
    pts = np.add.reduceat(d["pts"].astype(np.int32), starts, axis=0)
    real = np.add.reduceat(held.rows.pts.to_numpy(float), starts)
    q = qs(pts)
    r = cp.score_rows(q[:, cp.MEDIAN], q, real, pts.mean(axis=1))
    out.append({"version": name, "what": "sum of the team's players' points", "rows": len(real),
                **r})  # fmt: skip
    return pd.DataFrame(out)


def extra_corr(held: Held, d: dict, name: str) -> pd.DataFrame:
    """Correlations not in chainjoint: opponents (top five), minutes of teammates and of
    opponents, a player's points with his team's points and with the opponents'."""
    rows = held.rows
    top = np.flatnonzero(rows.top5.to_numpy())
    g, side = rows.g.to_numpy(), rows.side.to_numpy()
    i, j = game_pairs(rows.iloc[top].assign(g=g[top]))
    i, j = top[i], top[j]
    same = side[i] == side[j]
    out = []
    for what, s, sel in (("opponents' points (top five)", "pts", ~same),
                         ("teammates' minutes (top five)", "minutes", same),
                         ("opponents' minutes (top five)", "minutes", ~same)):  # fmt: skip
        y = rows[s].to_numpy(float)
        a, b = i[sel], j[sel]
        sim, real, k = pair_corr(d[s][a], d[s][b], y[a], y[b])
        out.append({"version": name, "what": what, "pairs": k, "simulated correlation": sim,
                    "real correlation": real})  # fmt: skip
    t = d["team"]
    ty = np.stack([held.games.home_score, held.games.away_score], axis=1).astype(float)
    y = rows.pts.to_numpy(float)
    for what, sd in (
        ("player's points with his team's points", side[top]),
        ("player's points with the opponents' points", 1 - side[top]),
    ):
        sim, real, k = pair_corr(d["pts"][top], t[g[top], sd], y[top], ty[g[top], sd])
        out.append({"version": name, "what": what + " (top five)", "pairs": k,
                    "simulated correlation": sim, "real correlation": real})  # fmt: skip
    return pd.DataFrame(out)


def score_version(tidy: Path, held: Held, d: dict, name: str, ranges: dict, seed: int,
                  chances: bool = True) -> dict:  # fmt: skip
    rows = held.rows
    singles, qd = single_scores(rows, d, name)
    totals = d["team"][:, 0].astype(np.float32) + d["team"][:, 1]
    dj = {"pts": d["pts"].astype(np.float32)}
    mask = np.ones(dj["pts"].shape, bool)
    corr_t, sums, events, notes, _ = cj.joint_scores(rows, dj, mask, totals, ranges,
                                                     dj["pts"].shape[1], seed)  # fmt: skip
    fixed = cj.fixed_mark_events(rows, dj["pts"], mask, totals).assign(version=name)
    del dj, mask
    out = {"scores": singles, "qd": qd, "fixed": fixed,
           "joint": pd.concat([corr_t.assign(table="correlation"),
                               sums.assign(table="pair sums"),
                               events.assign(table="events")],
                              ignore_index=True).assign(version=name),
           "teams": team_scores_table(held, d, name), "extra": extra_corr(held, d, name),
           "notes": notes}  # fmt: skip
    if chances:
        dd = {s: series_draws(d, s) for s in [*STATS, "pts+reb", "pts+reb+ast"]}
        m = np.ones(dd["pts"].shape, bool)
        out["chances"] = cj.likelihood_scores(tidy, rows, dd, m).assign(version=name)
    return out


# --------------------------------------------------------------------------- the run


@dataclass
class Fitted:
    params: sm.Params
    tfit: TeamFit
    links: Links
    pool: Pool
    held: Held
    notes: dict


def prepare(tidy: Path, fit_seasons=WALK, held_season: int = HELD,
            top5: pd.DataFrame | None = None) -> Fitted:  # fmt: skip
    """Everything fitted on fit_seasons; the held season's games and rows set up to draw."""
    notes = {}
    wf = load_rows(tidy)
    wf = wf[wf.season <= held_season]
    games, t = team_inputs(tidy, wf, tuple(fit_seasons), held_season)
    params = sm.fit_params(wf[wf.season.isin(fit_seasons)])
    tfit = fit_team(t, fit_seasons)
    t["point"] = team_point(tfit, t)
    point = np.full((len(games), 2), np.nan)
    point[t.g, t.side] = t.point
    fit_t = t[t.season.isin(fit_seasons)]
    tlat = np.full((len(games), 2), np.nan)
    tlat[fit_t.g, fit_t.side] = team_scores(tfit, fit_t)
    fit_rows = attach_games(wf[wf.season.isin(fit_seasons)], games)
    x = player_scores(params, fit_rows)
    links = fit_links(fit_rows, x, tlat)
    pool = build_pool(fit_rows, x, tlat, point)
    hg = games[games.season == held_season]
    hidx = hg.index.to_numpy()
    hg = hg.reset_index(drop=True)
    rows = attach_games(wf[wf.season == held_season], hg)
    for s in ("pts+reb", "pts+reb+ast"):
        rows[s] = sum(rows[p] for p in s.split("+"))
        rows[f"pred_{s}"] = sum(rows[f"pred_{p}"] for p in s.split("+"))
    rows["pid"] = rows.espn_player_id
    rows["real_total"] = (hg.home_score + hg.away_score).to_numpy()[rows.g]
    rows["blowout"] = (hg.home_score - hg.away_score).abs().to_numpy()[rows.g] >= cp.BLOWOUT
    if top5 is not None:  # the chain's top five (same pairs and rows as catalog I5 and I6)
        key = top5.set_index(top5.espn_game_id + "|" + top5.pid).top5
        rows["top5"] = key.reindex(rows.espn_game_id + "|" + rows.pid).fillna(False).to_numpy(bool)
    else:
        rows["top5"] = rows["rank"].to_numpy() < cj.TOP
    hp = point[hidx]
    missing = int((~np.isfinite(hp)).any(axis=1).sum())
    hp = np.where(np.isfinite(hp), hp, float(fit_t.score.mean()))  # a team without a forecast
    held = Held(hg, rows, hp)
    notes.update({"fit seasons": list(fit_seasons), "held season": held_season,
                  "held games": len(hg), "held rows": len(rows),
                  "held games with no team forecast (league mean used)": missing,
                  "fit rows (player scores)": len(fit_rows), "pool games": len(pool.t),
                  "team blend (intercept, regression, players per 240)":
                      tfit.coef.round(3).tolist(),
                  "players' normal scores, mean by channel": x.mean(axis=0).round(3).tolist(),
                  "players' normal scores, sd by channel": x.std(axis=0).round(3).tolist(),
                  "teams' points scores, correlation home-away": round(links.r_ha, 3)})  # fmt: skip
    return Fitted(params, tfit, links, pool, held, notes)


VERSIONS = ("A", "B", "G", *[f"R {r}" for r in RULES])


def run(tidy: Path, seed: int = SEED, n_draws: int = DRAWS, dev: bool = False,
        versions=VERSIONS) -> dict:  # fmt: skip
    t0 = time.time()
    top5 = None
    if not dev and (tidy / "chain_hazard_whole_rows.parquet").exists():
        top5 = pd.read_parquet(tidy / "chain_hazard_whole_rows.parquet",
                               columns=["espn_game_id", "pid", "top5"])  # fmt: skip
        top5 = top5.astype({"espn_game_id": str, "pid": str})
    fit = prepare(tidy, DEV_FIT if dev else WALK, DEV_HELD if dev else HELD, top5)
    fit.notes["prepare seconds"] = round(time.time() - t0, 1)
    res = {"scores": [], "joint": [], "teams": [], "extra": [], "chances": [], "fixed": [],
           "notes": fit.notes, "fit": fit, "rows": {}}  # fmt: skip
    ranges = None
    for v in versions:
        t1 = time.time()
        d = draw_version(v, fit.held, fit.params, fit.links, fit.tfit, fit.pool, n_draws, seed)
        t2 = time.time()
        if ranges is None:  # version A's points ranges: the "drawn independently" control
            ranges = {("A", "pts"): qs(d["pts"]) if v == "A" else None}
        sc = score_version(tidy, fit.held, d, v, ranges, seed, chances=not dev)
        for k in ("scores", "joint", "teams", "extra", "chances", "fixed"):
            if k in sc:
                res[k].append(sc[k])
        res["rows"][v] = {
            s: sc["qd"][s][:, [1, cp.MEDIAN, 17]] for s in ("pts", "pts+reb+ast", "minutes")
        }
        fit.notes[f"{v}: draw / score seconds"] = (round(t2 - t1, 1), round(time.time() - t2, 1))
        if v == "G":
            fit.notes["G: game matrices"] = d["link notes"]
        del d
    if not dev and (tidy / "simulated_validation_ahead.parquet").exists():
        res["scores"].append(stored_scores(tidy, fit.held.rows))
    for k in ("scores", "joint", "teams", "extra", "chances", "fixed"):
        res[k] = pd.concat(res[k], ignore_index=True) if res[k] else pd.DataFrame()
    fit.notes["total seconds"] = round(time.time() - t0, 1)
    return res


def stored_scores(tidy: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """nbaprops.simulate's stored A and B (simulated_validation_ahead.parquet: the untuned
    walk-forward file, as in catalog I5) on the same rows; the point is the stored median."""
    ranges = cj.ahead_ranges(tidy, rows)
    out = []
    for model in ("A", "B"):
        for s in SERIES:
            q = ranges[(model, s)]
            ok = np.isfinite(q).all(axis=1)
            y = rows[s].to_numpy(float)[ok]
            r = cp.score_rows(q[ok, cp.MEDIAN], q[ok], y)
            out.append({"version": f"stored {model} (simulate, untuned file)", "series": s,
                        "rows": int(ok.sum()), **r})  # fmt: skip
    return pd.DataFrame(out)


def chain_yardsticks(tidy: Path) -> dict:
    """The chain's saved scores (catalog I5, I6) for the report: hazard rule (pre-game choice)
    and simple rule, earlier-games roster (lead) and appeared roster."""
    out = {}
    for rule, pre in (("hazard", "chain_hazard_whole"), ("simple", "chain_whole")):
        try:
            sc = pd.read_csv(tidy / f"{pre}_scores.csv")
            jn = pd.read_csv(tidy / f"{pre}_joint.csv")
            ch = pd.read_csv(tidy / f"{pre}_chances.csv")
        except FileNotFoundError:
            continue
        sc = sc[(sc.split == "all") & sc.method.str.startswith("whole chain")]
        out[f"{rule} rule: scores"] = sc[
            [
                "method",
                "series",
                "rows",
                "mean miss, median point",
                "mean miss, mean point",
                "pinball",
                "inside 10-90",
            ]
        ]
        c = jn[(jn.bin == "all") & jn.what.notna()]
        out[f"{rule} rule: correlations"] = c[
            ["run", "what", "n", "chain correlation", "real correlation"]
        ]
        e = jn[jn.event.notna()]
        out[f"{rule} rule: events"] = e[
            [
                "run",
                "event",
                "method",
                "rows",
                "mean chance",
                "real rate",
                "log loss",
                "Brier",
                "chain: joint minus product",
                "real: covariance around the single chances",
            ]
        ]
        ps = jn[jn.table == "pair sums"]
        out[f"{rule} rule: pair sums"] = ps[
            ["run", "method", "rows", "mean miss, median point", "pinball", "inside 10-90"]
        ]
        out[f"{rule} rule: chances"] = ch[ch.series.isin(["double_double", "triple_double"])]
    return out


def write(res: dict, tidy: Path, prefix: str) -> None:
    for k in ("scores", "joint", "teams", "extra", "chances", "fixed"):
        if len(res[k]):
            res[k].to_csv(tidy / f"{prefix}_{k}.csv", index=False)
    team, pair = res["fit"].links.tables()
    team.to_csv(tidy / f"{prefix}_links_team.csv", index=False)
    pair.to_csv(tidy / f"{prefix}_links_pairs.csv", index=False)
    rows = res["fit"].held.rows[["espn_game_id", "espn_player_id", "team", "side", "rank",
                                 "pred_minutes", "top5"]].copy()  # fmt: skip
    for v, d in res["rows"].items():
        for s, q in d.items():
            for i, c in enumerate(("q10", "median", "q90")):
                rows[f"{v}|{s}|{c}"] = q[:, i]
    rows.to_parquet(tidy / f"{prefix}_rows.parquet", index=False)


def report(res: dict) -> None:
    fmt = "{:.4f}".format
    for k, v in res["notes"].items():
        print(f"{k}: {v}")
    team, pair = res["fit"].links.tables()
    print("\nG links (fitted on the walk fold): a player's scores with the teams' points")
    print(team.to_string(index=False, float_format="{:+.3f}".format))
    print("\nG links: two players, same channel")
    same = pair[pair["channel a"] == pair["channel b"]]
    print(same.to_string(index=False, float_format="{:+.3f}".format))
    cols = ["version", "series", "rows", "mean miss, median point", "mean miss, mean point",
            "pinball", "inside 10-90"]  # fmt: skip
    print("\nsingle stats and combined totals")
    print(res["scores"][cols].to_string(index=False, float_format=fmt))
    print("\nteams")
    print(res["teams"].to_string(index=False, float_format=fmt))
    print("\ncorrelations, joint")
    j = res["joint"]
    print(
        j[j.table == "correlation"][
            ["version", "what", "bin", "n", "chain correlation", "real correlation"]
        ].to_string(index=False, float_format=fmt)
    )
    print(
        j[j.table == "pair sums"][
            ["version", "method", "rows", "mean miss, median point", "pinball", "inside 10-90"]
        ].to_string(index=False, float_format=fmt)
    )
    print(j[j.table == "events"][["version", "event", "method", "rows", "mean chance",
                                  "real rate", "log loss", "Brier", "chain: joint minus product",
                                  "real: covariance around the single chances"]].to_string(
        index=False, float_format=fmt))  # fmt: skip
    f = res["fixed"]
    print("\nfixed marks (the same events for every version), all 15 pooled")
    print(f[f["player mark"].isna()].drop(columns=["player mark", "total mark"]).to_string(
        index=False, float_format=fmt))  # fmt: skip
    print("\nother correlations")
    print(res["extra"].to_string(index=False, float_format=fmt))
    for k, v in res.get("chain", {}).items():
        print(f"\nchain yardstick, {k}")
        print(v.to_string(index=False, float_format=fmt))
    if len(res["chances"]):
        c = res["chances"]
        print("\nchances (double-double, triple-double)")
        print(
            c[c.series.isin(["double_double", "triple_double"])].to_string(
                index=False, float_format=fmt
            )
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nbaprops.gamesim", description=__doc__)
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--dev", action="store_true", help="development look: fit 2020-21 to "
                    "2022-23, draw and score 2023-24 (inside the walk fold)")  # fmt: skip
    args = ap.parse_args(argv)
    res = run(args.tidy_dir, args.seed, args.draws, args.dev)
    if not args.dev:
        res["chain"] = chain_yardsticks(args.tidy_dir)
    report(res)
    prefix = "gamesim_dev" if args.dev else "gamesim"
    if args.seed != SEED:
        prefix += f"_s{args.seed}"
    write(res, args.tidy_dir, prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
