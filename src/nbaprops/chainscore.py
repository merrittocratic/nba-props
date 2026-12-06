"""Entry point: python -m nbaprops.chain --tidy-dir data/tidy_long --check (step 3 runs on top
of step 2; there is no separate entry point, since it needs the step 2 team inputs).

Step 3 of the Markov chain work (2026-12-05): the score in the chain. Steps 1 and 2 play every
possession the same way whatever the score. Real teams do not: the side that trails late fouls
on purpose and hurries threes, the side that leads slows down, and a blowout brings on the
bench. Here the ending mix and the possession length depend on the margin (seen from the side
with the ball) and the time left, on top of the team inputs of step 2.

The effect is a counted table, not a model. Cells are a time cell crossed with a margin band:
  time cells (chain.TIME_CELLS, 11): period 1; period 2 before and in its last 2:00 (the end of
    the half); period 3; period 4 with more than 6:00, 6:00 to 3:00, 3:00 to 1:00, 1:00 to
    0:24 and the last 0:24; overtime before and in its last 1:00;
  margin bands (chain.MARGIN_LABELS, 17): 20 or more behind, 13 to 19, 9 to 12, 6 to 8, 4 to 5,
    3, 2, 1, level, 1, 2, 3 ahead, 4 to 5, 6 to 8, 9 to 12, 13 to 19, 20 or more ahead.
The review of step 2 found the score effect in every period (a period's margin falls with the
margin before it: slopes -0.06, -0.05, -0.10 in periods 2 to 4 in the seasons to 2023-24), so
the cells cover the whole game, finer where it matters (late, close).

For each cell and each of the five endings, the log offset is log(observed / expected): the
observed count of the ending in the possessions of that cell and the count the step 2 chain
expects for the same possessions (the league table for its start and time band, moved by the
two teams' offsets and home court). Shrunk toward no effect with K pseudo-possessions:
log((O + K E/N) / (E + K E/N)). Length the same way: observed length over the length the
pools and the team pace expect, per cell and ending, with Kp pseudo-possessions. In the chain
these offsets are added to the team offsets on the log-odds scale (chain.adjust_ending, the
period clock untouched) and the length multiplier applies after the draw.

What "expected" holds the teams at matters. A team that leads is often the better team, so a
raw count by margin mixes team strength into the score effect (leaders seem to keep scoring
well). In the chain a lead is luck given the team inputs, so the table should hold strength
fixed as well as it can. Main version: the expected counts use each team's whole-season rates
in that season, leaving out the game itself (the same shrinkage as step 2, K 3000 and 1000).
These are later games than the one counted, but they are only used to fit the table on the
training seasons; the 2024-25 games are played with the pre-game inputs of step 2. Variant:
the expected counts use the pre-game players inputs of step 2 (what the chain knows before a
game), which leaves more strength in the table. Both are reported.

Fit on the possessions of 2020-21 to 2023-24 (the seasons with walk-forward inputs). K and Kp
are chosen on the same seasons: tables from 2020-21 to 2022-23, the log likelihood of the
2023-24 endings and the squared error of their log length. Then refit on all four.

Scored like step 2 on the 1,231 regular-season games of 2024-25, 400 games per matchup, seed
42: game total, margin and each team's points (mean miss of the simulated median, pinball over
19 quantiles, share inside 10-90), win chance (log loss, Brier), the spread of the predicted
margin across games, and within one matchup the simulated spread of the margin against the
spread of the real misses. Chains: players + score (the main one, on the step 2 players
inputs, as the step 2 review proposed), team + score, players + score with the pre-game
control, and the league chain + score (no teams, for the step 1 targets). Beside them the step 2
chains, the regression and the closing lines from step 2 (a yardstick, never an input).
--check adds the four score chains to the step 1 and 2 columns, plus the slope of each period's
margin on the margin before it. Outputs in --tidy-dir: chain_score_scores.csv,
chain_score_games.parquet, chain_score_table.csv (the fitted cells), chain_check_score.csv.

Expected (written 2026-12-05 before the first run). The table: late in period 4 the side that
trails by 1 to 3 ends more possessions in made and missed threes and shorter ones, the side
that leads by 1 to 6 ends far more in free throws (fouled on purpose; offset about +1 on the
log scale in the last 0:24) and its other possessions run longer; in blowouts (13 or more) the
leading side scores a little less and plays slower (bench), the trailing side a little more.
Earlier periods: small offsets (a few percent). The pre-game control gives weaker
(less negative) effects for leaders than the season control.
--check for players + score against players (step 2) and real: sd of the margin from 18.2 to
about 16.5 to 17 (real 15.9); margins of 20 or more from 28.7% to about 24% to 25% (real 21.0%);
margin of 5 or less from 22.7% to about 24.5% (real 25.8%); overtime from 2.2% to about 3.5% to
4.5% (real 4.9%); sd of the total about the same, 18.5 to 19 (real 19.8), since nothing here
adds a shared game factor; fourth-period points per team about the same, 28.0 to 28.6 (real
27.5): late fouls add points while leaders slow down; period margin slopes from about +0.02 to
about -0.03 to -0.06 (real about -0.05 to -0.10). League chain + score: margin sd from 17.0 to
about 15.5, overtime about 4%.
Scores: the total and team points about unchanged (players: 14.39 and 9.13 mean miss). Margin
mean miss about unchanged (11.16, within 0.1), margin pinball better by 1% to 2% (4.22 to about
4.15) as its ranges narrow (inside 10-90 from 88% to about 83%). Point margins flatten a little
(sd across games 6.2 to about 5.9). Win log loss a little better (0.619 to about 0.614), since
narrower margin ranges make the win chances less timid. Within one matchup the simulated margin
spread falls from about 17 to about 15 (real misses 14.2). Still behind the closing spread on
the margin (by about 5%) and the moneyline on win chance (by about 5%). The pre-game control
variant: between step 2 and the main version.

Added after the first run (2026-12-05): net inputs. Played on top of the step 2 inputs, the
score table flattened the point margins (sd across games 6.2 to 5.1) and worsened the margin
mean miss. The step 2 rates are counted from real games, where a good team spends time ahead
and easing off, so they already carry part of the score effect; the chain then applied it a
second time. "Net inputs" rebuilds the step 2 team and players inputs with the score taken
out (net_frame: each possession's ending counts 1 / the table's factor on that ending at its
cell, multiplier clipped to 0.2 to 5, and its length is divided by the table's length factor),
with the step 2 settings (no re-tuning). Both are reported; the K grid was widened down to 1
after K landed on its smallest value (10) in the first run.

Observed (2026-12-05; seed 42, 400 games per matchup; 936,309 possessions in the fit; about
5 minutes for the whole --check; a rerun repeats exactly). K 10 for the endings, Kp 1 for the
lengths (the 2023-24 log likelihood is flat from K 1 to 30: -1.47463 to -1.47464 against
-1.48045 with no table, 0.0058 a possession, about twice the gain of the step 2 team rates).
The table, late in period 4 (last 0:24 / 1:00-0:24): the side ahead by 1 to 8 ends +1.2 / +0.5
to +1.5 more in free throws, -2.9 to -4.1 / -0.3 to -1.2 in made threes (it runs the clock);
ahead by 9 or more: more turnovers (+0.8 to +1.4). Behind by 20 or more: made threes +0.5 in
the last 0:24, free throws -1.0 (no one fouls). The trailing side's made twos are quicker (length
-0.2 to -0.7 on the log scale), the leading side's slower from 3:00 to 0:24 (+0.2). Earlier in
the game: a few percent, leaders 13 or more ahead -0.03 to -0.16 on made twos. The pre-game
control gives almost the same table (made twos within 0.01).
All 1,231 games (mean miss / pinball; win: log loss / Brier):
  chain players (step 2):       total 14.39 / 5.33, margin 11.16 / 4.22, team 9.13 / 3.39,
                                win 0.619 / 0.215
  players + score:              14.33 / 5.34, 11.25 / 4.20, 9.16 / 3.40, 0.619 / 0.214
  players + score, net inputs:  14.34 / 5.34, 11.13 / 4.16, 9.14 / 3.39, 0.615 / 0.213
  players + score, pre-game:    14.37 / 5.35, 11.28 / 4.21, 9.18 / 3.41, 0.623 / 0.216
  team + score:                 14.53 / 5.40, 11.27 / 4.22, 9.26 / 3.43, 0.623 / 0.217
  team + score, net inputs:     14.52 / 5.40, 11.19 / 4.19, 9.20 / 3.42, 0.620 / 0.215
  league chain + score:         15.89 / 5.91, 12.66 / 4.71, 10.21 / 3.79, 0.693 / 0.250
  regression:                   14.55 / 5.39, 11.13 / 4.17, 9.19 / 3.41, 0.613 / 0.212
  closing line:                 14.14 / 5.22, 10.54 / 3.97, 8.86 / 3.29, 0.582 / 0.199
Inside 10-90 (total, margin, team points): players + score, net inputs 77%, 82%, 80% (step 2
players 76%, 89%, 83%; lines 79%, 81%, 80%). Predicted margin sd across games: step 2 players
6.20, players + score 5.06, net inputs 5.85, regression 7.18, closing spread 7.87. Within one
matchup the simulated margin sd is 14.3 to 14.4 for every score chain (step 2: 17.2) against
real misses of 14.2 to 14.4 around the chain's own forecast; the total's 17.0 against 17.9.
Total bias +0.76 (net inputs) against +0.27 for step 2.
--check (real / step 2 players / players + score / net inputs / league chain + score): sd of the
margin 15.9 / 18.2 / 15.2 / 15.5 / 14.2; margins of 20 or more 21.0% / 28.7% / 18.9% / 19.9% /
16.0%; margin of 5 or less 25.8% / 22.7% / 27.7% / 27.0% / 29.7%; overtime 4.9% / 2.2% / 3.5% /
3.4% / 3.8%; sd of the total 19.8 / 18.7 / 18.9 / 18.8 / 16.9; points per team by period, real
28.5, 28.3, 28.9, 27.5 against net inputs 29.1, 28.7, 28.6, 27.5; points per team 113.7 against
114.3 (step 2 114.0), possessions 99.1 against 100.2; period margin slopes (periods 2, 3, 4) real
-0.056, -0.013, -0.061, step 2 +0.025, +0.028, +0.026, net inputs -0.024, -0.023, -0.082.
Simulation noise (seeds 42 to 45, score chains): sd across seeds 0.01 to 0.03 on mean miss,
0.003 to 0.009 on pinball, 0.001 to 0.003 on log loss. Seed means, players + score, net inputs:
total 14.39 / 5.34, margin 11.11 / 4.16, team points 9.14, win log loss 0.612; players + score:
14.38, 11.24 / 4.20, 9.19, 0.618 (step 2 players, from its review: 14.40, 11.15, 0.619).
Against expectation: (1) the score pulls margins in more than I expected: margin sd 18.2 to
15.2 to 15.5 (expected 16.5 to 17), now a little narrow; margins of 20 or more 19% to 20%
(expected 24% to 25%), now below the real 21.0%; margin of 5 or less 27% to 28%, above the real
25.8%. Within one matchup the simulated margin spread (14.3 to 14.4) now equals the real
misses, against my guess of 15. (2) Overtime rose to 3.4% to 3.5%, the low end of what I
expected, still 30% short of the real 4.9%. The table keeps the end-of-period ending at its
table rate, so a leader running out the clock shows only as fewer made threes, not as more
possessions ending with the clock. (3) Fourth-period points came out exactly right (27.5,
expected unchanged), but periods 1 and 2 are now 0.6 and 0.5 too high: the period 1 cells
learned a training-season period effect (+0.02 to +0.07 on made twos at every margin) that
2024-25 does not have, and the total bias went from +0.3 to +0.8. (4) Played on the step 2
inputs the score made the forecast worse, not better, on the margin mean miss (11.16 to 11.24,
seed means) and flattened point margins (6.2 to 5.1), against my guess of a small flattening:
the step 2 inputs already carry part of the score effect. With net inputs the chain is the
best chain on the margin and win chance: margin mean miss 11.11 and pinball 4.16 (level with the
regression, 11.13 and 4.17; 0.4% and 1.4% ahead of step 2), win log loss 0.612 (level with the
regression 0.613; 1.1% ahead of step 2), total and team points unchanged. (5) The chain still
loses to the closing lines: net inputs, seed 42, margin 5.6% behind the closing spread on mean
miss and 4.7% on pinball, win log loss 5.7% behind the moneyline (seed mean 5.2%), total 1.4%
and 2.2% behind, team points 3.2% and 3.0%. (6) The pre-game control gives almost the same table
as the season control and slightly worse scores, so team strength leaking into the table was
smaller than I feared. (7) The total is untouched (sd 18.8 against 19.8; 77% inside 10-90):
nothing here adds a shared game factor, as expected.
Decision: carry players + score with net inputs forward as the chain for steps 4 to 6.

Review (2026-12-05). Rerun: logs and output files repeat byte for byte. No leak found: the
table is counted on 2020-21 to 2023-24 only, the whole-season control is used for those seasons
only, and the net inputs of a 2024-25 game are sums over earlier games. Net inputs were added
after the first look at 2024-25, so they were checked on a season that is not 2024-25: table
from 2020-21 to 2022-23, the 1,232 games of 2023-24 played before each was played (seeds 42 and
43, means). Step 2 players / players + score / net inputs: margin mean miss 11.17 / 11.27 /
11.13, margin pinball 4.22 / 4.22 / 4.17, win log loss 0.623 / 0.624 / 0.618, total mean miss
15.01 / 15.06 / 15.00, predicted margin sd 5.57 / 4.55 / 5.23. The same order as on 2024-25, so
the gain of net inputs is not a fit to the held season. Also not said above: the spread of team
points went from 13.1 (step 2 players) to 12.2 (net inputs) against a real 12.7, now a little
narrow like the margin; and the total bias rises with the possessions per team (99.95 to 100.19,
real 99.07), the late quick possessions of the table on top of a chain already 1% high.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chain
from nbaprops import chainteams as ct

FIT_SEASONS = ct.TRAIN_SEASONS  # 2020-21 to 2023-24
CHOOSE_FIT, CHOOSE_CHECK = (2021, 2022, 2023), 2024  # K and Kp: tables, then scored on
GRID_K = (1, 3, 10, 30, 100, 300, 1000, 3000)
T, M, NS = len(chain.TIME_CELLS), chain.N_MARGIN, ct.NS


# --------------------------------------------------------------------------- the inputs


def season_rates(tg: pd.DataFrame, st: ct.Settings, mean_len: float):
    """Control for fitting only: each team's rates over its whole season, leaving out the
    game itself, shrunk toward that season's league as in step 2. Returns rates (as
    rate_offsets) and a league frame by game (season shares) for game_offsets."""
    cols = [f"o_{c}" for c in ct.SUMS] + [f"d_{c}" for c in ct.SUMS]
    x = tg[cols].astype(float)
    prior = x.groupby([tg.team.to_numpy(), tg.season.to_numpy()]).transform("sum") - x
    per = tg.groupby("season")[[f"o_{c}" for c in ct.CNT] + ["o_obs", "o_exp"]].sum()
    shares = per[[f"o_{c}" for c in ct.CNT]].to_numpy()
    shares = shares / shares.sum(axis=1, keepdims=True)
    lgs = pd.DataFrame(shares, index=per.index, columns=[f"lg{j}" for j in range(NS)])
    lgs["lg_r"] = (per.o_obs / per.o_exp).to_numpy()
    by_game = tg.drop_duplicates("espn_game_id").set_index("espn_game_id").season
    league = lgs.reindex(by_game.to_numpy())
    league.index = by_game.index
    lg = league.loc[tg.espn_game_id, [f"lg{j}" for j in range(NS)]].to_numpy()
    lg_r = league.loc[tg.espn_game_id, "lg_r"].to_numpy()
    return ct.rate_offsets(prior, lg, lg_r, st.k, st.kp, mean_len), league


def expected(pf: pd.DataFrame, tg: pd.DataFrame, tables: chain.Tables, off, mult):
    """Per possession of pf: the five ending probabilities (given the period clock does not
    run out) and the expected length under the step 2 chain with the team-game offsets off
    (n_tg, 6) and length multipliers mult (n_tg,) of the side with the ball."""
    pos = pd.Series(np.arange(len(tg)), index=tg.espn_game_id + np.where(tg.home, "h", "a"))
    j = pos.reindex(pf.espn_game_id + np.where(pf.home, "h", "a")).to_numpy()
    ok = ~np.isnan(j)
    j = np.where(ok, j, 0).astype(int)
    prob = chain.adjust_ending(tables.ending[pf.start.to_numpy(), pf.band.to_numpy()], off[j])
    p5 = prob[:, ct.SHARE] / prob[:, ct.SHARE].sum(axis=1, keepdims=True)
    return p5, pf.exp.to_numpy() * mult[j], ok


def cells(pf: pd.DataFrame) -> np.ndarray:
    tc = chain.time_cell(pf.period.to_numpy(), pf.left.to_numpy())
    return tc * M + chain.margin_band(pf.margin_start.to_numpy())


# --------------------------------------------------------------------------- the table


@dataclass
class Counts:
    o: np.ndarray  # (cells, 5) observed endings
    e: np.ndarray  # (cells, 5) expected endings
    lo: np.ndarray  # (cells, 5) observed length
    le: np.ndarray  # (cells, 5) expected length
    n: np.ndarray  # (cells, 5) possessions by ending


def count(cell, ending, p5, obs_len, exp_len) -> Counts:
    c = T * M
    o, e, lo, le = (np.zeros((c, NS)) for _ in range(4))
    np.add.at(o, (cell, ending), 1.0)
    for j in range(NS):
        e[:, j] = np.bincount(cell, weights=p5[:, j], minlength=c)
    np.add.at(lo, (cell, ending), obs_len)
    np.add.at(le, (cell, ending), exp_len)
    return Counts(o, e, lo, le, o.copy())


def effect(cn: Counts, k: float, kp: float) -> chain.ScoreEffect:
    """Shrunk log observed over expected, endings and lengths (module docstring)."""
    n = cn.o.sum(axis=1, keepdims=True)
    a = k * cn.e / np.maximum(n, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(n > 0, np.log((cn.o + a) / (cn.e + a)), 0.0)
        mean = cn.le / np.maximum(cn.n, 1.0)
        rho = np.where(cn.n > 0, np.log((cn.lo + kp * mean) / (cn.le + kp * mean)), 0.0)
    out = chain.ScoreEffect.zero()
    out.off[:, :, ct.SHARE] = np.nan_to_num(lam).reshape(T, M, NS)
    out.pace[:, :, ct.SHARE] = np.nan_to_num(rho).reshape(T, M, NS)
    return out


def loglik(eff: chain.ScoreEffect, cell, ending, p5) -> float:
    w = p5 * np.exp(eff.off[:, :, ct.SHARE].reshape(T * M, NS)[cell])
    p = w[np.arange(len(w)), ending] / w.sum(axis=1)
    return float(np.log(p).mean())


def length_error(eff: chain.ScoreEffect, cell, ending, obs_len, exp_len) -> float:
    rho = eff.pace[:, :, ct.SHARE].reshape(T * M, NS)[cell, ending]
    e = np.log(np.maximum(obs_len, 0.5) / exp_len) - rho
    return float((exp_len * e**2).sum() / exp_len.sum())


def choose(inputs: dict, season) -> tuple[float, float, pd.DataFrame]:
    """K by the 2023-24 ending log likelihood and Kp by its length error, with tables counted
    on 2020-21 to 2022-23."""
    fit, chk = np.isin(season, CHOOSE_FIT), season == CHOOSE_CHECK
    cn = count(*(v[fit] for v in inputs.values()))
    a = {k: v[chk] for k, v in inputs.items()}
    rows = [
        (
            "none",
            np.inf,
            loglik(chain.ScoreEffect.zero(), a["cell"], a["ending"], a["p5"]),
            length_error(chain.ScoreEffect.zero(), a["cell"], a["ending"], a["obs"], a["exp"]),
        )
    ]
    for k in GRID_K:
        eff = effect(cn, k, k)
        rows.append(("table", k, loglik(eff, a["cell"], a["ending"], a["p5"]),
                     length_error(eff, a["cell"], a["ending"], a["obs"], a["exp"])))  # fmt: skip
    grid = pd.DataFrame(rows, columns=["version", "k", "loglik", "length_error"])
    tab = grid[grid.version == "table"]
    return float(tab.loc[tab.loglik.idxmax(), "k"]), float(tab.loc[tab.length_error.idxmin(),
                                                                   "k"]), grid  # fmt: skip


def fit_tables(ctx: dict, st: ct.Settings):
    """The main table (season control) and the variant (pre-game players control), with K and
    Kp chosen on the main control; returns both and the choice grid."""
    pf, tg, tables, home = ctx["pf"], ctx["tg"], ctx["tables"], ctx["home"]
    rates_s, league_s = season_rates(tg, st, ctx["mean_len"])
    off_s, mult_s = ct.game_offsets(rates_s, tg, league_s, home)
    off_p, mult_p = ct.game_offsets(ctx["versions"]["players"], tg, ctx["league"], home)
    rows = pf[pf.season.isin(FIT_SEASONS).to_numpy()].reset_index(drop=True)
    cell, ending = cells(rows), rows.ending.to_numpy()
    out = {}
    for name, off, mult in (("season", off_s, mult_s), ("pregame", off_p, mult_p)):
        p5, exp_len, ok = expected(rows, tg, tables, off, mult)
        out[name] = {"cell": cell[ok], "ending": ending[ok], "p5": p5[ok],
                     "obs": rows.obs.to_numpy()[ok], "exp": exp_len[ok]}  # fmt: skip
        out[name + "_season"] = rows.season.to_numpy()[ok]
    k, kp, grid = choose(out["season"], out["season_season"])
    effs = {name: effect(count(*out[name].values()), k, kp) for name in ("season", "pregame")}
    cn = count(*out["season"].values())
    return effs, k, kp, grid, cn, len(out["season"]["cell"])


def table_frame(eff: chain.ScoreEffect, cn: Counts) -> pd.DataFrame:
    """The fitted cells, long: time cell, margin band, possessions, and per ending the
    observed and expected counts, the offset and the length multiplier (log)."""
    rows = []
    for t in range(T):
        for m in range(M):
            c = t * M + m
            r = {"time cell": chain.TIME_CELLS[t], "margin": chain.MARGIN_LABELS[m],
                 "possessions": int(cn.o[c].sum())}  # fmt: skip
            for j, e in enumerate(ct.SHARE):
                name = chain.ENDINGS[e]
                r[f"{name}: observed"] = cn.o[c, j]
                r[f"{name}: expected"] = cn.e[c, j]
                r[f"{name}: offset"] = eff.off[t, m, e]
                r[f"{name}: length"] = eff.pace[t, m, e]
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- net inputs

MULT_CLIP = (0.2, 5.0)  # score multipliers clipped here when reweighting a possession


def net_frame(pf: pd.DataFrame, tables: chain.Tables, eff: chain.ScoreEffect) -> pd.DataFrame:
    """pf with each possession's ending indicator divided by the factor the score table puts
    on that ending's probability at its cell (against the table mix for its start and band),
    and its length divided by the table's length multiplier. Counts and lengths summed from
    this frame estimate a team's rates as if the score had no effect."""
    out = pf.copy()
    cell = cells(pf)
    ending = pf.ending.to_numpy()
    lam = eff.off[:, :, ct.SHARE].reshape(T * M, NS)[cell]
    p0 = tables.ending[pf.start.to_numpy(), pf.band.to_numpy()][:, ct.SHARE]
    p0 = p0 / p0.sum(axis=1, keepdims=True)
    mult = np.exp(lam) / (p0 * np.exp(lam)).sum(axis=1, keepdims=True)
    mine = np.clip(mult[np.arange(len(pf)), ending], *MULT_CLIP)
    for j in range(NS):
        out[f"c{j}"] = (ending == j) / mine
    rho = eff.pace[:, :, ct.SHARE].reshape(T * M, NS)[cell, ending]
    out["obs"] = pf.obs.to_numpy() / np.exp(rho)
    return out


def net_inputs(ctx: dict, st: ct.Settings, eff: chain.ScoreEffect) -> dict:
    """The step 2 team and players inputs rebuilt from net_frame, with the step 2 settings
    (no re-tuning): rates, home court, league and team-game rows."""
    pf = net_frame(ctx["pf"], ctx["tables"], eff)
    games, mean_len = ctx["games"], ctx["mean_len"]
    home = ct.home_court(pf[pf.season < ct.HELD])
    tg = ct.team_games(pf, games)
    league = ct.league_recent(games, tg, home.s_table)
    base = ct.team_rates(tg, league, st.n_last, st.k, st.kp, mean_len)
    pg = ct.player_games(pf, games)
    cols = [f"o_{c}" for c in ct.SUMS] + [f"d_{c}" for c in ct.SUMS]
    pg_prior = ct.prior_sums(pg, "pid", cols, st.n_last)
    players = ct.player_rates(pg_prior, pg, ctx["wf"], tg, league, st.k_player, st.kp_player,
                              mean_len, base)  # fmt: skip
    return {"team": base, "players": players, "tg": tg, "league": league, "home": home}


# --------------------------------------------------------------------------- the run


@dataclass
class Result:
    k: float
    kp: float
    grid: pd.DataFrame
    table: pd.DataFrame
    scores: pd.DataFrame
    sims: dict
    per_game: pd.DataFrame
    notes: dict
    ctx: dict = None  # what step 4 (nbaprops.chainplayers) builds on: the table, net inputs


def margin_notes(fc: dict, sims_t: dict | None, y: dict) -> dict:
    """Spread of the predicted margin across games; within one matchup, the simulated spread
    of the margin against the spread of the real misses around the forecast."""
    out = {"predicted margin sd across games": float(np.std(fc["margin"][0]))}
    out["real margin misses sd"] = float(np.std(y["margin"] - fc["margin"][0]))
    if sims_t is not None:
        out["simulated margin sd within a matchup"] = float(sims_t["margin"].std(axis=1).mean())
        out["simulated total sd within a matchup"] = float(sims_t["total"].std(axis=1).mean())
    out["real total misses sd"] = float(np.std(y["total"] - fc["total"][0]))
    return out


def run(res2: ct.Result, sims: int = ct.SIMS, league_games: int = 20000) -> Result:
    ctx, st = res2.ctx, res2.settings
    effs, k, kp, grid, cn, n_fit = fit_tables(ctx, st)
    tables, tg, league, home = ctx["tables"], ctx["tg"], ctx["league"], ctx["home"]
    jh, ja, y, n = ctx["jh"], ctx["ja"], ctx["y"], len(ctx["held"])
    has = ctx["has_line"]
    fcs = {k2: v for k2, v in ctx["fcs"].items()}  # step 2: league chain, chains, yardsticks
    out_sims, notes = {}, {}
    lg = chain.simulate(tables, league_games, ct.SEED, by_score=effs["season"])
    out_sims["league chain + score"] = lg
    one = ct.from_sims(ct.sim_targets(lg, 1))
    fcs["league chain + score"] = {
        t: (np.repeat(v[0], n), np.repeat(v[1], n, axis=0)) for t, v in one.items() if t != "win"
    }
    fcs["league chain + score"]["win"] = np.repeat(one["win"], n)
    net = net_inputs(ctx, st, effs["season"])
    step2 = {**ctx["versions"], "tg": tg, "league": league, "home": home}
    runs = (("players + score", "players", "season", step2),
            ("team + score", "team", "season", step2),
            ("players + score, pre-game control", "players", "pregame", step2),
            ("players + score, net inputs", "players", "season", net),
            ("team + score, net inputs", "team", "season", net))  # fmt: skip
    for name, version, control, src in runs:
        pos = pd.Series(
            np.arange(len(src["tg"])),
            index=src["tg"].espn_game_id + np.where(src["tg"].home, "h", "a"),
        )
        jh = pos.reindex(ctx["held"].espn_game_id + "h").to_numpy().astype(int)
        ja = pos.reindex(ctx["held"].espn_game_id + "a").to_numpy().astype(int)
        off, mult = ct.game_offsets(src[version], src["tg"], src["league"], src["home"])
        offset = np.repeat(np.stack([off[jh], off[ja]], axis=1), sims, axis=0)
        pace = np.repeat(np.stack([mult[jh], mult[ja]], axis=1), sims, axis=0)
        sim = chain.simulate(tables, n * sims, ct.SEED, offset=offset, pace=pace,
                             by_score=effs[control])  # fmt: skip
        tgt = ct.sim_targets(sim, n)
        fcs[name] = ct.from_sims(tgt)
        out_sims[name] = sim
        notes[name] = margin_notes(fcs[name], tgt, y)
    for name in ("chain players", "chain team", "regression", "closing line"):
        st_t = None
        if name in res2.sims:
            st_t = ct.sim_targets(res2.sims[name], n)
        notes[name] = margin_notes(fcs[name], st_t, y)
    lm = (lg.home_points - lg.away_points).to_numpy()
    notes["league chain + score: mean margin, median, home wins"] = (
        float(lm.mean()),
        float(np.median(lm)),
        float((lm > 0).mean()),
    )
    order = ["league chain", "league chain + score", "chain team", "team + score",
             "team + score, net inputs", "chain players", "players + score",
             "players + score, pre-game control", "players + score, net inputs", "regression",
             "closing line"]  # fmt: skip
    scores = pd.DataFrame({name: ct.score(fcs[name], y, has) for name in order})
    per = ctx["held"][["espn_game_id", "date", "home_team", "away_team", "home_score",
                       "away_score"]].copy()  # fmt: skip
    for name in order[1:]:
        tag = name.replace(" ", "_").replace(",", "").replace("+", "plus")
        per[f"{tag}_total"], per[f"{tag}_margin"] = fcs[name]["total"][0], fcs[name]["margin"][0]
        per[f"{tag}_win"] = fcs[name]["win"]
    notes["possessions in the fit (2020-21 to 2023-24)"] = n_fit
    notes["K (endings), Kp (length)"] = (k, kp)
    tab = table_frame(effs["season"], cn)
    pre = table_frame(effs["pregame"], cn)
    for e in chain.ENDINGS[:-1]:
        tab[f"{e}: offset, pre-game control"] = pre[f"{e}: offset"]
        tab[f"{e}: length, pre-game control"] = pre[f"{e}: length"]
    ctx3 = {"effect": effs["season"], "net": net}
    return Result(k, kp, grid, tab, scores, out_sims, per, notes, ctx3)


def check_columns(res: Result) -> pd.DataFrame:
    return pd.DataFrame({k: chain.summary(v) for k, v in res.sims.items()})


def show_table(tab: pd.DataFrame, cols: list[str], cells_: list[str]) -> str:
    t = tab[tab["time cell"].isin(cells_)].pivot(index="margin", columns="time cell")
    keep = [(c, tc) for c in cols for tc in cells_]
    t = t[keep].reindex(chain.MARGIN_LABELS)
    return t.to_string(float_format="{:+.2f}".format)


def report(res: Result, tidy: Path) -> None:
    print(f"\nstep 3: score table, K {res.k:g} (endings), Kp {res.kp:g} (length), chosen on "
          "2023-24 with tables from 2020-21 to 2022-23")  # fmt: skip
    print(res.grid.to_string(float_format="{:.5f}".format))
    late = ["P4 3:00-1:00", "P4 1:00-0:24", "P4 last 0:24"]
    for col in ("free_throws", "made_three", "turnover"):
        print(f"\noffset (log), {col}, late in period 4, by margin of the side with the ball")
        print(show_table(res.table, [f"{col}: offset"], late))
    print("\nlength multiplier (log), made_two, late in period 4")
    print(show_table(res.table, ["made_two: length"], late))
    print("\nmade_two offset (log) through the game (season control / pre-game control)")
    print(show_table(res.table, ["made_two: offset", "made_two: offset, pre-game control"],
                     ["P1", "P3", "P4 >6:00"]))  # fmt: skip
    for k, v in res.notes.items():
        if isinstance(v, dict):
            v = ", ".join(f"{a} {b:.2f}" for a, b in v.items())
        print(f"{k}: {v}")
    print("\nstep 3 scores, the 1,231 regular-season games of 2024-25 (all have a closing line)")
    print(res.scores.to_string(float_format="{:.4f}".format))
    res.scores.to_csv(tidy / "chain_score_scores.csv")
    res.table.to_csv(tidy / "chain_score_table.csv", index=False)
    res.per_game.to_parquet(tidy / "chain_score_games.parquet", index=False)
