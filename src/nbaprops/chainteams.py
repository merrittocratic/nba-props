"""Entry point: python -m nbaprops.chainteams --tidy-dir data/tidy_long [--sims 400]

Step 2 of the Markov chain work (2026-12-05): team strength and pace for a matchup. The
chain of nbaprops.chain plays the league-average game; here every game gets its two teams.
Per team and per game, from earlier games only:

  - how its offense ends possessions (made two, made three, miss and defensive rebound,
    turnover, free throws) and how its defense makes opponents end them, as shares of its
    possessions relative to the league;
  - its pace: real possession length over the length the league tables expect for the same
    start, ending and time band, on offense and on defense.

Rates are counts over the team's last N games (across seasons, so a new season starts from
the end of the last one) plus counts over the season to date (recent games count twice),
shrunk toward the league with K pseudo-possessions. "The league" is the league over the
1,230 games before the game's date, so a drift since the table seasons (more threes in
2024-25) comes in as well. N and K are chosen on 2020-21 to 2023-24 only, by the log
likelihood of each game's real endings and the squared error of its pace (choose_settings).

The chain combines offense and defense on the log-odds scale: for the home offense against
the away defense, each ending's probability from the league table (start, time band) is
multiplied by exp(off + def + home + drift) and the five non-period endings are scaled back
to their table total, so the period clock is untouched. off = log(team share / recent
league), def the same for the defense, drift = log(recent league / table league), home =
log(home offense share / all) from the table seasons. Lengths are multiplied by
pace_off * pace_def * home_pace / recent league pace. Points given the ending stay league.

Three ways to get the per-team numbers, all scored:
  (a) team: the team's own rates above.
  (b) players: on-floor rates of each player (the team's endings and pace while he is on
      the floor, the same N, season-to-date and shrinkage rule with its own K), averaged
      over the players of the game weighted by their walk-forward predicted minutes (the
      ahead model, walkforward_ahead_tuned.parquet). An absent player is not in the average.
  (c) team plus per-36: (a), with the made-three ending shifted by log of the players'
      predicted threes per 240 minutes (walk-forward per-36 rate times predicted minutes)
      against the team's usual over its last N games, and made two and free throws by the
      same ratio for points other than threes. This is where an absence changes the team.
The players in a game are the rows the walk-forward file has for it: players who appeared,
so who sits is taken as known (inactives are known before tip-off, a coach's DNP is not).

Scored on the 1,231 regular-season games of 2024-25, each simulated --sims times before it
is played: game total, margin and each team's points (mean miss of the simulated median,
pinball loss over 19 quantiles 0.05 to 0.95), win probability (log loss, Brier), and the
--check spreads. Yardsticks: the league-average chain of step 1 (no home court), a plain
regression of home and away points on the same team rates (numpy least squares, fitted on
the games of 2020-21 to 2023-24; ranges from its training residuals), and the closing total,
spread and moneyline (median over books in each game's last snapshot before its tip-off, from
game_lines.parquet; a yardstick, never an input) for the games that have them. Lines have
ranges from their 2023-24 residuals. The regression as first built (raw points on both
teams' offsets plus five
league-drift columns) ran 4.5 points low on the 2024-25 total. A second design (points less
the league's points per team over the 1,230 games before the date, no drift columns) was
chosen inside the training seasons (fit 2020-21 to 2022-23, checked on 2023-24: total miss
15.32 against 15.40, margin 11.26 against 11.50) and is the yardstick; the first is still
shown, as "regression, first design". Outputs: chain_team_scores.csv,
chain_team_scores_lines.csv, chain_team_games.parquet and (from chain --check)
chain_check_teams.csv in --tidy-dir.

Expected (written 2026-12-05 before the first run). Game total, mean miss: league chain
about 15.9, team chain (a) about 15.4, regression about 15.2, closing total about 14.6.
Margin: league chain about 12.7, (a) about 11.0, regression about 10.8, closing spread
about 10.4. Team points: league chain about 10.2, (a) about 9.5. Win probability: the
league chain gives one half for every game (log loss 0.693, Brier 0.250); (a) about 0.630
and 0.220; regression about 0.625 and 0.218; moneyline about 0.605 and 0.210. Pinball:
the chain's own spread inside one matchup is about 16.5 on the total against a real miss
spread nearer 18.5, so its ranges are too narrow on the total and its pinball 1% to 3%
behind the regression there; on the margin the step 1 chain was already too wide and team
gaps add to it, so its margin pinball is also a little behind. (b) within 1% of (a), a
little worse because on-floor rates are noisier; (c) a little better than (a), about 0.5%
on the margin and team points, since it sees absences. --check: the spread of the total
rises from 16.8 to 18 to 19 (real 19.8); the margin from 17.0 to about 18 (real 15.9, so
further off); overtime stays about 2.4% or falls (real 4.9%); averages within 1%. The
chain should land between the league chain and the regression and behind the lines on every
measure; I do not expect it to beat the regression on the mean, only to give the ranges
and joint outcomes the regression cannot.

Observed (2026-12-05, after review; tables and settings from seasons before 2024-25; 400
games per matchup, 1,231 games; about 100 seconds for the whole --check; a rerun repeats
exactly). Settings chosen on 2020-21 to 2023-24: last N 20 games, K 3000 possessions for the
ending mix, 1000 for pace; players K 1000 and 100. The team rates are weak per possession: the
log likelihood of the endings moves from -1.48806 (league) to -1.48539 (team) and -1.48513
(players), and the pace error from 0.00473 to 0.00361 and 0.00349. Home court: made threes
+1.2%, made twos +0.6%, free throws +1.4%, misses -1.3% (log scale), pace level.
All 1,231 games (mean miss / pinball; chain columns team, players, team+per-36):
  total: league chain 15.89 / 5.92; chain 14.57 / 5.41, 14.39 / 5.33, 14.56 / 5.39;
    regression 14.55 / 5.39 (first design 15.09 / 5.58); closing total 14.14 / 5.22.
  margin: league chain 12.66 / 4.69; chain 11.15 / 4.23, 11.16 / 4.22, 11.19 / 4.26;
    regression 11.13 / 4.17; closing spread 10.54 / 3.97.
  team points: league chain 10.21 / 3.78; chain 9.23 / 3.42, 9.13 / 3.39, 9.24 / 3.43;
    regression 9.19 / 3.41; lines 8.86 / 3.29.
  win (log loss / Brier): league chain 0.692 / 0.250; chain 0.621 / 0.215, 0.619 / 0.214,
    0.611 / 0.212; regression 0.613 / 0.212; moneyline 0.582 / 0.199.
  inside 10-90: chain total 76%, margin 88%, team points 83% (regression 81%, 79%, 80%;
    lines 79%, 80%, 80%).
Every game of 2024-25 has a closing line, so the line table is the same 1,231 games.
Simulation noise (seeds 42 to 45, 400 games per matchup, sd across seeds): 0.02 to 0.04 on
the total's mean miss, 0.02 to 0.05 on the margin's, 0.002 on log loss. Seed means: total
14.54 team, 14.40 players, 14.54 team+per-36; margin 11.15, 11.15, 11.21; log loss 0.622,
0.619, 0.610. Differences under about 0.5% between chain versions are noise.
--check (real / league chain / team / players / team+per-36): spread of the total 19.8 /
16.8 / 18.4 / 18.7 / 19.3; of the margin 15.9 / 17.0 / 18.1 / 18.2 / 19.2; margins of 20 or
more 21.0% / 25.1% / 28.5% / 28.7% / 31.4%; margin of 5 or less 25.8% / 24.5% / 23.0% /
22.7% / 21.6%; overtime 4.9% / 2.4% / 2.2% / 2.2% / 2.0%; possessions per team sd 5.2 / 3.8
/ 4.5 / 4.6 / 4.4; points per team within 0.3%; made threes 13.7% of endings against 13.5%
(team chain); fourth-period points 27.5 against 28.4.
Against expectation: (1) the chain is better than I expected on the total: the players chain
is 1.1% ahead of the regression on mean miss and on pinball, 1.8% and 2.2% behind the closing
total; the team chain is level with the regression. I expected it behind the regression.
(2) The margin is where it loses: 5.8% (team) to 6.2% (team+per-36) behind the closing spread
on mean miss, 6.2% to 7.2% on pinball, and 1.3% to 2.3% behind the regression on pinball,
because its ranges are too wide (88% inside 10-90) and its point margins too timid (sd of the
predicted margin 5.9 against 7.2 for the regression and 7.9 for the spread). Win chance: 5.0%
(team+per-36) to 6.7% (team) behind the moneyline on log loss. (3) The players version is the
best chain on the total and team points (about 1% better than team, beyond the noise) and level
with it on the margin, against my guess that it would be a little worse. With last game's
players in place of this game's it scores 14.42 on the total and 11.15 on the margin, so it
does not lean on knowing who appeared. (4) The per-36 shift helps win chance (1.5% on log
loss over team, beyond the noise) but not the mean total or margin, and widens every spread;
it also overstates the home side (margin bias +1.2). Its gain comes from this game's players:
with last game's players it is worse than no shift (log loss 0.641). (5) The margin spread
moved further from the real one, as expected, and overtime fell; both are step 3.
Review (2026-12-05): the closing-line yardstick first took the median over every "close"
snapshot a game was in, which included in-play prices for 825 of the 1,231 games (12% of rows
after tip-off). It now takes the last snapshot before tip-off (total 14.09 to 14.14, margin
10.51 to 10.54, log loss 0.580 to 0.582). The shrinkage weight for pace (mean expected length)
now comes from the seasons before 2024-25 only (14.5786 to 14.5774 seconds; the chain numbers
moved within the simulation noise).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chain

HELD = 2025  # 2024-25, scored; nothing later is read
TRAIN_SEASONS = (2021, 2022, 2023, 2024)  # where N and K are chosen and the regression fits
LINE_RESID_SEASON = 2024  # closing-line ranges from the 2023-24 residuals
SHARE = [i for i, e in enumerate(chain.ENDINGS) if e != "end_period"]  # the five endings
NS = len(SHARE)
LEAGUE_WINDOW = 1230  # games before the date that make "the league"
GRID_N = (5, 10, 20, 40)
GRID_K = (100, 300, 1000, 3000, 10000)
QUANTILES = np.array([round(0.05 * i, 2) for i in range(1, 20)])
MAX_SHIFT = 0.3  # per-36 shift in (c) clipped to +-0.3 on the log scale
SIMS = 400
SEED = 42


# --------------------------------------------------------------------------- loading


def load(tidy: Path, players: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regular-season possessions of games that reached four periods, seasons to HELD, and
    one row per game: espn_game_id, date (Eastern), season, home_team, away_team, scores."""
    cols = ["espn_game_id", "season", "possession", "period", "start_seconds", "offense_home",
            "start_kind", "ending", "points", "length", "margin_start"]  # fmt: skip
    if players:
        cols += ["offense_players", "defense_players"]
    p = pd.read_parquet(tidy / "possessions.parquet", columns=cols)
    p = p[p.season <= HELD]
    g = pd.read_parquet(tidy / "games.parquet")
    g = g[(g.season_type == 2) & (g.season <= HELD)].copy()
    g["espn_game_id"] = g.espn_game_id.astype(str)
    p = p[p.espn_game_id.isin(set(g.espn_game_id))]
    p = p[p.groupby("espn_game_id").period.transform("max") >= chain.REGULATION]
    g = g[g.espn_game_id.isin(set(p.espn_game_id))]
    g["date"] = g.tip_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    keep = ["espn_game_id", "date", "season", "home_team", "away_team", "home_score",
            "away_score"]  # fmt: skip
    return p, g[keep].sort_values(["date", "espn_game_id"]).reset_index(drop=True)


def expected_length(tables: chain.Tables) -> np.ndarray:
    """Mean real length the chain would draw for (start, ending, band); nan if none."""
    s, e, b = len(chain.STARTS), len(chain.ENDINGS), chain.N_BANDS
    out = np.full((s, e, b), np.nan)
    for si in range(s):
        for ei in range(e):
            for bi in range(b):
                pool = tables.lengths.get((si, ei, bi), tables.lengths.get((-1, ei, bi)))
                if pool is not None:
                    out[si, ei, bi] = pool.mean()
    return out


def possession_frame(poss: pd.DataFrame, tables: chain.Tables) -> pd.DataFrame:
    """Coded possessions that did not end the period: game, home flag, one column per
    ending (c0..c4), real and expected length; player lists if loaded."""
    src = poss.sort_values(["espn_game_id", "possession"], kind="stable").reset_index(drop=True)
    p = chain.prepare(src)
    p["home"] = src.offense_home.to_numpy()
    p["exp"] = expected_length(tables)[p.start, p.ending, p.band]
    for c in ("offense_players", "defense_players", "margin_start"):
        if c in src:
            p[c] = src[c].to_numpy()
    p = p[(p.ending != chain.END_PERIOD) & np.isfinite(p.exp)].reset_index(drop=True)
    for j, e in enumerate(SHARE):
        p[f"c{j}"] = (p.ending == e).astype(float)
    p["obs"] = p.length
    return p


CNT = [f"c{j}" for j in range(NS)]
SUMS = CNT + ["obs", "exp"]


def team_games(p: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game: offense sums (o_*) and the defense's (d_*, the opponent's
    offense), sorted by team and date."""
    side = p.groupby(["espn_game_id", "home"])[SUMS].sum()
    rows = []
    for home in (True, False):
        o = side.xs(home, level="home").add_prefix("o_")
        d = side.xs(not home, level="home").add_prefix("d_")
        t = games.assign(team=games.home_team if home else games.away_team, home=home)
        rows.append(t.join(o, on="espn_game_id").join(d, on="espn_game_id"))
    tg = pd.concat(rows, ignore_index=True).dropna(subset=["o_obs", "d_obs"])
    return tg.sort_values(["team", "date"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- rates


def prior_sums(df: pd.DataFrame, key: str, cols: list[str], n_last: int) -> pd.DataFrame:
    """For each row (df sorted by key, then date): sums of cols over the key's previous
    n_last rows (across seasons) plus over its earlier rows of the same season. The row's
    own values are never included."""
    x = df[cols].astype(float)
    excl = x.groupby(df[key].to_numpy()).cumsum() - x
    last = excl - excl.groupby(df[key].to_numpy()).shift(n_last).fillna(0.0)
    season = x.groupby([df[key].to_numpy(), df.season.to_numpy()]).cumsum() - x
    return last + season


def league_recent(games: pd.DataFrame, tg: pd.DataFrame, s_table: np.ndarray) -> pd.DataFrame:
    """Per game: the league's ending shares (lg0..lg4) and pace ratio (lg_r) over the
    LEAGUE_WINDOW games played before its date. No earlier games: the table's shares, 1."""
    per = tg.groupby("espn_game_id")[[f"o_{c}" for c in SUMS]].sum()
    g = games.join(per, on="espn_game_id")
    x = g[[f"o_{c}" for c in SUMS]].fillna(0.0).to_numpy()
    cum = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
    idx = np.searchsorted(g.date.to_numpy(), g.date.to_numpy(), side="left")
    lo = np.maximum(idx - LEAGUE_WINDOW, 0)
    s = cum[idx] - cum[lo]
    n = s[:, :NS].sum(axis=1, keepdims=True)
    share = np.where(n > 0, s[:, :NS] / np.maximum(n, 1), s_table)
    ratio = np.where(s[:, NS + 1] > 0, s[:, NS] / np.maximum(s[:, NS + 1], 1e-9), 1.0)
    out = pd.DataFrame(share, columns=[f"lg{j}" for j in range(NS)])
    out["lg_r"] = ratio
    # points per team over the same games (final scores), for the league-relative regression
    pts = np.vstack([[0.0], np.cumsum((g.home_score + g.away_score).to_numpy(float))[:, None]])
    k = idx - lo
    out["lg_pts"] = np.where(k > 0, (pts[idx, 0] - pts[lo, 0]) / np.maximum(2 * k, 1), np.nan)
    out["espn_game_id"] = g.espn_game_id.to_numpy()
    return out.set_index("espn_game_id")


def shrunk(counts: np.ndarray, lg: np.ndarray, k: float) -> np.ndarray:
    """Log offset of shares shrunk toward the league with k pseudo-possessions."""
    share = (counts + k * lg) / (counts.sum(axis=1, keepdims=True) + k)
    return np.log(share) - np.log(lg)


def shrunk_pace(obs, exp, lg_r, k: float, mean_len: float) -> np.ndarray:
    """Log pace offset (real over expected length, against the league), k possessions."""
    w = k * mean_len
    obs, exp, lg_r = (np.asarray(x, float) for x in (obs, exp, lg_r))
    return np.log((obs + w * lg_r) / (exp + w)) - np.log(lg_r)


def rate_offsets(prior: pd.DataFrame, lg: np.ndarray, lg_r, k, kp, mean_len, pre="") -> dict:
    """off (n,5), def (n,5), poff (n,), pdef (n,) from prior sums o_*/d_*."""
    o = prior[[f"{pre}o_{c}" for c in CNT]].to_numpy()
    d = prior[[f"{pre}d_{c}" for c in CNT]].to_numpy()
    return {
        "off": shrunk(o, lg, k),
        "def": shrunk(d, lg, k),
        "poff": shrunk_pace(prior[f"{pre}o_obs"], prior[f"{pre}o_exp"], lg_r, kp, mean_len),
        "pdef": shrunk_pace(prior[f"{pre}d_obs"], prior[f"{pre}d_exp"], lg_r, kp, mean_len),
    }


@dataclass
class Home:
    off: np.ndarray  # (2, 5) log offsets for the home ([0]) and away ([1]) offense
    pace: np.ndarray  # (2,) log pace offsets
    s_table: np.ndarray  # (5,) the table seasons' ending shares


def home_court(p_train: pd.DataFrame) -> Home:
    c = p_train.groupby("home")[SUMS].sum()
    allc = c[CNT].sum().to_numpy()
    s_all = allc / allc.sum()
    r_all = c.obs.sum() / c.exp.sum()
    off, pace = np.zeros((2, NS)), np.zeros(2)
    for i, home in enumerate((True, False)):
        row = c.loc[home]
        off[i] = np.log(row[CNT].to_numpy(float) / row[CNT].sum() / s_all)
        pace[i] = np.log(row.obs / row.exp / r_all)
    return Home(off, pace, s_all)


def game_offsets(rates: dict, side: pd.DataFrame, league: pd.DataFrame, home: Home):
    """Per team-game row: log offsets (n, 6 endings) and length multiplier (n,) for that
    team's offense against its opponent's defense. rates holds off/def/poff/pdef per row of
    side (team-game rows); the opponent is the other row of the same game."""
    key = side.espn_game_id.to_numpy() + np.where(side.home, "h", "a")
    opp = side.espn_game_id.to_numpy() + np.where(side.home, "a", "h")
    pos = pd.Series(np.arange(len(side)), index=key)
    j = pos.reindex(opp).to_numpy()
    ok = ~np.isnan(j)
    j = np.where(ok, j, 0).astype(int)
    lg = league.loc[side.espn_game_id, [f"lg{i}" for i in range(NS)]].to_numpy()
    lg_r = league.loc[side.espn_game_id, "lg_r"].to_numpy()
    h = np.where(side.home.to_numpy(), 0, 1)
    opp_def = np.where(ok[:, None], rates["def"][j], 0.0)
    opp_pdef = np.where(ok, rates["pdef"][j], 0.0)
    five = rates["off"] + opp_def + home.off[h] + np.log(lg) - np.log(home.s_table)
    off = np.zeros((len(side), len(chain.ENDINGS)))
    off[:, SHARE] = five
    mult = np.exp(rates["poff"] + opp_pdef + np.log(lg_r) + home.pace[h])
    return off, mult


def ending_loglik(off: np.ndarray, counts: np.ndarray, s_table: np.ndarray) -> float:
    """Mean log likelihood per possession of the real endings under the table's shares
    moved by the offsets (the start and time band left out)."""
    w = s_table * np.exp(off[:, SHARE])
    p = w / w.sum(axis=1, keepdims=True)
    return float((counts * np.log(p)).sum() / counts.sum())


def pace_error(mult: np.ndarray, obs, exp) -> float:
    """Squared error of the log pace, weighted by expected length."""
    e = np.log(np.asarray(obs) / np.asarray(exp)) - np.log(mult)
    return float((np.asarray(exp) * e**2).sum() / np.asarray(exp).sum())


# --------------------------------------------------------------------------- players


def player_games(p: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per player and game with on-floor sums: o_* over possessions his team had
    while he was on the floor (at their start), d_* over the opponent's. Sorted by player
    and date."""
    parts = []
    vals = p[SUMS].to_numpy(float)
    gid = p.espn_game_id.to_numpy()
    for col, pre in (("offense_players", "o_"), ("defense_players", "d_")):
        lists = p[col].to_numpy()
        lens = np.fromiter((len(x) for x in lists), int, len(lists))
        rows = np.repeat(np.arange(len(p)), lens)
        df = pd.DataFrame(vals[rows], columns=[pre + c for c in SUMS])
        df["pid"] = np.concatenate(lists).astype(str)
        df["espn_game_id"] = gid[rows]
        parts.append(df.groupby(["pid", "espn_game_id"]).sum())
    pg = parts[0].join(parts[1], how="outer").fillna(0.0).reset_index()
    pg = pg.merge(games[["espn_game_id", "date", "season"]], on="espn_game_id")
    return pg.sort_values(["pid", "date"], kind="stable").reset_index(drop=True)


def load_walkforward(tidy: Path) -> pd.DataFrame:
    cols = ["espn_game_id", "espn_player_id", "team", "season", "pred_minutes",
            "pred_rate36_pts", "pred_rate36_fg3m"]  # fmt: skip
    wf = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet", columns=cols)
    wf = wf[wf.season <= HELD].rename(columns={"espn_player_id": "pid"})
    wf["pid"] = wf.pid.astype(str)
    wf["espn_game_id"] = wf.espn_game_id.astype(str)
    wf["pred_minutes"] = wf.pred_minutes.clip(lower=0.0)
    return wf


def player_rates(pg_prior, pg, wf, tg, league, k, kp, mean_len, fallback: dict) -> dict:
    """(b): each player's shrunk on-floor offsets at the game, averaged over the team's
    walk-forward rows weighted by predicted minutes. A team-game with no walk-forward rows
    keeps the fallback (team) rates; a player with no row for the game counts as league."""
    lg = league.loc[pg.espn_game_id, [f"lg{i}" for i in range(NS)]].to_numpy()
    lg_r = league.loc[pg.espn_game_id, "lg_r"].to_numpy()
    r = rate_offsets(pg_prior, lg, lg_r, k, kp, mean_len)
    cols = [f"off{j}" for j in range(NS)] + [f"def{j}" for j in range(NS)] + ["poff", "pdef"]
    pr = pd.DataFrame(np.column_stack([r["off"], r["def"], r["poff"], r["pdef"]]), columns=cols)
    pr["pid"], pr["espn_game_id"] = pg.pid.to_numpy(), pg.espn_game_id.to_numpy()
    m = wf.merge(pr, on=["pid", "espn_game_id"], how="left").fillna({c: 0.0 for c in cols})
    m = m[m.pred_minutes > 0]
    w = m.pred_minutes.to_numpy()
    agg = pd.DataFrame(m[cols].to_numpy() * w[:, None], columns=cols)
    agg["w"], agg["espn_game_id"], agg["team"] = w, m.espn_game_id.to_numpy(), m.team.to_numpy()
    agg = agg.groupby(["espn_game_id", "team"]).sum()
    agg[cols] = agg[cols].div(agg.w, axis=0)
    a = agg.reindex(pd.MultiIndex.from_arrays([tg.espn_game_id, tg.team]))
    has = a.w.notna().to_numpy()
    out = {
        "off": np.where(has[:, None], a[cols[:NS]].to_numpy(), fallback["off"]),
        "def": np.where(has[:, None], a[cols[NS : 2 * NS]].to_numpy(), fallback["def"]),
        "poff": np.where(has, a.poff.to_numpy(), fallback["poff"]),
        "pdef": np.where(has, a.pdef.to_numpy(), fallback["pdef"]),
        "covered": has,
    }
    return out


def per36_shift(wf: pd.DataFrame, tg: pd.DataFrame, games: pd.DataFrame, n_last: int):
    """(c): log ratio of the players' predicted threes (and other points) per 240 minutes
    to the team's mean over its previous n_last games; (n, 2) for tg rows, 0 if unknown."""
    t = wf[wf.pred_minutes > 0].copy()
    t["t3"] = t.pred_rate36_fg3m * t.pred_minutes / 36
    t["oth"] = (t.pred_rate36_pts - 3 * t.pred_rate36_fg3m).clip(lower=0) * t.pred_minutes / 36
    g = t.groupby(["espn_game_id", "team"])[["t3", "oth", "pred_minutes"]].sum().reset_index()
    g[["t3", "oth"]] = g[["t3", "oth"]].mul(240 / g.pred_minutes, axis=0)
    g = g.merge(games[["espn_game_id", "date"]], on="espn_game_id")
    g = g.sort_values(["team", "date"], kind="stable")
    usual = g.groupby("team")[["t3", "oth"]].transform(
        lambda s: s.shift(1).rolling(n_last, min_periods=1).mean()
    )
    shift = np.log(g[["t3", "oth"]].to_numpy() / usual.to_numpy())
    shift = np.clip(np.nan_to_num(shift, nan=0.0, posinf=0.0, neginf=0.0), -MAX_SHIFT, MAX_SHIFT)
    s = pd.DataFrame(shift, columns=["s3", "so"], index=[g.espn_game_id, g.team])
    s = s.reindex(pd.MultiIndex.from_arrays([tg.espn_game_id, tg.team]))
    return s.fillna(0.0).to_numpy()


def with_per36(rates: dict, shift: np.ndarray) -> dict:
    off = rates["off"].copy()
    off[:, chain.ENDINGS.index("made_three")] += shift[:, 0]
    off[:, chain.ENDINGS.index("made_two")] += shift[:, 1]
    off[:, chain.ENDINGS.index("free_throws")] += shift[:, 1]
    return {**rates, "off": off}


# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    n_last: int
    k: float
    kp: float
    k_player: float
    kp_player: float
    grid: pd.DataFrame  # every setting tried, with its training loss


def team_rates(tg, league, n_last, k, kp, mean_len) -> dict:
    prior = prior_sums(tg, "team", [f"o_{c}" for c in SUMS] + [f"d_{c}" for c in SUMS], n_last)
    lg = league.loc[tg.espn_game_id, [f"lg{i}" for i in range(NS)]].to_numpy()
    lg_r = league.loc[tg.espn_game_id, "lg_r"].to_numpy()
    return rate_offsets(prior, lg, lg_r, k, kp, mean_len)


def choose_settings(tg, league, home, mean_len, pg, wf) -> Settings:
    """N and K by the log likelihood of the real endings, K for pace by the pace error, on
    the team-games of TRAIN_SEASONS only."""
    tr = tg.season.isin(TRAIN_SEASONS).to_numpy()
    counts = tg[[f"o_{c}" for c in CNT]].to_numpy()[tr]
    obs, exp = tg.o_obs.to_numpy()[tr], tg.o_exp.to_numpy()[tr]
    rows = []
    for n in GRID_N:
        for k in GRID_K:
            off, mult = game_offsets(team_rates(tg, league, n, k, k, mean_len), tg, league, home)
            rows.append(("team", n, k, ending_loglik(off[tr], counts, home.s_table),
                         pace_error(mult[tr], obs, exp)))  # fmt: skip
    grid = pd.DataFrame(rows, columns=["version", "n_last", "k", "loglik", "pace_error"])
    n_best = int(grid.loc[grid.loglik.idxmax(), "n_last"])
    k_best = float(grid.loc[grid.loglik.idxmax(), "k"])
    kp_best = float(grid[grid.n_last == n_best].sort_values("pace_error").k.iloc[0])
    base = team_rates(tg, league, n_best, k_best, kp_best, mean_len)
    pg_prior = prior_sums(pg, "pid", [f"o_{c}" for c in SUMS] + [f"d_{c}" for c in SUMS], n_best)
    prow = []
    for k in GRID_K:
        r = player_rates(pg_prior, pg, wf, tg, league, k, k, mean_len, base)
        off, mult = game_offsets(r, tg, league, home)
        prow.append(("players", n_best, k, ending_loglik(off[tr], counts, home.s_table),
                     pace_error(mult[tr], obs, exp)))  # fmt: skip
    pgrid = pd.DataFrame(prow, columns=grid.columns)
    kpl = float(pgrid.loc[pgrid.loglik.idxmax(), "k"])
    kppl = float(pgrid.sort_values("pace_error").k.iloc[0])
    # the league (all offsets zero) on the same rows, for scale
    zero = np.zeros((tr.sum(), len(chain.ENDINGS)))
    lg_row = ("league", 0, 0.0, ending_loglik(zero, counts, home.s_table),
              pace_error(np.ones(tr.sum()), obs, exp))  # fmt: skip
    grid = pd.concat([grid, pgrid, pd.DataFrame([lg_row], columns=grid.columns)])
    return Settings(n_best, k_best, kp_best, kpl, kppl, grid.reset_index(drop=True))


# --------------------------------------------------------------------------- forecasts

TARGETS = ("total", "margin", "home", "away")


def sim_targets(sim: pd.DataFrame, n: int) -> dict:
    """(n, sims) arrays of each target from simulate() rows grouped game by game."""
    h = sim.home_points.to_numpy().reshape(n, -1).astype(float)
    a = sim.away_points.to_numpy().reshape(n, -1).astype(float)
    return {"total": h + a, "margin": h - a, "home": h, "away": a}


def from_sims(t: dict) -> dict:
    """Forecast from simulated games: median as the point, 19 quantiles, home win share."""
    out = {k: (np.median(v, axis=1), np.quantile(v, QUANTILES, axis=1).T) for k, v in t.items()}
    out["win"] = (t["margin"] > 0).mean(axis=1)
    return out


def simulate_matchups(tables, off_h, off_a, mult_h, mult_a, sims: int, seed: int = SEED):
    """Every game played sims times with its own offsets; sims rows per game, in order."""
    offset = np.repeat(np.stack([off_h, off_a], axis=1), sims, axis=0)
    pace = np.repeat(np.stack([mult_h, mult_a], axis=1), sims, axis=0)
    return chain.simulate(tables, len(off_h) * sims, seed, offset=offset, pace=pace)


def regression_features(rates: dict, tg: pd.DataFrame, held: pd.DataFrame, league, home,
                        drift: bool = True):  # fmt: skip
    """Per game: both teams' offense, defense and pace offsets, and (drift) the league's
    shares and pace against the table seasons."""
    key = pd.Series(np.arange(len(tg)), index=tg.espn_game_id + np.where(tg.home, "h", "a"))
    cols = []
    for tag in ("h", "a"):
        j = key.reindex(held.espn_game_id + tag).to_numpy().astype(int)
        cols += [rates["off"][j], rates["def"][j], rates["poff"][j][:, None],
                 rates["pdef"][j][:, None]]  # fmt: skip
    lg = league.loc[held.espn_game_id]
    if drift:
        cols += [np.log(lg[[f"lg{i}" for i in range(NS)]].to_numpy()) - np.log(home.s_table),
                 np.log(lg.lg_r.to_numpy())[:, None]]  # fmt: skip
    return np.column_stack(cols + [np.ones((len(held), 1))])


def from_residuals(point: dict, resid: dict) -> dict:
    """Forecast from a point per target plus the quantiles of training residuals."""
    out = {k: (point[k], point[k][:, None] + np.quantile(resid[k], QUANTILES)[None]) for k in point}
    r = np.sort(resid["margin"])
    out["win"] = 1 - np.searchsorted(r, -point["margin"], side="right") / len(r)
    return out


def regression(rates, tg, games, league, home, train_mask, held_mask, relative=True) -> dict:
    """Least squares of home and away points on the team rates; ranges from residuals.
    relative (the yardstick): points less the league's points per team over the games
    before the date, without the drift columns. relative=False is the first design: raw
    points with the drift columns (it extrapolated badly; catalog I1)."""
    xt = regression_features(rates, tg, games[train_mask], league, home, drift=not relative)
    yt = games.loc[train_mask, ["home_score", "away_score"]].to_numpy(float)
    lg_t = league.loc[games.espn_game_id[train_mask], "lg_pts"].to_numpy() if relative else 0.0
    lg_h = league.loc[games.espn_game_id[held_mask], "lg_pts"].to_numpy() if relative else 0.0
    yt = yt - np.reshape(lg_t, (-1, 1))
    beta = np.linalg.lstsq(xt, yt, rcond=None)[0]
    rt = yt - xt @ beta
    xh = regression_features(rates, tg, games[held_mask], league, home, not relative) @ beta
    xh = xh + np.reshape(lg_h, (-1, 1))
    point = {"total": xh.sum(1), "margin": xh[:, 0] - xh[:, 1], "home": xh[:, 0], "away": xh[:, 1]}
    resid = {"total": rt.sum(1), "margin": rt[:, 0] - rt[:, 1], "home": rt[:, 0], "away": rt[:, 1]}
    return from_residuals(point, resid)


def implied(ml) -> np.ndarray:
    ml = np.asarray(ml, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ml > 0, 100 / (ml + 100), -ml / (-ml + 100))


def closing_lines(tidy: Path, game_ids=None) -> pd.DataFrame:
    """Median over books in the last snapshot before tip-off: total, home spread, no-vig
    home win chance. A "close" snapshot is slate-wide (one hour before each tip time of the
    day), so a game is also in snapshots taken after it tipped (in-play prices, which know
    the score) and in earlier ones; only its latest snapshot before its tip is used, as in
    nbaprops.wide. game_ids: keep these games only (nothing after 2024-25 is looked at)."""
    cols = ["kind", "espn_game_id", "snapshot_ts", "minutes_before_tip", "home_spread", "total",
            "home_ml", "away_ml"]  # fmt: skip
    gl = pd.read_parquet(tidy / "game_lines.parquet", columns=cols)
    gl = gl[(gl.kind == "close") & (gl.minutes_before_tip > 0) & gl.espn_game_id.notna()].copy()
    gl["espn_game_id"] = gl.espn_game_id.astype(str)
    if game_ids is not None:
        gl = gl[gl.espn_game_id.isin(set(game_ids))]
    gl = gl[gl.snapshot_ts == gl.groupby("espn_game_id").snapshot_ts.transform("max")].copy()
    h, a = implied(gl.home_ml), implied(gl.away_ml)
    gl["win"] = h / (h + a)
    out = gl.groupby("espn_game_id")[["total", "home_spread", "win"]].median()
    out.index = out.index.astype(str)
    return out.dropna()


def line_points(lines: pd.DataFrame) -> dict:
    t, s = lines.total.to_numpy(), lines.home_spread.to_numpy()
    return {"total": t, "margin": -s, "home": (t - s) / 2, "away": (t + s) / 2}


def actual(games: pd.DataFrame) -> dict:
    h, a = games.home_score.to_numpy(float), games.away_score.to_numpy(float)
    return {"total": h + a, "margin": h - a, "home": h, "away": a}


def pinball(y: np.ndarray, q: np.ndarray) -> float:
    """Pinball loss averaged over rows and the 19 quantiles."""
    d = y[:, None] - q
    return float(np.maximum(QUANTILES * d, (QUANTILES - 1) * d).mean())


def score(fc: dict, y: dict, rows=None) -> dict:
    """Mean miss, pinball and share inside 10-90 per target (team points: home and away
    together), and log loss and Brier of the home win chance."""
    rows = slice(None) if rows is None else rows
    out = {}
    for name, keys in (("total", ["total"]), ("margin", ["margin"]),
                       ("team points", ["home", "away"])):  # fmt: skip
        yy = np.concatenate([y[k][rows] for k in keys])
        pt = np.concatenate([fc[k][0][rows] for k in keys])
        q = np.concatenate([fc[k][1][rows] for k in keys])
        out[f"{name}: mean miss"] = float(np.abs(yy - pt).mean())
        out[f"{name}: bias"] = float((pt - yy).mean())
        out[f"{name}: pinball"] = pinball(yy, q)
        out[f"{name}: inside 10-90"] = float(((yy >= q[:, 1]) & (yy <= q[:, 17])).mean())
    win = (y["margin"][rows] > 0).astype(float)
    p = np.clip(fc["win"][rows], 1e-3, 1 - 1e-3)
    out["win: log loss"] = float(-(win * np.log(p) + (1 - win) * np.log(1 - p)).mean())
    out["win: Brier"] = float(((p - win) ** 2).mean())
    out["games"] = int(len(win))
    return out


# --------------------------------------------------------------------------- the run


@dataclass
class Result:
    settings: Settings
    scores: pd.DataFrame  # every game of HELD, chain versions, league chain, regression
    scores_lines: pd.DataFrame  # the games with a closing line, every method
    sims: dict  # name -> simulate() table (league: one shared set; others: sims per game)
    per_game: pd.DataFrame  # point forecasts and win chance per game and method
    notes: dict
    ctx: dict = None  # what step 3 (nbaprops.chainscore) builds on: tables, inputs, forecasts


def run(tidy: Path, sims: int = SIMS, league_games: int = 20000) -> Result:
    p, games = load(tidy, players=True)
    tables = chain.fit(p[p.season < HELD])
    pf = possession_frame(p, tables)
    pf["season"] = pf.espn_game_id.map(games.set_index("espn_game_id").season)
    mean_len = float(pf.exp[pf.season < HELD].mean())  # seasons before the held one only
    home = home_court(pf[pf.season < HELD])
    tg = team_games(pf, games)
    league = league_recent(games, tg, home.s_table)
    pg = player_games(pf, games)
    wf = load_walkforward(tidy)
    st = choose_settings(tg, league, home, mean_len, pg, wf)
    base = team_rates(tg, league, st.n_last, st.k, st.kp, mean_len)
    pg_prior = prior_sums(pg, "pid", [f"o_{c}" for c in SUMS] + [f"d_{c}" for c in SUMS], st.n_last)
    players = player_rates(pg_prior, pg, wf, tg, league, st.k_player, st.kp_player, mean_len, base)
    shift = per36_shift(wf, tg, games, st.n_last)
    versions = {"team": base, "players": players, "team_per36": with_per36(base, shift)}

    held_mask = (games.season == HELD).to_numpy()
    held = games[held_mask].reset_index(drop=True)
    y = actual(held)
    n = len(held)
    pos = pd.Series(np.arange(len(tg)), index=tg.espn_game_id + np.where(tg.home, "h", "a"))
    jh = pos.reindex(held.espn_game_id + "h").to_numpy().astype(int)
    ja = pos.reindex(held.espn_game_id + "a").to_numpy().astype(int)

    fcs, out_sims = {}, {}
    lg_sim = chain.simulate(tables, league_games, SEED)
    one = from_sims(sim_targets(lg_sim, 1))
    fcs["league chain"] = {k: (np.repeat(v[0], n), np.repeat(v[1], n, axis=0))
                           for k, v in one.items() if k != "win"}  # fmt: skip
    fcs["league chain"]["win"] = np.repeat(one["win"], n)
    out_sims["league chain"] = lg_sim
    for name, r in versions.items():
        off, mult = game_offsets(r, tg, league, home)
        sim = simulate_matchups(tables, off[jh], off[ja], mult[jh], mult[ja], sims)
        fcs[f"chain {name}"] = from_sims(sim_targets(sim, n))
        out_sims[f"chain {name}"] = sim
    train_mask = games.season.isin(TRAIN_SEASONS).to_numpy()
    # the yardstick: chosen inside the training seasons (fit 2020-21 to 2022-23, checked on
    # 2023-24) after the first design ran 4.5 points low on the 2024-25 total; both shown
    fcs["regression"] = regression(base, tg, games, league, home, train_mask, held_mask)
    fcs["regression, first design"] = regression(
        base, tg, games, league, home, train_mask, held_mask, relative=False
    )

    lines = closing_lines(tidy, games.espn_game_id)
    lr = games[games.season == LINE_RESID_SEASON].join(lines, on="espn_game_id", how="inner")
    resid = {k: actual(lr)[k] - line_points(lr)[k] for k in TARGETS}
    hl = held.join(lines, on="espn_game_id")
    has = hl.total.notna().to_numpy()
    fl = from_residuals(line_points(hl.fillna({"total": 0.0, "home_spread": 0.0})), resid)
    fl["win"] = hl.win.fillna(0.5).to_numpy()
    fcs["closing line"] = fl

    scores = pd.DataFrame({k: score(v, y) for k, v in fcs.items() if k != "closing line"})
    scores_lines = pd.DataFrame({k: score(v, y, has) for k, v in fcs.items()})
    per = held[["espn_game_id", "date", "home_team", "away_team", "home_score", "away_score"]]
    per = per.assign(has_line=has)
    for k, v in fcs.items():
        tag = k.replace(" ", "_")
        per = per.assign(**{f"{tag}_total": v["total"][0], f"{tag}_margin": v["margin"][0],
                            f"{tag}_win": v["win"]})  # fmt: skip
    held_tg = tg.season.to_numpy() == HELD
    notes = {
        "possessions in tables": tables.n,
        "team-games": len(tg),
        "player-games": len(pg),
        "held games": n,
        "held games with a closing line": int(has.sum()),
        "line residual games (2023-24)": len(lr),
        "held team-games covered by walk-forward rows": float(players["covered"][held_tg].mean()),
        "held team-games with a per-36 shift": float((np.abs(shift[held_tg]).sum(1) > 0).mean()),
        "per-36 shift sd (threes, other points)": shift[held_tg].std(axis=0).round(3).tolist(),
        "home offsets (made two .. free throws)": home.off[0].round(3).tolist(),
        "home pace offset": round(float(home.pace[0]), 4),
        "mean expected length (s)": round(mean_len, 2),
    }
    ctx = {"tables": tables, "pf": pf, "tg": tg, "league": league, "home": home,
           "mean_len": mean_len, "versions": versions, "games": games, "held": held, "y": y,
           "jh": jh, "ja": ja, "has_line": has, "fcs": fcs, "wf": wf}  # fmt: skip
    return Result(st, scores, scores_lines, out_sims, per, notes, ctx)


def check_columns(res: Result) -> pd.DataFrame:
    """chain.summary() of every simulated set, for the --check table."""
    return pd.DataFrame({k: chain.summary(v) for k, v in res.sims.items()})


def report(res: Result, tidy: Path, write: bool = True) -> None:
    st = res.settings
    print(f"settings (chosen on {TRAIN_SEASONS[0] - 1}-{TRAIN_SEASONS[-1] % 100:02d}): "
          f"last N {st.n_last}, K {st.k:g}, K pace {st.kp:g}, players K {st.k_player:g}, "
          f"players K pace {st.kp_player:g}")  # fmt: skip
    print(st.grid.to_string(float_format="{:.5f}".format))
    for k, v in res.notes.items():
        print(f"{k}: {v}")
    print("\nall regular-season games of 2024-25")
    print(res.scores.to_string(float_format="{:.4f}".format))
    print("\ngames with a closing line")
    print(res.scores_lines.to_string(float_format="{:.4f}".format))
    if not write:  # step 3 runs on top: the step 2 files are left as they are
        return
    res.scores.to_csv(tidy / "chain_team_scores.csv")
    res.scores_lines.to_csv(tidy / "chain_team_scores_lines.csv")
    res.per_game.to_parquet(tidy / "chain_team_games.parquet", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nbaprops.chainteams", description=__doc__)
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--sims", type=int, default=SIMS)
    args = ap.parse_args(argv)
    report(run(args.tidy_dir, args.sims), args.tidy_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
