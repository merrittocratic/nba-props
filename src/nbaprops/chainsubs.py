"""Entry point: python -m nbaprops.chain --tidy-dir data/tidy_long --check (step 5 runs on top
of steps 2 to 4; it plays the step 3 chain, so there is no separate entry point).

Step 5 of the Markov chain work (2026-12-05): substitutions, who is on the floor. Step 4 laid
the real lineups on the simulated clock. Here a rule puts five players a side on the floor
through the simulated game, so the chain makes its own minutes. The team chain is players +
score with net inputs (catalog I2); its games play exactly as in step 3 (the rule draws from
its own generator and only watches the possessions).

The rule (the simplest version the plan asks for first):
  pattern: each player's usual on-floor share in each of the 48 game minutes, from his earlier
    games only (stints as played): last N games plus the season to date (recent games twice,
    as in steps 2 and 4), shrunk with K pseudo-games toward the league's average pattern for
    players of his minutes band (training seasons). An overtime minute takes the pattern of the
    same minute of the last five of period 4.
  scaled to his predicted minutes: the pattern is scaled (capped at 1 a minute) so it sums to
    his walk-forward predicted minutes, times a game factor exp(sigma z - sigma^2 / 2), z one
    normal draw per player and simulated game (a coach's night, foul trouble, a matchup: the
    spread the pattern alone cannot give).
  five on the floor: at each moment the team's shares are scaled so they sum to five (capped
    at 1). That is the player's target chance of being on the floor now.
  moves at dead balls and period breaks (plan findings 3 and 4): after each possession, each
    team looks at a change with alpha times the counted chance that its five changes after the
    ending just played, in the time cell of the next possession (chain.TIME_CELLS), with a
    blowout flag (period 4, margin 13 or more), counted on training seasons; it looks at up to
    n players, n drawn from the counted numbers changed. Key = logit(target) + gamma x (minutes
    behind his target so far) + tau x a Gumbel draw. The lowest keys on the floor go out for the
    highest keys on the bench, pair by pair, only where the bench key is ahead by more than
    delta (so the five often stays). At a period break any of the five may change by the same
    rule; the game starts with the five highest keys.
  blowout override: in period 4 with a margin of 13 or more, a player's target is the counted
    on-floor share of a player of his rank (by predicted minutes within the roster) for the
    time cell, margin band (13-19, 20-24, 25 or more) and whether his team leads (training
    seasons); the ending mix stays at team level (step 3), as the step 3 review asked.
N and K are chosen on 2020-21 to 2023-24 by the squared error of the pattern (scaled to the
real minutes) against the real minute-by-minute on-floor share. alpha, delta, tau and sigma
are chosen on 2023-24 (the training season nearest the held one, its games simulated with
CHOOSE_SIMS games per matchup, the earlier-games roster) by minutes pinball; gamma is fixed at
1 (1, 2 and 4 gave the same minutes in a development run). Fouls are not in the rule: the chain
does not draw who commits a foul.

Two rosters, both scored:
  appeared: the walk-forward rows of the game, the players who appeared, as steps 2 to 4 used.
    It knows who played (no late scratches, every listed player gets on), and the team's
    minutes sum to 240.
  earlier games: the players with a walk-forward row for the team in its last LOOKBACK games or
    earlier this season, with this game's predicted minutes where he has a row, else his latest
    earlier prediction. Each is available in a simulated game with the counted chance for which
    of the team's last LOOKBACK games he appeared in (32 cells, 0 = none of them; training
    seasons), at least five a side. The honest pre-game roster: who plays is drawn, not known.
    A row is scored on the simulated games where its player was available, so the chain, like
    the ahead model, gives minutes for a player who plays; a player new to the team has no row
    on the roster and scores 0 minutes.
A third run, appeared roster without the blowout override, shows what the override does.

Scored per player-game on the walk-forward rows of the 1,231 games of 2024-25, 400 simulated
games per matchup, seed 42: minutes against the box score. Mean miss of the method's own point
(the simulated median for the chain), mean miss of the mean and of the median, root mean square
miss, pinball over 19 quantiles, share inside 10-90, bias; all rows and split by games with a
final margin of 20 or more. Yardsticks on the same rows: the ahead model's predicted minutes
(ranges from nbaprops.simulate version A; the statmodel rows have no minutes range and B's equal
A's) and the same predictions scaled so each team's appearing players sum to 240 (ranges scaled
alike; it knows who appeared, like the chain on that roster).
--check adds a minutes table (chain_check_subs.csv): minutes per player-game, their spread and
tails, the top five players' minutes in blowouts and other games, the share of team possessions
that start with a new five, runs of one five and new fives at period starts, real against each
roster. Outputs in --tidy-dir: chain_subs_scores.csv, chain_subs_rows.parquet,
chain_subs_grid.csv, chain_check_subs.csv.

Expected (written 2026-12-05 before the first run; catalog I4). Yardsticks computed before
writing this, on the 26,331 rows: ahead model mean miss 4.73 minutes on its mean point, 4.70 on
version A's median, pinball 1.766, 83.8% inside 10-90; scaled to 240, mean miss 4.51 (4.8% ahead,
from knowing who appeared). N 20 to 40 games, K 3 to 10. gamma about 1, sigma 0.15 to 0.3. Chain
on the appeared roster: mean miss 4.45 to 4.55 on the median point (level with or a little ahead
of the 240 scaling, about 4% ahead of the ahead model), pinball about 1.70, inside 10-90 78% to
84%. Chain on the earlier-games roster: 3% to 7% behind the ahead model (4.9 to 5.1, bias -0.5 to
-1 minute). In games with a final margin of 20 or more a little better against the ahead model
than elsewhere, only a little since a blowout is not known before it. --check: a new five in 9%
to 10% of team possessions (real 9.6%), runs of one five about 10 possessions, a new five at
60% to 80% of period starts (real 75.9%), sd of minutes 10.5 to 11 (real 11.0), 36 or more
minutes about 12% (real 12.3%), the top five play less in simulated blowouts. The team games
repeat step 3 exactly.

Design changes after a look at 2024-25 (disclosed): the first version (forced swaps at the
counted rate, a fresh five at every period break, Gumbel scale 1, an earlier-games roster of
the last five games with everyone available) was run on 2024-25 with 40 games per matchup and
one setting (gamma 1, sigma 0.2). It gave mean miss 4.66 and pinball 1.786 on the appeared
roster (inside 10-90 65%; players predicted 28 minutes or more 1.3 minutes low, the bench high)
and 5.37 and 2.120 on the earlier-games roster (14.4 players a side against 10.7 who appear;
1,049 rows of players back from an absence off the roster). Development looks on the same data
(the rule's seconds against its own targets; the targets themselves were right) led to the
strict swaps with delta, alpha, tau, the period-break swaps, the season-to-date roster and the
appearance chances. The settings of the final rule were then chosen on 2023-24 only.

Observed (2026-12-05; seed 42, 400 games per matchup, the whole --check 41 minutes and 7.1 GB at
its peak, of which the 54-setting grid on 2023-24 about 25 minutes; the team games repeat step
3 exactly for all three runs; the step 1 to 4 files are unchanged). Pattern: N 5, K 10 (squared
error 0.1419 against 0.1872 for a flat pattern scaled to the minutes; N 5 is the shortest window
offered). Rule (2023-24, 50 games per matchup): alpha 3, delta 2, tau 0.5, sigma 0.2, pinball
1.987; delta, tau and sigma are at the low edge of their grids, but the surface is flat (the 54
settings span 1.987 to 2.120; alpha 3 or 6 with sigma 0.2 all within 0.012). 18.3 players a side
on the earlier-games roster; 423 of the 26,331 rows (real mean 13.5 minutes) are off it.
Minutes, all rows (mean miss of own point / of the mean / of the median, root mean square,
pinball, inside 10-90, bias):
  chain, appeared roster:              4.524 / 4.526 / 4.524, 5.880, 1.748, 64%, -0.19
  chain, earlier-games roster:         4.994 / 5.040 / 4.994, 6.684, 1.946, 69%, -0.09
  chain, appeared roster, no override: 4.490 / 4.476 / 4.490, 5.889, 1.747, 65%, -0.15
  ahead model:                         4.733 / 4.733 / 4.702, 6.216, 1.766, 84%, +0.04
  ahead model scaled to 240:           4.507 / 4.507 / 4.505, 5.884, 1.683, 82%, -0.13
Final margin 20 or more (6,246 rows), mean miss of the median and pinball: appeared 4.216 and
1.638, no override 4.391 and 1.716, earlier games 4.902 and 1.912, ahead model 4.826 and 1.787,
scaled to 240 4.392 and 1.627. Under 20: 4.620 and 1.782, 4.521 and 1.757, 5.022 and 1.956, 4.664
and 1.759, 4.540 and 1.700. Predicted 28 minutes or more: appeared 4.030 (bias -0.76), no
override 3.918 (+0.24), ahead model 3.959, scaled to 240 3.956; under 28: 4.781, 4.788, 5.089,
4.791 (the chain inside 10-90 only 56% there).
--check (real / appeared / earlier games / appeared, no override; every row weighs the same):
minutes per player-game 22.57 / 22.52 / 22.80 / 22.52; sd 10.85 / 9.85 / 10.49 / 10.45; 36 or
more 11.7% / 8.5% / 10.8% / 10.9%; 40 or more 2.7% / 2.5% / 4.0% / 3.7%; under 10 15.3% / 12.7%
/ 13.2% / 14.1%; top five (by predicted minutes) in games decided by 20 or more 27.7 / 27.8 /
28.0 / 30.7, in other games 31.4 / 30.7 / 30.8 / 30.9; a new five in 8.5% / 13.7% / 13.4% /
13.6% of team possessions (not period starts); runs of one five 9.9 / 6.9 / 7.1 / 7.0
possessions; a new five at 80% / 65% / 65% / 64% of period breaks.
Against expectation: (1) on the appeared roster the point is as expected (4.52, 3.8% ahead of
the ahead model median against median, 4.4% mean against mean, 5.4% on root mean square), but
it only matches the plain 240 scaling (0.4% behind on mean miss, level on root mean square): the
gain over the ahead model is knowing who appeared, not the rule. (2) Its ranges are much too
narrow (64% inside 10-90, expected 78% to 84%; 56% for players predicted under 28 minutes), so
its pinball, 1.748, is only 1.0% ahead of the ahead model and 3.9% behind the 240 scaling. The
grid on 2023-24 chose the smallest game factor, so the spread the rule lacks is not the kind a
factor on the target gives. (3) The honest earlier-games roster is 6.2% behind the ahead model
on mean miss (expected 3% to 7%), 7.5% on root mean square and 10.2% on pinball, with almost no
bias (expected -0.5 to -1: the appearance chances work on average); 1.6% behind in games decided
by 20 or more, 7.7% in the rest. (4) The blowout override
makes simulated blowouts real (the top five play 27.8 minutes in them, real 27.7; 30.7 without
it) and wins in games decided by 20 or more (4.22 against 4.39 without it), but costs more in
the other games (4.62 against 4.52) and plays the top players 0.76 minutes low overall: without
it the chain is 0.8% better on mean miss and level on pinball. Against the ahead model the
chain does much better in blowouts (12.6% ahead, median against median) than elsewhere (0.9%),
more than the "little" expected, but so does the 240 scaling (9.0%): the ahead model's minutes
run 1.1 high in blowouts. (5) Lineups churn too much: a new five in 13.7% of team possessions
against 8.5%, runs of 6.9 possessions against 9.9; period breaks 65% against 80%. The grid
chose alpha 3 (three times the counted chance of looking at a change) because tracking the
targets needs it; at alpha 1 the top players run short. (6) sd of minutes 9.85 against 10.85,
36 or more minutes 8.5% against 11.7%.
Where the chain loses: to the 240 scaling on every measure but root mean square (mean miss
0.4%, pinball 3.9%), to the ahead model on the honest roster everywhere (6.2% to 10.2%), on
range width, and on lineup churn. The fitted hazard model the plan offers for a poor simple rule
was not built: on its point measures the simple rule is level with the yardstick that knows the
same roster; its faults are the ranges and the churn (see catalog I4).
Review (2026-12-05): three fixes, then the whole --check rerun twice with identical files. (a)
The override ranked a player by his roster slot, but its table is counted by rank among the
players who appeared; on the earlier-games roster (18 a side, about 11 available) that gave the
wrong row. It now ranks among the players available in the simulated game. The appeared roster
is unchanged to the last digit; the earlier-games roster went from 4.992 / 6.737 / 1.957 (mean
miss, root mean square, pinball) to the figures above, and its top five in simulated blowouts
from 29.4 minutes to 28.0. The chosen settings did not change. (b) The --check column of the
earlier-games roster weighted a row by how often its player was available, so likely players
counted more (minutes 23.94, 36 or more 13.6%); every row now weighs the same. (c) New fives
at period starts were counted over every period end, the last one of the game included; they
are now counted over the breaks where the game goes on (66% became 65%). No leak found: a
game's rosters, patterns and appearance chances are the same with every later stint and
walk-forward row removed (three dates checked). Seed noise (seed 43, same settings): mean miss
moves by 0.005 or less, pinball by 0.001, so the gaps above are not noise.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chain
from nbaprops import chainplayers as cp
from nbaprops import chainteams as ct

MINUTES = 48
OT_MINUTE = 43  # an overtime minute takes the pattern of minute 43.. of regulation
ON = [f"m{m}" for m in range(MINUTES)]
GRID_N = (5, 10, 20, 40)
GRID_K = (1, 3, 10, 30)
BAND_EDGES = [12.0, 20.0, 26.0, 31.0, 35.0]  # minutes bands for the league pattern
LOOKBACK = 5  # earlier-games roster: the team's last 5 games
BLOW_MARGIN = 13  # the blowout flag and override: period 4, margin 13 or more
BLOW_EDGES = [19.5, 24.5]  # override bands: 13-19, 20-24, 25 or more
P4_CELLS = range(4, 9)  # chain.TIME_CELLS of period 4
MAX_RANK = 13  # rank 13 and deeper share one row of the override table
GAMMA = 1.0  # key per minute behind the target (1, 2 and 4 gave the same minutes in a dev look)
GRID_ALPHA = (1.0, 3.0, 6.0)  # dead balls the rule looks at, times the counted change rate
GRID_DELTA = (2.0, 3.0, 5.0)  # a bench key must be ahead by more than this to come in
GRID_TAU = (0.5, 1.0)  # scale of the Gumbel draw in the keys
GRID_SIGMA = (0.2, 0.35, 0.5)  # sd of the game factor on a player's target
CHOOSE_SEASON = 2024  # 2023-24
CHOOSE_SIMS = 50
PRIOR_APPEAR = 20.0  # pseudo-counts pulling a thin appearance cell to the pooled chance
PRIOR_RATE = 50.0  # pseudo-counts pulling a thin change-rate cell to its time cell's rate
DAY = 100000  # key = player code * DAY + day number


# --------------------------------------------------------------------------- patterns


def stint_minutes(tidy: Path, games: pd.DataFrame) -> pd.DataFrame:
    """One row per player and game (stints as played): seconds on the floor in each game
    minute (m0..m47), overtime seconds, minutes, home flag; sorted by player and date."""
    s = pd.read_parquet(tidy / "stints.parquet",
                        columns=["espn_game_id", "start_seconds", "end_seconds", "home_players",
                                 "away_players"],
                        filters=[("espn_game_id", "in", list(games.espn_game_id))])  # fmt: skip
    s["espn_game_id"] = s.espn_game_id.astype(str)
    parts = []
    for col, home in (("home_players", True), ("away_players", False)):
        lens = s[col].map(len).to_numpy()
        pid = np.concatenate(s[col].to_numpy()).astype(str)
        parts.append(pd.DataFrame({"r": np.repeat(np.arange(len(s)), lens), "home": home,
                                   "pid": pid}))  # fmt: skip
    x = pd.concat(parts, ignore_index=True)
    gid = s.espn_game_id.to_numpy()[x.r]
    code, uniq = pd.factorize(pd.Series(gid) + "|" + x.pid + "|" + x.home.astype(str))
    a, b = s.start_seconds.to_numpy(float)[x.r], s.end_seconds.to_numpy(float)[x.r]
    out = np.zeros((len(uniq), MINUTES + 1))
    for m in range(MINUTES):
        ov = np.clip(np.minimum(b, 60.0 * m + 60) - np.maximum(a, 60.0 * m), 0, 60)
        out[:, m] = np.bincount(code, ov, len(uniq))
    out[:, MINUTES] = np.bincount(code, np.clip(b - np.maximum(a, 2880.0), 0, None), len(uniq))
    parts = pd.Series(uniq).str.split("|", expand=True)
    pg = pd.DataFrame(out, columns=ON + ["ot"])
    pg["espn_game_id"], pg["pid"], pg["home"] = parts[0], parts[1], parts[2] == "True"
    pg["minutes"] = out.sum(axis=1) / 60.0
    pg = pg.merge(games[["espn_game_id", "date", "season"]], on="espn_game_id")
    return pg.sort_values(["pid", "date"], kind="stable").reset_index(drop=True)


class History:
    """Sums of a player's minute-by-minute seconds over his games before a date: last n games
    plus the season to date (as ct.prior_sums), from cumulative sums."""

    def __init__(self, pg: pd.DataFrame, cols=ON):
        self.pindex = pd.Index(pd.unique(pg.pid))
        self.pc = self.pindex.get_indexer(pg.pid)
        self.day = pg.date.to_numpy().astype("datetime64[D]").astype(np.int64)
        self.key = self.pc * DAY + self.day
        self.season = pg.season.to_numpy()
        x = np.column_stack([pg[list(cols)].to_numpy(float), np.ones(len(pg))])
        self.C = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
        self.first = np.searchsorted(self.key, np.arange(len(self.pindex)) * DAY)
        blk = np.r_[True, (self.pc[1:] != self.pc[:-1]) | (self.season[1:] != self.season[:-1])]
        self.season_first = np.maximum.accumulate(np.where(blk, np.arange(len(pg)), 0))

    def asof(self, pid, date, season, n_last: int) -> np.ndarray:
        """(rows, cols + 1): the sums (seconds by minute by default) and the game count;
        zeros for no earlier game. Step 6 uses other columns (share and rate counts)."""
        pc = self.pindex.get_indexer(pd.Index(pid).astype(str))
        day = np.asarray(date).astype("datetime64[D]").astype(np.int64)
        j = np.searchsorted(self.key, np.maximum(pc, 0) * DAY + day, side="left") - 1
        ok = (pc >= 0) & (j >= 0) & (self.pc[np.maximum(j, 0)] == pc)
        j = np.maximum(j, 0)
        lo = np.maximum(j - n_last + 1, self.first[np.maximum(pc, 0)])
        out = self.C[j + 1] - self.C[lo]
        same = self.season[j] == np.asarray(season)
        out = out + np.where(same[:, None], self.C[j + 1] - self.C[self.season_first[j]], 0.0)
        return np.where(ok[:, None], out, 0.0)


def band_of(minutes) -> np.ndarray:
    return np.searchsorted(BAND_EDGES, np.asarray(minutes, float))


def league_shape(pg: pd.DataFrame) -> np.ndarray:
    """(bands, 48) average on-floor share by minute of players in each minutes band."""
    b = band_of(pg.minutes)
    x = pg[ON].to_numpy() / 60.0
    return np.vstack([x[b == i].mean(axis=0) for i in range(len(BAND_EDGES) + 1)])


def pattern(sums: np.ndarray, k: float, shape: np.ndarray, band) -> np.ndarray:
    """(rows, 48) on-floor share by minute, shrunk with k pseudo-games of the band's shape."""
    return (sums[:, :MINUTES] / 60.0 + k * shape[band]) / (sums[:, MINUTES:] + k)


def scale_to(p: np.ndarray, target) -> np.ndarray:
    """p scaled by c per row so that sum(min(1, c p)) is the target (minutes, at most 48)."""
    target = np.minimum(np.asarray(target, float), (p > 0).sum(axis=1) - 1e-6)
    lo, hi = np.zeros(len(p)), np.full(len(p), 1e4)
    for _ in range(50):
        mid = (lo + hi) / 2
        big = np.minimum(1.0, mid[:, None] * p).sum(axis=1) > target
        hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    return np.minimum(1.0, lo[:, None] * p)


def choose_pattern(pg: pd.DataFrame, hist: History, shape: np.ndarray):
    """N and K by the squared error of the pattern scaled to the real minutes against the
    real on-floor share by minute, on the player-games of the training seasons."""
    tr = pg[pg.season.isin(ct.TRAIN_SEASONS) & (pg.minutes >= 1)].reset_index(drop=True)
    real = tr[ON].to_numpy() / 60.0
    rows = []
    for n in GRID_N:
        sums = hist.asof(tr.pid, tr.date, tr.season, n)
        for k in GRID_K:
            q = scale_to(pattern(sums, k, shape, band_of(tr.minutes)), tr.minutes)
            rows.append((n, k, float(((q - real) ** 2).mean()), len(tr)))
    flat = scale_to(np.ones_like(real), tr.minutes)  # no pattern, for scale
    rows.append((0, 0, float(((flat - real) ** 2).mean()), len(tr)))
    grid = pd.DataFrame(rows, columns=["n_last", "k", "squared error", "player-games"])
    best = grid[grid.n_last > 0].sort_values("squared error").iloc[0]
    return int(best.n_last), float(best.k), grid


# --------------------------------------------------------------------------- rosters


@dataclass
class Roster:
    """Per game (in the order of the games given), side (0 home, 1 away) and slot (rank by
    predicted minutes): target pattern Q (games, 2, slots, 48), valid, rank, and the slot of
    each player (index pid|game|side -> slot)."""

    Q: np.ndarray
    valid: np.ndarray
    avail: np.ndarray  # chance the slot's player is available (1 on the appeared roster)
    rank: np.ndarray
    slots: pd.Series
    size: float  # mean players a side


def walk_rows(tidy: Path, games: pd.DataFrame) -> pd.DataFrame:
    cols = ["espn_game_id", "espn_player_id", "team", "season", "fold", "minutes",
            "pred_minutes"]  # fmt: skip
    wf = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet", columns=cols)
    wf = wf[wf.season <= ct.HELD].rename(columns={"espn_player_id": "pid"})
    wf["pid"], wf["espn_game_id"] = wf.pid.astype(str), wf.espn_game_id.astype(str)
    wf["pred_minutes"] = wf.pred_minutes.clip(lower=0.0)
    g = games[["espn_game_id", "date", "home_team", "away_team"]]
    wf = wf.merge(g, on="espn_game_id")
    wf["side"] = np.where(wf.team == wf.home_team, 0, np.where(wf.team == wf.away_team, 1, -1))
    return wf[wf.side >= 0].reset_index(drop=True)


def earlier_roster(sel: pd.DataFrame, games: pd.DataFrame, wf: pd.DataFrame) -> pd.DataFrame:
    """(espn_game_id, side, pid, pred_minutes, bits, appeared): the team's players of its last
    LOOKBACK games and of its earlier games this season; bits marks which of the last LOOKBACK
    he appeared in (1 = the last game, 2 = the one before, ...; 0 = none of them); this game's
    prediction where he has a row, else his latest earlier one; appeared: he has a row in this
    game (used only to count the appearance table on training seasons)."""
    tgm = pd.concat([games.assign(team=games.home_team), games.assign(team=games.away_team)])
    tgm = tgm.sort_values(["team", "date"], kind="stable")
    seen = wf[["espn_game_id", "team", "pid"]]
    parts = []
    for lag in range(1, LOOKBACK + 1):
        prev = tgm.groupby("team").espn_game_id.shift(lag)
        m = pd.DataFrame({"espn_game_id": tgm.espn_game_id, "team": tgm.team, "prev": prev})
        m = m[m.espn_game_id.isin(set(sel.espn_game_id)) & m.prev.notna()]
        m = m.merge(seen.rename(columns={"espn_game_id": "prev"}), on=["prev", "team"])
        parts.append(m.assign(bits=2 ** (lag - 1)))
    first = wf.groupby(["team", "season", "pid"], as_index=False).date.min()
    now = tgm[tgm.espn_game_id.isin(set(sel.espn_game_id))][["espn_game_id", "team", "season",
                                                             "date"]]  # fmt: skip
    m = now.merge(first.rename(columns={"date": "first"}), on=["team", "season"])
    parts.append(m[m["first"] < m.date][["espn_game_id", "team", "pid"]].assign(bits=0))
    r = pd.concat(parts).groupby(["espn_game_id", "team", "pid"], as_index=False).bits.sum()
    r = r.merge(sel[["espn_game_id", "date", "home_team"]], on="espn_game_id")
    r["side"] = np.where(r.team == r.home_team, 0, 1)
    cur = wf[["espn_game_id", "pid", "pred_minutes"]]
    r = r.merge(cur, on=["espn_game_id", "pid"], how="left")
    r["appeared"] = r.pred_minutes.notna()
    last = wf[["pid", "date", "pred_minutes"]].rename(columns={"pred_minutes": "last_pred"})
    r = pd.merge_asof(r.sort_values("date"), last.sort_values("date"), on="date", by="pid",
                      allow_exact_matches=False)  # fmt: skip
    r["pred_minutes"] = r.pred_minutes.fillna(r.last_pred).fillna(0.0)
    return r[["espn_game_id", "side", "pid", "pred_minutes", "bits", "appeared"]]


def appear_table(tr: pd.DataFrame) -> np.ndarray:
    """(2 ** LOOKBACK,) chance a roster player appears, by which of the team's last LOOKBACK
    games he appeared in; counted on earlier_roster rows of training-season games."""
    n = np.bincount(tr.bits, minlength=2**LOOKBACK).astype(float)
    a = np.bincount(tr.bits, tr.appeared.astype(float), minlength=2**LOOKBACK)
    pooled = a.sum() / max(n.sum(), 1.0)
    return (a + PRIOR_APPEAR * pooled) / (n + PRIOR_APPEAR)


def build_roster(members: pd.DataFrame, sel: pd.DataFrame, hist: History, n_last: int, k: float,
                 shape: np.ndarray, appear: np.ndarray | None = None) -> Roster:  # fmt: skip
    """members: espn_game_id, side, pid, pred_minutes (and bits, with appear) for the games of
    sel. Without appear every member is available."""
    m = members.merge(sel[["espn_game_id", "date", "season"]], on="espn_game_id")
    m["g"] = pd.Index(sel.espn_game_id).get_indexer(m.espn_game_id)
    m = m.sort_values(["g", "side", "pred_minutes", "pid"], ascending=[True, True, False, True],
                      kind="stable").reset_index(drop=True)  # fmt: skip
    m["slot"] = m.groupby(["g", "side"]).cumcount()
    n_slots = int(m.slot.max()) + 1
    sums = hist.asof(m.pid, m.date, m.season, n_last)
    q = scale_to(pattern(sums, k, shape, band_of(m.pred_minutes)), m.pred_minutes)
    Q = np.zeros((len(sel), 2, n_slots, MINUTES), np.float32)
    valid = np.zeros((len(sel), 2, n_slots), bool)
    g, s, sl = m.g.to_numpy(), m.side.to_numpy(), m.slot.to_numpy()
    Q[g, s, sl], valid[g, s, sl] = q, True
    avail = np.zeros(valid.shape)
    avail[g, s, sl] = 1.0 if appear is None else appear[m.bits.to_numpy()]
    rank = np.minimum(np.broadcast_to(np.arange(n_slots), valid.shape), MAX_RANK - 1)
    slots = pd.Series(sl, index=m.pid + "|" + m.espn_game_id + "|" + m.side.astype(str))
    return Roster(Q, valid, avail, rank.copy(), slots, float(valid.sum(axis=2).mean()))


# --------------------------------------------------------------------------- counted tables


@dataclass
class SubTables:
    rate: np.ndarray  # (endings, time cells, blowout flag) chance a team's five changes
    n_change: np.ndarray  # (blowout flag, 5) chance of 1..5 players changed
    blow: np.ndarray  # (P4 cells, margin bands, leads, ranks) on-floor share


def team_fives(pf: pd.DataFrame):
    """(n, 5) sorted player codes of the home and away five at each possession's start."""
    flat = [np.concatenate(pf[c].to_numpy()) for c in ("offense_players", "defense_players")]
    index = pd.Index(pd.unique(np.concatenate(flat)).astype(str))
    off = cp.lineup_codes(pf.offense_players.to_numpy(), index)
    dfn = cp.lineup_codes(pf.defense_players.to_numpy(), index)
    home = pf.home.to_numpy()[:, None]
    return np.sort(np.where(home, off, dfn), axis=1), np.sort(np.where(home, dfn, off), axis=1)


def changes(pf: pd.DataFrame):
    """Per possession and team (home, away): players changed since the previous possession of
    the same game, and whether it is a period's first possession; -1 where unknown."""
    h, a = team_fives(pf)
    gid, per = pf.espn_game_id.to_numpy(), pf.period.to_numpy()
    first = np.r_[True, (gid[1:] != gid[:-1]) | (per[1:] != per[:-1])]
    new_game = np.r_[True, gid[1:] != gid[:-1]]
    out = []
    for f in (h, a):
        prev = np.vstack([f[:1], f[:-1]])
        kept = (f[:, :, None] == prev[:, None, :]).any(axis=2).sum(axis=1)
        full = (f >= 0).all(axis=1) & (prev >= 0).all(axis=1) & ~new_game
        out.append(np.where(full, 5 - kept, -1))
    return np.stack(out, axis=1), first


def sub_tables(pf: pd.DataFrame, rank_of: pd.Series) -> SubTables:
    """Counted from the possessions of the training seasons (pf rows, sorted by game)."""
    ch, first = changes(pf)
    end_prev = np.r_[0, pf.ending.to_numpy()[:-1]]
    tc = chain.time_cell(pf.period.to_numpy(), pf.left.to_numpy())
    margin = np.abs(pf.margin_start.to_numpy())
    blow = ((pf.period.to_numpy() == 4) & (margin >= BLOW_MARGIN)).astype(int)
    E, T = len(chain.ENDINGS), len(chain.TIME_CELLS)
    n, c = np.zeros((E, T, 2)), np.zeros((E, T, 2))
    nk = np.zeros((2, 5))
    for s in (0, 1):
        ok = (~first) & (ch[:, s] >= 0)
        np.add.at(n, (end_prev[ok], tc[ok], blow[ok]), 1.0)
        np.add.at(c, (end_prev[ok], tc[ok], blow[ok]), (ch[ok, s] > 0).astype(float))
        moved = ok & (ch[:, s] > 0)
        np.add.at(nk, (blow[moved], ch[moved, s] - 1), 1.0)
    pooled = c.sum(axis=0) / np.maximum(n.sum(axis=0), 1.0)
    rate = (c + PRIOR_RATE * pooled[None]) / (n + PRIOR_RATE)
    n_change = (nk + 1.0) / (nk + 1.0).sum(axis=1, keepdims=True)
    # the override: seconds-weighted on-floor share by rank, late in period 4
    cell = tc - P4_CELLS[0]
    m = (pf.period.to_numpy() == 4) & (cell >= 0) & (margin >= BLOW_MARGIN)
    band = np.searchsorted(BLOW_EDGES, margin)
    hm = np.where(pf.home.to_numpy(), pf.margin_start.to_numpy(), -pf.margin_start.to_numpy())
    num = np.zeros((len(P4_CELLS), len(BLOW_EDGES) + 1, 2, MAX_RANK))
    den = np.zeros(num.shape[:3])
    w = pf.obs.to_numpy(float)
    gid = pf.espn_game_id.to_numpy()
    for col_home, side in ((True, 0), (False, 1)):
        lists = np.where(pf.home.to_numpy() == col_home, pf.offense_players.to_numpy(),
                         pf.defense_players.to_numpy())[m]  # fmt: skip
        lead = ((hm if side == 0 else -hm)[m] > 0).astype(int)
        lens = np.fromiter((len(x) for x in lists), int, len(lists))
        rows = np.repeat(np.arange(len(lists)), lens)
        pid = np.concatenate(lists).astype(str)
        key = pd.Index(pid + "|" + np.repeat(gid[m], lens))
        r = rank_of.reindex(key).fillna(MAX_RANK - 1).to_numpy().astype(int)
        np.add.at(num, (cell[m][rows], band[m][rows], lead[rows], r), w[m][rows])
        np.add.at(den, (cell[m], band[m], lead), w[m])
    blow_share = num / np.maximum(den[..., None], 1e-9)
    return SubTables(rate, n_change, blow_share)


def real_moves(pf: pd.DataFrame) -> dict:
    """Real share of team possessions with a new five (not a period's first), mean run of one
    five, and share of period starts with a new five."""
    ch, first = changes(pf)
    mid = np.concatenate([ch[~first, s] for s in (0, 1)])
    mid = mid[mid >= 0]
    st = np.concatenate([ch[first, s] for s in (0, 1)])
    st = st[st >= 0]
    allc = np.concatenate([ch[:, 0], ch[:, 1]])
    n_runs = (allc != 0).sum()
    return {"new five, share of team possessions (not period starts)": float((mid > 0).mean()),
            "run of one five (possessions)": float(len(allc) / max(n_runs, 1)),
            "new five at a period start, share": float((st > 0).mean())}  # fmt: skip


# --------------------------------------------------------------------------- the rule


def minute_of(period, clock) -> np.ndarray:
    m = np.minimum((np.asarray(clock, float) // 60).astype(int), 11)
    reg = (np.asarray(period) - 1) * 12 + m
    ot = OT_MINUTE + np.minimum((np.asarray(clock, float) // 60).astype(int), 4)
    return np.where(np.asarray(period) <= chain.REGULATION, reg, ot)


def to_five(q: np.ndarray) -> np.ndarray:
    """Scale the last axis to sum to five, each capped at 1 (a few rounds)."""
    for _ in range(4):
        q = np.minimum(1.0, q * (5.0 / np.maximum(q.sum(axis=-1, keepdims=True), 1e-9)))
    return q


class SubRule:
    """The step 5 callback for chain.simulate: puts five a side on the floor, adds up each
    slot's seconds (sec) and target seconds (tgt). sims simulated games per roster game."""

    def __init__(self, sims, ro: Roster, tabs: SubTables, rs: dict, seed, override=True):
        self.sims, self.ro, self.tabs, self.override = sims, ro, tabs, override
        self.gamma, self.tau, self.delta = rs["gamma"], rs["tau"], rs["delta"]
        self.rate = np.minimum(1.0, rs["alpha"] * tabs.rate)
        sigma = rs["sigma"]
        n = len(ro.Q) * sims
        self.rng = np.random.default_rng([seed, 5])
        z = self.rng.standard_normal((n, 2, ro.Q.shape[2])).astype(np.float32)
        # who is available in each simulated game; at least five a side (the top slots)
        self.on = np.repeat(ro.valid, sims, axis=0) & (
            self.rng.random(z.shape) < np.repeat(ro.avail, sims, axis=0)
        )
        short = self.on.sum(axis=2) < 5
        top = np.repeat(ro.valid, sims, axis=0) & (np.arange(z.shape[2]) < 5)
        self.on |= short[:, :, None] & top
        # rank among the players available in this simulated game, as the override table is
        # counted by rank among the players who appeared (on the appeared roster: the slot)
        self.rank = np.clip(np.cumsum(self.on, axis=2) - 1, 0, MAX_RANK - 1).astype(np.int8)
        self.factor = np.where(self.on, np.exp(sigma * z - sigma**2 / 2), 0.0).astype(np.float32)
        self.sec = np.zeros(self.factor.shape, np.float32)
        self.tgt = np.zeros(self.factor.shape, np.float32)
        self.score = np.zeros((n, 2), np.int32)
        self.lineup = np.zeros((n, 2, 5), np.int16)
        self.stats = {"team possessions": 0, "new fives": 0, "period starts": 0,
                      "period breaks": 0, "new fives at period starts": 0}  # fmt: skip
        self.fresh(np.arange(n), np.ones(n, int))

    def target(self, idx, period, clock) -> np.ndarray:
        """(k, 2, slots) chance each slot is on the floor now."""
        g = idx // self.sims
        q = to_five(self.ro.Q[g, :, :, minute_of(period, clock)] * self.factor[idx])
        if not self.override:
            return q
        left = chain.period_length(period) - np.asarray(clock, float)
        cell = chain.time_cell(period, left) - P4_CELLS[0]
        mh = self.score[idx, 0] - self.score[idx, 1]
        m = (np.asarray(period) == 4) & (cell >= 0) & (np.abs(mh) >= BLOW_MARGIN)
        if m.any():
            band = np.searchsorted(BLOW_EDGES, np.abs(mh[m]))
            for s, sign in ((0, 1), (1, -1)):
                lead = (sign * mh[m] > 0).astype(int)
                b = self.tabs.blow[cell[m][:, None], band[:, None], lead[:, None],
                                   self.rank[idx[m], s]]  # fmt: skip
                q[m, s] = to_five(np.where(self.on[idx[m], s], b, 0.0))
        return q

    def keys(self, idx, q) -> np.ndarray:
        behind = (self.tgt[idx] - self.sec[idx]) / 60.0
        u = self.rng.random(q.shape)
        k = np.log(np.clip(q, 5e-3, 1 - 5e-3) / (1 - np.clip(q, 5e-3, 1 - 5e-3)))
        k = k + self.gamma * behind - self.tau * np.log(-np.log(np.clip(u, 1e-12, 1 - 1e-12)))
        return np.where(self.on[idx], k, -np.inf)

    def fresh(self, idx, period) -> None:
        """The game starts: the five highest keys a side."""
        key = self.keys(idx, self.target(idx, period, np.zeros(len(idx))))
        self.lineup[idx] = np.sort(np.argsort(-key, axis=2, kind="stable")[:, :, :5], axis=2)

    def swap(self, idx, s, n_out, period, clock, stat="new fives", count=None) -> None:
        """Side s of games idx: up to n_out players go, lowest keys on the floor for highest
        keys on the bench, each pair only if the bench key is ahead by more than delta. count:
        the games whose change is added to the stat (all of them if None)."""
        if len(idx) == 0:
            return
        key = self.keys(idx, self.target(idx, period, clock))[:, s]
        rows = np.arange(len(idx))[:, None]
        on = self.lineup[idx, s].astype(int)
        on_key = key[rows, on]
        bench = key.copy()
        bench[rows, on] = -np.inf
        out_pos = np.argsort(on_key, axis=1, kind="stable")
        in_slot = np.argsort(-bench, axis=1, kind="stable")[:, :5]
        in_key = np.take_along_axis(bench, in_slot, axis=1)
        new = on.copy()
        for j in range(5):
            with np.errstate(invalid="ignore"):  # no bench left and a pad on the floor: nan
                gain = in_key[:, j] - on_key[rows[:, 0], out_pos[:, j]]
            do = (j < n_out) & np.isfinite(in_key[:, j]) & (gain > self.delta)
            new[do, out_pos[do, j]] = in_slot[do, j]
        moved = (new != on).any(axis=1)
        self.stats[stat] += int(moved.sum() if count is None else (moved & count).sum())
        self.lineup[idx, s] = new

    def __call__(self, idx, period, clock, side, end, pts, length):
        q = self.target(idx, period, clock)
        self.sec[idx[:, None, None], np.arange(2)[None, :, None], self.lineup[idx]] += length[
            :, None, None
        ].astype(np.float32)
        self.tgt[idx] += (q * length[:, None, None]).astype(np.float32)
        self.stats["team possessions"] += 2 * len(idx)
        self.score[idx, side] += pts
        c1 = clock + length
        plen = chain.period_length(period)
        over = (c1 >= plen - 1e-9) | (end == chain.END_PERIOD)
        br = idx[over]  # a period break: any number may change, by the same rule
        # the game goes on unless regulation is over and the score is not level; a finished
        # game still makes the draws (so the numbers repeat) but is not counted as a break
        on = (period[over] < chain.REGULATION) | (self.score[br, 0] == self.score[br, 1])
        self.stats["period starts"] += 2 * len(br)  # = the periods' first possessions
        self.stats["period breaks"] += 2 * int(on.sum())
        for s in (0, 1):
            self.swap(br, s, np.full(len(br), 5), period[over] + 1, np.zeros(len(br)),
                      "new fives at period starts", on)  # fmt: skip
        go = ~over
        i2, p2, c2, e2 = idx[go], period[go], c1[go], end[go]
        tc = chain.time_cell(p2, plen[go] - c2)
        mh = self.score[i2, 0] - self.score[i2, 1]
        blow = ((p2 == 4) & (np.abs(mh) >= BLOW_MARGIN)).astype(int)
        for s in (0, 1):
            opened = self.rng.random(len(i2)) < self.rate[e2, tc, blow]
            k = chain.draw(self.tabs.n_change[blow[opened]], self.rng.random(int(opened.sum())))
            self.swap(i2[opened], s, k + 1, p2[opened], c2[opened])


# --------------------------------------------------------------------------- the runs


def team_inputs(res3, sel: pd.DataFrame, sims: int):
    """Step 3 offsets and pace (players + score, net inputs) for the games of sel."""
    net = res3.ctx["net"]
    pos = pd.Series(np.arange(len(net["tg"])),
                    index=net["tg"].espn_game_id + np.where(net["tg"].home, "h", "a"))  # fmt: skip
    jh = pos.reindex(sel.espn_game_id + "h").to_numpy().astype(int)
    ja = pos.reindex(sel.espn_game_id + "a").to_numpy().astype(int)
    off, mult = ct.game_offsets(net["players"], net["tg"], net["league"], net["home"])
    offset = np.repeat(np.stack([off[jh], off[ja]], axis=1), sims, axis=0)
    pace = np.repeat(np.stack([mult[jh], mult[ja]], axis=1), sims, axis=0)
    return offset, pace


def play(tables, res3, sel, ro, tabs, sims, rs: dict, override=True):
    """The step 3 chain on the games of sel with the rule (rs: gamma, alpha, delta, tau,
    sigma) on roster ro."""
    rule = SubRule(sims, ro, tabs, rs, ct.SEED, override)
    offset, pace = team_inputs(res3, sel, sims)
    sim = chain.simulate(tables, len(sel) * sims, ct.SEED, offset=offset, pace=pace,
                         by_score=res3.ctx["effect"], on_possession=rule)  # fmt: skip
    return rule, sim


def draws_for(rows: pd.DataFrame, ro: Roster, rule: SubRule, sims: int):
    """(rows, sims) simulated minutes of each walk-forward row and whether he was available
    in that simulated game; 0 minutes, all available, if not on the roster."""
    j = ro.slots.reindex(rows.pid + "|" + rows.espn_game_id + "|" + rows.side.astype(str))
    sl = j.fillna(-1).to_numpy().astype(int)
    sec = rule.sec.reshape(len(ro.Q), sims, 2, -1)
    on = rule.on.reshape(len(ro.Q), sims, 2, -1)
    at = (rows.g.to_numpy(), slice(None), rows.side.to_numpy(), np.maximum(sl, 0))
    out = np.where((sl >= 0)[:, None], sec[at] / 60.0, 0.0).astype(np.float32)
    return out, np.where((sl >= 0)[:, None], on[at], True)


def summarise(d: np.ndarray, mask: np.ndarray):
    """Median, the 19 quantiles and the mean of each row's draws where mask; a row with no
    such draw counts as 0 minutes (as off the roster)."""
    c = mask.sum(axis=1)
    x = np.sort(np.where(mask, d, np.inf), axis=1)
    x = np.where(c[:, None] > 0, x, 0.0)
    pos = ct.QUANTILES[None, :] * np.maximum(c[:, None] - 1, 0)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(c[:, None] - 1, 0))
    a, b = np.take_along_axis(x, lo, axis=1), np.take_along_axis(x, hi, axis=1)
    q = np.where(c[:, None] > 0, a + (pos - lo) * (b - a), 0.0)
    mean = np.where(c > 0, np.where(mask, d, 0.0).sum(axis=1) / np.maximum(c, 1), 0.0)
    return q[:, cp.MEDIAN], q, mean


def choose_rule(tables, res3, games, wf, hist, n_last, k, shape, tabs, appear):
    """alpha, delta, tau and sigma by minutes pinball on 2023-24 (earlier-games roster,
    CHOOSE_SIMS games per matchup); gamma is fixed."""
    sel = games[games.season == CHOOSE_SEASON].reset_index(drop=True)
    ro = build_roster(earlier_roster(sel, games, wf), sel, hist, n_last, k, shape, appear)
    rows = wf[wf.espn_game_id.isin(set(sel.espn_game_id))].copy()
    rows["g"] = pd.Index(sel.espn_game_id).get_indexer(rows.espn_game_id)
    y = rows.minutes.to_numpy(float)
    out = []
    names = ["alpha", "delta", "tau", "sigma"]
    for vals in itertools.product(GRID_ALPHA, GRID_DELTA, GRID_TAU, GRID_SIGMA):
        rs = {"gamma": GAMMA, **dict(zip(names, vals, strict=True))}
        rule, _ = play(tables, res3, sel, ro, tabs, CHOOSE_SIMS, rs)
        pt, q, mean = summarise(*draws_for(rows, ro, rule, CHOOSE_SIMS))
        st = rule.stats
        inside = float(((y >= q[:, 1]) & (y <= q[:, 17])).mean())
        out.append((*vals, ct.pinball(y, q), float(np.abs(y - pt).mean()),
                    float(np.abs(y - mean).mean()), inside,
                    st["new fives"] / (st["team possessions"] - st["period starts"])))  # fmt: skip
        del rule
    grid = pd.DataFrame(out, columns=[*names, "pinball", "mean miss", "mean miss, mean point",
                                      "inside 10-90", "new five share"])  # fmt: skip
    best = grid.sort_values("pinball").iloc[0]
    return {"gamma": GAMMA, **{c: float(best[c]) for c in names}}, grid


@dataclass
class Result:
    settings: dict
    grids: dict
    scores: pd.DataFrame
    rows: pd.DataFrame
    check: pd.DataFrame
    notes: dict


def check_table(rows, draws, masks, sim_margin, moves, real_moves_, top5) -> pd.DataFrame:
    """Minutes per player-game, spread, tails, top five in blowouts; lineup moves. Simulated
    draws count only where the player was available (masks)."""

    def summ(x, blow, mask=None):
        # every row weighs the same: a row's draws share its weight, however many of the
        # simulated games its player was available in (else likely players would count more)
        t5 = np.broadcast_to(top5[:, None] if x.ndim == 2 else top5, x.shape)
        w = np.ones(x.shape)
        if mask is not None:
            w = mask / np.maximum(mask.sum(axis=1, keepdims=True), 1)

        def avg(v, sel=None):
            ws = w if sel is None else w * sel
            return float((v * ws).sum() / ws.sum()) if ws.sum() > 0 else float("nan")

        mean = avg(x)
        return {"minutes per player-game": mean, "sd of minutes": avg((x - mean) ** 2) ** 0.5,
                "36 or more minutes, share": avg(x >= 36),
                "40 or more minutes, share": avg(x >= 40),
                "under 10 minutes, share": avg(x < 10),
                "top five, minutes in games won or lost by 20 or more": avg(x, t5 & blow),
                "top five, minutes in other games": avg(x, t5 & ~blow)}  # fmt: skip

    real_blow = rows.blowout.to_numpy()
    t = {"real 2024-25": {**summ(rows.minutes.to_numpy(float), real_blow), **real_moves_}}
    for name, d in draws.items():
        t[name] = {**summ(d, sim_margin[name] >= cp.BLOWOUT, masks[name]), **moves[name]}
    return pd.DataFrame(t)


def inputs(ctx: dict, tidy: Path) -> dict:
    """What the rule needs before any setting is chosen (also used by step 6, chainwhole):
    stint minutes, their history, the league shape, walk rows, counted tables, appearances."""
    games, pf = ctx["games"], ctx["pf"]
    pg = stint_minutes(tidy, games)
    hist = History(pg)
    shape = league_shape(pg[pg.season.isin(ct.TRAIN_SEASONS) & (pg.minutes >= 1)])
    wf = walk_rows(tidy, games)
    rank_of = pd.Series(
        wf.groupby(["espn_game_id", "side"]).pred_minutes.rank(ascending=False, method="first")
        .clip(upper=MAX_RANK).to_numpy() - 1,
        index=wf.pid + "|" + wf.espn_game_id,
    )  # fmt: skip
    rank_of = rank_of[~rank_of.index.duplicated()]
    tabs = sub_tables(pf[pf.season.isin(ct.TRAIN_SEASONS)].reset_index(drop=True), rank_of)
    tr = games[games.season.isin(ct.TRAIN_SEASONS)]
    appear = appear_table(earlier_roster(tr, games, wf))
    return {"pg": pg, "hist": hist, "shape": shape, "wf": wf, "tabs": tabs, "appear": appear}


def run(res2: ct.Result, res3, tidy: Path, sims: int = ct.SIMS) -> Result:
    ctx = res2.ctx
    games, held, tables, pf = ctx["games"], ctx["held"], ctx["tables"], ctx["pf"]
    x = inputs(ctx, tidy)
    pg, hist, shape, wf, tabs, appear = (x[c] for c in ("pg", "hist", "shape", "wf", "tabs",
                                                         "appear"))  # fmt: skip
    n_last, k, pgrid = choose_pattern(pg, hist, shape)
    rs, rgrid = choose_rule(tables, res3, games, wf, hist, n_last, k, shape, tabs,
                                      appear)  # fmt: skip

    rows = wf[wf.espn_game_id.isin(set(held.espn_game_id))].copy().reset_index(drop=True)
    rows["g"] = pd.Index(held.espn_game_id).get_indexer(rows.espn_game_id)
    margin = (held.home_score - held.away_score).abs().to_numpy()
    rows["blowout"] = margin[rows.g] >= cp.BLOWOUT
    appeared = build_roster(rows[["espn_game_id", "side", "pid", "pred_minutes"]], held, hist,
                            n_last, k, shape)  # fmt: skip
    earlier = build_roster(earlier_roster(held, games, wf), held, hist, n_last, k, shape, appear)
    runs = (("chain, appeared roster", appeared, True),
            ("chain, earlier-games roster", earlier, True),
            ("chain, appeared roster, no override", appeared, False))  # fmt: skip
    draws, masks, sim_margin, moves, same = {}, {}, {}, {}, {}
    step3 = res3.sims["players + score, net inputs"]
    for name, ro, override in runs:
        rule, sim = play(tables, res3, held, ro, tabs, sims, rs, override)
        draws[name], masks[name] = draws_for(rows, ro, rule, sims)
        hm = (sim.home_points - sim.away_points).abs().to_numpy().reshape(len(held), sims)
        sim_margin[name] = hm[rows.g.to_numpy()]
        st = rule.stats
        mid = st["team possessions"] - st["period starts"]
        moves[name] = {
            "new five, share of team possessions (not period starts)": st["new fives"] / mid,
            "run of one five (possessions)": st["team possessions"]
            / (st["new fives"] + st["new fives at period starts"]),
            "new five at a period start, share": st["new fives at period starts"]
            / st["period breaks"],
        }
        same[name] = bool(
            len(sim) == len(step3)
            and (sim.home_points.to_numpy() == step3.home_points.to_numpy()).all()
            and (sim.away_points.to_numpy() == step3.away_points.to_numpy()).all()
        )
        del rule, sim

    # yardsticks
    y = rows.minutes.to_numpy(float)
    ahead = pd.read_parquet(tidy / "simulated_validation_ahead.parquet")
    ahead = ahead[ahead.model == "A"]
    ahead.index = ahead.espn_player_id.astype(str) + "|" + ahead.espn_game_id.astype(str)
    qn = [f"minutes_q{round(100 * q):02d}" for q in ct.QUANTILES]
    qa = ahead.reindex(rows.pid + "|" + rows.espn_game_id)[qn].to_numpy(float)
    team_sum = rows.groupby(["espn_game_id", "side"]).pred_minutes.transform("sum").to_numpy()
    f240 = 240.0 / np.maximum(team_sum, 1e-9)
    methods = {name: summarise(d, masks[name]) for name, d in draws.items()}
    methods["ahead model"] = (rows.pred_minutes.to_numpy(), qa, rows.pred_minutes.to_numpy())
    methods["ahead model scaled to 240"] = (rows.pred_minutes.to_numpy() * f240, qa * f240[:, None],
                                            rows.pred_minutes.to_numpy() * f240)  # fmt: skip
    splits = {"all": np.ones(len(rows), bool), "final margin 20 or more": rows.blowout.to_numpy(),
              "final margin under 20": ~rows.blowout.to_numpy(),
              "predicted 28 minutes or more": rows.pred_minutes.to_numpy() >= 28,
              "predicted under 28 minutes": rows.pred_minutes.to_numpy() < 28}  # fmt: skip
    common = np.logical_and.reduce([np.isfinite(q).all(axis=1) for _, q, _ in methods.values()])
    out = []
    for name, (point, q, mean) in methods.items():
        for sp, mask in splits.items():
            ok = mask & common
            r = cp.score_rows(point[ok], q[ok], y[ok], mean[ok])
            out.append({"method": name, "split": sp, "rows": int(ok.sum()), **r})
    scores = pd.DataFrame(out)
    for name, (point, q, mean) in methods.items():
        tag = name.replace("chain, ", "").replace(" ", "_").replace(",", "").replace("-", "_")
        rows[f"{tag}_median"], rows[f"{tag}_mean"] = point, mean
        rows[f"{tag}_q10"], rows[f"{tag}_q90"] = q[:, 1], q[:, 17]
    top5 = rows.groupby(["espn_game_id", "side"]).pred_minutes.rank(
        ascending=False, method="first").to_numpy() <= 5  # fmt: skip
    real = real_moves(pf[pf.season == ct.HELD].reset_index(drop=True))
    check = check_table(rows, draws, masks, sim_margin, moves, real, top5)
    in_earlier = earlier.slots.reindex(rows.pid + "|" + rows.espn_game_id + "|"
                                       + rows.side.astype(str)).notna()  # fmt: skip
    notes = {
        "pattern settings (chosen on 2020-21 to 2023-24)": f"N {n_last}, K {k:g}",
        "rule settings (chosen on 2023-24)": ", ".join(f"{a} {b:g}" for a, b in rs.items()),
        "player-games with stints": len(pg),
        "scored rows (walk-forward rows of the held games)": len(rows),
        "rows in games with a final margin of 20 or more": int(rows.blowout.sum()),
        "players a side, appeared roster": round(appeared.size, 2),
        "players a side, earlier-games roster": round(earlier.size, 2),
        "rows not on the earlier-games roster (score 0 minutes)": int((~in_earlier).sum()),
        "real minutes of those rows, mean": float(y[~in_earlier.to_numpy()].mean()),
        "team games repeat step 3 exactly": same,
        "change rate, overall (training)": float(tabs.rate.mean()),
    }
    settings = {"n_last": n_last, "k": k, **rs}
    return Result(settings, {"pattern": pgrid, "rule": rgrid}, scores, rows, check, notes)


def report(res: Result, tidy: Path) -> None:
    print("\nstep 5: substitutions (who is on the floor)")
    for key, v in res.notes.items():
        print(f"{key}: {v}")
    print("\npattern settings, squared error of the scaled pattern (training seasons)")
    print(res.grids["pattern"].to_string(float_format="{:.5f}".format))
    print("\nrule settings, minutes on 2023-24 (earlier-games roster)")
    print(res.grids["rule"].to_string(float_format="{:.4f}".format))
    cols = ["rows", "mean miss", "mean miss, mean point", "mean miss, median point",
            "root mean square miss, mean point", "pinball", "inside 10-90", "bias"]  # fmt: skip
    for split in res.scores.split.unique():
        print(f"\nstep 5 scores, minutes, {split}")
        t = res.scores[res.scores.split == split].set_index("method")[cols]
        print(t.to_string(float_format="{:.3f}".format))
    print("\n--check, minutes and lineups: real 2024-25 against the chain")
    print(res.check.to_string(float_format="{:.3f}".format))
    res.scores.to_csv(tidy / "chain_subs_scores.csv", index=False)
    pd.concat([g.assign(grid=n) for n, g in res.grids.items()]).to_csv(
        tidy / "chain_subs_grid.csv", index=False
    )
    res.check.to_csv(tidy / "chain_check_subs.csv")
    res.rows.drop(columns=["g"]).to_parquet(tidy / "chain_subs_rows.parquet", index=False)
