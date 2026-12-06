"""Entry point: python -m nbaprops.chain --tidy-dir data/tidy_long [--check] [--games 20000]
[--sims 400] [--step1-only | --step2-only | --step3-only | --step4-only | --step5-only]
[--reuse-step5] [--hazard-only [--seed 43]]

--check covers every step built so far: the step 1 table below, the step 2 team chains of
nbaprops.chainteams and the step 3 score chains of nbaprops.chainscore (their scores on
2024-25 and their columns in the same table, written to chain_check_score.csv with the step 3
files; the step 2 files are not rewritten), then step 4, the players of nbaprops.chainplayers
(the step 3 chain played again with the real lineups; its scores per player-game and a player
table, chain_check_players.csv; the game columns are step 3's), then step 5, the substitution
rule of nbaprops.chainsubs (the step 3 chain with its own lineups; minutes per player-game and a
minutes and lineups table, chain_check_subs.csv), then step 6, the whole chain of
nbaprops.chainwhole (steps 2 to 5 together, pre-game and from a point in the game; its scores and
chain_check_whole.csv). --step5-only stops after step 5; --reuse-step5 skips steps 4 and 5 (their
files stay as they are) and runs step 6 with the step 5 settings read from chain_subs_grid.csv
(the same settings, without the 25-minute grid). --step4-only stops after step 4; --step3-only
stops after step 3; --step2-only stops after step 2 and writes its files and chain_check_teams.csv;
--step1-only writes chain_check.csv as before. --hazard-only plays steps 1 to 3 again without
writing their files, then runs the hazard rule for substitutions of nbaprops.chainhazard beside
the step 5 rule (step 5 and step 6 settings read from their files; outputs chain_hazard_*);
--seed sets its seed (42 by default; another seed adds _s<seed> to the file names).

A Markov chain of possessions: a game played one possession at a time. Step 1 of the chain
work (2026-12-05): the TEAM chain. It knows nothing about players or about which teams are
playing; it is the league-average game. Players (who takes the shot, the rebound, the
assist), team strength and substitutions are the next steps and are not here.

The state before a possession is: the period, the seconds left in it, which side has the
ball, how the possession starts (after a make, after a defensive rebound, after a turnover,
after free throws, at the start of a period) and the score. From a state the chain draws:

  1. how the possession ends (made two, made three, miss and defensive rebound, turnover,
     free throws, end of period), with probabilities that depend on how it started and on
     the time left in the period (four bands: 8 seconds or less, 8 to 24, 24 to 40, more);
  2. the points, given the ending (a made two is 2, or 3 with the foul; free throws 0 to 3);
  3. how long it took, drawn from the real lengths of possessions with the same start,
     ending and time band, never more than the time left;
  4. how the next possession starts, given the ending. The other side always gets the ball
     (in the table the same side keeps it after 0.1% of possessions; ignored).
A period ends when its clock runs out. The first possession of period 1 goes to either side
with an even chance; that side also starts period 4 and the other side starts periods 2 and
3 (the league's rule). A game tied after four periods plays five-minute overtimes until it
is not. Points scored by the defence during a possession (0.1%) are left out.

Every probability is a count from nbaprops.possessions (regular-season games that reached
four periods), smoothed toward the same table without the start kind when a cell is thin
(PRIOR pseudo-counts). Nothing is fitted by a model. The chain is "memoryless": nothing but
the state above carries from one possession to the next, so there are no hot streaks, no
foul trouble, no garbage time and no team ahead easing off.

--check fits the tables on the seasons before 2024-25, simulates --games league-average
games and puts them beside the real 2024-25 regular season: possessions and points per team,
the spread of team points, totals and margins, overtime share, points by period and the mix
of endings. Real games differ by who is playing and the chain's do not, so its spreads
should come out narrower.

Expected (written 2026-12-05 before the first run). Possessions per team within 1% of the
real 98.9 and points per team within 1% of 113.5 (the tables are from earlier seasons, when
scoring was a little different, so up to 2% off would not be a surprise). Share of games to
overtime 5% to 7% (real 4.9%). Spread (standard deviation) of team points 11 to 12 against
the real 13.3; of the total 16 to 18 against 21.2; of the margin 15 to 17 against 15.9. I
expect the total to be the clearest miss: with no team pace or strength the chain cannot
make fast, high-scoring games. The margin should be close, because the chain misses two
things that pull opposite ways: the gap between good and bad teams (wider margins) and
teams easing off or pressing when the score is lopsided (narrower).

Observed (2026-12-05; tables from 1,404,705 possessions of 2018-19 to 2023-24, 20,000 games
in 3 seconds, against the 1,231 regular-season games of 2024-25). Possessions per team 100.1
against 99.1 (+1.1%); points per team 113.0 against 113.7 (-0.6%); points by period within
2.3%. Made threes are 12.4% of endings against 13.7% in 2024-25 (the tables are older
seasons). Spread of team points 12.0 against 12.7; of the total 16.8 against 19.8; of the
margin 17.0 against 15.9. Margins of 20 or more: 25.1% against 21.0%. Overtime: 2.4% of
games against 4.9%.
Against expectation: (1) the margin is 7% too WIDE although the chain has no good and bad
teams, so real games must pull scores together more than team gaps push them apart: a
memoryless chain lets a lead run on, real teams ease off when ahead and press when behind.
(2) Overtime is half the real rate (I expected 5% to 7%): the same thing at the end of a
close game, where the trailing team fouls, shoots threes and plays for the tie; the chain's
state has the score but its probabilities do not use it. (3) The total's spread is 15% too
narrow, as expected (no team pace or scoring level); possessions per team spread 3.8
against 5.2. Next: team strength and pace per game, then the score in the state (late and
close, and blowouts), then players and substitutions.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STARTS = ["period_start", "after_make", "after_def_rebound", "after_turnover",
          "after_free_throws"]  # fmt: skip
ENDINGS = ["made_two", "made_three", "miss_def_rebound", "turnover", "free_throws",
           "end_period"]  # fmt: skip
END_PERIOD = ENDINGS.index("end_period")
RARE_START, RARE_ENDING = "after_free_throws", "turnover"  # where the 0.1% oddities go
BAND_EDGES = [8.0, 24.0, 40.0]  # seconds left in the period when the possession starts
N_BANDS = len(BAND_EDGES) + 1
PERIOD_SECONDS, OVERTIME_SECONDS, REGULATION = 720.0, 300.0, 4
MAX_POINTS = 4  # points on one possession are capped here (5 or more: 0.01%)
PRIOR = 200.0  # pseudo-counts pulling a thin cell toward the table without the start kind
MIN_LENGTHS = 50  # fewer real lengths than this in a cell: use the cell without the start
MAX_STEPS = 600  # a guard; a real game is about 200 possessions

# step 3 (nbaprops.chainscore): cells of time left and margin (from the side with the ball)
TIME_CELLS = ["P1", "P2 >2:00", "P2 last 2:00", "P3", "P4 >6:00", "P4 6:00-3:00",
              "P4 3:00-1:00", "P4 1:00-0:24", "P4 last 0:24", "OT >1:00",
              "OT last 1:00"]  # fmt: skip
MARGIN_EDGES = [-19.5, -12.5, -8.5, -5.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 5.5, 8.5,
                12.5, 19.5]  # fmt: skip
MARGIN_LABELS = ["-20+", "-13..-19", "-9..-12", "-6..-8", "-4..-5", "-3", "-2", "-1", "0", "+1",
                 "+2", "+3", "+4..5", "+6..8", "+9..12", "+13..19", "+20+"]  # fmt: skip
N_MARGIN = len(MARGIN_LABELS)


def time_cell(period, left) -> np.ndarray:
    """Step 3 time cell (index into TIME_CELLS) for the period and seconds left in it."""
    period, left = np.asarray(period), np.asarray(left, float)
    p4 = np.select([left > 360, left > 180, left > 60, left > 24], [4, 5, 6, 7], 8)
    return np.select(
        [period == 1, period == 2, period == 3, period == 4],
        [np.zeros_like(p4), np.where(left > 120, 1, 2), np.full_like(p4, 3), p4],
        np.where(left > 60, 9, 10),
    )


def margin_band(margin) -> np.ndarray:
    """Step 3 margin band (index into MARGIN_LABELS) for the margin of the side with the ball."""
    return np.searchsorted(MARGIN_EDGES, np.asarray(margin, float))


@dataclass
class ScoreEffect:
    """Step 3: log offsets for the endings (time cell, margin band, ending) and log length
    multipliers per (time cell, margin band, ending), added on top of any team offsets."""

    off: np.ndarray
    pace: np.ndarray

    @classmethod
    def zero(cls) -> ScoreEffect:
        shape = (len(TIME_CELLS), N_MARGIN, len(ENDINGS))
        return cls(np.zeros(shape), np.zeros(shape))


def period_length(period) -> np.ndarray:
    return np.where(np.asarray(period) <= REGULATION, PERIOD_SECONDS, OVERTIME_SECONDS)


def band_of(left) -> np.ndarray:
    """Time band (0 = 8 seconds or less ... 3 = more than 40) for seconds left."""
    return np.searchsorted(BAND_EDGES, np.asarray(left, float), side="left")


@dataclass
class Tables:
    ending: np.ndarray  # (start, band, ending) probabilities
    points: np.ndarray  # (ending, 0..MAX_POINTS) probabilities
    next_start: np.ndarray  # (ending, start) probabilities
    lengths: dict  # (start, ending, band) -> sorted real lengths; (-1, ending, band) pooled
    n: int  # possessions counted


def prepare(poss: pd.DataFrame) -> pd.DataFrame:
    """Possessions with the chain's codes: start, ending, band, next start, points."""
    p = poss.sort_values(["espn_game_id", "possession"], kind="stable").reset_index(drop=True)
    start = p.start_kind.astype(str).where(p.start_kind.astype(str).isin(STARTS), RARE_START)
    ending = p.ending.astype(str).where(p.ending.astype(str).isin(ENDINGS), RARE_ENDING)
    out = pd.DataFrame(
        {
            "espn_game_id": p.espn_game_id.to_numpy(),
            "period": p.period.to_numpy(),
            "start": pd.Categorical(start, STARTS).codes,
            "ending": pd.Categorical(ending, ENDINGS).codes,
            "points": np.minimum(p.points.to_numpy(), MAX_POINTS),
            "length": p.length.to_numpy(float),
        }
    )
    left = period_length(out.period) - (p.start_seconds - period_start_seconds(p.period))
    out["left"] = left.to_numpy(float)
    out["band"] = band_of(left.to_numpy())
    same = (out.espn_game_id == out.espn_game_id.shift(-1)) & (out.period == out.period.shift(-1))
    out["next_start"] = np.where(same, out.start.shift(-1).fillna(-1), -1).astype(int)
    return out


def period_start_seconds(period) -> np.ndarray:
    period = np.asarray(period)
    regulation = REGULATION * PERIOD_SECONDS
    return np.where(period <= REGULATION, (period - 1) * PERIOD_SECONDS,
                    regulation + (period - REGULATION - 1) * OVERTIME_SECONDS)  # fmt: skip


def fit(poss: pd.DataFrame) -> Tables:
    """Count the tables from a possessions table (see the module docstring)."""
    p = prepare(poss)
    s, b, e = len(STARTS), N_BANDS, len(ENDINGS)
    counts = np.zeros((s, b, e))
    np.add.at(counts, (p.start, p.band, p.ending), 1.0)
    pooled = counts.sum(axis=0)
    # a band with no possessions at all (toy data) takes the mix of all bands
    pooled = np.where(pooled.sum(axis=1, keepdims=True) > 0, pooled, pooled.sum(axis=0))
    pooled_p = pooled / pooled.sum(axis=1, keepdims=True)
    ending = (counts + PRIOR * pooled_p[None]) / (counts.sum(axis=2, keepdims=True) + PRIOR)

    points = np.zeros((e, MAX_POINTS + 1))
    np.add.at(points, (p.ending, p.points), 1.0)
    points /= points.sum(axis=1, keepdims=True)

    nxt = np.zeros((e, s))
    known = p[p.next_start >= 0]
    np.add.at(nxt, (known.ending, known.next_start), 1.0)
    nxt[END_PERIOD] = 0.0
    nxt[END_PERIOD, STARTS.index("period_start")] = 1.0
    nxt /= nxt.sum(axis=1, keepdims=True)

    lengths = {}
    real = p[p.ending != END_PERIOD]
    for (ei, bi), g in real.groupby(["ending", "band"]):
        lengths[(-1, ei, bi)] = np.sort(g.length.to_numpy())
    for (si, ei, bi), g in real.groupby(["start", "ending", "band"]):
        if len(g) >= MIN_LENGTHS:
            lengths[(si, ei, bi)] = np.sort(g.length.to_numpy())
    return Tables(ending, points, nxt, lengths, len(p))


def draw(prob: np.ndarray, u: np.ndarray) -> np.ndarray:
    """One category per row of prob (n, k), from uniform draws u (n,)."""
    c = np.cumsum(prob, axis=1)
    return np.minimum((u[:, None] > c).sum(axis=1), prob.shape[1] - 1)


def adjust_ending(prob: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Ending probabilities (m, endings) moved by log-odds offsets (m, endings): each ending
    other than end_period is multiplied by exp(offset) and the five are scaled back to their
    table total, so the chance the period clock runs out is unchanged."""
    w = prob * np.exp(offset)
    w[:, END_PERIOD] = prob[:, END_PERIOD]
    rest = np.arange(len(ENDINGS)) != END_PERIOD
    scale = prob[:, rest].sum(axis=1) / np.maximum(w[:, rest].sum(axis=1), 1e-300)
    w[:, rest] *= scale[:, None]
    return w


def simulate(
    tables: Tables,
    n: int,
    seed: int = 42,
    offset: np.ndarray | None = None,
    pace: np.ndarray | None = None,
    by_score: ScoreEffect | None = None,
    on_possession=None,
    state: dict | None = None,
) -> pd.DataFrame:
    """Play n games. One row per game: home_points, away_points, home_poss, away_poss,
    periods, points by period (regulation) as hp1..hp4 and ap1..ap4, and how many
    possessions ended each way (end_<ending>).

    Without offset and pace every game is the league-average game (step 1). offset (n, 2,
    endings) holds log-odds offsets for each game's endings when the home side ([:, 0]) or the
    away side ([:, 1]) has the ball (see adjust_ending); pace (n, 2) multiplies the drawn
    possession lengths the same way (step 2, nbaprops.chainteams). Neither uses random draws,
    so a game with zero offsets and pace 1 plays exactly as in step 1. by_score (step 3,
    nbaprops.chainscore) adds offsets and length multipliers that depend on the time cell and
    the margin of the side with the ball at each possession; it uses no random draws either,
    so a zero ScoreEffect plays exactly as without it. on_possession (step 4,
    nbaprops.chainplayers) is called after every step with (games, period, seconds played in
    the period at the start, side with the ball, ending, points, length) for the games that
    played a possession; it draws from its own generator, so the games play exactly as
    without it. state (step 6, nbaprops.chainwhole) starts every game from a point in it:
    arrays (n,) "period", "clock" (seconds played in it), "home_ball", "start" (index into
    STARTS), "tip" (home had the game's first possession) and (n, 2) "score"; it replaces the
    tip-off values after the same tip draw, so a game without it plays exactly as before.
    Points by period count only from the start."""
    rng = np.random.default_rng(seed)
    period = np.ones(n, int)
    clock = np.zeros(n)  # seconds played in the period
    tip = rng.random(n) < 0.5  # True: home has the first possession of the game
    home_ball = tip.copy()
    start = np.full(n, STARTS.index("period_start"))
    score = np.zeros((n, 2), int)  # [:, 0] home, [:, 1] away
    poss = np.zeros((n, 2), int)
    by_period = np.zeros((n, 2, REGULATION), int)
    ends = np.zeros((n, len(ENDINGS)), int)
    live = np.ones(n, bool)
    if state is not None:
        period = np.asarray(state["period"], int).copy()
        clock = np.asarray(state["clock"], float).copy()
        tip = np.asarray(state["tip"], bool).copy()
        home_ball = np.asarray(state["home_ball"], bool).copy()
        start = np.asarray(state["start"], int).copy()
        score = np.asarray(state["score"], int).copy()
    for _ in range(MAX_STEPS):
        idx = np.flatnonzero(live)
        if len(idx) == 0:
            break
        left = period_length(period[idx]) - clock[idx]
        band = band_of(left)
        side = np.where(home_ball[idx], 0, 1)
        prob = tables.ending[start[idx], band]
        off = None if offset is None else offset[idx, side]
        if by_score is not None:
            tc = time_cell(period[idx], left)
            mb = margin_band(score[idx, side] - score[idx, 1 - side])
            off = by_score.off[tc, mb] if off is None else off + by_score.off[tc, mb]
        if off is not None:
            prob = adjust_ending(prob, off)
        end = draw(prob, rng.random(len(idx)))
        length = np.empty(len(idx))
        cell = start[idx] * 1000 + end * 10 + band
        u = rng.random(len(idx))
        for c in np.unique(cell):
            m = cell == c
            si, ei, bi = int(c // 1000), int(c % 1000 // 10), int(c % 10)
            if ei == END_PERIOD:
                length[m] = left[m]
                continue
            pool = tables.lengths.get((si, ei, bi))
            if pool is None:
                pool = tables.lengths.get((-1, ei, bi))
            if pool is None:  # an ending never seen in this band: it takes the time left
                length[m] = left[m]
                continue
            length[m] = pool[np.minimum((u[m] * len(pool)).astype(int), len(pool) - 1)]
        if pace is not None:
            length = length * pace[idx, side]
        if by_score is not None:
            length = length * np.exp(by_score.pace[tc, mb, end])
        length = np.minimum(length, left)
        pts = draw(tables.points[end], rng.random(len(idx)))
        if on_possession is not None:
            on_possession(idx, period[idx], clock[idx], side, end, pts, length)
        score[idx, side] += pts
        poss[idx, side] += 1
        ends[idx, end] += 1
        reg = period[idx] <= REGULATION
        by_period[idx[reg], side[reg], period[idx[reg]] - 1] += pts[reg]
        clock[idx] += length
        over = (clock[idx] >= period_length(period[idx]) - 1e-9) | (end == END_PERIOD)
        # still in the period: the other side has the ball
        go = idx[~over]
        home_ball[go] = ~home_ball[go]
        start[go] = draw(tables.next_start[end[~over]], rng.random(len(go)))
        # the period is over
        done = idx[over]
        finished = (period[done] >= REGULATION) & (score[done, 0] != score[done, 1])
        live[done[finished]] = False
        more = done[~finished]
        period[more] += 1
        clock[more] = 0.0
        start[more] = STARTS.index("period_start")
        nxt = period[more]
        # periods 2 and 3: the side that did not have the opening possession; period 4: the
        # side that did; overtime: an even chance (a jump ball)
        home_ball[more] = np.where(
            nxt <= 3, ~tip[more], np.where(nxt == 4, tip[more], rng.random(len(more)) < 0.5)
        )
    out = pd.DataFrame(
        {"home_points": score[:, 0], "away_points": score[:, 1], "home_poss": poss[:, 0],
         "away_poss": poss[:, 1], "periods": period}
    )  # fmt: skip
    for q in range(REGULATION):
        out[f"hp{q + 1}"], out[f"ap{q + 1}"] = by_period[:, 0, q], by_period[:, 1, q]
    for i, name in enumerate(ENDINGS):
        out[f"end_{name}"] = ends[:, i]
    return out


# --------------------------------------------------------------------------- the check


def real_games(poss: pd.DataFrame) -> pd.DataFrame:
    """The same per-game table as simulate(), from real possessions."""
    p = prepare(poss)
    p["home"] = poss.sort_values(
        ["espn_game_id", "possession"], kind="stable"
    ).offense_home.to_numpy()
    g = p.groupby("espn_game_id")
    out = pd.DataFrame({"periods": g.period.max()})
    for side, tag in ((True, "home"), (False, "away")):
        mine = p[p.home == side].groupby("espn_game_id")
        out[f"{tag}_points"] = mine.points.sum()
        out[f"{tag}_poss"] = mine.points.size()
        for q in range(REGULATION):
            per = p[(p.home == side) & (p.period == q + 1)].groupby("espn_game_id").points.sum()
            out[f"{tag[0]}p{q + 1}"] = per
    for i, name in enumerate(ENDINGS):
        out[f"end_{name}"] = p[p.ending == i].groupby("espn_game_id").size()
    return out.fillna(0).reset_index()


def summary(g: pd.DataFrame) -> dict:
    team_pts = np.concatenate([g.home_points, g.away_points])
    team_poss = np.concatenate([g.home_poss, g.away_poss])
    total, margin = g.home_points + g.away_points, g.home_points - g.away_points
    ends = g[[f"end_{e}" for e in ENDINGS]].sum()
    out = {
        "games": len(g),
        "possessions per team": team_poss.mean(),
        "points per team": team_pts.mean(),
        "points per 100 possessions": 100 * team_pts.sum() / team_poss.sum(),
        "spread of team points (sd)": team_pts.std(),
        "spread of possessions per team (sd)": team_poss.std(),
        "spread of the total (sd)": total.std(),
        "spread of the margin (sd)": margin.std(),
        "team points, 10th percentile": np.quantile(team_pts, 0.1),
        "team points, 90th percentile": np.quantile(team_pts, 0.9),
        "margin of 20 or more, share": (margin.abs() >= 20).mean(),
        "margin of 5 or less, share": (margin.abs() <= 5).mean(),
        "overtime share": (g.periods > REGULATION).mean(),
    }
    for q in range(REGULATION):
        out[f"points per team, period {q + 1}"] = (
            g[f"hp{q + 1}"].mean() + g[f"ap{q + 1}"].mean()
        ) / 2
    for e in ENDINGS:
        out[f"ending share: {e}"] = ends[f"end_{e}"] / ends.sum()
    # step 3: does a period's margin fall with the margin before it (slope of one on the other)
    before = np.zeros(len(g))
    for q in range(REGULATION):
        m = (g[f"hp{q + 1}"] - g[f"ap{q + 1}"]).to_numpy(float)
        if q > 0:
            b = before - before.mean()
            out[f"margin slope, period {q + 1} on before"] = float((b * m).sum() / (b * b).sum())
        before = before + m
    return out


def load(tidy: Path) -> pd.DataFrame:
    """Regular-season possessions of games that reached four periods."""
    cols = ["espn_game_id", "season", "possession", "period", "start_seconds", "offense_home",
            "start_kind", "ending", "points", "length"]  # fmt: skip
    p = pd.read_parquet(tidy / "possessions.parquet", columns=cols)
    games = pd.read_parquet(tidy / "games.parquet", columns=["espn_game_id", "season_type"])
    p = p[p.espn_game_id.isin(set(games[games.season_type == 2].espn_game_id.astype(str)))]
    whole = p.groupby("espn_game_id").period.transform("max") >= REGULATION
    return p[whole]


def check(tidy: Path, n_games: int, held: int = 2025) -> pd.DataFrame:
    p = load(tidy)
    tables = fit(p[p.season < held])
    print(f"tables from {tables.n:,} possessions of seasons before {held}")
    sim = simulate(tables, n_games)
    real = real_games(p[p.season == held])
    a, b = summary(real), summary(sim)
    t = pd.DataFrame({"real 2024-25": a, "chain": b})
    t["chain / real"] = t.chain / t["real 2024-25"]
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nbaprops.chain", description=__doc__)
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--step1-only", action="store_true", help="league-average chain only")
    ap.add_argument("--step2-only", action="store_true", help="steps 1 and 2, step 2 files")
    ap.add_argument("--step3-only", action="store_true", help="steps 1 to 3, no players")
    ap.add_argument("--step4-only", action="store_true", help="steps 1 to 4, no substitutions")
    ap.add_argument("--step5-only", action="store_true", help="steps 1 to 5, no whole chain")
    ap.add_argument(
        "--reuse-step5",
        action="store_true",
        help="skip steps 4 and 5; step 6 reads the step 5 settings from its file",
    )
    ap.add_argument("--sims", type=int, default=400, help="steps 2, 3: games played per matchup")
    ap.add_argument(
        "--hazard-only",
        action="store_true",
        help="steps 1 to 3 without their files, then the hazard rule (chain_hazard_* files)",
    )
    ap.add_argument("--seed", type=int, default=42, help="--hazard-only: seed of its runs")
    args = ap.parse_args(argv)
    t = check(args.tidy_dir, args.games)
    if args.hazard_only:
        from nbaprops import chainhazard, chainscore, chainteams

        res = chainteams.run(args.tidy_dir, args.sims, args.games)
        res3 = chainscore.run(res, args.sims, args.games)
        resh = chainhazard.run(res, res3, args.tidy_dir, args.sims, args.seed)
        chainhazard.report(resh, args.tidy_dir, t["real 2024-25"])
        return 0
    if args.step1_only:
        print(t.to_string(float_format="{:.3f}".format))
        t.to_csv(args.tidy_dir / "chain_check.csv")
        return 0
    from nbaprops import chainteams  # step 2: team strength and pace for each matchup

    res = chainteams.run(args.tidy_dir, args.sims, args.games)
    chainteams.report(res, args.tidy_dir, write=args.step2_only)
    cols = chainteams.check_columns(res).drop(columns="league chain")
    if not args.step2_only:
        from nbaprops import chainscore  # step 3: the score in the chain

        res3 = chainscore.run(res, args.sims, args.games)
        chainscore.report(res3, args.tidy_dir)
        cols = cols.join(chainscore.check_columns(res3))
    t = t.join(cols)
    for c in cols:
        t[f"{c} / real"] = t[c] / t["real 2024-25"]
    print("\n--check: real 2024-25, league chain (step 1), team chains (step 2), score (step 3)")
    print(t.to_string(float_format="{:.3f}".format))
    t.to_csv(
        args.tidy_dir / ("chain_check_teams.csv" if args.step2_only else "chain_check_score.csv")
    )
    if args.step2_only or args.step3_only:
        return 0
    subs_settings, shares_set = None, None
    if not args.reuse_step5:
        from nbaprops import chainplayers  # step 4: who gets the stat, real lineups

        res4 = chainplayers.run(res, res3, args.tidy_dir, args.sims)
        chainplayers.report(res4, args.tidy_dir)
        shares_set = (res4.n_last, res4.k, res4.k_assisted)
        del res4
        if args.step4_only:
            return 0
        from nbaprops import chainsubs  # step 5: substitutions, the chain's own lineups

        res5 = chainsubs.run(res, res3, args.tidy_dir, args.sims)
        chainsubs.report(res5, args.tidy_dir)
        subs_settings = res5.settings
        del res5
        if args.step5_only:
            return 0
    from nbaprops import chainwhole  # step 6: the whole chain

    res6 = chainwhole.run(res, res3, args.tidy_dir, args.sims, subs_settings, shares_set)
    chainwhole.report(res6, args.tidy_dir, t["real 2024-25"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
