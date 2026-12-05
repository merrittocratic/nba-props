"""Entry point: python -m nbaprops.possseq --tidy-dir data/tidy_long [--season N] [--check]

The sequence input for the possession network (step 3 of the possessions plan): one
sequence per player per game, one step per possession of the game (both teams'), in order,
whether or not he is on the floor. Built from possessions.parquet, possession_events.parquet,
stints.parquet and box_scores.parquet (nbaprops.possessions, nbaprops.plays and
nbaprops.ingame already handle the ESPN quirks). No model is fitted here.

    uv run --group model --group torch python -m nbaprops.possseq --tidy-dir data/tidy_long \
        --season 2025
    uv run --group model --group torch python -m nbaprops.possseq --tidy-dir data/tidy_long
    uv run --group model --group torch python -m nbaprops.possseq --tidy-dir data/tidy_long --check

Seasons are ESPN's label (2025 = 2024-25). Nothing after 2025 is read: every file is cut by
season or by the game ids of the seasons up to 2025 in the read itself, and --season above
2025 stops. Rows kept are those of nbaprops.ingame / ingamemodel (season types 2 and 3, not
game 401838140, box-score minutes above 0, did not play false, some stint time) minus the 11
All-Star and exhibition games (a side with under 100 games in the possessions table, as
eda/22_possessions_first_look.py does). Sides that are not five a side (0.31% of possessions)
need no special case: everything per player is read from who is in each stint.

When the prediction is made. The prediction at step k is made AFTER possession k is over.
Its inputs may use possession k and everything before it, and nothing later. The step's time
t_k is the later of the possession's end_seconds and the latest game_seconds of any event
filed in it (some rebounds and free throws are filed after end_seconds), made non-decreasing
by a running maximum. Targets at step k are the REST of the game after t_k: final minus so
far, for minutes, pts, reb, ast and fg3m. So-far counts are the possession_events of
possessions <= k; floor time is the stints cut at t_k (seconds of each stint inside [0, t_k],
as nbaprops.ingame cuts them); finals are the totals of all events and all stints, so so far
+ rest = final holds exactly. Being on the floor "now" is the stint covering t_k (start <
t_k <= end, as ingame.on_floor_at); "at the start" is the lineup at the possession's first
action (its start_stint). Limits that come with the stints and are shared with the checkpoint
models: they are reconstructed after the game and who starts periods 2 to 4 is worked out
from that whole period's plays (rare gaps filled from box minutes), so a live model could
not read them as they are.

Layout (one folder per season, <tidy-dir>/possseq/<season>/):
    X.npy       float16 (n_steps, 47)  the step inputs, INPUT_COLUMNS in order
    Y.npy       int16   (n_steps, 5)   rest of game: minutes x 100 (rounded), pts, reb, ast, fg3m
    S.npy       float32 (n_seq, 8)     per-sequence inputs, STATIC_COLUMNS in order
    index.parquet one row per sequence: espn_game_id, espn_player_id, team, home, started,
                season, offset, length, ck6 ... ck42 (step of the checkpoint read, -1 if none),
                final_min, final_pts, final_reb, final_ast, final_fg3m (events and stints),
                has_pregame
    meta.json   column lists, scale, sizes, build seconds
Sequence i is X[offset_i : offset_i + length_i], steps in game order; all players of a game
share the same steps (length = possessions in the game). Data files are not in git.
Loader: load_season (memmaps), SeqSeason.batch (padded tensors and mask), collate, Scaler,
masked_pinball. Pre-game predictions come ONLY from walkforward_ahead.parquet (models that
had not seen the game), 2021 onward; before that has_pregame is 0 and the predictions 0.

Step inputs (INPUT_COLUMNS): time (elapsed and left minutes, period, overtime flag, minutes
left in the period), margin from his team's side after the possession, whether his team had
the ball, the ending (one-hot of nbaprops.possessions.ENDINGS), points scored by his team
and by the other in the possession, its length, on the floor at its start and now, what he
did in it (14 event counts), his running totals (pts, reb, ast, fg3m, fga, fta, tov, pf),
floor minutes so far, the length of his current stretch on and off the floor, his team's
possessions so far and per 48 minutes, and the seconds since the lineup last changed.

Expected (written 2026-12-04, before the full build). Table weight: 189,000 player-games
over 2018-19 to 2024-25 (21.3 players a game) at about 198 possessions a game is about 37
million steps; at 47 half-precision inputs plus 5 int16 targets that is 104 bytes a step,
about 3.9 GB for X and Y together, about 560 MB for the largest season. Average steps per
game 198 (99 possessions a team; 196 to 200 by season), so a sequence is about 28 times the
checkpoint table's 7 steps. Build time under 10 minutes for all seasons on the laptop.
Reconciliation against ingame_predictions.parquet (2025 player-games, the like-for-like
step: last possession ended by the checkpoint, so one may be in progress and the table's
so-far counts include plays of that possession up to the checkpoint clock): share of
so-far values equal about 99% or more at 12, 24 and 36 minutes (a quarter ends a possession)
and 88% to 97% at 6, 18, 30 and 42 for points, 93% to 98% for rebounds, 95% to 99% for
assists, 97% to 99.5% for threes; the average gap in points about 0.05 to 0.2 at the
mid-quarter checkpoints and near 0 at quarter ends; floor minutes gap 0.05 to 0.15 at the
mid-quarter checkpoints and under 0.02 at quarter ends. Margin equal in 90% or more.
So far + rest = final (events and stints) exact for all four counts; against the box-score
finals in the checkpoint file equal in about 99% (pts 99.9, reb 99.1, ast 99.8, fg3m 99.98,
as H1 (b)); final minutes within 0.05 in 99%. Players with no possession ended by the
checkpoint: none after minute 6 (a possession ends in every 6 minutes).

Observed (2026-12-04, first full build, 2018-19 to 2024-25, 8,878 games after the 11 All-Star
and exhibition games): 37.25 million steps estimated, 37.25 million built (the estimate counts
box-score players; the build also needs stint time), 104 bytes a step, 3.6 GB on disk in all
(X, Y, S and index; 2025 is 28,023 sequences, 5,542,561 steps, 577 MB against an estimate of
576 MB for X and Y). 197.8 steps a game in 2025. Build 5 to 6 seconds a season (about 40
seconds for the seven; the estimate pass reads the possessions and box scores again). A
rebuild gives byte-identical files (md5 of X, Y and S for 2025 checked). Reconciliation (2025,
27,515 player-games in ingame_predictions.parquet, all found, none without a step): so-far
points equal in 99.94% to 100.00% at every checkpoint, rebounds 99.81% to 100.00%, assists and
threes 100.00%, margin 98.71% to 100.00%; floor minutes within 0.05 minutes in 96.8% to 97.0%
at 12, 24 and 36 and in 61.9% to 63.6% at 6, 18, 30 and 42 (average gap 0.07 minutes, 4
seconds, the stretch between the last possession's end and the checkpoint clock). So far +
rest = final against the checkpoint file's finals: pts 99.96%, reb 99.30%, ast 99.71%, fg3m
100.00% (the box score's own disagreements with the plays), minutes within 0.05 in 100%. At the
last step of a game the rest of minutes is 0.055 on average (up to 0.4): time after the last
possession's t_k. All 47 columns finite; five starters a team in every team-game.

Against expectation: table weight, steps per game, build time (far under 10 minutes) and the
quarter-end figures as expected. Wrong: I expected 88% to 97% equal for points and 93% to 98%
for rebounds at the mid-quarter checkpoints; they are 99.9% or more, because a player's
events sit at the END of a possession, so a possession in progress at the checkpoint has
almost none before the checkpoint clock. The minutes gap is where the in-progress possession
shows (62% within 0.05 against the 0.05 to 0.15 minutes expected for the average gap: the
average is 0.07, as guessed, but I did not expect the share within 0.05 to be that low).

Review (2026-12-04, after the build; nothing above was changed and nothing was rebuilt). No
defect found in the builder. Every 2018-19 and 2024-25 game was cut after five random steps
(possessions and events after step k removed, stints cut at t_k) and rebuilt: the inputs of
steps <= k were bit-identical in all 13,135 cuts; four builders with a leak put in on purpose
were caught. The 2024-25 test of that kind is in tests/test_possseq.py. Two figures above
need a note. The steps built are 37,244,479 (37.24 million, not 37.25). The 0.07 minutes is
the floor-time gap averaged over players, about half of whom are on the floor; the clock
gap itself, checkpoint minus t_k of the step read, averages 8.8 seconds at minute 18 (median
7, largest 46) and 0.7 seconds at minute 36. Where the so-far counts differ from the
checkpoint file the step always has fewer, never more. Inputs to treat with care, all from
the tables and none from the builder: the lineup columns rest on stints rebuilt after the
game (0.04% of 2024-25 stints are guessed from box minutes); end_other (0.03% of
possessions) is decided by which team acts next; who gets a sequence at all (box minutes
above 0) is known only after the game, as in the checkpoint table. The number of steps in a
game is not an input and must not become one: read the sequences forwards only.

Clock steps (2026-12-05). The review found the possession models were read 8.5 to 9.3 seconds
behind the checkpoint clock at 6, 18, 30 and 42 minutes, missing substitutions made at dead
balls. Every sequence now also has a step at each of 3, 6, ..., 45 game minutes (CLOCK_MINUTES,
index columns clk3 ... clk45), placed after the last possession ended by that clock. It holds
the game at the clock: time, lineup, floor time and stretches at the clock, and the plays of a
possession still in progress that happened by the clock (ingame's boundary rule), which are
then left out of that possession's own step so nothing is counted twice. It has no ending, is
no possession (team_poss does not move), and the new 48th input is_clock is 1. On the floor
"at the start" is the lineup at the clock for a clock step. The models are read at the clock
step. ck6 ... ck42 still give the possession step of the old read. The files before this
change are kept beside the new ones as possseq_v1 (data, not in git).
Expected (before the rebuild): 37.24 million possession steps plus 15 a sequence for 189,000
sequences = about 40.1 million steps, 106 bytes a step, about 4.25 GB; 2025 about 5.96 million
steps, 212.8 a game. Reconciliation at the clock step against the checkpoint table: so-far
points, rebounds, assists and threes equal in 99.9% or more at all seven checkpoints (as
before); floor minutes within 0.05 in 99.5% or more at all seven (was 62% to 64% at 6, 18, 30
and 42); margin equal in 99.5% or more (was 98.7% at the lowest). Build under 2 minutes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import ingamemodel as igm
from nbaprops.ingame import CHECKPOINT_MINUTES, PERIOD_SECONDS
from nbaprops.possessions import ENDINGS, EVENT_KINDS, period_stop

LAST_SEASON = 2025
FIRST_SEASON = 2019
REAL_TEAM_GAMES = 100
SEASON_TYPES = igm.SEASON_TYPES
BAD_GAMES = set(igm.BAD_GAMES)
QUANTILES = igm.QUANTILES
TARGETS = igm.TARGETS  # minutes, pts, reb, ast, fg3m
MIN_SCALE = 100  # Y stores rest minutes x 100, rounded, as int16
GAME_SECONDS = 2880.0
TOTALS = ["pts", "reb", "ast", "fg3m", "fga", "fta", "tov", "pf"]
INPUT_COLUMNS = [
    "t_min", "game_left_min", "period", "is_ot", "period_left_min",
    "margin", "team_has_ball",
    *[f"end_{e}" for e in ENDINGS],
    "pts_for", "pts_against", "length",
    "on_floor_start", "on_floor_now",
    *[f"did_{k}" for k in EVENT_KINDS],
    *[f"tot_{s}" for s in TOTALS],
    "floor_min", "on_stretch_min", "off_stretch_min",
    "team_poss", "team_pace", "since_lineup_change_min",
    "is_clock",
]  # fmt: skip
N_IN = len(INPUT_COLUMNS)
STATIC_COLUMNS = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m",
                  "has_pregame", "home", "started"]  # fmt: skip
PRE = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m"]
CK_COLUMNS = [f"ck{m}" for m in CHECKPOINT_MINUTES]
CLOCK_MINUTES = list(range(3, 46, 3))  # a clock step is added at each of these game minutes
CLK_COLUMNS = [f"clk{m}" for m in CLOCK_MINUTES]
FINAL_COLUMNS = ["final_min", "final_pts", "final_reb", "final_ast", "final_fg3m"]
KIND_ID = {k: i for i, k in enumerate(EVENT_KINDS)}
END_ID = {e: i for i, e in enumerate(ENDINGS)}
BYTES_PER_STEP = N_IN * 2 + len(TARGETS) * 2
COL = {c: i for i, c in enumerate(INPUT_COLUMNS)}


def _check_season(season: int) -> None:
    if season > LAST_SEASON:
        raise SystemExit(f"season {season} is after {LAST_SEASON}: not read in this plan")


# ---------------------------------------------------------------------------------------
# One game


def checkpoint_steps(t: np.ndarray, period: np.ndarray, minutes=None) -> np.ndarray:
    """Last possession ended by each clock mark: the last one with t_k <= M x 60 that also
    meets ingame's period rule (period <= ceil(cut / 720)); -1 when there is none. `minutes`
    defaults to the seven checkpoints."""
    out = []
    for m in CHECKPOINT_MINUTES if minutes is None else minutes:
        cut = m * 60.0
        ok = (period <= int(np.ceil(cut / PERIOD_SECONDS))) & (t <= cut)
        idx = np.nonzero(ok)[0]
        out.append(int(idx[-1]) if len(idx) else -1)
    return np.array(out, dtype=np.int64)


def build_game(poss: pd.DataFrame, ev: pd.DataFrame, stints: pd.DataFrame,
               players: pd.DataFrame, clock_minutes: list[int] | None = None) -> dict:  # fmt: skip
    """The sequences of one game.

    poss: one row per possession (possession, period, start_seconds, end_seconds,
        offense_home, start_stint, ending). ev: possession_events rows (possession,
        espn_player_id, home, kind, points, game_seconds). stints: stint, start_seconds,
        end_seconds, home_players, away_players. players: espn_player_id, home (the rows of
        the sequences, in order). clock_minutes: game minutes at which a clock step is added
        (none by default; the season build passes CLOCK_MINUTES).

    A clock step at minute M sits right after the last possession ended by M x 60 (the
    checkpoint rule) and holds the game as it stands at that clock: its time is M x 60, the
    events of a possession still in progress that happened by the clock (ingame's rule: period
    <= ceil(cut / 720) and game_seconds <= cut) are counted in it and NOT again in that
    possession's own step, which then holds only what came after the clock (events, points
    and length). It has no ending, counts as no possession, and is_clock is 1.

    Returns x (N, P, N_IN) float32, rest (N, P, 5) float64 (minutes, pts, reb, ast, fg3m),
    so_far (N, P, 5) float64, final (P, 5), t (N,), ck (7,) the possession step of each
    checkpoint read, clk (len(clock_minutes),) the clock steps, is_clock (N,), started (P,),
    n_dropped_events. N = possessions + clock steps. Step k reads nothing after its own time
    (tested)."""
    poss = poss.sort_values("possession")
    K, P = len(poss), len(players)
    pids = players.espn_player_id.astype(str).to_numpy()
    home_p = players.home.to_numpy(bool)
    pos_no = poss.possession.to_numpy()
    period_p = poss.period.to_numpy(int)
    start_p = poss.start_seconds.to_numpy(float)
    end_p = poss.end_seconds.to_numpy(float)
    off_home_p = poss.offense_home.to_numpy(bool)

    # events -> (possession, player column, kind)
    ek = np.searchsorted(pos_no, ev.possession.to_numpy())
    ok = (ek < K) & (pos_no[np.minimum(ek, K - 1)] == ev.possession.to_numpy())
    n_dropped = int((~ok).sum())
    ev = ev[ok]
    ek = ek[ok]
    kind = ev.kind.astype(str).map(KIND_ID).to_numpy(int)
    pc = pd.Index(pids).get_indexer(ev.espn_player_id.fillna("").astype(str).to_numpy())
    ev_home = ev.home.to_numpy(bool)
    ev_pts = ev.points.to_numpy(float)
    ev_gs = ev.game_seconds.to_numpy(float)

    # possession time: later of the end and the latest event filed in it, never going back
    last_ev = np.full(K, -np.inf)
    np.maximum.at(last_ev, ek, ev_gs)
    t_p = np.maximum.accumulate(np.maximum(end_p, last_ev))

    # merged order: possessions and clock steps
    marks = list(clock_minutes or [])
    M = len(marks)
    cuts = np.array([m * 60.0 for m in marks])
    pmax = np.array([int(np.ceil(c / PERIOD_SECONDS)) for c in cuts], dtype=int)
    idx = checkpoint_steps(t_p, period_p, marks) if M else np.zeros(0, np.int64)
    N = K + M
    pos_p = np.arange(K) + np.searchsorted(idx, np.arange(K), side="left")  # marks before it
    pos_c = idx + 1 + np.arange(M)
    nxt = np.minimum(idx + 1, max(K - 1, 0))
    if M and K:
        in_prog = (idx + 1 < K) & (start_p[nxt] < cuts) & (period_p[nxt] <= pmax)
    else:
        in_prog = np.zeros(M, bool)
    is_clock = np.zeros(N, bool)
    is_clock[pos_c] = True

    def ex(a_p, a_c, dtype=float):
        out = np.zeros(N, dtype=dtype)
        out[pos_p] = a_p
        if M:
            out[pos_c] = a_c
        return out

    t = np.maximum.accumulate(ex(t_p, cuts))
    period = ex(period_p, pmax, int)
    seg_start = start_p.copy()
    for m in np.nonzero(in_prog)[0]:
        seg_start[nxt[m]] = max(seg_start[nxt[m]], cuts[m])
    length = np.clip(
        ex(end_p - seg_start, np.where(in_prog, cuts - start_p[nxt], 0.0) if M else 0.0), 0.0, None
    )
    ball_h = ex(off_home_p, in_prog & off_home_p[nxt] if M else False, bool)
    ball_a = ex(~off_home_p, in_prog & ~off_home_p[nxt] if M else False, bool)
    n_poss_h = np.cumsum(ex(off_home_p, False, bool))
    n_poss_a = np.cumsum(ex(~off_home_p, False, bool))

    # events -> step: the possession's own step, or the first clock step it had happened by
    es = pos_p[ek]
    placed = np.zeros(len(ek), bool)
    for m in range(M):
        early = (ek > idx[m]) & (ev_gs <= cuts[m]) & (period_p[ek] <= pmax[m]) & ~placed
        es[early] = pos_c[m]
        placed |= early

    # points and score by side
    pts_h = np.zeros(N)
    pts_a = np.zeros(N)
    np.add.at(pts_h, es[ev_home], ev_pts[ev_home])
    np.add.at(pts_a, es[~ev_home], ev_pts[~ev_home])
    margin_h = np.cumsum(pts_h) - np.cumsum(pts_a)

    # per player events by kind and running totals
    counts = np.zeros((N, P, len(EVENT_KINDS)), dtype=np.float64)
    has = pc >= 0
    np.add.at(counts, (es[has], pc[has], kind[has]), 1.0)
    pts_e = np.zeros((N, P))
    np.add.at(pts_e, (es[has], pc[has]), ev_pts[has])

    def k_(name: str) -> np.ndarray:
        return counts[:, :, KIND_ID[name]]

    step_stats = {
        "pts": pts_e,
        "reb": k_("oreb") + k_("dreb"),
        "ast": k_("assist"),
        "fg3m": k_("three_make"),
        "fga": k_("shot_attempt"),
        "fta": k_("ft_attempt"),
        "tov": k_("turnover"),
        "pf": k_("foul_committed"),
    }
    cum = {s: np.cumsum(v, axis=0) for s, v in step_stats.items()}
    final_counts = np.stack([cum[s][-1] for s in TOTALS[:4]], axis=1) if N else np.zeros((P, 4))

    # stints: presence, floor time, status now, stretches
    stints = stints.sort_values(["start_seconds", "stint"], kind="stable")
    st_id = stints.stint.to_numpy()
    st_s = stints.start_seconds.to_numpy(float)
    st_e = stints.end_seconds.to_numpy(float)
    S = len(stints)
    col_of = {p: i for i, p in enumerate(pids)}
    pres = np.zeros((S, P), dtype=bool)
    for s, (hp, ap) in enumerate(zip(stints.home_players, stints.away_players, strict=False)):
        for p in (*hp, *ap):
            c = col_of.get(str(p))
            if c is not None:
                pres[s, c] = True
    presf = pres.astype(np.float64)
    inside = np.clip(np.minimum(st_e[None, :], t[:, None]) - st_s[None, :], 0.0, None)
    floor_secs = inside @ presf  # (N, P) seconds on the floor inside [0, t_k]
    total_secs = (st_e - st_s) @ presf  # (P,)
    j = np.clip(np.searchsorted(st_e, t, side="left"), 0, S - 1)  # stint covering t_k
    on_now = pres[j]
    sidx = {int(s): i for i, s in enumerate(st_id)}
    ss_p = poss.start_stint.to_numpy()
    # a clock step: the lineup at the clock (a possession's start_stint is the lineup at its
    # first action, which can come after the clock)
    js = j.copy()
    js[pos_p] = [sidx.get(int(x), jj) for x, jj in zip(ss_p, j[pos_p], strict=True)]
    on_start = pres[js]
    stretch_start = np.zeros((S, P))
    for s in range(S):
        if s == 0:
            stretch_start[s] = 0.0 if S == 0 else st_s[0]
        else:
            same = pres[s] == pres[s - 1]
            stretch_start[s] = np.where(same, stretch_start[s - 1], st_s[s])
    stretch = np.clip(t[:, None] - stretch_start[j], 0.0, None)
    on_stretch = np.where(on_now, stretch, 0.0) / 60.0
    off_stretch = np.where(on_now, 0.0, stretch) / 60.0
    since_change = np.clip(t - st_s[j], 0.0, None) / 60.0

    # game-level columns, oriented to each player's side
    hp_ = home_p[None, :]
    margin = np.where(hp_, margin_h[:, None], -margin_h[:, None])
    ball = np.where(hp_, ball_h[:, None], ball_a[:, None])
    end_oh = np.zeros((N, len(ENDINGS)))
    for i, e in zip(pos_p, poss.ending.astype(str), strict=True):
        if e in END_ID:
            end_oh[i, END_ID[e]] = 1.0
    team_poss = np.where(hp_, n_poss_h[:, None], n_poss_a[:, None])
    pace = team_poss * GAME_SECONDS / np.maximum(t, 60.0)[:, None]
    p_stop = np.array([period_stop(int(p)) for p in period])
    one = np.ones((1, P))
    cols: dict[str, np.ndarray] = {
        "t_min": (t / 60.0)[:, None] * one,
        "game_left_min": np.clip(48.0 - t / 60.0, 0.0, None)[:, None] * one,
        "period": np.clip(period, 1, 5).astype(float)[:, None] * one,
        "is_ot": (period > 4).astype(float)[:, None] * one,
        "period_left_min": np.clip((p_stop - t) / 60.0, 0.0, None)[:, None] * one,
        "margin": margin,
        "team_has_ball": ball.astype(float),
        "pts_for": np.where(hp_, pts_h[:, None], pts_a[:, None]),
        "pts_against": np.where(hp_, pts_a[:, None], pts_h[:, None]),
        "length": length[:, None] * one,
        "on_floor_start": on_start.astype(float),
        "on_floor_now": on_now.astype(float),
        "floor_min": floor_secs / 60.0,
        "on_stretch_min": on_stretch,
        "off_stretch_min": off_stretch,
        "team_poss": team_poss.astype(float),
        "team_pace": pace,
        "since_lineup_change_min": since_change[:, None] * one,
        "is_clock": is_clock.astype(float)[:, None] * one,
    }
    for i, e in enumerate(ENDINGS):
        cols[f"end_{e}"] = end_oh[:, i][:, None] * one
    for i, k in enumerate(EVENT_KINDS):
        cols[f"did_{k}"] = counts[:, :, i]
    for s in TOTALS:
        cols[f"tot_{s}"] = cum[s]
    x = np.stack([cols[c] for c in INPUT_COLUMNS], axis=-1).astype(np.float32)

    # targets
    so_far = np.concatenate(
        [(floor_secs / 60.0)[:, :, None], np.stack([cum[s] for s in TOTALS[:4]], axis=-1)],
        axis=-1,
    )
    final = np.concatenate([(total_secs / 60.0)[:, None], final_counts], axis=1)
    rest = final[None, :, :] - so_far
    ck = checkpoint_steps(t_p, period_p)
    ck = np.where(ck >= 0, pos_p[np.maximum(ck, 0)], -1) if K else ck
    return {
        "x": x, "rest": rest, "so_far": so_far, "final": final, "t": t, "ck": ck,
        "clk": pos_c, "is_clock": is_clock,
        "started": on_start[pos_p[0]] if K else np.zeros(P, bool),
        "n_dropped_events": n_dropped,
    }  # fmt: skip


# ---------------------------------------------------------------------------------------
# A season


def exhibition_games(tidy: Path) -> set[str]:
    """Games with a side that has under 100 games in the possessions table (All-Star etc.)."""
    p = pd.read_parquet(
        tidy / "possessions.parquet",
        columns=["espn_game_id", "season", "offense_team", "defense_team"],
        filters=[("season", "<=", LAST_SEASON)],
    )
    p = p[p.season <= LAST_SEASON]
    per = pd.concat(
        [
            p[["espn_game_id", "offense_team"]].set_axis(["g", "team"], axis=1),
            p[["espn_game_id", "defense_team"]].set_axis(["g", "team"], axis=1),
        ]
    ).drop_duplicates()
    n = per.groupby("team").g.nunique()
    return set(per[per.team.isin(n[n < REAL_TEAM_GAMES].index)].g)


def read_season(tidy: Path, season: int) -> dict:
    """The tables of one season, each cut by season (or by that season's game ids) in the read."""
    _check_season(season)
    odd = exhibition_games(tidy)
    games = pd.read_parquet(
        tidy / "games.parquet",
        columns=["espn_game_id", "season", "season_type"],
        filters=[("season", "==", season)],
    )
    games = games[(games.season == season) & games.season_type.isin(SEASON_TYPES)]
    keep = set(games.espn_game_id.astype(str)) - BAD_GAMES - odd
    ids = sorted(keep)
    poss = pd.read_parquet(
        tidy / "possessions.parquet",
        columns=["espn_game_id", "season", "possession", "period", "start_seconds",
                 "end_seconds", "offense_home", "start_stint", "ending"],
        filters=[("season", "==", season)],
    )  # fmt: skip
    poss = poss[(poss.season == season) & poss.espn_game_id.isin(keep)]
    ids = sorted(set(poss.espn_game_id))
    f = [("espn_game_id", "in", ids)]
    ev = pd.read_parquet(tidy / "possession_events.parquet", filters=f)
    ev = ev[ev.espn_game_id.isin(keep)]
    st = pd.read_parquet(
        tidy / "stints.parquet",
        columns=["espn_game_id", "stint", "start_seconds", "end_seconds", "home_players",
                 "away_players"],
        filters=f,
    )  # fmt: skip
    st = st[st.espn_game_id.isin(keep)]
    box = pd.read_parquet(
        tidy / "box_scores.parquet",
        columns=["espn_game_id", "espn_player_id", "team", "home", "did_not_play", "minutes"],
        filters=f,
    )
    box = box[box.espn_game_id.isin(keep)]
    box = box[(~box.did_not_play) & (box.minutes > 0)].drop_duplicates(
        ["espn_game_id", "espn_player_id"]
    )
    pre = pd.read_parquet(
        tidy / "walkforward_ahead.parquet",
        columns=["espn_game_id", "espn_player_id", "season", *PRE],
        filters=[("season", "==", season)],
    )
    pre = pre[pre.season == season].drop(columns="season")
    return {"poss": poss, "ev": ev, "stints": st, "box": box, "pre": pre, "n_odd": len(odd)}


def estimate(tidy: Path, seasons: list[int]) -> pd.DataFrame:
    """Rows = games x possessions x players, and what they weigh, before anything is built."""
    rows = []
    odd = exhibition_games(tidy)
    for season in seasons:
        _check_season(season)
        p = pd.read_parquet(
            tidy / "possessions.parquet", columns=["espn_game_id", "season"],
            filters=[("season", "==", season)],
        )  # fmt: skip
        p = p[(p.season == season) & ~p.espn_game_id.isin(odd | BAD_GAMES)]
        k = p.groupby("espn_game_id").size()
        box = pd.read_parquet(
            tidy / "box_scores.parquet",
            columns=["espn_game_id", "did_not_play", "minutes"],
            filters=[("espn_game_id", "in", list(k.index))],
        )
        box = box[(~box.did_not_play) & (box.minutes > 0)]
        n = box.groupby("espn_game_id").size().reindex(k.index).fillna(0)
        rows.append(
            {"season": season, "games": len(k), "possessions": int(k.sum()),
             "sequences": int(n.sum()), "steps": int(((k + len(CLOCK_MINUTES)) * n).sum())}
        )  # fmt: skip
    out = pd.DataFrame(rows)
    out["mb"] = out.steps * BYTES_PER_STEP / 1e6
    return out


def build_season(tidy: Path, season: int, out_dir: Path | None = None) -> dict:
    """Build and write one season; returns timing and size."""
    t0 = time.time()
    d = read_season(tidy, season)
    ev_g = {g: x for g, x in d["ev"].groupby("espn_game_id", sort=False)}
    st_g = {g: x for g, x in d["stints"].groupby("espn_game_id", sort=False)}
    bx_g = {g: x for g, x in d["box"].groupby("espn_game_id", sort=False)}
    pre = d["pre"].set_index(["espn_game_id", "espn_player_id"])
    xs, ys, stat, rows = [], [], [], []
    offset, dropped, seq = 0, 0, 0
    for g, pg in d["poss"].groupby("espn_game_id", sort=True):
        if g not in st_g or g not in bx_g or g not in ev_g:
            continue
        st, bx = st_g[g], bx_g[g]
        on_stint = set()
        for hp, ap, a, b in zip(st.home_players, st.away_players, st.start_seconds,
                                st.end_seconds, strict=False):  # fmt: skip
            if b > a:
                on_stint.update(str(p) for p in (*hp, *ap))
        bx = bx[bx.espn_player_id.astype(str).isin(on_stint)]
        bx = bx.sort_values(["home", "espn_player_id"], ascending=[False, True])
        if bx.empty or len(pg) == 0:
            continue
        res = build_game(pg, ev_g[g], st, bx[["espn_player_id", "home"]], CLOCK_MINUTES)
        K, P = res["x"].shape[0], len(bx)
        dropped += res["n_dropped_events"]
        xs.append(res["x"].transpose(1, 0, 2).reshape(P * K, N_IN).astype(np.float16))
        y = np.empty((K, P, 5), dtype=np.int16)
        y[:, :, 0] = np.round(res["rest"][:, :, 0] * MIN_SCALE).clip(0, 32767)
        y[:, :, 1:] = res["rest"][:, :, 1:]
        ys.append(y.transpose(1, 0, 2).reshape(P * K, 5))
        p_rows = pre.reindex(pd.MultiIndex.from_arrays(
            [[g] * P, bx.espn_player_id.astype(str).to_numpy()]))  # fmt: skip
        pv = p_rows[PRE].to_numpy(np.float32)
        has_pre = ~np.isnan(pv).any(axis=1)
        pv = np.where(has_pre[:, None], pv, 0.0)
        s = np.column_stack([pv, has_pre, bx.home.to_numpy(bool), res["started"]]).astype(
            np.float32
        )
        stat.append(s)
        for i in range(P):
            rows.append(
                {"espn_game_id": g, "espn_player_id": str(bx.espn_player_id.iloc[i]),
                 "team": bx.team.iloc[i], "home": bool(bx.home.iloc[i]),
                 "started": bool(res["started"][i]), "season": season,
                 "offset": offset + i * K, "length": K,
                 **dict(zip(CK_COLUMNS, res["ck"].tolist(), strict=False)),
                 **dict(zip(CLK_COLUMNS, res["clk"].tolist(), strict=True)),
                 **dict(zip(FINAL_COLUMNS, res["final"][i].tolist(), strict=False)),
                 "has_pregame": bool(has_pre[i])}
            )  # fmt: skip
        offset += P * K
        seq += P
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    S = np.concatenate(stat)
    index = pd.DataFrame(rows)
    index.insert(0, "seq", np.arange(len(index)))
    out = (out_dir or tidy / "possseq") / str(season)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    np.save(out / "Y.npy", Y)
    np.save(out / "S.npy", S)
    index.to_parquet(out / "index.parquet", index=False)
    secs = time.time() - t0
    size = sum(f.stat().st_size for f in out.iterdir() if f.suffix == ".npy")
    meta = {"season": season, "n_steps": int(len(X)), "n_seq": int(len(index)),
            "n_games": int(index.espn_game_id.nunique()), "input_columns": INPUT_COLUMNS,
            "static_columns": STATIC_COLUMNS, "targets": TARGETS, "min_scale": MIN_SCALE,
            "checkpoints": CHECKPOINT_MINUTES, "clock_minutes": CLOCK_MINUTES,
            "build_seconds": round(secs, 1),
            "npy_bytes": size, "dropped_events": dropped}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ---------------------------------------------------------------------------------------
# Loading, batching, loss


@dataclass
class SeqSeason:
    season: int
    X: np.ndarray  # (n_steps, N_IN) float16, memmap
    Y: np.ndarray  # (n_steps, 5) int16, memmap
    S: np.ndarray  # (n_seq, 8) float32
    index: pd.DataFrame

    def __len__(self) -> int:
        return len(self.index)

    def sequence(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x (L, N_IN) float16, rest (L, 5) float32 in minutes / counts, static (8,))."""
        o, n = int(self.index.offset.iat[i]), int(self.index.length.iat[i])
        return self.X[o : o + n], rest_float(self.Y[o : o + n]), self.S[i]

    def batch(self, ids, scaler: Scaler | None = None) -> dict:
        """Padded batch of the sequences `ids` (positions in the index); see collate."""
        seqs = [self.sequence(int(i)) for i in ids]
        return collate([s[0] for s in seqs], [s[1] for s in seqs], np.stack([s[2] for s in seqs]),
                       scaler)  # fmt: skip

    def checkpoint_rows(self, minute: int) -> tuple[np.ndarray, np.ndarray]:
        """(sequence positions that have a step, absolute row of X and Y at the clock step)."""
        ck = self.index[f"clk{minute}"].to_numpy()
        ok = ck >= 0
        return np.nonzero(ok)[0], self.index.offset.to_numpy()[ok] + ck[ok]


def rest_float(y: np.ndarray) -> np.ndarray:
    """Y (int16) back to float32: minutes / MIN_SCALE in column 0, counts after."""
    out = np.asarray(y, dtype=np.float32).copy()
    out[..., 0] /= MIN_SCALE
    return out


def load_season(tidy: Path, season: int, mmap: bool = True) -> SeqSeason:
    _check_season(season)
    d = tidy / "possseq" / str(season)
    mode = "r" if mmap else None
    return SeqSeason(
        season,
        np.load(d / "X.npy", mmap_mode=mode),
        np.load(d / "Y.npy", mmap_mode=mode),
        np.load(d / "S.npy"),
        pd.read_parquet(d / "index.parquet"),
    )


class Scaler:
    """Mean and standard deviation per input column (and per static column) from the rows of
    the given sequences (use the fit games only), standardised and clipped to +-8 on use."""

    CLIP = 8.0

    def __init__(self, seasons: list[SeqSeason], seq_ids: list[np.ndarray]) -> None:
        n, s1, s2 = 0, np.zeros(N_IN), np.zeros(N_IN)
        st = np.concatenate([ss.S[ids] for ss, ids in zip(seasons, seq_ids, strict=False)])
        r1, r2 = np.zeros(len(TARGETS)), np.zeros(len(TARGETS))
        for ss, ids in zip(seasons, seq_ids, strict=False):
            for i in ids:
                o, ln = int(ss.index.offset.iat[i]), int(ss.index.length.iat[i])
                a = np.asarray(ss.X[o : o + ln], dtype=np.float64)
                s1 += a.sum(0)
                s2 += (a * a).sum(0)
                r = np.asarray(rest_float(ss.Y[o : o + ln]), dtype=np.float64)
                r1 += r.sum(0)
                r2 += (r * r).sum(0)
                n += ln
        self.mean = (s1 / n).astype(np.float32)
        self.std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0)).astype(np.float32)
        self.std = np.where(self.std > 1e-6, self.std, 1.0).astype(np.float32)
        self.smean = st.mean(0).astype(np.float32)
        self.sstd = np.where(st.std(0) > 1e-6, st.std(0), 1.0).astype(np.float32)
        self.rest_std = np.sqrt(np.maximum(r2 / n - (r1 / n) ** 2, 0.0)).astype(np.float32)

    def x(self, a: np.ndarray) -> np.ndarray:
        return np.clip((a.astype(np.float32) - self.mean) / self.std, -self.CLIP, self.CLIP)

    def s(self, a: np.ndarray) -> np.ndarray:
        return np.clip((a - self.smean) / self.sstd, -self.CLIP, self.CLIP).astype(np.float32)


def collate(xs: list[np.ndarray], ys: list[np.ndarray], statics: np.ndarray,
            scaler: Scaler | None = None) -> dict:  # fmt: skip
    """Pad sequences of different lengths to the longest. Returns x (B, T, N_IN) float32,
    y (B, T, 5) float32, static (B, 8) float32, mask (B, T) bool (True exactly on real steps),
    lengths (B,). Padded x and y are 0 (after scaling, if a scaler is given)."""
    lengths = np.array([len(a) for a in xs])
    B, T = len(xs), int(lengths.max())
    x = np.zeros((B, T, xs[0].shape[1]), dtype=np.float32)
    y = np.zeros((B, T, ys[0].shape[1]), dtype=np.float32)
    mask = np.arange(T)[None, :] < lengths[:, None]
    for i, (a, b) in enumerate(zip(xs, ys, strict=False)):
        x[i, : len(a)] = scaler.x(a) if scaler is not None else a
        y[i, : len(b)] = b
    st = np.asarray(statics, dtype=np.float32)
    return {"x": x, "y": y, "static": scaler.s(st) if scaler is not None else st,
            "mask": mask, "lengths": lengths}  # fmt: skip


def masked_pinball(pred, y, mask):
    """Pinball loss over 19 quantiles, averaged over real steps only (torch).
    pred (B, T, targets, 19), y (B, T, targets), mask (B, T) bool. Padded steps are selected
    out before any arithmetic, so whatever sits in them (even NaN) changes neither the loss
    nor the gradients."""
    import torch

    taus = torch.tensor(QUANTILES, dtype=pred.dtype, device=pred.device)
    p, t = pred[mask], y[mask]  # (n_real, targets, 19), (n_real, targets)
    diff = t.unsqueeze(-1) - p
    return torch.maximum(taus * diff, (taus - 1) * diff).mean()


# ---------------------------------------------------------------------------------------
# Reconciliation


def reconcile(tidy: Path, ss: SeqSeason) -> list[str]:
    """The clock step against ingame_predictions.parquet (2025 player-games)."""
    keys = ["espn_game_id", "espn_player_id"]
    cols = [*keys, "season", "checkpoint", "pts", "reb", "ast", "fg3m", "min", "margin",
            *FINAL_COLUMNS]  # fmt: skip
    pr = pd.read_parquet(tidy / "ingame_predictions.parquet", columns=cols,
                         filters=[("season", "<=", LAST_SEASON)])  # fmt: skip
    pr = pr[pr.season == ss.season]
    idx = ss.index.reset_index(drop=True)
    lines = [f"reconciliation, season {ss.season}: step state at the clock step against "
             "ingame_predictions.parquet"]  # fmt: skip
    n_pg = pr[keys].drop_duplicates().shape[0]
    have = pr[keys].drop_duplicates().merge(idx[keys], on=keys)
    lines.append(f"player-games in the file {n_pg:,}; found in the sequences {len(have):,}")
    tot_cols = {c: COL[f"tot_{c}"] for c in ("pts", "reb", "ast", "fg3m")}
    for m in CHECKPOINT_MINUTES:
        c = pr[pr.checkpoint == m].merge(
            idx[[*keys, "seq", "offset", f"clk{m}"]], on=keys, how="left"
        )
        miss = c.seq.isna() | (c[f"clk{m}"] < 0)
        c = c[~miss]
        row = (c.offset + c[f"clk{m}"]).to_numpy(np.int64)
        xr = np.asarray(ss.X[row], dtype=np.float64)
        parts = [f"checkpoint {m:2d}: n={len(c):,} no step {int(miss.sum())}"]
        for stat, ci in tot_cols.items():
            d = xr[:, ci] - c[stat].to_numpy(float)
            parts.append(f"{stat} equal {np.mean(d == 0):.2%} gap {np.abs(d).mean():.3f}")
        dm = xr[:, COL["floor_min"]] - c["min"].to_numpy(float)
        parts.append(
            f"min within 0.05 {np.mean(np.abs(dm) <= 0.05):.2%} gap {np.abs(dm).mean():.3f}"
        )
        dg = xr[:, COL["margin"]] - c["margin"].to_numpy(float)
        parts.append(f"margin equal {np.mean(dg == 0):.2%} gap {np.abs(dg).mean():.3f}")
        lines.append(" | ".join(parts))
    lines.append("so far + rest = final, against the file's final_* (box score; minutes: stints)")
    for m in CHECKPOINT_MINUTES:
        c = pr[pr.checkpoint == m].merge(idx[[*keys, "offset", f"clk{m}"]], on=keys, how="left")
        c = c[c[f"clk{m}"].notna() & (c[f"clk{m}"] >= 0)]
        row = (c.offset + c[f"clk{m}"]).to_numpy(np.int64)
        xr = np.asarray(ss.X[row], dtype=np.float64)
        yr = rest_float(ss.Y[row]).astype(np.float64)
        parts = [f"checkpoint {m:2d}"]
        for j, (stat, ci) in enumerate(tot_cols.items(), start=1):
            tot = xr[:, ci] + yr[:, j]
            parts.append(f"{stat} equal {np.mean(tot == c[f'final_{stat}'].to_numpy(float)):.2%}")
        dmin = xr[:, COL["floor_min"]] + yr[:, 0] - c["final_min"].to_numpy(float)
        parts.append(
            f"min within 0.05 {np.mean(np.abs(dmin) <= 0.05):.2%} gap {np.abs(dmin).mean():.3f}"
        )
        lines.append(" | ".join(parts))
    # events-and-stints finals stored in the index against the file's box finals, last rows
    lines.append("index finals (events and stints) against the file's final_*, all player-games")
    f1 = pr[pr.checkpoint == pr.checkpoint.min()].merge(idx[[*keys, *FINAL_COLUMNS]], on=keys,
                                                        suffixes=("", "_seq"))  # fmt: skip
    parts = []
    for c in FINAL_COLUMNS[1:]:
        parts.append(f"{c[6:]} equal {np.mean(f1[c] == f1[c + '_seq']):.2%}")
    parts.append(f"min within 0.05 {np.mean(np.abs(f1.final_min - f1.final_min_seq) <= 0.05):.2%}")
    lines.append(" | ".join(parts))
    return lines


# ---------------------------------------------------------------------------------------
# Entry point


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nbaprops.possseq", description=__doc__)
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--season", type=int, default=None, help="one season (ESPN label); default all")
    ap.add_argument("--check", action="store_true", help="reconcile built 2025 files only")
    args = ap.parse_args(argv)
    tidy = args.tidy_dir
    seasons = [args.season] if args.season else list(range(FIRST_SEASON, LAST_SEASON + 1))
    for s in seasons:
        _check_season(s)
    est = estimate(tidy, list(range(FIRST_SEASON, LAST_SEASON + 1)))
    print(
        f"estimate: {N_IN} inputs x 2 bytes + 5 targets x 2 bytes = {BYTES_PER_STEP} bytes a step"
    )
    print(est.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
    tot = est.steps.sum()
    print(f"all seasons: {tot:,} steps, {tot * BYTES_PER_STEP / 1e9:.2f} GB (X and Y)")
    if not args.check:
        for s in seasons:
            meta = build_season(tidy, s)
            print(f"season {s}: {meta['n_seq']:,} sequences, {meta['n_games']:,} games, "
                  f"{meta['n_steps']:,} steps, {meta['npy_bytes'] / 1e6:,.0f} MB on disk, "
                  f"built in {meta['build_seconds']} s, events outside possessions "
                  f"{meta['dropped_events']}")  # fmt: skip
    if LAST_SEASON in seasons:
        ss = load_season(tidy, LAST_SEASON)
        print(f"average steps per game {ss.index.length.mean():.1f}")
        for line in reconcile(tidy, ss):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
