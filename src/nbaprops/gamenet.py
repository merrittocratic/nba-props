"""Entry point: python -m nbaprops.gamenet {prepare,fair,fit,level,sample,score,bench} ...

A learned game simulator (2026-12-10; catalog Part N). A network that plays a whole NBA game one
possession at a time, the same game the Markov chain of catalog Part I plays, with the chain's
counted tables replaced by learned conditionals. Everything has run on the LAPTOP: data
preparation, the fits (CPU), the draws (MPS) and the scorer. The Databricks GPU job
(deploy/databricks/gamenet/) was built and never run (the workspace's GPU service is not
enabled). The real scores are in catalog N3 and at the end of this docstring.

    uv run --group model --group torch python -m nbaprops.gamenet prepare --fold main
    uv run --group model --group torch python -m nbaprops.gamenet fair --fold main
    uv run --group model --group torch python -m nbaprops.gamenet fit --fold main --seed 42 \
        [--batch 64] [--device cpu|mps|cuda] [--max-games N] [--epochs E]
    uv run --group model --group torch python -m nbaprops.gamenet level --fold main --seed 42
    uv run --group model --group torch python -m nbaprops.gamenet sample --fold main --seed 42 \
        [--sims 400] [--starts 0,12,24,36] [--rosters earlier,strict,appeared,fair] \
        [--length-draw even|fit] [--max-games N]
    uv run --group model --group torch python -m nbaprops.gamenet score --fold main --seed 42
    uv run --group model --group torch python -m nbaprops.gamenet bench --fold main

Paths. --tidy-dir is where the repo's tables are (data/tidy_long; read by prepare and score
only). --work-dir is where this module reads and writes its own files (default
<tidy-dir>/gamenet); each fold has its own folder <work-dir>/<fold>/, which is all that fit and
sample read, so the same code runs on Databricks with --work-dir pointing at a Unity Catalog
volume (/Volumes/themerrittocracytest/nba_props/...). prepare and score run on the laptop
(they read the repo's tables and the saved yardsticks); fit and sample run anywhere with torch.

Folds (seasons are ESPN's label, 2025 = 2024-25). main: fitted on 2020-21 to 2023-24, scored on
2024-25. dev: fitted on 2020-21 to 2022-23, scored on 2023-24. 2020-21 is the first season with
out-of-sample walk-forward forecasts (walkforward_ahead_tuned.parquet), which describe the
players, so fitting starts there. Ten percent of the fit seasons' games (by game, seed 42) are
held out for early stopping ("stop" games). Nothing after 2024-25 is read: every table is cut
by season in the read or straight after it. Games: regular season, reached four periods (as
chainteams.load), the 11 All-Star and exhibition games out (as possseq.exhibition_games).

The game, one step per possession (the possessions table of nbaprops.possessions):
  state before possession k: period, seconds left in it, game seconds elapsed, the score,
    which side has the ball, the previous possession's ending, points and length, whether it
    is a period's first possession, both fives, and for every rostered player his minutes,
    points, rebounds, assists and threes so far and how long he has been on (or off) the floor
    in the current stretch.
  1. substitutions, each team (before every possession, so at every dead ball and period
     break the data has; the network learns from the ending just played when a change can
     happen): how many change (0 to 5, never more than the available bench), who comes off (a
     Plackett-Luce draw without replacement over the five on the floor) and who comes on (the
     same over the available bench). At the first possession each team picks its starting
     five the same way. Five a side at every step by construction, so a team's minutes are 5 x
     the game's length (240 in regulation, 25 more per overtime) in every simulated game.
  2. the ending (the chain's six: made two, made three, miss and defensive rebound, turnover,
     free throws, end of period; the possessions table's rare "other" counts as a turnover, as
     chain.py does), its points (0 to 4, only the combinations the fit seasons have), its
     length (22 bins of 2 to 22 seconds, uniform inside a bin, never past the period's clock;
     an end of period takes the rest of the clock, so it cannot be drawn with more than 72
     seconds left, the longest possession there is) and the number of offensive rebounds (0
     to 3).
  3. who gets the stat, by pointers over the five on the floor (plus a "team" entry, which
     credits no player): the scorer of the possession's points (all of them; threes for a made
     three), whether a made shot was assisted and by whom (not the scorer), each offensive
     rebounder, and the defensive rebounder (always after a miss and defensive rebound, learned
     after free throws, never otherwise).
  The next possession goes to the other side; at a period break the period rule (the side with
  the first possession also starts period 4, the other side periods 2 and 3, a coin flip in
  overtime); after period 4 a level game goes to five-minute overtimes. As in the chain, points
  scored by the defence inside a possession (0.1%) are left out and the same side never has
  two possessions in a row.

Players are described by FEATURES known before tip-off, never by a learned per-player id:
  the ahead model's out-of-sample forecast for the game (walkforward_ahead_tuned.parquet:
  predicted minutes, per-36 rates and counts for pts, reb, ast, fg3m; a player without a row
  for this game takes his latest EARLIER row, and one with none is flagged no_forecast), his
  rank by predicted minutes on the roster and whether he is in its top five, and his usual
  on-floor pattern (chainsubs: seconds by game minute over his last 20 games plus the season
  to date, strictly before the game's date, shrunk with 3 pseudo-games toward the league's
  shape for his minutes band; eight 6-minute blocks) with the log of his number of earlier
  games. Team inputs: each side's points per possession for and against and possessions per
  game over its earlier games this season, shrunk toward the league average of the earlier
  seasons. Rookies and players new to a team are handled by the features. Never the betting
  line.

The network. A player encoder (an MLP of his descriptors and his state so far) gives every
rostered player a vector; a team is a masked MEAN of those vectors over its five on the floor
and over its available bench (mean, not sum, and the count is not an input, so the size of the
roster is not read). A GRU cell carries the history of the game (every possession's state,
ending, points, length and both fives). Heads, factorised per step as above; the pointers score
each player's vector against the step's context. Teacher forcing on real games: the loss is the
sum of every head's negative log-likelihood, averaged per possession, and each term is the log
chance of what the sampler would draw under the same masks: a set of players changed is the
exact chance of the set (every order summed), a possession that ran to the end of the clock is
the chance its length reaches the clock, and a real target the sampler can never draw (55 of
943,238 fit and stop possessions on main: a rare points value, an assist credited to the
scorer) is left out and counted. The same `step` code gives the log-likelihoods (real actions)
and the draws (sampling), so nothing differs between the two. The fit calls it once for all the
possessions of a batch (teacher_loss: under teacher forcing the state before each step is a
running sum of the data, and only the GRU needs a loop); the sampler calls it once a step.
teacher_loss_steps is the slow step-by-step reference the fast one must equal (tests).

Rosters (as chainsubs and boxbayes; every number names its roster):
  earlier-games roster (the lead, the honest pre-game roster): chainsubs.earlier_roster, the
    team's players of its last five games and of its earlier games this season, each available
    in a simulated game with the counted chance for which of the last five he appeared in
    (cs.appear_table, counted on the fold's fit seasons), at least five a side. Who plays is
    drawn, not known. A scored row counts the simulated games where his player was available;
    a player not on this roster scores 0 (as the chain). A player's rank and top-five flag
    are recomputed in every simulated game among the players available in it, as the fit saw
    them (rank among those who played); the stored rank is his place among all 18 listed.
  strict roster (review, 2026-12-10): the earlier-games roster with every player described
    by his latest forecast from BEFORE the game (never this game's row, which exists only for
    a player who appeared). Sampled beside the earlier-games roster where
    roster_strict.parquet exists. It is an upper bound on what the fresh rows are worth, not
    the size of a leak: an older forecast is also a worse forecast (minutes miss 5.02 against
    4.72 for the players who appeared), and in real use every listed player has a fresh one.
  appeared roster: the players who appeared (walk-forward rows, plus anyone the stints have on
    the floor). It knows who played; the number who appear correlates +0.63 with the size of
    the final margin (catalog J1, Review), so it also knows something about blowouts.
  roster known at the checkpoint (`fair`, second review, 2026-12-10; in-game starts only):
    the players who have been on the floor by the checkpoint, plus every other member of the
    earlier-games roster, described by his latest EARLIER forecast and available with the
    chance that a listed player with no minutes yet still appears (late_table: by his
    pre-game counted chance, his earlier predicted minutes and the size of the margin at the
    checkpoint, counted on the fold's fit seasons). An in-game start on the appeared roster
    is handed everyone who appears later, which is knowledge of the rest of the game.
  Training uses the appeared roster of the fit games (who could have played is all there).

Sampling: batched roll-outs on the device, --sims games per matchup (400 as the chain), pre-game
from the tip and in-game from the real state after minutes 12, 24 and 36, on the appeared
roster (as the chain's in-game runs; "knows who appears later") and on the roster known at the
checkpoint: the real possessions of the periods already played are fed through the same step
code (teacher forcing, real lineups and credits), then the network plays the rest. Neither
in-game roster knows that a player seen so far cannot return (six fouls, an ejection, an
injury): he stays available, and the network has no foul count.
Seed 42; the random numbers come from one torch generator per chunk on the device, so a
run repeats exactly on the same device and chunk size (tests on the CPU; checked on MPS).
A fit stopped by the wall-clock cap or a failure resumes from its last finished epoch and
gives the same model as an uninterrupted one on the same device (tests, CPU); a fit that has
stopped early is not trained further by a rerun. Every model, checkpoint and draw file is
written to local disk and then copied (save_safely), because a Databricks volume path takes no
random writes.

Scores (`score`, on the laptop, after `sample`; the same rows and rules as the chain's and
gamesim's tables, through chainjoint's functions): single stats, combined totals and minutes
(mean miss of the median against the ahead model's median, pinball over 19 quantiles, inside
10-90) beside the ahead model and versions A and B on the same rows, with the chain (simple and
hazard rule), boxbayes and gamesim read from their saved files; the game total and margin
(margin inside 10-90 by the signed rule of possjoint/boxbayes) beside the closing line as a
yardstick only; a player's points with the game total (correlation, fixed-mark joint log loss
via chainjoint.fixed_mark_events, and joint_scores' events); two teammates; double-doubles and
the ladder against nbaprops.likelihoods; substitution realism (a new five's share of team
possessions, run of one five, minute ranges); in-game final totals (the real figure at the
checkpoint plus the simulated rest) against the checkpoint trees and the possession GRU
(chainjoint.ingame_scores), for both in-game rosters, on all rows and split by whether the
row's player had played by the checkpoint. The in-game rows are of players who appeared in the
game (the saved models' tables hold no one else), for every model alike; a not-yet-seen player
on the roster known at the checkpoint is read on the simulated games he is in. The game total
is also given with the stop games' level (`level`: real / simulated total on the fit seasons'
stop games), beside the raw row. On dev only what has 2023-24 inputs is scored (single stats,
team totals, fixed marks, the check table).

Limits known before any fit: no fouls (foul trouble drives many substitutions; the chain has
none either); lineups are the stints rebuilt after the game, so nothing is live; the credit
gives all of a possession's points to one scorer (prepare reports how often the real
possession had two); the appeared roster used for training is the same roster that leaks
blowouts at scoring time, and the earlier-games roster's descriptor for a player who appeared is
this game's walk-forward prediction while one who did not takes his latest earlier prediction
(inherited from chainsubs.earlier_roster, which the chain and boxbayes use; the network has no
input that marks a forecast's age and is fitted on fresh ones only, and the strict roster
bounds the effect). The step credits rebuild a 2024-25 player's real points exactly in 94.5%
of player-games (mean absolute gap 0.07 points, 0.3% off by more than 2; free throws by a
second player in the possession are most of it); the scores compare the draws with the REAL
box score, so the gap counts as model error. A period ends when a possession reaches the end
of the clock or is an end of period; the real table leaves a median 1.3 seconds unplayed after
a period's last shot, which the sampler fills with a short end-of-period possession (about two
more possessions a game than the table has).

The clock (second review, 2026-12-10; catalog N3, Review). Three errors in how the sampler
spends the clock partly cancel. (1) A possession's length is drawn evenly inside its bin, but
the data's lengths are whole seconds in 93% of possessions (14 or 15 in the bin 14 to 16), so
the even draw is 0.47 s too long. (2) The network's own lengths are short (its length head,
teacher-forced on its own fit games, averages 0.15 s under the real lengths). (3) The sampler
plays all 2,880 seconds where the table's possessions cover 2,868, and plays about two more
possessions in the last 24 seconds of periods than the real game has, which score. (2) differs
by fit: main seed 42 ends 2 to 3 possessions and 2 to 3 points a game short, main seed 43 (whose
lengths are not short) 8 possessions and 6 points short; overtime is about 2% of games against a
real 5% in both. --length-draw fit corrects (1) alone (length_within_bins, counted on the fit
games): it leaves seed 42 4 to 6 points too high and seed 43 1 to 2 high. The even draw is the
default (chosen on seed 42's stop games) and every reported score uses it; `level` counts each
fit's level on its stop games and score reports it beside the raw total. The level also moves
with the season (the dev fold's game total is 3 points high). Fixing the clock needs a change to
the step data and a refit (not done).

Status (2026-12-10, after the second review): three real runs exist, all on the laptop (fit on
the CPU, draws on MPS, 400 games per matchup): main seed 42, main seed 43 and dev seed 42. The
Databricks GPU job was never run. 436,310 parameters. Prepare: main 6,001 games, 1,187,157
possessions, 72.6 MB; dev 4,770 games, 60.3 MB. Pre-game, on the earlier-games roster (the
lead), single stats sit between the chain and the ahead model (points about 1.5% behind the
ahead model), substitutions are close to real, and the game total's level is off by 2 to 6
points, differently by fit and by season. In-game, the appeared roster knows who
appears later; on the roster known at the checkpoint the simulator is level with the possession
GRU. Lineups are rebuilt after the game, so nothing is live. The scores, against the
expectation written before each run, are in catalog Part N (N3 and N3, Review).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from nbaprops import chain

SEED = 42
FOLDS = {"main": ((2021, 2022, 2023, 2024), 2025), "dev": ((2021, 2022, 2023), 2024)}
FIRST_SEASON = 2021  # first season with walk-forward forecasts
HIST_FIRST = 2019  # earlier seasons feed the players' patterns and the team inputs only
LAST_SEASON = 2025  # nothing later is read
STOP_SHARE = 0.10
REAL_TEAM_GAMES = 100  # a side with fewer games in the possessions table is an exhibition

ENDINGS = list(chain.ENDINGS)  # made_two, made_three, miss_def_rebound, turnover, ft, end_period
N_END = len(ENDINGS)
END_PERIOD = ENDINGS.index("end_period")
MADE = (ENDINGS.index("made_two"), ENDINGS.index("made_three"))
THREE = ENDINGS.index("made_three")
MAX_POINTS = 4
N_PTS = MAX_POINTS + 1
DUR_EDGES = np.array([*range(0, 42, 2), 50.0, 72.0], float)  # seconds; 22 bins
N_DUR = len(DUR_EDGES) - 1
DUR_MAX = float(DUR_EDGES[-1])
MAX_OREB = 3
TEAM_CODE = -2  # a credit to the team, or to a player not on the floor at the first action
NONE_CODE = -1
REG_PERIODS, MAX_PERIODS = 4, 8
MAX_STEPS = 420  # a guard; a real game is about 200 possessions (overtime up to about 260)
NEG = -1e9

N_LAST, K_PATTERN = 20, 3.0  # the pattern: last 20 games + season to date, 3 pseudo-games
PAT_BLOCKS = 8
K_PPP, K_PACE = 500.0, 5.0  # team inputs: pseudo-possessions and pseudo-games of the league
PRED = ["pred_minutes", "pred_rate36_pts", "pred_rate36_reb", "pred_rate36_ast",
        "pred_rate36_fg3m", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m"]  # fmt: skip
DESC = [*PRED, "rank", "top5", "no_forecast", "hist_games",
        *[f"pat{i}" for i in range(PAT_BLOCKS)]]  # fmt: skip
TEAM_CTX = ["home_off_ppp", "home_def_ppp", "home_pace", "away_off_ppp", "away_def_ppp",
            "away_pace"]  # fmt: skip
STEP_I8 = ["period", "offense", "ending", "points", "n_oreb", "scorer", "assisted", "assister",
           "oreb0", "oreb1", "oreb2", "dreb_flag", "dreb", "last_in_period"]  # fmt: skip
SIMS = 400
STARTS = (0, 12, 24, 36)
STATS = ["pts", "reb", "ast", "fg3m"]
ROSTERS = ("earlier", "strict", "appeared")
FAIR_MINUTES = (12, 24, 36)  # in-game starts with a roster that knows only the game so far
FAIR_BASE = (0.1, 0.3, 0.6, 0.85)  # edges: the pre-game counted chance of appearing
FAIR_PM = (8.0, 16.0, 24.0)  # edges: predicted minutes of the latest EARLIER forecast
FAIR_MARGIN = (9.5, 19.5)  # edges: size of the margin at the checkpoint
FAIR_PRIOR = 20.0  # pseudo-rows of the cell's rate without the margin
IG_KNOWS = "gamenet, knows who appears later"
IG_FAIR = "gamenet, roster known at the checkpoint"
ROSTER_NAMES = {"earlier": "gamenet, earlier-games roster",
                "strict": "gamenet, earlier-games roster, earlier forecasts only",
                "appeared": "gamenet, appeared roster (knows who played)"}  # fmt: skip
SKIPPED = "targets outside a mask (a count, not a loss)"
LOSS_VERSION = 2  # 2: the loss after the review of 2026-12-10 (exact set term, masks, clock)


def save_safely(write, dest: Path) -> None:
    """Run write(path) on a local temporary file, then copy the finished file to dest in one
    sequential pass. A Unity Catalog volume path (/Volumes/...) takes no random writes or
    appends, which torch.save and numpy's zip writer make; a plain copy is sequential. The
    copy lands beside dest first and is renamed over it, so an interrupted run leaves the last
    complete file (where the path cannot rename, it is copied straight to dest)."""
    dest = Path(dest)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / dest.name
        write(tmp)
        part = dest.with_name(dest.name + ".part")
        try:
            shutil.copyfile(tmp, part)
            os.replace(part, dest)
        except OSError:
            shutil.copyfile(tmp, dest)
            if part.exists():
                part.unlink()


def period_bounds(period):
    """(game seconds at the period's start, its length) for numpy or torch periods."""
    if isinstance(period, torch.Tensor):
        p = period.to(torch.float32)
        reg = p <= REG_PERIODS
        start = torch.where(reg, 720.0 * (p - 1), 2880.0 + 300.0 * (p - 5))
        return start, torch.where(reg, torch.full_like(p, 720.0), torch.full_like(p, 300.0))
    p = np.asarray(period, float)
    reg = p <= REG_PERIODS
    return np.where(reg, 720.0 * (p - 1), 2880.0 + 300.0 * (p - 5)), np.where(reg, 720.0, 300.0)


def fold_dir(work: Path, fold: str) -> Path:
    return Path(work) / fold


# =========================================================================== prepare (laptop)


def exhibition_games(tidy: Path) -> set[str]:
    """Games with a side that has under 100 games in the possessions table (All-Star etc.);
    possseq.exhibition_games, copied so this module does not import scikit-learn."""
    p = pd.read_parquet(tidy / "possessions.parquet",
                        columns=["espn_game_id", "season", "offense_team", "defense_team"],
                        filters=[("season", "<=", LAST_SEASON)])  # fmt: skip
    per = pd.concat([p[["espn_game_id", "offense_team"]].set_axis(["g", "team"], axis=1),
                     p[["espn_game_id", "defense_team"]].set_axis(["g", "team"], axis=1)]
                    ).drop_duplicates()  # fmt: skip
    n = per.groupby("team").g.nunique()
    return set(per[per.team.isin(n[n < REAL_TEAM_GAMES].index)].g.astype(str))


def load_games(tidy: Path, held: int) -> pd.DataFrame:
    """chainteams' games (regular season, reached four periods), seasons HIST_FIRST to held,
    exhibitions out; one row per game in date order."""
    from nbaprops import chainteams as ct

    _, g = ct.load(tidy)
    g = g[(g.season >= HIST_FIRST) & (g.season <= held)]
    g = g[~g.espn_game_id.isin(exhibition_games(tidy))]
    return g.reset_index(drop=True)


def team_context(poss: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per game: each side's points per possession for and against and possessions per game
    over its EARLIER games of the season, shrunk toward the league of the earlier seasons
    (K_PPP pseudo-possessions, K_PACE pseudo-games). Nothing from the game itself or later."""
    p = poss.merge(games[["espn_game_id", "home_team", "away_team"]], on="espn_game_id")
    p["off_team"] = np.where(p.offense_home, p.home_team, p.away_team)
    p["def_team"] = np.where(p.offense_home, p.away_team, p.home_team)
    o = p.groupby(["espn_game_id", "off_team"]).agg(pf=("points", "sum"), nf=("points", "size"))
    d = p.groupby(["espn_game_id", "def_team"]).agg(pa=("points", "sum"), na=("points", "size"))
    o.index.names = d.index.names = ["espn_game_id", "team"]
    tg = o.join(d, how="outer").fillna(0.0).reset_index()
    tg = tg.merge(games[["espn_game_id", "date", "season"]], on="espn_game_id")
    tg = tg.sort_values(["team", "date", "espn_game_id"], kind="stable").reset_index(drop=True)
    grp = tg.groupby(["team", "season"])
    for c in ("pf", "nf", "pa", "na"):
        tg[f"c_{c}"] = grp[c].cumsum() - tg[c]
    tg["c_games"] = grp.cumcount()
    by_season = tg.groupby("season")[["pf", "nf", "na"]].sum()
    games_s = tg.groupby("season").size()
    lg = {}
    for s in sorted(tg.season.unique()):
        prev = by_season.index < s
        if prev.any():
            lg[s] = (by_season.pf[prev].sum() / by_season.nf[prev].sum(),
                     by_season.nf[prev].sum() / games_s[prev].sum())  # fmt: skip
        else:  # the first season read: its own league (used only for history, not fitted)
            lg[s] = (by_season.pf[s] / by_season.nf[s], by_season.nf[s] / games_s[s])
    l_ppp = tg.season.map(lambda s: lg[s][0]).to_numpy(float)
    l_pace = tg.season.map(lambda s: lg[s][1]).to_numpy(float)
    tg["off_ppp"] = (tg.c_pf + K_PPP * l_ppp) / (tg.c_nf + K_PPP)
    tg["def_ppp"] = (tg.c_pa + K_PPP * l_ppp) / (tg.c_na + K_PPP)
    tg["pace"] = (tg.c_nf + K_PACE * l_pace) / (tg.c_games + K_PACE)
    out = games[["espn_game_id", "home_team", "away_team"]].copy()
    for side in ("home", "away"):
        m = tg.rename(columns={"team": f"{side}_team"})[
            ["espn_game_id", f"{side}_team", "off_ppp", "def_ppp", "pace"]
        ]
        m = m.rename(columns={c: f"{side}_{c}" for c in ("off_ppp", "def_ppp", "pace")})
        out = out.merge(m, on=["espn_game_id", f"{side}_team"], how="left")
    return out[["espn_game_id", *TEAM_CTX]]


def descriptors(members: pd.DataFrame, wf: pd.DataFrame, hist, shape: np.ndarray,
                own_row: bool = True) -> pd.DataFrame:  # fmt: skip
    """DESC per roster member. members: espn_game_id, side, pid, date, season (one row per
    member). wf: walk-forward rows (espn_game_id, pid, date, PRED). hist: chainsubs.History of
    stint seconds by game minute; shape: the league's pattern by minutes band. This game's
    walk-forward row (a pre-game forecast from a model that had not seen the season), else
    the player's latest row from an EARLIER date, else no_forecast. The pattern reads games
    strictly before the date. Rank and top five within (game, side) of these members (the
    sampler recomputes both among the players available in each simulated game). own_row
    False: this game's row is never read, so every member takes his latest EARLIER forecast
    (the "strict" roster: a walk-forward row exists only for a player who appeared, so on the
    earlier-games roster reading it tells a fresh forecast from a stale one by who played)."""
    from nbaprops import chainsubs as cs

    m = members.reset_index(drop=True).copy()
    m["_i"] = np.arange(len(m))
    cur = wf[["espn_game_id", "pid", *PRED]].drop_duplicates(["espn_game_id", "pid"])
    m = m.merge(cur, on=["espn_game_id", "pid"], how="left")
    last = wf[["pid", "date", *PRED]].rename(columns={c: f"l_{c}" for c in PRED})
    last = last.sort_values("date", kind="stable")
    m = (
        pd.merge_asof(
            m.sort_values("date", kind="stable"),
            last,
            on="date",
            by="pid",
            allow_exact_matches=False,
        )
        .sort_values("_i")
        .reset_index(drop=True)
    )
    have = m.pred_minutes.notna() & own_row
    for c in PRED:
        m[c] = m[c].where(have, m[f"l_{c}"]).astype(float)
    m["no_forecast"] = m.pred_minutes.isna().astype(float)
    for c in PRED:
        m[c] = m[c].fillna(0.0).clip(lower=0.0)
    sums = hist.asof(m.pid.to_numpy(), m.date.to_numpy(), m.season.to_numpy(), N_LAST)
    pat = cs.pattern(sums, K_PATTERN, shape, cs.band_of(m.pred_minutes.to_numpy()))
    blocks = pat.reshape(len(m), PAT_BLOCKS, -1).mean(axis=2)
    for i in range(PAT_BLOCKS):
        m[f"pat{i}"] = blocks[:, i]
    m["hist_games"] = np.log1p(sums[:, -1])
    m = m.sort_values(["espn_game_id", "side", "pred_minutes", "pid"],
                      ascending=[True, True, False, True], kind="stable")  # fmt: skip
    m["rank"] = m.groupby(["espn_game_id", "side"]).cumcount().astype(float)
    m["top5"] = (m["rank"] < 5).astype(float)
    m = m.sort_values("_i").reset_index(drop=True)
    return m[[*members.columns, *DESC]]


def credits(p: pd.DataFrame, ev: pd.DataFrame, home5: np.ndarray, away5: np.ndarray,
            slot_of: dict) -> dict:  # fmt: skip
    """Per possession (rows of p, in order): scorer, assisted, assister, offensive rebounders,
    defensive rebound flag and rebounder, as roster slots (TEAM_CODE: the team, or a player
    not in that side's five at the first action; NONE_CODE: none). The scorer is the offence's
    player with the most points in the possession."""
    n = len(p)
    key = pd.Series(np.arange(n), index=p.espn_game_id.astype(str) + "|" + p.possession.astype(str))
    e = ev.assign(step=key.reindex(ev.espn_game_id.astype(str) + "|"
                                   + ev.possession.astype(str)).to_numpy())  # fmt: skip
    e = e[np.isfinite(e.step.to_numpy(float))].copy()
    e["step"] = e.step.astype(int)
    off_home = p.offense_home.to_numpy(bool)[e.step.to_numpy()]
    e["off"] = e.home.to_numpy(bool) == off_home
    e["pid"] = e.espn_player_id.fillna("").astype(str)
    kind = e.kind.astype(str)
    gid = p.espn_game_id.astype(str).to_numpy()
    offense = np.where(p.offense_home.to_numpy(bool), 0, 1)

    def slot_on(steps, pids, side):
        """Roster slot of each (step, pid) if he is in that side's five at the step."""
        out = np.full(len(steps), TEAM_CODE, np.int16)
        for i, (k, pid, sd) in enumerate(zip(steps, pids, side, strict=True)):
            sl = slot_of.get((gid[k], int(sd), pid))
            if sl is None or pid == "":
                continue
            five = home5[k] if sd == 0 else away5[k]
            if (five == sl).any():
                out[i] = sl
        return out

    res = {
        c: np.full(n, NONE_CODE, np.int16)
        for c in ("scorer", "assisted", "assister", "oreb0", "oreb1", "oreb2", "dreb_flag", "dreb")
    }
    res["n_oreb"] = np.zeros(n, np.int16)
    split = np.zeros(n, bool)
    # scorer
    s = e[kind.isin(["shot_make", "ft_make"]) & e.off]
    s = s.groupby(["step", "pid"], as_index=False).points.sum()
    s = s[s.points > 0]
    split[s.step.value_counts().loc[lambda c: c > 1].index.to_numpy()] = True
    s = s.sort_values(["step", "points"], ascending=[True, False], kind="stable")
    s = s.drop_duplicates("step")
    st = s.step.to_numpy()
    res["scorer"][st] = slot_on(st, s.pid.to_numpy(), offense[st])
    # assists (a made two or three only)
    ending = p.ending_code.to_numpy()
    made = np.isin(ending, MADE)
    res["assisted"][made] = 0
    a = e[(kind == "assist") & e.off].drop_duplicates("step")
    a = a[made[a.step.to_numpy()]]
    st = a.step.to_numpy()
    res["assisted"][st] = 1
    sl = slot_on(st, a.pid.to_numpy(), offense[st])
    res["assister"][st] = np.where(sl >= 0, sl, NONE_CODE)  # not on the floor: unknown
    # offensive rebounds (players and team), up to MAX_OREB
    o = e[(kind == "oreb") & e.off].copy()
    o["j"] = o.groupby("step").cumcount()
    res["n_oreb"] = np.minimum(np.bincount(o.step, minlength=n), MAX_OREB).astype(np.int16)
    o = o[o.j < MAX_OREB]
    for j in range(MAX_OREB):
        oo = o[o.j == j]
        st = oo.step.to_numpy()
        res[f"oreb{j}"][st] = slot_on(st, oo.pid.to_numpy(), offense[st])
    # defensive rebound (the first by the defence)
    res["dreb_flag"][:] = 0
    d = e[(kind == "dreb") & ~e.off].drop_duplicates("step")
    st = d.step.to_numpy()
    res["dreb_flag"][st] = 1
    res["dreb"][st] = slot_on(st, d.pid.to_numpy(), 1 - offense[st])
    res["split_points"] = split
    return res


def true_totals(ev: pd.DataFrame) -> pd.DataFrame:
    """Each player's pts, reb, ast, fg3m from the raw possession events.

    Read as possessions.reconstruct reads them."""
    from nbaprops import possessions as pm

    t = pm.reconstruct(ev)
    return t.rename(columns={"espn_player_id": "pid"}).astype({"pid": str, "espn_game_id": str})


def build_steps(p: pd.DataFrame, ev: pd.DataFrame, slot_of: dict, gindex: pd.Index):
    """The step arrays of every game of p (sorted by game order, possession). Returns
    (arrays, notes)."""
    n = len(p)
    notes = {}
    period = p.period.to_numpy()
    start, plen = period_bounds(period)
    clock = np.clip(start + plen - p.start_seconds.to_numpy(float), 0.0, plen)
    dur = np.clip(p.end_seconds.to_numpy(float) - p.start_seconds.to_numpy(float), 0.0, DUR_MAX)
    gid = p.espn_game_id.astype(str).to_numpy()
    home_off = p.offense_home.to_numpy(bool)
    fives = {}
    bad = 0
    for side, (a, b) in ((0, ("offense_players", "defense_players")),
                         (1, ("defense_players", "offense_players"))):  # fmt: skip
        lists = np.where(home_off, p[a].to_numpy(), p[b].to_numpy())
        out = np.full((n, 5), -1, np.int16)
        for i, lst in enumerate(lists):
            if lst is None or len(lst) != 5:
                continue
            sl = [slot_of.get((gid[i], side, str(x))) for x in lst]
            if any(v is None for v in sl):
                continue
            out[i] = sorted(sl)
        ok = (out >= 0).all(axis=1)
        bad += int((~ok).sum())
        # not five a side (0.3% of possessions): carry the last five of the game, else the next
        df = pd.DataFrame(np.where(ok[:, None], out, np.nan))
        df = df.groupby(gid).ffill().groupby(gid).bfill()
        fives[side] = df.to_numpy().astype(np.int16)
    notes["side-possessions not five a side (carried from a neighbour)"] = bad
    nxt_period = np.r_[period[1:], -1]
    nxt_game = np.concatenate([gid[1:], np.array([""], dtype=object)])
    ending_code = p.ending.astype(str).map({e: i for i, e in enumerate(ENDINGS)})
    ending_code = ending_code.fillna(ENDINGS.index("turnover")).to_numpy().astype(np.int16)
    p = p.assign(ending_code=ending_code)
    cr = credits(p, ev, fives[0], fives[1], slot_of)
    notes["possessions with points from two players (all credited to the top scorer)"] = int(
        cr.pop("split_points").sum())  # fmt: skip
    arr = {
        "period": period.astype(np.int16),
        "offense": np.where(home_off, 0, 1).astype(np.int16),
        "ending": ending_code,
        "points": np.clip(p.points.to_numpy(), 0, MAX_POINTS).astype(np.int16),
        "last_in_period": ((nxt_period != period) | (nxt_game != gid)).astype(np.int16),
        **cr,
        "clock": clock.astype(np.float32),
        "duration": dur.astype(np.float32),
        "home5": fives[0],
        "away5": fives[1],
    }
    arr = {k: (v.astype(np.int8) if k in STEP_I8 or k in ("home5", "away5") else v)
           for k, v in arr.items()}  # fmt: skip
    return arr, notes


def credit_check(p: pd.DataFrame, arr: dict, roster: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """How far the step credits rebuild each player's real totals (fit and held games)."""
    g = p.g.to_numpy()
    off = arr["offense"].astype(int)
    rows = []
    for col, stat, side, amount in (("scorer", "pts", off, arr["points"]),
                                    ("assister", "ast", off, None),
                                    ("oreb0", "reb", off, None), ("oreb1", "reb", off, None),
                                    ("oreb2", "reb", off, None), ("dreb", "reb", 1 - off, None),
                                    ("scorer", "fg3m", off, None)):  # fmt: skip
        sl = arr[col].astype(int)
        m = sl >= 0
        if stat == "fg3m":
            m &= arr["ending"] == THREE
        amt = np.ones(len(sl)) if amount is None else amount.astype(float)
        rows.append(pd.DataFrame({"g": g[m], "side": side[m], "slot": sl[m], "stat": stat,
                                  "v": amt[m]}))  # fmt: skip
    c = pd.concat(rows).groupby(["g", "side", "slot", "stat"]).v.sum().unstack(fill_value=0.0)
    c = c.reset_index().merge(roster[["g", "side", "slot", "pid", "espn_game_id"]],
                              on=["g", "side", "slot"])  # fmt: skip
    t = true_totals(ev[ev.espn_game_id.isin(set(p.espn_game_id))])
    m = t.merge(c, on=["espn_game_id", "pid"], how="left", suffixes=("", "_net")).fillna(0.0)
    out = {}
    for s in STATS:
        out[f"{s}: player-games equal"] = float((m[s] == m[f"{s}_net"]).mean())
        out[f"{s}: share of the real total credited"] = float(m[f"{s}_net"].sum() / m[s].sum())
    return out


def prepare(tidy: Path, work: Path, fold: str) -> dict:
    """Everything fit and sample need for one fold, in <work>/<fold>/."""
    from nbaprops import chainsubs as cs

    t0 = time.time()
    fit_seasons, held = FOLDS[fold]
    out = fold_dir(work, fold)
    out.mkdir(parents=True, exist_ok=True)
    notes = {"fold": fold, "fit seasons": list(fit_seasons), "held season": held}
    games_all = load_games(tidy, held)
    games = games_all[games_all.season >= FIRST_SEASON].reset_index(drop=True)
    gindex = pd.Index(games.espn_game_id)
    rng = np.random.default_rng(SEED)
    fit_ids = games.espn_game_id[games.season.isin(fit_seasons)].sort_values().to_numpy()
    stop = set(rng.choice(fit_ids, int(round(STOP_SHARE * len(fit_ids))), replace=False))
    games["split"] = np.where(games.season == held, "held",
                              np.where(games.espn_game_id.isin(stop), "stop", "fit"))  # fmt: skip
    # possessions (every season read for the team inputs; steps for FIRST_SEASON on)
    pcols = ["espn_game_id", "season", "possession", "period", "start_seconds", "end_seconds",
             "offense_home", "ending", "points", "offense_players", "defense_players"]  # fmt: skip
    poss = pd.read_parquet(tidy / "possessions.parquet", columns=pcols,
                           filters=[("season", "<=", held)])  # fmt: skip
    poss = poss[poss.espn_game_id.isin(set(games_all.espn_game_id))]
    ctx = team_context(poss[["espn_game_id", "offense_home", "points"]], games_all)
    games = games.merge(ctx, on="espn_game_id", how="left")
    p = poss[poss.espn_game_id.isin(set(gindex))].copy()
    del poss
    p["g"] = gindex.get_indexer(p.espn_game_id)
    p = p.sort_values(["g", "possession"], kind="stable").reset_index(drop=True)
    ev = pd.read_parquet(tidy / "possession_events.parquet",
                         columns=["espn_game_id", "possession", "espn_player_id", "home", "kind",
                                  "points"],
                         filters=[("espn_game_id", "in", list(gindex))])  # fmt: skip
    ev["espn_game_id"] = ev.espn_game_id.astype(str)
    # walk-forward rows (pre-game forecasts) and the stint history
    wf = cs.walk_rows(tidy, games_all)
    wf = wf[wf.season <= held]
    wcols = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet",
                            columns=["espn_game_id", "espn_player_id", "season", "pts", "reb",
                                     "ast", "fg3m", *PRED[1:]])  # fmt: skip
    wcols = wcols[wcols.season <= held].drop(columns="season")
    wcols = wcols.rename(columns={"espn_player_id": "pid"}).astype({"espn_game_id": str,
                                                                    "pid": str})  # fmt: skip
    wf = wf.merge(wcols, on=["espn_game_id", "pid"], how="left")
    pg = cs.stint_minutes(tidy, games_all)
    hist = cs.History(pg)
    shape = cs.league_shape(pg[pg.season.isin(fit_seasons) & (pg.minutes >= 1)])
    # appeared roster: walk rows of the game plus anyone in its lineups
    lin = []
    for side in (0, 1):
        lists = np.where(p.offense_home.to_numpy(bool) == (side == 0), p.offense_players.to_numpy(),
                         p.defense_players.to_numpy())  # fmt: skip
        lens = np.array([0 if x is None else len(x) for x in lists])
        flat = np.concatenate([np.asarray(x) for x in lists if x is not None and len(x)])
        lin.append(pd.DataFrame({"espn_game_id": np.repeat(p.espn_game_id.to_numpy(), lens),
                                 "side": side, "pid": flat.astype(str)}))  # fmt: skip
    lin = pd.concat(lin).drop_duplicates()
    walk = wf[wf.espn_game_id.isin(set(gindex))][["espn_game_id", "side", "pid"]]
    members = pd.concat([walk, lin]).drop_duplicates(["espn_game_id", "side", "pid"])
    notes["appeared roster: members not in the walk-forward rows"] = int(
        len(members) - len(members.merge(walk, on=["espn_game_id", "side", "pid"])))  # fmt: skip
    members = members.merge(games[["espn_game_id", "date", "season"]], on="espn_game_id")
    ros = descriptors(members, wf, hist, shape)
    ros["g"] = gindex.get_indexer(ros.espn_game_id)
    ros = ros.sort_values(["g", "side", "rank"], kind="stable").reset_index(drop=True)
    ros["slot"] = ros.groupby(["g", "side"]).cumcount()
    slot_of = dict(zip(zip(ros.espn_game_id, ros.side.astype(int), ros.pid, strict=True),
                       ros.slot.astype(int), strict=True))  # fmt: skip
    arr, n2 = build_steps(p, ev, slot_of, gindex)
    notes.update(n2)
    off = np.flatnonzero(np.r_[True, p.g.to_numpy()[1:] != p.g.to_numpy()[:-1]])
    n_steps = np.diff(np.r_[off, len(p)])
    games["offset"], games["n_steps"] = -1, 0
    games.loc[p.g.to_numpy()[off], "offset"] = off
    games.loc[p.g.to_numpy()[off], "n_steps"] = n_steps
    notes["games without possessions (dropped from every split)"] = int((games.n_steps == 0).sum())
    games.loc[games.n_steps == 0, "split"] = "none"
    notes["credit check (step credits against the real events)"] = credit_check(
        p, arr, ros, ev)  # fmt: skip
    # the masks the heads use, counted on the fit games
    fit_steps = np.isin(p.g.to_numpy(), np.flatnonzero(games.split.isin(["fit"]).to_numpy()))
    ct_pts = np.zeros((N_END, N_PTS))
    np.add.at(
        ct_pts, (arr["ending"][fit_steps].astype(int), arr["points"][fit_steps].astype(int)), 1
    )
    allowed_pts = (ct_pts / np.maximum(ct_pts.sum(axis=1, keepdims=True), 1)) > 5e-4
    dr = np.zeros(N_END)
    for k in range(N_END):
        m = fit_steps & (arr["ending"] == k)
        dr[k] = arr["dreb_flag"][m].mean() if m.any() else 0.0
    dreb_mode = np.where(dr < 1e-3, 0, np.where(dr > 1 - 1e-3, 1, 2))
    # held season: earlier-games roster and the scored rows
    held_games = games[games.split == "held"]
    sel = held_games[["espn_game_id", "date", "home_team", "season"]]
    fit_sel = games_all[games_all.season.isin(fit_seasons)]
    appear = cs.appear_table(cs.earlier_roster(fit_sel, games_all, wf))
    er = cs.earlier_roster(sel, games_all, wf)
    er["avail"] = appear[er.bits.to_numpy()]
    er = er.merge(games[["espn_game_id", "date", "season"]], on="espn_game_id")
    er_d = descriptors(er[["espn_game_id", "side", "pid", "date", "season", "avail"]], wf,
                       hist, shape)  # fmt: skip
    er_d["g"] = gindex.get_indexer(er_d.espn_game_id)
    er_d = er_d.sort_values(["g", "side", "rank"], kind="stable").reset_index(drop=True)
    er_d["slot"] = er_d.groupby(["g", "side"]).cumcount()
    # the same members and slots, described by forecasts made before this game only
    st_d = descriptors(er[["espn_game_id", "side", "pid", "date", "season", "avail"]], wf,
                       hist, shape, own_row=False)  # fmt: skip
    st_d = st_d.merge(er_d[["espn_game_id", "side", "pid", "g", "slot"]],
                      on=["espn_game_id", "side", "pid"], how="left", validate="1:1")  # fmt: skip
    st_d = st_d.sort_values(["g", "side", "slot"], kind="stable").reset_index(drop=True)
    rows = held_rows(tidy, wf, held_games, fold)
    rows["g"] = gindex.get_indexer(rows.espn_game_id)
    for name, r in (("appeared", ros), ("earlier", er_d)):
        k = pd.Series(r.slot.to_numpy(), index=r.espn_game_id + "|" + r.side.astype(str) + "|"
                      + r.pid)  # fmt: skip
        rows[f"slot_{name}"] = k.reindex(rows.espn_game_id + "|" + rows.side.astype(str) + "|"
                                         + rows.pid).fillna(-1).astype(int).to_numpy()  # fmt: skip
    notes["held rows"] = len(rows)
    notes["held rows not on the earlier-games roster"] = int((rows.slot_earlier < 0).sum())
    notes["held rows not on the appeared roster"] = int((rows.slot_appeared < 0).sum())
    notes["slots per side, max (appeared, earlier)"] = (int(ros.slot.max()) + 1,
                                                        int(er_d.slot.max()) + 1)  # fmt: skip
    notes["players a side, mean (appeared, earlier)"] = (
        float(ros.groupby(["g", "side"]).size().mean()),
        float(er_d.groupby(["g", "side"]).size().mean()))  # fmt: skip
    # write
    np.savez(out / "steps.npz", **arr)
    games.to_parquet(out / "games.parquet", index=False)
    ros.to_parquet(out / "roster_appeared.parquet", index=False)
    er_d.to_parquet(out / "roster_earlier.parquet", index=False)
    st_d.to_parquet(out / "roster_strict.parquet", index=False)
    rows.to_parquet(out / "rows.parquet", index=False)
    meta = {"allowed_pts": allowed_pts.tolist(), "dreb_mode": dreb_mode.tolist(),
            "desc": DESC, "team_ctx": TEAM_CTX, "endings": ENDINGS,
            "dur_edges": DUR_EDGES.tolist(), "seed": SEED, "fold": fold,
            "fit_seasons": list(fit_seasons), "held": held,
            "games by split": games.split.value_counts().to_dict(),
            "steps": int(len(p)), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    notes.update({"games by split": meta["games by split"], "steps": meta["steps"],
                  "bytes on disk (fold folder, to upload)": size,
                  "seconds": round(time.time() - t0, 1)})  # fmt: skip
    (out / "prepare_notes.json").write_text(json.dumps(notes, indent=1, default=str))
    return notes


def held_rows(tidy: Path, wf: pd.DataFrame, held_games: pd.DataFrame, fold: str) -> pd.DataFrame:
    """The scored rows: walk-forward rows of the held games (the chain's and gamesim's 26,331
    rows on main), with chainjoint's columns; top five as the chain's where its file exists."""
    from nbaprops import chainjoint as cj
    from nbaprops import chainplayers as cp

    r = wf[wf.espn_game_id.isin(set(held_games.espn_game_id))].copy()
    r = r[["espn_game_id", "pid", "side", "minutes", "pred_minutes", *STATS,
           *[f"pred_{s}" for s in STATS]]].reset_index(drop=True)  # fmt: skip
    for c in ("pts+reb", "pts+reb+ast"):
        r[c] = sum(r[s] for s in c.split("+"))
        r[f"pred_{c}"] = sum(r[f"pred_{s}"] for s in c.split("+"))
    hg = held_games.set_index("espn_game_id")
    r["real_total"] = (hg.home_score + hg.away_score).reindex(r.espn_game_id).to_numpy()
    r["blowout"] = (hg.home_score - hg.away_score).abs().reindex(r.espn_game_id).to_numpy() >= (
        cp.BLOWOUT)  # fmt: skip
    f = tidy / "chain_hazard_whole_rows.parquet"
    if fold == "main" and f.exists():
        t = pd.read_parquet(f, columns=["espn_game_id", "pid", "top5"])
        t = t.astype({"espn_game_id": str, "pid": str})
        key = t.set_index(t.espn_game_id + "|" + t.pid).top5
        r = r[(r.espn_game_id + "|" + r.pid).isin(set(key.index))].reset_index(drop=True)
        r["top5"] = key.reindex(r.espn_game_id + "|" + r.pid).fillna(False).to_numpy(bool)
    else:
        rank = r.groupby(["espn_game_id", "side"]).pred_minutes.rank(ascending=False,
                                                                     method="first")  # fmt: skip
        r["top5"] = rank.to_numpy() <= cj.TOP
    return r


# =========================================================================== fair in-game rosters


def seen_by(steps: dict, n_steps: np.ndarray, minute: int, slots: int):
    """Per game, from the real steps of the periods played by the minute (12, 24 or 36): who
    has been on the floor ((G, 2, slots) bool, appeared-roster slots) and the score ((G, 2))."""
    G = len(n_steps)
    g = np.repeat(np.arange(G), n_steps)
    pre = steps["period"] <= minute // 12
    seen = np.zeros((G, 2, slots), bool)
    for side, key in ((0, "home5"), (1, "away5")):
        seen[g[pre][:, None], side, steps[key][pre].astype(int)] = True
    score = np.zeros((G, 2))
    np.add.at(
        score, (g[pre], steps["offense"][pre].astype(int)), steps["points"][pre].astype(float)
    )
    return seen, score


def late_cells(base, pred_minutes, margin):
    """The cell of late_table for each listed player not yet seen."""
    size = np.abs(np.asarray(margin, float))
    return (
        np.searchsorted(FAIR_BASE, np.asarray(base, float), side="right"),
        np.searchsorted(FAIR_PM, np.asarray(pred_minutes, float), side="right"),
        np.searchsorted(FAIR_MARGIN, size, side="right"),
    )


def late_table(base, pred_minutes, margin, appeared) -> np.ndarray:
    """Chance that a listed player with no minutes by a checkpoint still appears, counted by
    his pre-game counted chance (5 bands), the predicted minutes of his latest earlier forecast
    (4) and the size of the margin at the checkpoint (3); each cell shrunk toward its rate
    without the margin (FAIR_PRIOR pseudo-rows). Counted on fit-season games only."""
    b, m, k = late_cells(base, pred_minutes, margin)
    shape = (len(FAIR_BASE) + 1, len(FAIR_PM) + 1, len(FAIR_MARGIN) + 1)
    y = np.asarray(appeared, float)
    n = np.zeros(shape)
    a = np.zeros(shape)
    np.add.at(n, (b, m, k), 1.0)
    np.add.at(a, (b, m, k), y)
    pooled = a.sum(-1, keepdims=True) / np.maximum(n.sum(-1, keepdims=True), 1.0)
    return (a + FAIR_PRIOR * pooled) / (n + FAIR_PRIOR)


def prepare_fair(tidy: Path, work: Path, fold: str) -> dict:
    """The in-game rosters that know only the game so far (second review, 2026-12-10), one per
    checkpoint, in <work>/<fold>/roster_fair<minute>.parquet (after `prepare`).

    The in-game runs on the appeared roster are handed every player who appears at any point,
    including those with no minutes yet at the checkpoint (their later appearance tells of a
    blowout or an injury), and no listed player who never plays. Here, at minute m:
      known: a player who has been on the floor in the periods played. Available, described by
        this game's forecast row (it exists because he appeared, which is known by now).
      not yet seen: every other member of the earlier-games roster, described by his latest
        EARLIER forecast (the strict rule, whether or not he appears later) and available in a
        simulated game with the chance late_table gives, counted on the fold's fit seasons.
      A player who appears later without being on the earlier-games roster is not listed.
    Slots: a player on the appeared roster keeps his slot there (the real steps of the
    periods played name those slots); the other listed players take the slots after them."""
    from nbaprops import chainsubs as cs

    fit_seasons, held = FOLDS[fold]
    d = fold_dir(work, fold)
    games = pd.read_parquet(d / "games.parquet")
    with np.load(d / "steps.npz") as z:
        steps = {k: z[k] for k in ("period", "offense", "points", "home5", "away5")}
    ros = pd.read_parquet(d / "roster_appeared.parquet")
    S = int(ros.slot.max()) + 1
    n_steps = games.n_steps.to_numpy()
    gid = pd.Index(games.espn_game_id)
    # fit seasons: the listed players of every game, by the same rule as the held rosters
    games_all = load_games(tidy, held)
    wf = cs.walk_rows(tidy, games_all)
    wf = wf[wf.season <= held]
    fit_sel = games_all[games_all.season.isin(fit_seasons)]
    er = cs.earlier_roster(fit_sel, games_all, wf)
    er["base"] = cs.appear_table(er)[er.bits.to_numpy()]
    er["g"] = gid.get_indexer(er.espn_game_id)
    er = er[er.g >= 0].merge(fit_sel[["espn_game_id", "date"]], on="espn_game_id")
    last = wf[["pid", "date", "pred_minutes"]].rename(columns={"pred_minutes": "earlier_pm"})
    er["_i"] = np.arange(len(er))
    er = pd.merge_asof(er.sort_values("date", kind="stable"), last.sort_values("date"),
                       on="date", by="pid", allow_exact_matches=False)  # fmt: skip
    er = er.sort_values("_i").reset_index(drop=True)
    er["earlier_pm"] = er.earlier_pm.fillna(0.0)
    er = er.merge(ros[["g", "side", "pid", "slot"]], on=["g", "side", "pid"], how="left")
    on_roster = er.slot.notna().to_numpy()
    eg, es = er.g.to_numpy(), er.side.to_numpy().astype(int)
    esl = er.slot.fillna(0).astype(int).to_numpy()
    held_g = np.flatnonzero((games.split == "held").to_numpy())
    app = ros[ros.g.isin(set(held_g))].reset_index(drop=True)
    st = pd.read_parquet(d / "roster_strict.parquet")
    st = st.merge(app[["g", "side", "pid", "slot"]].rename(columns={"slot": "slot_app"}),
                  on=["g", "side", "pid"], how="left")  # fmt: skip
    n_app = app.groupby(["g", "side"]).slot.max() + 1
    notes = {"fold": fold, "fit-season listed player-games": len(er)}
    for minute in FAIR_MINUTES:
        seen, score = seen_by(steps, n_steps, minute, S)
        unseen = ~(on_roster & seen[eg, es, esl])
        margin = score[eg, 0] - score[eg, 1]
        table = late_table(er.base[unseen], er.earlier_pm[unseen], margin[unseen],
                           on_roster[unseen])  # fmt: skip
        known = app[seen[app.g.to_numpy(), app.side.to_numpy().astype(int), app.slot.to_numpy()]]
        known = known[["espn_game_id", "g", "side", "pid", "slot", *DESC]].assign(
            avail=1.0, known=True
        )
        sl = st.slot_app.fillna(0).astype(int).to_numpy()
        sg, ss = st.g.to_numpy(), st.side.to_numpy().astype(int)
        rest = st[~(st.slot_app.notna().to_numpy() & seen[sg, ss, sl])].copy()
        rg = rest.g.to_numpy()
        b, m, k = late_cells(rest.avail, rest.pred_minutes, score[rg, 0] - score[rg, 1])
        rest["avail"] = table[b, m, k]
        new = rest.slot_app.isna()
        first = n_app.reindex(pd.MultiIndex.from_frame(rest[["g", "side"]])).fillna(0).to_numpy()
        extra = rest[new].groupby(["g", "side"]).cumcount()
        rest["slot"] = rest.slot_app
        rest.loc[new, "slot"] = first[new.to_numpy()] + extra.to_numpy()
        rest["slot"] = rest.slot.astype(int)
        rest = rest[["espn_game_id", "g", "side", "pid", "slot", *DESC, "avail"]].assign(
            known=False
        )
        out = pd.concat([known, rest], ignore_index=True)
        out = out.sort_values(["g", "side", "slot"], kind="stable").reset_index(drop=True)
        if out.duplicated(["g", "side", "slot"]).any():
            raise SystemExit("fair roster: a slot is used twice")
        out.to_parquet(d / f"roster_fair{minute}.parquet", index=False)
        later = rest.merge(app[["g", "side", "pid"]].assign(later=True),
                           on=["g", "side", "pid"], how="left").later.notna()  # fmt: skip
        notes[f"minute {minute}"] = {
            "fit seasons: listed players not yet seen": int(unseen.sum()),
            "fit seasons: share of them who appear later": float(on_roster[unseen].mean()),
            "table (pre-game chance x earlier predicted minutes x margin)": table.round(4).tolist(),
            "held: known players a side": float(len(known) / (2 * len(held_g))),
            "held: listed, not yet seen, a side": float(len(rest) / (2 * len(held_g))),
            "held: their mean chance": float(rest.avail.mean()),
            "held: share of them who appear later": float(later.mean()),
            "held: players who appear later and are not listed": int(
                len(app) - len(known) - int(later.sum())
            ),
            "slots a side, largest": int(out.slot.max()) + 1,
        }
    (d / "fair_notes.json").write_text(json.dumps(notes, indent=1))
    return notes


# =========================================================================== data on the device


@dataclass
class FoldData:
    games: pd.DataFrame
    steps: dict
    rosters: dict  # name -> (desc (G, 2, S, D) float32, valid (G, 2, S), avail (G, 2, S))
    rows: pd.DataFrame
    meta: dict
    ctx: np.ndarray  # (G, 6) team inputs


def roster_arrays(ros: pd.DataFrame, n_games: int, avail_col: str | None = None):
    S = int(ros.slot.max()) + 1
    desc = np.zeros((n_games, 2, S, len(DESC)), np.float32)
    valid = np.zeros((n_games, 2, S), bool)
    avail = np.zeros((n_games, 2, S), np.float32)
    g, s, sl = ros.g.to_numpy(), ros.side.to_numpy().astype(int), ros.slot.to_numpy()
    desc[g, s, sl] = ros[DESC].to_numpy(np.float32)
    valid[g, s, sl] = True
    avail[g, s, sl] = 1.0 if avail_col is None else ros[avail_col].to_numpy(np.float32)
    return desc, valid, avail


def load_fold(
    work: Path,
    fold: str,
    rosters=("appeared", "earlier", "strict", *[f"fair{m}" for m in FAIR_MINUTES]),
) -> FoldData:
    d = fold_dir(work, fold)
    games = pd.read_parquet(d / "games.parquet")
    with np.load(d / "steps.npz") as z:
        steps = {k: z[k] for k in z.files}
    meta = json.loads((d / "meta.json").read_text())
    out = {}
    for name in rosters:
        if not (d / f"roster_{name}.parquet").exists():
            continue  # strict: prepared before the first review; fair<m>: `fair` not run
        ros = pd.read_parquet(d / f"roster_{name}.parquet")
        out[name] = roster_arrays(ros, len(games), None if name == "appeared" else "avail")
    rows = pd.read_parquet(d / "rows.parquet")
    ctx = games[TEAM_CTX].to_numpy(np.float32)
    return FoldData(games, steps, out, rows, meta, ctx)


def batch_steps(fd: FoldData, gidx: np.ndarray, upto: np.ndarray | None = None) -> dict:
    """(B, T) arrays of the real steps of games gidx (padded); upto: steps per game to take."""
    off = fd.games.offset.to_numpy()[gidx]
    n = fd.games.n_steps.to_numpy()[gidx] if upto is None else upto
    T = max(int(n.max()), 1)
    out = {"valid": np.arange(T)[None, :] < n[:, None]}
    idx = np.where(out["valid"], off[:, None] + np.arange(T)[None, :], 0)
    for k, v in fd.steps.items():
        out[k] = v[idx]
    return out


# =========================================================================== the network


@dataclass
class Config:
    emb: int = 64
    hidden: int = 128
    lr: float = 2e-3
    weight_decay: float = 0.01
    batch: int = 32
    epochs: int = 30
    patience: int = 3
    clip: float = 1.0
    seed: int = SEED


N_DYN = 9
N_G = 22


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def masked_mean(e: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    w = m.to(e.dtype).unsqueeze(-1)
    return (e * w).sum(-2) / w.sum(-2).clamp(min=1.0)


def pick(x: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """x (B, 2, ...) at side (B,)."""
    return x[torch.arange(x.shape[0], device=x.device), side]


@dataclass
class State:
    desc: torch.Tensor  # (B, 2, S, D) standardised
    valid: torch.Tensor  # (B, 2, S) bool
    avail: torch.Tensor  # (B, 2, S) bool
    ctx: torch.Tensor  # (B, 6) standardised
    on: torch.Tensor
    sec: torch.Tensor
    pts: torch.Tensor
    reb: torch.Tensor
    ast: torch.Tensor
    fg3m: torch.Tensor
    last_change: torch.Tensor
    score: torch.Tensor  # (B, 2)
    period: torch.Tensor  # (B,) long
    clock: torch.Tensor  # (B,) seconds left in the period
    offense: torch.Tensor  # (B,) long, 0 home
    tip: torch.Tensor  # (B,) long: the side with the game's first possession
    pstart: torch.Tensor  # (B,) bool
    first: torch.Tensor  # (B,) bool
    prev_end: torch.Tensor  # (B,) long, N_END = none
    prev_pts: torch.Tensor
    prev_dur: torch.Tensor
    h: torch.Tensor
    done: torch.Tensor
    n_steps: torch.Tensor
    counters: dict = field(default_factory=dict)


def new_state(desc, valid, avail, ctx, hidden: int) -> State:
    B, _, S, _ = desc.shape
    dev = desc.device
    z = torch.zeros((B, 2, S), device=dev)
    zb = torch.zeros(B, device=dev)
    return State(
        desc,
        valid,
        avail,
        ctx,
        torch.zeros((B, 2, S), dtype=torch.bool, device=dev),
        z.clone(),
        z.clone(),
        z.clone(),
        z.clone(),
        z.clone(),
        z.clone(),
        torch.zeros((B, 2), device=dev),
        torch.ones(B, dtype=torch.long, device=dev),
        torch.full((B,), 720.0, device=dev),
        torch.zeros(B, dtype=torch.long, device=dev),
        torch.zeros(B, dtype=torch.long, device=dev),
        torch.ones(B, dtype=torch.bool, device=dev),
        torch.ones(B, dtype=torch.bool, device=dev),
        torch.full((B,), N_END, dtype=torch.long, device=dev),
        zb.clone(),
        zb.clone(),
        torch.zeros((B, hidden), device=dev),
        torch.zeros(B, dtype=torch.bool, device=dev),
        torch.zeros(B, dtype=torch.long, device=dev),
        {
            k: torch.zeros(B, device=dev)
            for k in (
                "team possessions",
                "new fives",
                "period starts",
                "new fives at period starts",
            )
        },
    )


class Draw:
    """Random numbers for sampling from one generator (CPU, MPS or CUDA), so a run repeats."""

    def __init__(self, device: torch.device, seed: int):
        try:
            self.gen = torch.Generator(device=device)
            self.dev = device
        except RuntimeError:  # a device without its own generator: draw on the CPU
            self.gen = torch.Generator()
            self.dev = torch.device("cpu")
        self.gen.manual_seed(int(seed))
        self.out = device

    def u(self, *shape) -> torch.Tensor:
        x = torch.rand(shape, generator=self.gen, device=self.dev)
        return x.to(self.out).clamp(1e-7, 1 - 1e-7)

    def cat(self, logits: torch.Tensor) -> torch.Tensor:
        """One draw per row from softmax(logits) (inverse cdf)."""
        p = torch.softmax(logits.float(), -1)
        c = p.cumsum(-1)
        return (c < self.u(logits.shape[0], 1) * c[:, -1:]).sum(-1).clamp(max=logits.shape[-1] - 1)

    def bern(self, logit: torch.Tensor) -> torch.Tensor:
        return self.u(logit.shape[0]) < torch.sigmoid(logit.float())

    def topn(self, scores: torch.Tensor, cand: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """A set of n per row drawn without replacement, Plackett-Luce on exp(scores) over cand
        (Gumbel top-n). scores (R, S), cand (R, S), n (R,)."""
        g = -torch.log(-torch.log(self.u(*scores.shape)))
        key = (scores.float() + g).masked_fill(~cand, NEG)
        order = torch.sort(key, dim=-1, descending=True, stable=True).indices
        rank = torch.empty_like(order)
        rank.scatter_(-1, order, torch.arange(scores.shape[-1], device=scores.device).expand_as(
            order).contiguous())  # fmt: skip
        return (rank < n[:, None]) & cand


_PERMS = {n: torch.tensor(list(itertools.permutations(range(n)))) for n in range(1, 6)}


def set_logprob(scores: torch.Tensor, cand: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """log P(the chosen set is drawn) when Draw.topn draws len(chosen) of cand without
    replacement (Plackett-Luce on exp(scores)): the exact probability of the SET, the sum over
    every order its members can be drawn in (at most 5! = 120). scores, cand, chosen (R, S);
    chosen within cand, at most five a row. (Until the review of 2026-12-10 this was the one
    most likely order: a lower bound, loose by up to log 120 for a starting five.)"""
    s = scores.float()
    n = chosen.sum(-1)
    rest = torch.logsumexp(s.masked_fill(~(cand & ~chosen), NEG), -1)  # candidates not chosen
    key = torch.where(chosen, s.detach(), torch.full_like(s, NEG))
    order = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :5]
    top = s.gather(-1, order)  # the chosen scores first
    lp = torch.zeros(s.shape[0], device=s.device)
    for k in range(1, 6):
        rows = torch.nonzero(n == k)[:, 0]
        if rows.numel() == 0:
            continue
        xp = top[rows, :k][:, _PERMS[k].to(s.device)]  # (r, k!, k): every order
        seq = torch.cat([rest[rows, None, None].expand(-1, xp.shape[1], 1), xp.flip(-1)], -1)
        den = torch.logcumsumexp(seq, -1)[..., 1:].flip(-1)  # log-sum of what is left at each draw
        lp = lp.scatter(0, rows, torch.logsumexp((xp - den).sum(-1), -1))
    return lp


def nll_cat(logits: torch.Tensor, target: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """-log softmax(logits)[target] where active, else 0. A target on a masked entry (which
    the sampler can never draw) is left out; `inside_mask` counts those."""
    lp = torch.log_softmax(logits.float(), -1)
    t = target.clamp(min=0, max=logits.shape[-1] - 1)
    ok = active & inside_mask(logits, target)
    return torch.where(ok, -lp.gather(-1, t[:, None])[:, 0], torch.zeros_like(lp[:, 0]))


def inside_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    t = target.clamp(min=0, max=logits.shape[-1] - 1)
    return logits.float().gather(-1, t[:, None])[:, 0] > NEG / 2


def nll_bern(logit: torch.Tensor, target: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logit.float(), target.float().clamp(0, 1),
                                              reduction="none")  # fmt: skip
    return torch.where(active, loss, torch.zeros_like(loss))


DUR_WITHIN_K = 200  # order statistics kept per length bin (length_within_bins)
DUR_WITHIN_MIN = 50  # a bin with fewer fit possessions is drawn evenly


def length_within_bins(duration: np.ndarray, ending: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """(N_DUR, DUR_WITHIN_K): where inside its length bin a possession falls, as a share of the
    bin's width, at DUR_WITHIN_K evenly spaced ranks, counted on the possessions given (the fit
    games'; not an end of period, not cut by the clock). The data's clock is in whole seconds
    for 93% of possessions, so a possession in the bin 14 to 16 is 14 or 15 seconds long, 14.5
    on average, where an even draw gives 15.0 (second review, 2026-12-10: an even draw made the
    simulated possessions 0.47 s too long before the clock's cut). A bin with under
    DUR_WITHIN_MIN possessions keeps the even draw."""
    d = np.asarray(duration, float)
    keep = (np.asarray(ending) != END_PERIOD) & (np.asarray(clock, float) - d > 1e-3)
    d = d[keep]
    lo, w = DUR_EDGES[:-1], np.diff(DUR_EDGES)
    b = np.clip(np.searchsorted(DUR_EDGES, np.minimum(d, DUR_MAX - 1e-3), side="right") - 1,
                0, N_DUR - 1)  # fmt: skip
    ranks = (np.arange(DUR_WITHIN_K) + 0.5) / DUR_WITHIN_K
    out = np.tile(ranks, (N_DUR, 1))
    for k in range(N_DUR):
        x = np.sort(d[b == k])
        if len(x) >= DUR_WITHIN_MIN:
            f = x[np.minimum((ranks * len(x)).astype(int), len(x) - 1)]
            out[k] = np.clip((f - lo[k]) / w[k], 0.0, 1.0)
    return out.astype(np.float32)


class GameNet(nn.Module):
    def __init__(self, cfg: Config, allowed_pts, dreb_mode, desc_mean, desc_sd, ctx_mean, ctx_sd,
                 dur_within=None):  # fmt: skip
        super().__init__()
        E, H = cfg.emb, cfg.hidden
        self.cfg = cfg
        nd = len(DESC)
        self.register_buffer("allowed_pts", torch.tensor(np.asarray(allowed_pts, bool)))
        self.register_buffer("dreb_mode", torch.tensor(np.asarray(dreb_mode, np.int64)))
        self.register_buffer("desc_mean", torch.tensor(np.asarray(desc_mean, np.float32)))
        self.register_buffer("desc_sd", torch.tensor(np.asarray(desc_sd, np.float32)))
        self.register_buffer("ctx_mean", torch.tensor(np.asarray(ctx_mean, np.float32)))
        self.register_buffer("ctx_sd", torch.tensor(np.asarray(ctx_sd, np.float32)))
        self.register_buffer("dur_lo", torch.tensor(DUR_EDGES[:-1], dtype=torch.float32))
        self.register_buffer("dur_w", torch.tensor(np.diff(DUR_EDGES), dtype=torch.float32))
        # where inside a length bin the sampler draws (length_within_bins); None: evenly. Not
        # saved with the weights (it is counted from the fold's fit games when a model is made)
        self.register_buffer(
            "dur_within",
            None if dur_within is None else torch.tensor(np.asarray(dur_within, np.float32)),
            persistent=False,
        )
        self.player = mlp(nd + N_DYN, E, E)
        ctx_in = H + N_G + len(TEAM_CTX) + 4 * E
        self.ctx_pre = mlp(ctx_in, H, H)
        self.sub_team = mlp(H + 2 * E + 2, H, H)
        self.sub_n = nn.Linear(H, 6)
        self.sub_pe, self.sub_pz, self.sub_po = nn.Linear(E, H), nn.Linear(H, H), nn.Linear(H, 2)
        self.ctx_out = mlp(ctx_in, H, H)
        self.end_head = nn.Linear(H, N_END)
        self.end_emb = nn.Embedding(N_END, 16)
        self.pts_head = mlp(H + 16, H, N_PTS)
        self.dur_head = mlp(H + 16, H, N_DUR)
        self.oreb_head = nn.Linear(H + 16, MAX_OREB + 1)
        self.credit = mlp(H + 16 + N_PTS, H, H)
        self.cr_e, self.cr_z, self.cr_o = nn.Linear(E, H), nn.Linear(H, H), nn.Linear(H, 4)
        self.cr_team = nn.Linear(H, 3)
        self.assisted = nn.Linear(H, 1)
        self.dreb_head = nn.Linear(H, 1)
        self.gru = nn.GRUCell(N_G + N_END + N_PTS + 1 + 2 * E, H)
        self.length_draw = "even"  # "fit": draw inside a length bin as the fit games fall in it

    # ------------------------------------------------------------------ inputs
    def norm_desc(self, desc: torch.Tensor) -> torch.Tensor:
        return (desc - self.desc_mean) / self.desc_sd

    def norm_ctx(self, ctx: torch.Tensor) -> torch.Tensor:
        return (ctx - self.ctx_mean) / self.ctx_sd

    @staticmethod
    def elapsed(st: State) -> torch.Tensor:
        start, plen = period_bounds(st.period)
        return start + plen - st.clock

    def game_features(self, st: State) -> torch.Tensor:
        B = st.period.shape[0]
        off = st.offense
        rows = torch.arange(B, device=off.device)
        own, opp = st.score[rows, off], st.score[rows, 1 - off]
        per = F.one_hot((st.period.clamp(max=5) - 1), 5).float()
        prev = F.one_hot(st.prev_end, N_END + 1).float()
        cols = [st.clock / 720.0, self.elapsed(st) / 2880.0, (own - opp) / 20.0,
                (st.score[:, 0] - st.score[:, 1]) / 20.0, (off == 0).float(), st.pstart.float(),
                st.first.float(), st.prev_pts / 3.0, st.prev_dur / 24.0,
                st.score.sum(1) / 230.0]  # fmt: skip
        return torch.cat([per, prev, torch.stack(cols, -1)], -1)

    def dynamic(self, st: State) -> torch.Tensor:
        el = self.elapsed(st)[:, None, None]
        stretch = (el - st.last_change) / 720.0
        is_off = (torch.arange(2, device=el.device)[None, :] == st.offense[:, None]).float()
        home = torch.tensor([1.0, 0.0], device=el.device)[None, :].expand_as(is_off)
        b = lambda x: x[:, :, None].expand_as(st.sec)  # noqa: E731
        return torch.stack([st.on.float(), st.sec / 2880.0, st.pts / 30.0, st.reb / 15.0,
                            st.ast / 10.0, st.fg3m / 5.0, stretch.expand_as(st.sec), b(is_off),
                            b(home)], -1)  # fmt: skip

    def encode(self, st: State):
        """What a step reads that does not depend on the history vector: the game features
        and every rostered player's vector."""
        return self.game_features(st), self.player(torch.cat([st.desc, self.dynamic(st)], -1))

    @staticmethod
    def gru_input(g, ending, points, dur, po2) -> torch.Tensor:
        """What the history reads of one possession: the state before it, its ending, points
        and length, and both fives that played it."""
        return torch.cat([g, F.one_hot(ending, N_END).to(g.dtype),
                          F.one_hot(points, N_PTS).to(g.dtype), (dur / 24.0)[:, None],
                          po2[:, 0], po2[:, 1]], -1)  # fmt: skip

    # ------------------------------------------------------------------ one possession
    def step(self, st: State, real: dict | None = None, fmask: torch.Tensor | None = None,
             draw: Draw | None = None, train: bool = False, enc=None,
             losses_only: bool = False):  # fmt: skip
        """Play (or, with real actions, score) one possession for every game of the batch.
        real: the step's real values (B,) each, plus 'next_on' (B, 2, S); fmask: games whose
        step is real (forced). enc: encode(st) if the caller already has it. losses_only: stop
        after the losses (teacher_loss, where every row is one real possession whose state and
        history were built beforehand). Returns (state, losses)."""
        B, _, S, _ = st.desc.shape
        dev = st.desc.device
        forced = fmask if fmask is not None else torch.zeros(B, dtype=torch.bool, device=dev)
        all_forced = train
        active = ~st.done

        def choose(sampled_fn, real_v):
            if all_forced:
                return real_v
            s = sampled_fn()
            if real_v is None:
                return s
            f = forced.view(-1, *([1] * (s.dim() - 1)))
            return torch.where(f, real_v.to(s.dtype), s)

        if real is not None:
            st.period = torch.where(forced, real["period"], st.period)
            st.clock = torch.where(forced, real["clock"], st.clock)
            st.offense = torch.where(forced, real["offense"], st.offense)
            st.pstart = torch.where(forced, real["pstart"], st.pstart)
            st.tip = torch.where(forced & st.first, real["offense"], st.tip)
        off, dfn = st.offense, 1 - st.offense
        g, e = enc if enc is not None else self.encode(st)
        avail = st.valid & st.avail
        on = st.on
        pool_on, pool_b = masked_mean(e, on), masked_mean(e, avail & ~on)
        c = self.ctx_pre(torch.cat([st.h, g, st.ctx, pick(pool_on, off), pick(pool_on, dfn),
                                    pick(pool_b, off), pick(pool_b, dfn)], -1))  # fmt: skip
        L = {}
        skipped = torch.zeros(B, device=dev)

        def cat_loss(logits, target, act):
            nonlocal skipped
            skipped = skipped + (act & ~inside_mask(logits, target)).float()
            return nll_cat(logits, target, act)

        # 1. substitutions, both sides at once
        side = torch.arange(2, device=dev)
        is_off = (side[None, :] == off[:, None]).float()
        home = (side[None, :] == 0).float().expand(B, 2)
        z = self.sub_team(torch.cat([c[:, None].expand(B, 2, c.shape[-1]), pool_on, pool_b,
                                     is_off[..., None], home[..., None]], -1))  # fmt: skip
        bench = avail & ~on
        nmax = bench.sum(-1).clamp(max=5)
        n_logits = self.sub_n(z).float().masked_fill(
            torch.arange(6, device=dev)[None, None, :] > nmax[..., None], NEG)  # fmt: skip
        ps = self.sub_po(F.gelu(self.sub_pe(e) + self.sub_pz(z)[:, :, None])).float()
        first2 = st.first[:, None].expand(B, 2)
        if real is not None:
            nxt = real["next_on"]
            off_r, on_r = on & ~nxt, nxt & ~on
            n_r = on_r.sum(-1)
        else:
            off_r = on_r = n_r = None

        def sampled_n():
            n = draw.cat(n_logits.reshape(B * 2, 6)).reshape(B, 2)
            return torch.where(first2, torch.full_like(n, 5), n)

        n = choose(sampled_n, n_r)
        off_set = choose(lambda: draw.topn(ps[..., 0].reshape(B * 2, S), on.reshape(B * 2, S),
                                           n.reshape(-1)).reshape(B, 2, S), off_r)  # fmt: skip
        on_set = choose(lambda: draw.topn(ps[..., 1].reshape(B * 2, S), bench.reshape(B * 2, S),
                                          n.reshape(-1)).reshape(B, 2, S), on_r)  # fmt: skip
        if train:
            act2 = active[:, None].expand(B, 2) & ~first2
            L["subs: how many"] = nll_cat(n_logits.reshape(B * 2, 6), n.reshape(-1),
                                          act2.reshape(-1)).reshape(B, 2).sum(1)  # fmt: skip
            in_n = inside_mask(n_logits.reshape(B * 2, 6), n.reshape(-1)).reshape(B, 2)
            skipped = skipped + (act2 & ~in_n).float().sum(1)
            lp_off = set_logprob(ps[..., 0].reshape(B * 2, S), on.reshape(B * 2, S),
                                 off_set.reshape(B * 2, S)).reshape(B, 2)  # fmt: skip
            lp_on = set_logprob(ps[..., 1].reshape(B * 2, S), bench.reshape(B * 2, S),
                                on_set.reshape(B * 2, S)).reshape(B, 2)  # fmt: skip
            L["subs: who comes off"] = -(lp_off * act2).sum(1)
            L["subs: who comes on"] = -(lp_on * active[:, None]).sum(1)
        new_on = (on & ~off_set) | on_set
        changed = (new_on != on).any(-1).float()  # (B, 2)
        if not train:
            cnt = (active & ~forced & ~st.first).float()
            k = st.counters
            k["team possessions"] += 2 * cnt
            k["period starts"] += 2 * cnt * st.pstart.float()
            k["new fives"] += cnt * (~st.pstart).float() * changed.sum(1)
            k["new fives at period starts"] += cnt * st.pstart.float() * changed.sum(1)
        # 2. the possession
        po2, pb2 = masked_mean(e, new_on), masked_mean(e, avail & ~new_on)
        co = self.ctx_out(torch.cat([st.h, g, st.ctx, pick(po2, off), pick(po2, dfn),
                                     pick(pb2, off), pick(pb2, dfn)], -1))  # fmt: skip
        # an end of period takes the rest of the clock, and no possession is longer than
        # DUR_MAX, so that ending cannot be drawn with more than DUR_MAX seconds left
        is_end = torch.arange(N_END, device=dev) == END_PERIOD
        end_logits = self.end_head(co).float().masked_fill(
            (st.clock > DUR_MAX)[:, None] & is_end[None, :], NEG)  # fmt: skip
        ending = choose(lambda: draw.cat(end_logits), real["ending"] if real else None)
        ee = self.end_emb(ending)
        ce = torch.cat([co, ee], -1)
        pts_logits = self.pts_head(ce).float().masked_fill(~self.allowed_pts[ending], NEG)
        points = choose(lambda: draw.cat(pts_logits), real["points"] if real else None)
        dur_logits = self.dur_head(ce).float()
        if all_forced:
            dur = real["duration"]
        else:
            b = draw.cat(dur_logits)
            frac = draw.u(B)
            if self.length_draw == "fit" and self.dur_within is not None:  # as the fit games
                kk = self.dur_within.shape[1]
                frac = self.dur_within[b, (frac * kk).long().clamp(max=kk - 1)]
            dur_s = self.dur_lo[b] + frac * self.dur_w[b]
            dur_s = torch.where(ending == END_PERIOD, st.clock, torch.minimum(dur_s, st.clock))
            dur = dur_s if real is None else torch.where(forced, real["duration"], dur_s)
        oreb_logits = self.oreb_head(ce).float()
        n_oreb = choose(lambda: draw.cat(oreb_logits), real["n_oreb"] if real else None)
        if train:
            dbin = torch.bucketize(dur.clamp(max=DUR_MAX - 1e-3), self.dur_lo, right=True) - 1
            L["ending"] = cat_loss(end_logits, ending, active)
            # a real (ending, points) pair rarer than 1 in 2,000 within its ending is outside
            # the mask: left out and counted, as every target the sampler cannot draw
            L["points"] = cat_loss(pts_logits, points, active)
            # length: the bin of the real length; a possession that ran to the end of the
            # clock is what the sampler draws whenever its length reaches the clock, so its
            # term is the chance of that (each bin's share at or past the clock)
            timed = active & (ending != END_PERIOD)
            cut = timed & (st.clock - dur <= 1e-3) & (st.clock < DUR_MAX)
            past = ((self.dur_lo + self.dur_w)[None, :] - st.clock[:, None]) / self.dur_w[None, :]
            tail = -torch.logsumexp(torch.log_softmax(dur_logits, -1)
                                    + torch.log(past.clamp(1e-12, 1.0)), -1)  # fmt: skip
            L["length"] = torch.where(cut, tail, nll_cat(dur_logits, dbin, timed & ~cut))
            L["offensive rebounds"] = cat_loss(oreb_logits, n_oreb, active)
        # 3. who gets the stat
        cc = self.credit(torch.cat([co, ee, F.one_hot(points, N_PTS).to(co.dtype)], -1))
        q = self.cr_o(F.gelu(self.cr_e(e) + self.cr_z(cc)[:, None, None])).float()  # (B,2,S,4)
        tq = self.cr_team(cc).float()
        on_off, on_def = pick(new_on, off), pick(new_on, dfn)
        q_off, q_def = pick(q, off), pick(q, dfn)

        def ptr(scores, cand, team):
            x = scores.masked_fill(~cand, NEG)
            return x if team is None else torch.cat([x, team[:, None]], -1)

        def code(v):  # real slot codes -> pointer index (TEAM_CODE -> S)
            return torch.where(v == TEAM_CODE, torch.full_like(v, S), v)

        sc_logits = ptr(q_off[..., 0], on_off, tq[:, 0])
        scorer = choose(lambda: draw.cat(sc_logits), code(real["scorer"]) if real else None)
        has_pts = points > 0
        made = (ending == MADE[0]) | (ending == MADE[1])
        a_logit = self.assisted(cc)[:, 0].float()
        assisted = choose(lambda: draw.bern(a_logit), real["assisted"] == 1 if real else None)
        assisted = assisted & made & has_pts
        sc_oh = F.one_hot(scorer.clamp(min=0), S + 1)[:, :S].bool() & (scorer >= 0)[:, None]
        as_logits = ptr(q_off[..., 1], on_off & ~sc_oh, None)
        assister = choose(lambda: draw.cat(as_logits), real["assister"] if real else None)
        or_logits = ptr(q_off[..., 2], on_off, tq[:, 1])
        orebs = []
        for j in range(MAX_OREB):
            orebs.append(choose(lambda: draw.cat(or_logits),
                                code(real[f"oreb{j}"]) if real else None))  # fmt: skip
        mode = self.dreb_mode[ending]
        d_logit = self.dreb_head(cc)[:, 0].float()
        dflag = choose(lambda: draw.bern(d_logit), real["dreb_flag"] == 1 if real else None)
        dflag = torch.where(mode == 0, torch.zeros_like(dflag),
                            torch.where(mode == 1, torch.ones_like(dflag), dflag))  # fmt: skip
        dr_logits = ptr(q_def[..., 3], on_def, tq[:, 2])
        dreb = choose(lambda: draw.cat(dr_logits), code(real["dreb"]) if real else None)
        if train:
            L["scorer"] = cat_loss(
                sc_logits, scorer, active & has_pts & (real["scorer"] != NONE_CODE)
            )
            am = active & made & has_pts & (real["assisted"] >= 0)
            L["assisted"] = nll_bern(a_logit, real["assisted"], am)
            # (12 real possessions on main credit the assist to the scorer, whom the pointer
            # masks: left out and counted)
            L["assister"] = cat_loss(as_logits, assister, am & assisted & (assister >= 0)
                                     & (assister < S))  # fmt: skip
            L["offensive rebounder"] = sum(
                cat_loss(
                    or_logits, orebs[j], active & (n_oreb > j) & (real[f"oreb{j}"] != NONE_CODE)
                )
                for j in range(MAX_OREB)
            )
            L["defensive rebound"] = nll_bern(d_logit, real["dreb_flag"], active & (mode == 2))
            L["defensive rebounder"] = cat_loss(dr_logits, dreb, active & dflag
                                                & (real["dreb"] != NONE_CODE))  # fmt: skip
            L[SKIPPED] = skipped
            if losses_only:
                return st, L
        # 4. update the state
        a = active.float()
        sd_off = F.one_hot(off, 2).float()[:, :, None]  # (B, 2, 1)
        sd_def = F.one_hot(dfn, 2).float()[:, :, None]

        def oh(ix, keep):  # pointer index -> (B, S) one-hot of a player (team / none -> 0)
            ok = keep & (ix >= 0) & (ix < S)
            return F.one_hot(ix.clamp(0, S - 1), S).float() * ok.float()[:, None]

        pts_i = oh(scorer, has_pts) * points.float()[:, None]
        three = oh(scorer, has_pts & (ending == THREE))
        ast_i = oh(assister, assisted)
        or_i = sum(oh(orebs[j], n_oreb > j) for j in range(MAX_OREB))
        dr_i = oh(dreb, dflag)
        st.pts = st.pts + a[:, None, None] * sd_off * pts_i[:, None]
        st.fg3m = st.fg3m + a[:, None, None] * sd_off * three[:, None]
        st.ast = st.ast + a[:, None, None] * sd_off * ast_i[:, None]
        st.reb = st.reb + a[:, None, None] * (sd_off * or_i[:, None] + sd_def * dr_i[:, None])
        st.score = st.score + a[:, None] * F.one_hot(off, 2).float() * points.float()[:, None]
        el0 = self.elapsed(st)
        st.last_change = torch.where((new_on != on) & active[:, None, None], el0[:, None, None],
                                     st.last_change)  # fmt: skip
        st.sec = st.sec + a[:, None, None] * new_on.float() * dur[:, None, None]
        st.on = torch.where(active[:, None, None], new_on, on)
        h = self.gru(self.gru_input(g, ending, points, dur, po2), st.h)
        st.h = torch.where(active[:, None], h.to(st.h.dtype), st.h)
        # 5. the next possession
        after = st.clock - dur
        over = (after <= 1e-3) | (ending == END_PERIOD)
        if real is not None:
            over = torch.where(forced, real["last_in_period"] == 1, over)
        level = st.score[:, 0] == st.score[:, 1]
        game_over = over & (st.period >= REG_PERIODS) & (~level | (st.period >= MAX_PERIODS))
        nper = st.period + over.long()
        _, nlen = period_bounds(nper)
        coin = (draw.u(B) < 0.5).long() if draw is not None else torch.zeros_like(off)
        rule = torch.where((nper == 2) | (nper == 3), 1 - st.tip,
                           torch.where(nper == 4, st.tip, coin))  # fmt: skip
        st.prev_end = torch.where(active, ending, st.prev_end)
        st.prev_pts = torch.where(active, points.float(), st.prev_pts)
        st.prev_dur = torch.where(active, dur, st.prev_dur)
        st.period = torch.where(active, nper, st.period)
        st.clock = torch.where(active, torch.where(over, nlen, after), st.clock)
        st.offense = torch.where(active, torch.where(over, rule, 1 - off), st.offense)
        st.pstart = torch.where(active, over, st.pstart)
        st.first = st.first & ~active
        st.n_steps = st.n_steps + active.long()
        st.done = st.done | (active & game_over) | (st.n_steps >= MAX_STEPS)
        return st, L


def real_step(bt: dict, t: int, S: int, device, rep: np.ndarray | None = None) -> dict:
    """The step-t tensors of a batch_steps dict; rep: repeat its games (one row per sim)."""

    def col(k, j=t):
        x = bt[k][:, j]
        return x if rep is None else x[rep]

    r = {}
    for k in (
        "period",
        "offense",
        "ending",
        "points",
        "n_oreb",
        "scorer",
        "assisted",
        "assister",
        "oreb0",
        "oreb1",
        "oreb2",
        "dreb_flag",
        "dreb",
        "last_in_period",
    ):
        r[k] = torch.from_numpy(col(k).astype(np.int64)).to(device)
    r["clock"] = torch.from_numpy(col("clock").astype(np.float32)).to(device)
    r["duration"] = torch.from_numpy(col("duration").astype(np.float32)).to(device)
    per = col("period")
    prev_p = col("period", t - 1) if t > 0 else np.full(len(per), -1)
    r["pstart"] = torch.from_numpy((per != prev_p) | (t == 0)).to(device)
    nxt = np.zeros((len(per), 2, S), bool)
    for s, key in ((0, "home5"), (1, "away5")):
        five = col(key).astype(int)
        np.put_along_axis(nxt[:, s], np.clip(five, 0, S - 1), True, axis=1)
    r["next_on"] = torch.from_numpy(nxt).to(device)
    return r


# =========================================================================== fit


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def norm_stats(fd: FoldData, gmask: np.ndarray):
    desc, valid, _ = fd.rosters["appeared"]
    x = desc[gmask][valid[gmask]]
    m, s = x.mean(axis=0), x.std(axis=0)
    c = fd.ctx[gmask]
    return m, np.where(s > 1e-6, s, 1.0), np.nanmean(c, axis=0), np.where(
        np.nanstd(c, axis=0) > 1e-6, np.nanstd(c, axis=0), 1.0)  # fmt: skip


def make_model(fd: FoldData, cfg: Config) -> GameNet:
    fit = (fd.games.split == "fit").to_numpy()
    dm, ds, cm, cs_ = norm_stats(fd, fit)
    fit_step = np.repeat(fit, fd.games.n_steps.to_numpy())  # steps are stored in game order
    within = length_within_bins(fd.steps["duration"][fit_step], fd.steps["ending"][fit_step],
                                fd.steps["clock"][fit_step])  # fmt: skip
    return GameNet(cfg, fd.meta["allowed_pts"], fd.meta["dreb_mode"], dm, ds, cm, cs_, within)


def roster_tensors(net: GameNet, fd: FoldData, name: str, gidx: np.ndarray, device,
                   avail: np.ndarray | None = None):  # fmt: skip
    desc, valid, av = fd.rosters[name]
    # the last slot in use (slots are filled from 0 except on the in-game "fair" rosters)
    S = int(np.flatnonzero(valid[gidx].any(axis=(0, 1))).max()) + 1
    d = torch.from_numpy(desc[gidx][:, :, :S]).to(device)
    v = torch.from_numpy(valid[gidx][:, :, :S]).to(device)
    a = torch.from_numpy((av[gidx][:, :, :S] > 0) if avail is None else avail[:, :, :S]).to(device)
    ctx = torch.from_numpy(np.nan_to_num(fd.ctx[gidx], nan=0.0)).to(device)
    return net.norm_desc(d), v, a & v, net.norm_ctx(ctx), S


def rank_among_available(desc: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    """desc (raw, (N, 2, S, D)) with rank and top5 recomputed among the available players of
    each side, by predicted minutes (ties in slot order, which is the stored rank's order).
    The network was fitted on appeared rosters, where a player's rank is his place among the
    players who played; on the earlier-games roster the stored rank is his place among about
    18 listed players, most of them not in a given simulated game. On an appeared roster this
    changes nothing (tests)."""
    pm = desc[..., DESC.index("pred_minutes")]
    key = torch.where(avail, pm, torch.full_like(pm, -1e9))
    order = torch.sort(key, dim=-1, descending=True, stable=True).indices
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(pm.shape[-1], device=pm.device).expand_as(
        order).contiguous())  # fmt: skip
    out = desc.clone()
    r = torch.where(avail, rank.to(desc.dtype), desc[..., DESC.index("rank")])
    out[..., DESC.index("rank")] = r
    out[..., DESC.index("top5")] = torch.where(avail, (rank < 5).to(desc.dtype),
                                               desc[..., DESC.index("top5")])  # fmt: skip
    return out


def real_seq(bt: dict, S: int, device) -> dict:
    """Every step of a batch_steps dict at once: (B, T) tensors, 'next_on' (B, T, 2, S) and
    'pstart' (B, T), with the values real_step gives one step at a time."""
    r = {k: torch.from_numpy(bt[k].astype(np.int64)).to(device) for k in STEP_I8}
    r["clock"] = torch.from_numpy(bt["clock"].astype(np.float32)).to(device)
    r["duration"] = torch.from_numpy(bt["duration"].astype(np.float32)).to(device)
    per = bt["period"]
    pst = np.ones(per.shape, bool)
    pst[:, 1:] = per[:, 1:] != per[:, :-1]
    r["pstart"] = torch.from_numpy(pst).to(device)
    nxt = np.zeros((*per.shape, 2, S), bool)
    for s, key in ((0, "home5"), (1, "away5")):
        np.put_along_axis(nxt[:, :, s], np.clip(bt[key].astype(int), 0, S - 1), True, axis=2)
    r["next_on"] = torch.from_numpy(nxt).to(device)
    return r


def teacher_states(net: GameNet, r: dict, vt: torch.Tensor, desc, valid, avail, ctx) -> State:
    """The state before every real possession of a batch, all at once, one row per (game,
    step): what `step` would hold after being forced through the earlier real steps. Under
    teacher forcing nothing in it but the history vector depends on the network, so it is a
    set of running sums of the real actions (the same sums `step` makes in its part 4). The
    history vector is left at zero for the caller. r: real_seq; vt (B, T) real steps."""
    B, T = vt.shape
    S = desc.shape[2]
    dev = desc.device
    a = vt.float()
    off = r["offense"]
    nxt = r["next_on"]
    points, ending = r["points"], r["ending"]
    has_pts = points > 0
    made = (ending == MADE[0]) | (ending == MADE[1])
    assisted = (r["assisted"] == 1) & made & has_pts
    mode = net.dreb_mode[ending]
    dflag = (mode == 1) | ((mode == 2) & (r["dreb_flag"] == 1))

    def oh(ix, keep):  # (B, T) slot codes -> (B, T, S) one-hot of a player (team, none -> 0)
        ix = torch.where(ix == TEAM_CODE, torch.full_like(ix, S), ix)
        ok = keep & (ix >= 0) & (ix < S)
        return F.one_hot(ix.clamp(0, S - 1), S).float() * ok.float()[..., None]

    def before(x):  # running sum of the real steps before each step, along T
        c = torch.cumsum(x * a.view(B, T, *([1] * (x.dim() - 2))), 1)
        return torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], 1)

    sd_off = F.one_hot(off, 2).float()[..., None]  # (B, T, 2, 1)
    sd_def = F.one_hot(1 - off, 2).float()[..., None]
    pts_i = oh(r["scorer"], has_pts) * points.float()[..., None]
    or_i = sum(oh(r[f"oreb{j}"], r["n_oreb"] > j) for j in range(MAX_OREB))
    pts = before(sd_off * pts_i[:, :, None])
    fg3m = before(sd_off * oh(r["scorer"], has_pts & (ending == THREE))[:, :, None])
    ast = before(sd_off * oh(r["assister"], assisted)[:, :, None])
    reb = before(sd_off * or_i[:, :, None] + sd_def * oh(r["dreb"], dflag)[:, :, None])
    score = before(F.one_hot(off, 2).float() * points.float()[..., None])
    sec = before(nxt.float() * r["duration"][:, :, None, None])
    on = torch.cat([torch.zeros_like(nxt[:, :1]), nxt[:, :-1]], 1)
    start, plen = period_bounds(r["period"])
    el0 = start + plen - r["clock"]  # (B, T) game seconds at the step's start
    step_ix = torch.arange(T, device=dev).view(1, T, 1, 1)
    changed = (nxt != on) & vt[:, :, None, None]
    last = torch.cummax(torch.where(changed, step_ix, torch.full_like(step_ix, -1)), 1).values
    last = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], 1)  # before the step
    el_at = el0[:, :, None, None].expand(B, T, 2, S).gather(1, last.clamp(min=0))
    last_change = torch.where(last >= 0, el_at, torch.zeros_like(el_at))
    first = torch.zeros((B, T), dtype=torch.bool, device=dev)
    first[:, 0] = True

    def prev(x, fill):
        return torch.cat([torch.full_like(x[:, :1], fill), x[:, :-1]], 1)

    N = B * T

    def per_game(x):  # (B, ...) -> (B * T, ...)
        return x[:, None].expand(B, T, *x.shape[1:]).reshape(N, *x.shape[1:])

    def flat(x):
        return x.reshape(N, *x.shape[2:])

    return State(
        desc=per_game(desc), valid=per_game(valid), avail=per_game(avail), ctx=per_game(ctx),
        on=flat(on), sec=flat(sec), pts=flat(pts), reb=flat(reb), ast=flat(ast),
        fg3m=flat(fg3m), last_change=flat(last_change), score=flat(score),
        period=flat(r["period"]), clock=flat(r["clock"]), offense=flat(off),
        tip=per_game(off[:, 0]), pstart=flat(r["pstart"]), first=flat(first),
        prev_end=flat(prev(ending, N_END)), prev_pts=flat(prev(points.float(), 0.0)),
        prev_dur=flat(prev(r["duration"], 0.0)),
        h=torch.zeros((N, net.cfg.hidden), device=dev), done=~flat(vt),
        n_steps=torch.zeros(N, dtype=torch.long, device=dev), counters={},
    )  # fmt: skip


def teacher_loss(net: GameNet, fd: FoldData, gidx: np.ndarray, device, amp: bool = False):
    """Mean negative log-likelihood per possession over the real games gidx, and its parts.

    Every possession of the batch goes through `step` in ONE call (rows = games x steps), not
    one call per step: with real actions the state before each step is a running sum of the
    data (teacher_states), so only the history vector needs a loop over the steps, and that
    loop is one small GRU cell call a step. The heads, masks and loss terms are `step`'s own,
    so this is the same number as teacher_loss_steps (tests), about 10 times faster."""
    bt = batch_steps(fd, gidx)
    desc, valid, avail, ctx, S = roster_tensors(net, fd, "appeared", gidx, device)
    vt = torch.from_numpy(bt["valid"]).to(device)
    B, T = vt.shape
    r = real_seq(bt, S, device)
    st = teacher_states(net, r, vt, desc, valid, avail, ctx)
    rf = {k: v.reshape(B * T, *v.shape[2:]) for k, v in r.items()}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        g, e = net.encode(st)
        y = net.gru_input(g, rf["ending"], rf["points"], rf["duration"],
                          masked_mean(e, rf["next_on"])).reshape(B, T, -1)  # fmt: skip
        h = torch.zeros((B, net.cfg.hidden), device=device)
        hs = []
        for t in range(T):  # the history before each step
            hs.append(h)
            h = torch.where(vt[:, t, None], net.gru(y[:, t], h).to(h.dtype), h)
        st.h = torch.stack(hs, 1).reshape(B * T, -1)
        _, L = net.step(st, rf, fmask=vt.reshape(-1), train=True, enc=(g, e), losses_only=True)
    n = vt.sum()
    return _loss_parts(L, n)


def _loss_parts(sums: dict, n: torch.Tensor):
    tot = sum(v.float().sum() for k, v in sums.items() if k != SKIPPED)
    parts = {k: float(v.detach().float().sum()) / (1.0 if k == SKIPPED else float(n))
             for k, v in sums.items()}  # fmt: skip
    return tot / n, parts, int(n)


def teacher_loss_steps(net: GameNet, fd: FoldData, gidx: np.ndarray, device, amp: bool = False):
    """teacher_loss one step at a time, through the loop the sampler runs (`step` with real
    actions carrying its own state). Slow; kept as the reference teacher_loss must equal."""
    bt = batch_steps(fd, gidx)
    desc, valid, avail, ctx, S = roster_tensors(net, fd, "appeared", gidx, device)
    st = new_state(desc, valid, avail, ctx, net.cfg.hidden)
    T = bt["valid"].shape[1]
    vt = torch.from_numpy(bt["valid"]).to(device)
    sums: dict = {}
    for t in range(T):
        st.done = ~vt[:, t]
        r = real_step(bt, t, S, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            st, L = net.step(st, r, fmask=vt[:, t], train=True)
        for k, v in L.items():
            sums[k] = sums.get(k, 0.0) + v.float().sum()
    return _loss_parts(sums, vt.sum())


def fit(work: Path, fold: str, seed: int = SEED, device_name: str = "auto",
        max_games: int | None = None, epochs: int | None = None, batch: int | None = None,
        amp: bool | None = None, max_minutes: float | None = None) -> dict:  # fmt: skip
    """Teacher-forced fit on the fold's fit games, early stopping on its stop games;
    checkpoints every epoch in <work>/<fold>/fit_s<seed>/ (a retried job resumes)."""
    device = pick_device(device_name)
    cfg = Config(seed=seed)
    if epochs is not None:
        cfg.epochs = epochs
    if batch is not None:
        cfg.batch = batch
    amp = (device.type == "cuda") if amp is None else amp
    torch.manual_seed(seed)
    np.random.seed(seed)
    fd = load_fold(work, fold, rosters=("appeared",))
    fit_g = np.flatnonzero((fd.games.split == "fit").to_numpy())
    stop_g = np.flatnonzero((fd.games.split == "stop").to_numpy())
    if max_games is not None:
        r = np.random.default_rng(seed)
        fit_g = np.sort(r.choice(fit_g, min(max_games, len(fit_g)), replace=False))
        stop_g = np.sort(r.choice(stop_g, min(max(max_games // 9, 8), len(stop_g)), replace=False))
    net = make_model(fd, cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    out = fold_dir(work, fold) / (f"fit_s{seed}" + ("" if max_games is None else
                                                    f"_smoke{max_games}"))  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "checkpoint.pt"
    state = {"epoch": 0, "best": math.inf, "bad": 0, "history": [], "best_state": None}
    if ck.exists():
        try:
            saved = torch.load(ck, map_location=device, weights_only=False)
        except Exception as exc:  # a checkpoint cut off mid-copy: start again
            print(f"checkpoint not readable ({exc}); starting from epoch 0", flush=True)
            saved = None
        if saved is not None and (saved.get("fit games") != len(fit_g)
                                  or saved.get("loss version") != LOSS_VERSION):  # fmt: skip
            raise SystemExit(f"{ck} is from another fit (fit games {saved.get('fit games')}, "
                             f"loss version {saved.get('loss version')}; this run: {len(fit_g)}, "
                             f"{LOSS_VERSION}): remove the folder {out} to refit")  # fmt: skip
        if saved is not None:
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            state = saved["state"]
            print(f"resuming after epoch {state['epoch']}", flush=True)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"gamenet fit: fold {fold}, seed {seed}, device {device}, amp {amp}, parameters "
          f"{n_par:,}, fit games {len(fit_g)}, stop games {len(stop_g)}", flush=True)  # fmt: skip
    t_start = time.time()
    # a fit that already stopped early stays stopped: a rerun only rewrites model.pt
    first_ep = cfg.epochs if state["bad"] >= cfg.patience else state["epoch"]
    for ep in range(first_ep, cfg.epochs):
        net.train()
        order = np.random.default_rng([seed, ep]).permutation(fit_g)
        t0, losses, n_poss, n_batches = time.time(), [], 0, 0
        for i in range(0, len(order), cfg.batch):
            b = np.sort(order[i : i + cfg.batch])
            loss, _, n = teacher_loss(net, fd, b, device, amp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.clip)
            opt.step()
            if not math.isfinite(float(loss.detach())):
                raise SystemExit(f"loss is not finite in epoch {ep + 1}; nothing saved for it")
            losses.append(float(loss.detach()) * n)
            n_poss += n
            n_batches += 1
        train_s = time.time() - t0
        net.eval()
        with torch.no_grad():
            sl, sn, parts = 0.0, 0, {}
            for i in range(0, len(stop_g), cfg.batch * 2):
                b = stop_g[i : i + cfg.batch * 2]
                loss, pt, n = teacher_loss(net, fd, b, device, amp)
                sl += float(loss) * n
                sn += n
                for k, v in pt.items():
                    parts[k] = parts.get(k, 0.0) + v * (1 if k == SKIPPED else n)
        stop_nll = sl / max(sn, 1)
        rec = {"epoch": ep + 1, "train nll per possession": sum(losses) / max(n_poss, 1),
               "stop nll per possession": stop_nll, "train seconds": round(train_s, 1),
               "batches": n_batches, "possessions": n_poss,
               "seconds per batch": round(train_s / max(n_batches, 1), 3),
               "stop parts": {k: v / (1 if k == SKIPPED else max(sn, 1))
                              for k, v in parts.items()}}  # fmt: skip
        state["history"].append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "stop parts"}), flush=True)
        if stop_nll < state["best"] - 1e-4:
            state["best"], state["bad"] = stop_nll, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            state["bad"] += 1
        state["epoch"] = ep + 1
        payload = {"model": net.state_dict(), "opt": opt.state_dict(), "state": state,
                   "cfg": asdict(cfg), "fit games": len(fit_g),
                   "loss version": LOSS_VERSION}  # fmt: skip
        save_safely(lambda f, payload=payload: torch.save(payload, f), ck)
        if state["bad"] >= cfg.patience:
            break
        if max_minutes is not None and (time.time() - t_start) / 60 > max_minutes:
            print("wall-clock cap reached", flush=True)
            break
    if state["best_state"] is None:
        raise SystemExit("no epoch finished: nothing to save")
    final = {"model": state["best_state"], "cfg": asdict(cfg), "meta": fd.meta,
             "loss version": LOSS_VERSION}  # fmt: skip
    save_safely(lambda f: torch.save(final, f), out / "model.pt")
    summary = {"parameters": n_par, "fit games": len(fit_g), "stop games": len(stop_g),
               "device": str(device), "amp": amp, "loss version": LOSS_VERSION,
               "history": state["history"],
               "best stop nll": state["best"]}  # fmt: skip
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_model(work: Path, fold: str, seed: int, device, tag: str = "") -> GameNet:
    fd = load_fold(work, fold, rosters=("appeared",))
    saved = torch.load(fold_dir(work, fold) / f"fit_s{seed}{tag}" / "model.pt",
                       map_location=device, weights_only=False)  # fmt: skip
    if saved.get("loss version") != LOSS_VERSION:
        print(f"warning: this model was fitted with loss version {saved.get('loss version')} "
              f"(now {LOSS_VERSION}); refit it before reading its scores", flush=True)  # fmt: skip
    net = make_model(fd, Config(**saved["cfg"]))
    net.load_state_dict(saved["model"])
    return net.to(device).eval()


# =========================================================================== sample


def draw_availability(avail_p: np.ndarray, valid: np.ndarray, sims: int, seed) -> np.ndarray:
    """(G * sims, 2, S) who is available in each simulated game: each with his chance, at
    least five a side (the most likely of the rest added)."""
    rng = np.random.default_rng(seed)
    p = np.repeat(avail_p, sims, axis=0)
    v = np.repeat(valid, sims, axis=0)
    a = (rng.random(p.shape) < p) & v
    short = a.sum(-1) < 5
    if short.any():
        r, s = np.nonzero(short)
        for i, j in zip(r, s, strict=True):
            order = np.argsort(-np.where(v[i, j] & ~a[i, j], p[i, j], -1.0), kind="stable")
            need = 5 - int(a[i, j].sum())
            a[i, j, order[:need]] = True
    return a


@torch.no_grad()
def play(net: GameNet, fd: FoldData, roster: str, gidx: np.ndarray, sims: int, seed, device,
         minute: int = 0, avail: np.ndarray | None = None, trace=None) -> dict:  # fmt: skip
    """Simulate sims games for each of games gidx (appeared or earlier roster), from the tip
    (minute 0) or from the real state after minute 12, 24 or 36 (real possessions of the
    periods played fed through the same step code first). Returns numpy accumulators.
    trace(t, state, before): called after every step with the state before it (tests)."""
    G = len(gidx)
    rep = np.repeat(np.arange(G), sims)
    if avail is None:
        avail = np.repeat(fd.rosters[roster][1][gidx], sims, axis=0)
    _, valid, _, ctx, S = roster_tensors(net, fd, roster, gidx, device)
    ridx = torch.from_numpy(rep).to(device)
    av = torch.from_numpy(avail[:, :, :S]).to(device) & valid[ridx]
    raw = torch.from_numpy(fd.rosters[roster][0][gidx][:, :, :S]).to(device)[ridx]
    desc = net.norm_desc(rank_among_available(raw, av))
    del raw
    st = new_state(desc, valid[ridx], av, ctx[ridx], net.cfg.hidden)
    draw = Draw(device, seed)
    prefix = None
    if minute > 0:
        per = fd.steps["period"]
        off = fd.games.offset.to_numpy()[gidx]
        n = fd.games.n_steps.to_numpy()[gidx]
        upto = np.array(
            [int((per[o : o + k] <= minute // 12).sum()) for o, k in zip(off, n, strict=True)]
        )
        prefix = batch_steps(fd, gidx, upto)
        pre_len = torch.from_numpy(np.repeat(upto, sims)).to(device)
    snap = None
    t = 0
    while not bool(st.done.all()) and t < MAX_STEPS:
        before = None
        if trace is not None:
            before = {k: getattr(st, k).clone() for k in ("on", "pts", "reb", "ast", "fg3m",
                                                          "sec", "done")}  # fmt: skip
        if prefix is not None and t < prefix["valid"].shape[1]:
            r = real_step(prefix, t, S, device, rep)
            fm = t < pre_len
            st, _ = net.step(st, r, fmask=fm, draw=draw)
        else:
            st, _ = net.step(st, None, draw=draw)
        if trace is not None:
            trace(t, st, before)
        t += 1
        if prefix is not None and t <= int(pre_len.max()):
            at = (pre_len == t)[:, None, None]
            snap = {k: torch.where(at, getattr(st, k), snap[k] if snap is not None else
                                   torch.zeros_like(getattr(st, k)))
                    for k in ("sec", "pts", "reb", "ast", "fg3m")}  # fmt: skip
    out = {k: getattr(st, k).cpu().numpy() for k in ("sec", "pts", "reb", "ast", "fg3m")}
    out["avail"] = st.avail.cpu().numpy()
    out["score"] = st.score.cpu().numpy()
    out["period"] = st.period.cpu().numpy()
    out["steps"] = st.n_steps.cpu().numpy()
    out["counters"] = {k: v.cpu().numpy() for k, v in st.counters.items()}
    if snap is not None:
        out["snap"] = {k: v.cpu().numpy() for k, v in snap.items()}
    return out


def sample(work: Path, fold: str, seed: int = SEED, device_name: str = "auto", sims: int = SIMS,
           starts=STARTS, max_games: int | None = None, chunk_games: int = 50,
           tag: str = "", rosters=None, length_draw: str = "even") -> dict:  # fmt: skip
    """Draws for the scored rows: pre-game on both rosters, in-game on the appeared roster
    ("knows who appears later") and, where `fair` has written them, on the rosters known at
    the checkpoint (fair_m<minute>.npz).
    Writes <work>/<fold>/samples_s<seed><tag>/<roster>_m<minute>.npz: per row (rows, sims)
    minutes, pts, reb, ast, fg3m (in-game: the REST of the game after the minute) and
    availability; per game (games, sims) both teams' points; churn counters. rosters: only
    these of earlier, strict, appeared, fair (default all); a run of some keeps the others'
    files. length_draw "fit" draws a possession's place inside its length bin as the fit games
    fall in it; the default "even" is the sampler every reported score was drawn with."""
    device = pick_device(device_name)
    net = load_model(work, fold, seed, device, tag)
    net.length_draw = length_draw
    fd = load_fold(work, fold)
    held = np.flatnonzero((fd.games.split == "held").to_numpy())
    if max_games is not None and max_games < len(held):
        # spread over the season: its first games have thin earlier-games rosters
        held = held[np.unique(np.linspace(0, len(held) - 1, max_games).round().astype(int))]
    rows = fd.rows[fd.rows.g.isin(set(held))].reset_index(drop=True)
    out_dir = fold_dir(work, fold) / f"samples_s{seed}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = {}
    plan = [("earlier", 0), ("strict", 0), ("appeared", 0)]
    plan += [("appeared", m) for m in starts if m > 0]
    plan += [("fair", m) for m in starts if m > 0]
    plan = [(r, m) for r, m in plan if m in starts and (r if r != "fair" else f"fair{m}")
            in fd.rosters and (rosters is None or r in rosters)]  # fmt: skip
    for label, minute in plan:
        t0 = time.time()
        roster = f"fair{minute}" if label == "fair" else label
        # the strict roster has the earlier-games roster's members in the same slots
        col = {"strict": "slot_earlier", "fair": "slot_appeared"}.get(label, f"slot_{roster}")
        slot = rows[col].to_numpy()
        if label == "fair":  # a row's player keeps his appeared-roster slot if he is listed
            v = fd.rosters[roster][1]
            listed = v[rows.g.to_numpy(), rows.side.to_numpy().astype(int),
                       np.clip(slot, 0, v.shape[2] - 1)]  # fmt: skip
            slot = np.where(listed & (slot >= 0), slot, -1)
        R = len(rows)
        res = {k: np.zeros((R, sims), np.float16 if k == "minutes" else np.uint8)
               for k in ("minutes", *STATS)}  # fmt: skip
        res["avail"] = np.ones((R, sims), bool)
        team = np.zeros((len(held), sims, 2), np.int16)
        cnt = {}
        for ci, a in enumerate(range(0, len(held), chunk_games)):
            gi = held[a : a + chunk_games]
            av = None
            if roster != "appeared":  # the same availability draws for earlier and strict
                _, valid, ap = fd.rosters[roster]
                av = draw_availability(ap[gi], valid[gi], sims, [seed, minute, ci, 1])
            o = play(net, fd, roster, gi, sims, int(seed * 1000003 + minute * 101 + ci), device,
                     minute, av)  # fmt: skip
            S = o["sec"].shape[-1]
            team[a : a + len(gi)] = o["score"].reshape(len(gi), sims, 2)
            for k, v in o["counters"].items():
                cnt[k] = cnt.get(k, 0.0) + float(v.sum())
            cnt["overtime games"] = cnt.get("overtime games", 0.0) + float((o["period"] > 5).sum())
            cnt["games"] = cnt.get("games", 0.0) + float(len(o["period"]))
            cnt["possessions"] = cnt.get("possessions", 0.0) + float(o["steps"].sum())
            k = "games cut at the step guard"
            cnt[k] = cnt.get(k, 0.0) + float((o["steps"] >= MAX_STEPS).sum())
            m = np.isin(rows.g.to_numpy(), gi)
            r_ = np.flatnonzero(m)
            gl = pd.Index(gi).get_indexer(rows.g.to_numpy()[m])
            sd = rows.side.to_numpy()[m].astype(int)
            sl = slot[m]
            ok = (sl >= 0) & (sl < S)
            b = gl[:, None] * sims + np.arange(sims)[None, :]
            j = np.clip(sl, 0, S - 1)
            for k, src in (("minutes", "sec"), *[(s, s) for s in STATS]):
                v = o[src].reshape(-1, 2, S)
                x = v[b, sd[:, None], j[:, None]]
                if "snap" in o:
                    x = x - o["snap"][src].reshape(-1, 2, S)[b, sd[:, None], j[:, None]]
                x = x / 60.0 if k == "minutes" else x
                x = np.where(ok[:, None], x, 0)
                res[k][r_] = (x if k == "minutes" else np.rint(np.clip(x, 0, 255))).astype(
                    res[k].dtype)  # fmt: skip
            av_ = o["avail"].reshape(-1, 2, S)[b, sd[:, None], j[:, None]]
            res["avail"][r_] = np.where(ok[:, None], av_, True)
        secs = time.time() - t0
        timing[f"{label}, minute {minute}"] = {"seconds": round(secs, 1),
                                                "games": len(held), "sims": sims,
                                                "seconds per simulated game": secs / (
                                                    len(held) * sims)}  # fmt: skip
        save_safely(lambda f, res=res, team=team, cnt=cnt: np.savez_compressed(
            f, team=team, games=held, **res, counters=json.dumps(cnt)),
            out_dir / f"{label}_m{minute}.npz")  # fmt: skip
        print(f"sampled {label} roster from minute {minute}: {len(held)} games x {sims} in "
              f"{secs:.1f} s", flush=True)  # fmt: skip
    save_safely(lambda f: rows.to_parquet(f, index=False), out_dir / "rows.parquet")
    meta = {"device": str(device), "sims": sims, "games": len(held), "seed": seed,
            "timing": timing, "chunk games": chunk_games, "length draw": length_draw}  # fmt: skip
    mf = out_dir / "sample_meta.json"
    if rosters is not None and mf.exists():  # a run of some rosters keeps the others' timing
        old = json.loads(mf.read_text())
        meta["timing"] = {**old.get("timing", {}), **timing}
    mf.write_text(json.dumps(meta, indent=1))
    return meta


def stop_level(work: Path, fold: str, seed: int = SEED, device_name: str = "auto",
               sims: int = 40, tag: str = "", chunk_games: int = 100) -> dict:  # fmt: skip
    """The level of the simulated game on the STOP games (fit-season games the fit did not
    train on; appeared roster, the only one they have): real against simulated game total,
    possessions and overtime, and the factor real / simulated total. `score` reports the game
    total with that factor beside the raw one, never instead of it. Nothing of the held season
    is read. Written to <work>/<fold>/fit_s<seed><tag>/stop_level.json."""
    device = pick_device(device_name)
    net = load_model(work, fold, seed, device, tag)
    fd = load_fold(work, fold, rosters=("appeared",))
    gs = np.flatnonzero((fd.games.split == "stop").to_numpy())
    hg = fd.games.iloc[gs]
    bt = batch_steps(fd, gs)
    real_total = (hg.home_score + hg.away_score).to_numpy(float)
    tot, n, ot = [], [], []
    for ci, a in enumerate(range(0, len(gs), chunk_games)):
        o = play(net, fd, "appeared", gs[a : a + chunk_games], sims,
                 int(seed * 1000003 + 7 * 101 + ci), device, 0)  # fmt: skip
        tot.append(o["score"].sum(1))
        n.append(o["steps"])
        ot.append(o["period"] > 5)
    tot, n, ot = np.concatenate(tot), np.concatenate(n), np.concatenate(ot)
    out = {"fold": fold, "seed": seed, "stop games": len(gs), "sims": sims,
           "real total": float(real_total.mean()), "simulated total": float(tot.mean()),
           "factor": float(real_total.mean() / tot.mean()),
           "real possessions": float(hg.n_steps.mean()), "simulated possessions": float(n.mean()),
           "real overtime share": float(((bt["period"] * bt["valid"]).max(1) > 4).mean()),
           "simulated overtime share": float(ot.mean())}  # fmt: skip
    f = fold_dir(work, fold) / f"fit_s{seed}{tag}" / "stop_level.json"
    f.write_text(json.dumps(out, indent=1))
    return out


# =========================================================================== score (laptop)


def cdf_at(quantiles: np.ndarray, x: np.ndarray) -> np.ndarray:
    """ingamemodel.cdf_at, copied so this module needs no scikit-learn."""
    from nbaprops.chainteams import QUANTILES

    q = np.asarray(quantiles, float)
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], QUANTILES, [1.0]])
    x = np.asarray(x, float)
    idx = np.clip((knots <= x[:, None]).sum(axis=1), 1, len(levels) - 1)
    r = np.arange(len(x))
    lo, hi = knots[r, idx - 1], knots[r, idx]
    w = hi - lo
    f = np.clip(np.where(w > 0, (x - lo) / np.where(w > 0, w, 1.0), 1.0), 0.0, 1.0)
    return levels[idx - 1] + f * (levels[idx] - levels[idx - 1])


def cover80_signed(actual, quantiles, seed: int = SEED) -> float:
    """possjoint.cover80_signed (as boxbayes copies it): inside 10-90 with a randomised
    position, for a whole number that can be negative (the margin)."""
    y = np.asarray(actual, float)
    below, above = cdf_at(quantiles, y - 0.5), cdf_at(quantiles, y + 0.5)
    pos = below + np.random.default_rng(seed).uniform(size=len(y)) * (above - below)
    return float(((pos >= 0.1) & (pos < 0.9)).mean())


def real_churn(fd: FoldData, gidx: np.ndarray) -> dict:
    """The real lineups of games gidx, by the counters' definitions."""
    bt = batch_steps(fd, gidx)
    v = bt["valid"]
    new_mid = new_ps = poss = ps = 0
    for key in ("home5", "away5"):
        f = bt[key].astype(int)
        ch = (f[:, 1:] != f[:, :-1]).any(-1) & v[:, 1:]
        pst = (bt["period"][:, 1:] != bt["period"][:, :-1]) & v[:, 1:]
        new_mid += int((ch & ~pst).sum())
        new_ps += int((ch & pst).sum())
        poss += int(v[:, 1:].sum())
        ps += int(pst.sum())
    return {"new five, share of team possessions (not period starts)": new_mid / max(poss - ps, 1),
            "run of one five (possessions)": poss / max(new_mid + new_ps, 1),
            "new five at a period start, share": new_ps / max(ps, 1)}  # fmt: skip


def score(tidy: Path, work: Path, fold: str, seed: int = SEED, tag: str = "") -> dict:
    """Score the saved draws on the laptop beside every yardstick on the same rows."""
    from nbaprops import chainjoint as cj
    from nbaprops import chainplayers as cp
    from nbaprops import chainteams as ct

    d = fold_dir(work, fold)
    sd = d / f"samples_s{seed}{tag}"
    fd = load_fold(work, fold, rosters=())
    rows = pd.read_parquet(sd / "rows.parquet")
    first = next(sd.glob("*_m0.npz"))
    with np.load(first) as z:
        held = z["games"]  # the games sampled, in the order of the team arrays
    gpos = pd.Index(held)
    rows["g"] = gpos.get_indexer(rows.g)
    hg = fd.games.iloc[held].reset_index(drop=True)
    main = fold == "main"
    runs, tables, notes = {}, {}, {"fold": fold, "seed": seed, "rows": len(rows),
                                   "games": len(held)}  # fmt: skip

    def load(roster, minute):
        z = np.load(sd / f"{roster}_m{minute}.npz")
        out = {k: z[k].astype(np.float32) for k in ("minutes", *STATS)}
        out["pts+reb"] = out["pts"] + out["reb"]
        out["pts+reb+ast"] = out["pts+reb"] + out["ast"]
        return out, z["avail"], z["team"].astype(float), json.loads(str(z["counters"]))

    draws = {}
    for roster in ROSTERS:
        if (sd / f"{roster}_m0.npz").exists():
            draws[roster] = load(roster, 0)
            runs[ROSTER_NAMES[roster]] = draws[roster][:2]
    ranges = cj.ahead_ranges(tidy, rows) if main else {
        (m, s): np.full((len(rows), 19), np.nan) for m in ("statmodel", "A", "B")
        for s in [*cj.SERIES, "minutes"]}  # fmt: skip
    tables["singles"] = cj.single_scores(rows, runs, ranges)
    tables["yardsticks"] = saved_yardsticks(tidy, fold)
    # game total and margin, closing line as a yardstick only
    real = {
        "game total": (hg.home_score + hg.away_score).to_numpy(float),
        "margin": (hg.home_score - hg.away_score).to_numpy(float),
        "team points": np.concatenate([hg.home_score, hg.away_score]).astype(float),
    }
    gt = []
    lf = d / f"fit_s{seed}{tag}" / "stop_level.json"
    level = json.loads(lf.read_text())["factor"] if lf.exists() else None
    notes["game total level from the stop games (factor)"] = level
    for roster, (_dd, _mask, team, _cnt) in draws.items():
        x = {"game total": team[..., 0] + team[..., 1], "margin": team[..., 0] - team[..., 1],
             "team points": np.concatenate([team[..., 0], team[..., 1]])}  # fmt: skip
        for k, y in real.items():
            q = np.quantile(x[k], ct.QUANTILES, axis=1, method="inverted_cdf").T
            r = cp.score_rows(q[:, cp.MEDIAN], q, y, x[k].mean(axis=1))
            row = {"method": ROSTER_NAMES[roster], "what": k, "rows": len(y), **r,
                   "sd across draws": float(x[k].std(axis=1).mean())}  # fmt: skip
            if k == "margin":
                row["inside 10-90"] = cover80_signed(y, q)
                p = np.clip((x[k] > 0).mean(axis=1), 1e-3, 1 - 1e-3)
                w = (y > 0).astype(float)
                row["win log loss"] = float(-(w * np.log(p) + (1 - w) * np.log(1 - p)).mean())
            gt.append(row)
            if level is not None and k != "margin":
                # beside the raw row, never instead of it: every draw times the stop games'
                # real / simulated total (stop_level; fit seasons only)
                r = cp.score_rows(level * q[:, cp.MEDIAN], level * q, y, level * x[k].mean(axis=1))
                gt.append({"method": ROSTER_NAMES[roster] + ", level from the stop games",
                           "what": k, "rows": len(y), **r,
                           "sd across draws": float(level * x[k].std(axis=1).mean())})  # fmt: skip
    try:
        lines = ct.closing_lines(tidy, hg.espn_game_id).reindex(hg.espn_game_id)
        ok = lines.total.notna().to_numpy()
        for k, pt in (("game total", lines.total.to_numpy()),
                      ("margin", -lines.home_spread.to_numpy())):  # fmt: skip
            gt.append({"method": "closing line (yardstick only)", "what": k, "rows": int(ok.sum()),
                       "mean miss": float(np.abs(real[k][ok] - pt[ok]).mean())})  # fmt: skip
    except (FileNotFoundError, KeyError) as exc:
        notes["closing line"] = f"not read: {exc}"
    tables["game"] = pd.DataFrame(gt)
    # joint outcomes, chances and the check table
    joint, fixed, chances, check = [], [], [], {}
    if "earlier" in draws or "appeared" in draws:
        y = rows.pts.to_numpy(float)
        i, j = cj.pairs_of(rows)
        real_pairs = float(np.corrcoef(y[i] - rows.pred_pts.to_numpy()[i],
                                       y[j] - rows.pred_pts.to_numpy()[j])[0, 1])  # fmt: skip
        check["real"] = {**cj.real_check(rows, real_pairs), **real_churn(fd, held)}
    for roster, (dd, mask, team, cnt) in draws.items():
        name = ROSTER_NAMES[roster]
        totals = team[..., 0] + team[..., 1]
        fixed.append(cj.fixed_mark_events(rows, dd["pts"], mask, totals).assign(run=name))
        rho = np.nan
        if main:
            corr, sums, ev, jn, rho_ = cj.joint_scores(rows, dd, mask, totals, ranges,
                                                       dd["pts"].shape[1], seed)  # fmt: skip
            rho = float(np.nanmean(rho_))
            joint.append(pd.concat([corr.assign(table="correlation"),
                                    sums.assign(table="pair sums"),
                                    ev.assign(table="events")]).assign(run=name))  # fmt: skip
            chances.append(
                cj.likelihood_scores(tidy, rows, dd, mask)
                .assign(run=name)
                .replace({"method": {"whole chain": "gamenet"}})
            )
        stats = {"team possessions": cnt["team possessions"], "new fives": cnt["new fives"],
                 "period starts": cnt["period starts"],
                 "new fives at period starts": cnt["new fives at period starts"]}  # fmt: skip
        check[name] = cj.player_check(rows, dd, mask, stats, rho)
        check[name]["new five at a period start, share"] = cnt["new fives at period starts"] / max(
            cnt["period starts"], 1)  # fmt: skip
        check[name]["overtime, share of games"] = cnt["overtime games"] / max(cnt["games"], 1)
    tables["fixed"] = pd.concat(fixed, ignore_index=True) if fixed else pd.DataFrame()
    tables["joint"] = pd.concat(joint, ignore_index=True) if joint else pd.DataFrame()
    tables["chances"] = pd.concat(chances, ignore_index=True) if chances else pd.DataFrame()
    tables["check"] = pd.DataFrame(check)
    # in-game: real so far + simulated rest, against the saved models. Two rosters: the
    # appeared roster (it knows who appears later) and the roster known at the checkpoint
    # (`fair`), whose not-yet-seen players are scored on the simulated games they are in, as
    # the pre-game lead (the saved models' rows are of players who appeared in the game, so
    # every model here is read given that the row's player appears). Splits: whether the
    # row's player had played by the checkpoint.
    ig = []
    if main:
        for minute in (12, 24, 36):
            have = [(lab, name) for lab, name in (("appeared", IG_KNOWS), ("fair", IG_FAIR))
                    if (sd / f"{lab}_m{minute}.npz").exists()]  # fmt: skip
            if not have:
                continue
            ck = pd.read_parquet(
                tidy / "ingame_checkpoints.parquet",
                columns=["espn_game_id", "espn_player_id", "season", "checkpoint", "min", *STATS],
                filters=[("season", "==", 2025), ("checkpoint", "==", minute)],
            )
            ck = ck.astype({"espn_game_id": str, "espn_player_id": str})
            so = ck.set_index(ck.espn_game_id + "|" + ck.espn_player_id)
            so = so[~so.index.duplicated()].reindex(rows.espn_game_id + "|" + rows.pid)
            played = so["min"].fillna(0.0).to_numpy() > 0
            splits = {"all": np.ones(len(rows), bool), "played by the checkpoint": played,
                      "not yet played": ~played}  # fmt: skip
            for k, (lab, name) in enumerate(have):
                dd, mask, _, _ = load(lab, minute)
                fin = {s: dd[s] + so[s].fillna(0.0).to_numpy(np.float32)[:, None] for s in STATS}
                fin["minutes"] = dd["minutes"] + so["min"].fillna(0.0).to_numpy(np.float32)[:, None]
                for sp, m in splits.items():
                    t = cj.ingame_scores(tidy, rows[m], {a: b[m] for a, b in fin.items()},
                                         minute, mask[m])  # fmt: skip
                    t = t.replace({"model": {"whole chain": name}}).assign(split=sp)
                    ig.append(t if k == 0 else t[t.model == name])
    tables["ingame"] = pd.concat(ig, ignore_index=True) if ig else pd.DataFrame()
    notes["minutes per slot check"] = "team minutes are 5 x game length by construction"
    pre = d / f"scores_s{seed}{tag}"
    pre.mkdir(exist_ok=True)
    for k, t in tables.items():
        t.to_csv(pre / f"{k}.csv", index=(k == "check"))
    (pre / "notes.json").write_text(json.dumps(notes, indent=1, default=str))
    return {"tables": tables, "notes": notes}


def saved_yardsticks(tidy: Path, fold: str) -> pd.DataFrame:
    """The other simulators' saved single-stat scores on the same rows (main fold): the chain
    (simple and hazard rule), boxbayes and gamesim; dev: boxbayes and gamesim's dev files."""
    want = ["mean miss, median point", "mean miss, mean point", "pinball", "inside 10-90"]
    out = []
    files = ([("chain, simple rule", "chain_whole_scores.csv", "method"),
              ("chain, hazard rule", "chain_hazard_whole_scores.csv", "method"),
              ("boxbayes", "boxbayes_main_scores.csv", None),
              ("gamesim", "gamesim_scores.csv", "version")] if fold == "main" else
             [("boxbayes", "boxbayes_dev_scores.csv", None),
              ("gamesim", "gamesim_dev_scores.csv", "version")])  # fmt: skip
    for src, fname, col in files:
        f = tidy / fname
        if not f.exists():
            continue
        t = pd.read_csv(f)
        if "split" in t.columns:
            t = t[t.split == "all"]
        if col is None:
            name = t[[c for c in ("version", "roster") if c in t.columns]].astype(str).agg(
                ", ".join, axis=1)  # fmt: skip
        else:
            name = t[col].astype(str)
        keep = [c for c in want if c in t.columns]
        out.append(pd.DataFrame({"source": src, "method": name.to_numpy(),
                                 "series": t.series.to_numpy(), "rows": t.get("rows"),
                                 **{c: t[c].to_numpy() for c in keep}}))  # fmt: skip
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# =========================================================================== bench


def bench(work: Path, fold: str, device_name: str = "auto", batches=(32, 64),
          chunks=(10, 40), sims: int = 40, n_steps: int = 3) -> dict:  # fmt: skip
    """Seconds per training batch (forward and backward over whole games) at a few batch sizes
    (and once through the slow step-by-step reference) and seconds per simulated game at a
    few chunk sizes, with an untrained model."""
    device = pick_device(device_name)
    torch.manual_seed(SEED)
    fd = load_fold(work, fold)
    net = make_model(fd, Config()).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    fit_g = np.flatnonzero((fd.games.split == "fit").to_numpy())
    out = {"device": str(device), "parameters": sum(p.numel() for p in net.parameters()),
           "train": {}, "sample": {}}  # fmt: skip
    for b in batches:
        ts = []
        for k in range(n_steps):
            g = np.sort(fit_g[k * b : (k + 1) * b])
            t0 = time.time()
            loss, _, n = teacher_loss(net, fd, g, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append(time.time() - t0)
        out["train"][b] = {"seconds per batch": float(np.median(ts)),
                           "seconds per game": float(np.median(ts)) / b}  # fmt: skip
    t0 = time.time()
    loss, _, _ = teacher_loss_steps(net, fd, np.sort(fit_g[: batches[0]]), device)
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    out["train, step by step (reference)"] = {batches[0]: {"seconds per batch": time.time() - t0}}
    held = np.flatnonzero((fd.games.split == "held").to_numpy())
    net.eval()
    for c in chunks:
        gi = held[:c]
        for roster in ("appeared", "earlier"):
            av = None
            if roster == "earlier":
                _, valid, ap = fd.rosters["earlier"]
                av = draw_availability(ap[gi], valid[gi], sims, [SEED, 9])
            t0 = time.time()
            o = play(net, fd, roster, gi, sims, SEED, device, 0, av)
            secs = time.time() - t0
            out["sample"][f"{roster}, {c} games x {sims}"] = {
                "seconds": secs, "seconds per simulated game": secs / (c * sims),
                "steps per game, mean": float(o["steps"].mean())}  # fmt: skip
    return out


# =========================================================================== main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["prepare", "fair", "fit", "level", "sample", "score",
                                      "bench"])  # fmt: skip
    ap.add_argument("--fold", choices=list(FOLDS), default="main")
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--sims", type=int, default=SIMS)
    ap.add_argument("--starts", default=",".join(str(s) for s in STARTS))
    ap.add_argument("--chunk-games", type=int, default=50)
    ap.add_argument("--model-tag", default="", help="e.g. _smoke300: read fit_s<seed><tag>")
    ap.add_argument(
        "--rosters",
        default=None,
        help="sample only these (earlier,strict,appeared,fair); default all",
    )
    ap.add_argument("--length-draw", choices=["even", "fit"], default="even")
    a = ap.parse_args(argv)
    work = a.work_dir if a.work_dir is not None else a.tidy_dir / "gamenet"
    if a.stage == "prepare":
        print(json.dumps(prepare(a.tidy_dir, work, a.fold), indent=1, default=str))
    elif a.stage == "fair":
        print(json.dumps(prepare_fair(a.tidy_dir, work, a.fold), indent=1))
    elif a.stage == "fit":
        s = fit(work, a.fold, a.seed, a.device, a.max_games, a.epochs, a.batch,
                max_minutes=a.max_minutes)  # fmt: skip
        print(json.dumps({k: v for k, v in s.items() if k != "history"}, indent=1))
    elif a.stage == "level":
        print(json.dumps(stop_level(work, a.fold, a.seed, a.device, tag=a.model_tag), indent=1))
    elif a.stage == "sample":
        starts = tuple(int(x) for x in a.starts.split(","))
        only = None if a.rosters is None else tuple(a.rosters.split(","))
        print(json.dumps(sample(work, a.fold, a.seed, a.device, a.sims, starts, a.max_games,
                                a.chunk_games, a.model_tag, only, a.length_draw),
                         indent=1))  # fmt: skip
    elif a.stage == "score":
        res = score(a.tidy_dir, work, a.fold, a.seed, a.model_tag)
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            for k, t in res["tables"].items():
                print(f"\n== {k}")
                print(t.to_string(float_format="{:.4f}".format) if len(t) else "(none)")
        print(json.dumps(res["notes"], indent=1, default=str))
    elif a.stage == "bench":
        print(json.dumps(bench(work, a.fold, a.device), indent=1))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.exit(main())
