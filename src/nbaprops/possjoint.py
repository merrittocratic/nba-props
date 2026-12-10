"""Entry point: python -m nbaprops.possjoint --tidy-dir data/tidy_long STAGE [--fold F] [--seed S]

In-game JOINT outcomes from a checkpoint (catalog Part K, 2026-12-06): rest-of-game outcomes
that move together, all conditional on the state at a checkpoint (game minute 6, 12, ..., 42).
Nothing here sees a betting line, and nothing is live: lineups and who is on the floor are
rebuilt after the game (as possnet and ingamemodel), so this is a study of the joint, not a
model that could run during a game.

Folds. main: the joint layer is fitted on 2020-21 to 2023-24 and scored on 2024-25 (the same
27,515 player-games of 1,315 games as eda/possession_scores.py). dev: fitted on 2020-21 to
2022-23 and scored on 2023-24, a second season held out inside training; its GRU is a refit of
possnet's gru on those seasons (possjoint_work/gru_dev_s42 and _s43, about 20 minutes each on
MPS; the saved possnet models are read, never retrained). Within the training seasons the games
are split as possnet's (ingamemodel.split_games, seed 42): fit 80%, stop 10%, calib 10%. The
marginal models fit on fit and stop on stop; the JOINT FOLD is the stop and calib games of the
training seasons, used for every correlation, the learned nets and the recalibration. Nothing
after 2024-25 is read.

Marginals (never changed here). A player's rest-of-game quantiles (19 levels) for minutes,
points, rebounds, assists and threes at checkpoints 6, 12, ..., 42 come from the possnet GRU
(source gru; seeds 42 and 43) or from ingamemodel's checkpoint trees (source trees; refitted on
the fold's seasons with ingamemodel's recipe, which is deterministic; the main refit is checked
against the saved boosted columns). Final = so far + rest.

K1, team rest-of-game forecast (no line). Each team's rest-of-game points from boosted trees
(ingamemodel's recipe: poisson loss, trees counted on stop games, ranges from calib misses per
checkpoint and fifth of the middle) on: checkpoint, both teams' points and possessions so far,
points per possession so far, margin and its size, home, playoff, and a pre-game forecast of
each team's points (gamesim's blend of chainteams' regression and the players' predicted points
per 240 predicted minutes from walkforward_ahead, refitted on the training seasons), with the
part of it still to come at that clock. Yardsticks with ranges built the same way (calib
misses): points so far scaled by time (so far x (48 - t) / t), and pre-game share (pre-game
forecast x (48 - t) / 48). "Pregame minus so far" (pre-game less points so far, floored at 0)
is also shown. The game total and margin are drawn from the two teams with the team-team link.
Chosen model: the trees, as the only one that reads the state and the pre-game forecast
together; the K1 table says how far ahead it is.

K2, link baseline (Gaussian copula, as gamesim G). Per game and checkpoint one correlation
matrix over [home points, away points, five channels per player of both teams]. Normal scores
of real rest-of-game results under each model's own quantiles (probability integral transform,
counts randomised over [y - 0.5, y + 0.5]) on the joint fold; correlations pooled per
checkpoint in cells of (channel, tier) with tiers bench / rotation / starters by pre-game
predicted minutes (under 15, 15 to 28, 28 and over): team with team; player with own team's
points and with the opponents'; within a player; two players as teammates and as opponents.
Made positive definite where needed (eigenvalues clipped). Draws x = L eps, u = Phi(x), values
read off each row's quantiles, so with no links the draws are the independent draws number for
number and with links every variable keeps its own range (tested).

K3, learned joint (option i: a state-dependent copula). The same matrix, but the entries that
carry most of the dependence are set row by row: Fisher z = atanh(link) + RhoNet(state), four
small nets (two layers of 64) for player with team (own or opponents, by channel), within a
player (the ten channel pairs), two teammates on the same channel (symmetric in the order) and
team with team. Inputs: time left, margin and its size, on the floor, minutes per game minute
so far, started, fouls, pre-game predicted minutes and points, minutes and points so far, the
player's five rest medians and 10-90 widths, both teams' rest medians (and for teams their
widths and home). Trained on the bivariate normal likelihood of the joint-fold normal scores,
80/20 by game to stop early, seeded. The last layer starts at zero, so before training the
learned joint is the link exactly (tested). Where a learned game matrix is not positive
definite it is shrunk toward the link (link + lam (learned - link), largest such lam; the
joint-fold look found clipping eigenvalues moved entries by up to 0.25). Chosen over (ii) a
GRU with a joint head and (iii) a residual net on draws because it leaves the marginals
untouched by construction, the link is its special case (so any gain is the state-dependence
alone), and it costs minutes, not a GRU retrain.

Measures (held season, every checkpoint): single stats from the draws against the source's
quantiles (must be unchanged); fixed-mark joint events on FINAL values (a top-five player's
points over 9.5 / 14.5 / 19.5 / 24.5 / 29.5 with the game total over 215.5 / 225.5 / 235.5, and
two top-five teammates both over 9.5 / 14.5 / 19.5 / 24.5), log loss of the product of the single
chances, the link and the learned joint, each also with single chances recalibrated (Platt per
checkpoint on the joint fold, the method's odds ratio kept through the Plackett formula); joint
minus product against the real covariance; correlations of rest-of-game misses, simulated
against real, by checkpoint (player with game total, own team, opponents, teammates); combined
totals (points + rebounds, points + rebounds + assists) against the independent convolution.
A second seed (43) for the GRU source and the learned nets.

Stages: devgru (dev GRU refit, one seed), prepare (rows, GRU inference, trees refit, team
model), team (K1 scores), run (one source and seed: links, learned nets, draws, scores; with
--fit-only a development look on the joint fold that draws nothing held), report.

EXPECTATION (written before any scoring run): see docs/eda_catalog.md Part K (K1 to K3).

Review (2026-12-06; catalog K1 to K3, Review). A rerun of the untouched code for main gru seed 42
repeated every table byte for byte (533 s) and the notes apart from seconds; after the changes
below all six runs repeated `_fixed`, `_comb`, `_single` and `_links` byte for byte and `_corr`
in every old column. `prepare` rebuilt in memory for main equals the saved file exactly. No
leak: the joint fold's games are the stop and calib games of possnet's own split; the GRU only
chose its epoch on the stop games; nothing held enters a fit. Two limits: the trees' ranges
(players and teams) are fitted on the calib games, half of the joint fold, so there their
normal scores and the recalibration are in sample (no difference shows between stop, calib and
held); and normal scores have sd 1.15 to 1.3, since results beyond the 19 quantiles' short
tails are clipped to +-3.72. What changed:
  - Fixed: the margin's share inside 10-90 was scored with the counts' rule, which puts a result
    of 0 or less at a random place below its cdf value. With cover80_signed it is 82% to 87%
    drawn independently and 77% to 81% with the team link, not 70% to 76% and 64% to 71%: the
    link gets the total's range and the margin's right together.
  - Fixed: the recalibrated joint used the DRAWS constant, not the run's --draws.
  - Added: `_fixed_open.csv`, the fixed-mark table on row-events not yet decided at the
    checkpoint (87% of player-and-total row-events, 75% of teammate ones). Same conclusions:
    2024-25 the link 0.6% to 0.7% better than the product raw, 0.4% to 0.5% recalibrated;
    2023-24 0.0% to 0.2% better raw and 0.1% worse recalibrated; two teammates never better.
  - Added: `_corr.csv` columns with misses clipped at 4 sds. The plain "real" correlation is
    decided by a few rows with a range close to a point (misses of 200 sds under the trees);
    clipped, the trees and the GRU agree (0.19 to 0.20 with the game total) and the link is
    0.01 to 0.03 below both. "The link overstates the trees' links" was that artefact.
  - Added: `_state.csv`. Rows sorted by learned minus link, where the link is nearly flat (.20
    to .22): the real correlation of a player's points with his team's runs from .08 to .12 in
    the lowest fifth to .34 to .37 in the highest, in both seasons, both seeds and both
    sources. So the state-dependence is the nets' own and holds out of sample; it does not
    move the scores because the learned joint chance differs from the link's by 0.002 on
    average, a third of what the link adds to the product, and the gain goes with the square.
  - Not built (design changes): a least-squares line per checkpoint for the team forecast (it
    is 0.1% to 1.0% ahead of the trees and 0.4% to 2.0% ahead of the pre-game share in both
    seasons, so "the score so far adds little" stands); joint chances from the bivariate normal
    instead of counts (the counts cost the joint 0.00003 of log loss against the product).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import special
from torch import nn

from nbaprops import chainjoint as cj
from nbaprops import ingamemodel as igm
from nbaprops import possnet as pn
from nbaprops import possseq as ps
from nbaprops.ingame import CHECKPOINT_MINUTES, PERIOD_SECONDS
from nbaprops.torchmodel import pick_device

SEED = 42
CK = list(CHECKPOINT_MINUTES)  # 6, 12, ..., 42
NC = len(CK)
TARGETS = igm.TARGETS  # minutes, pts, reb, ast, fg3m: the five channels of a player
NT = len(TARGETS)
PTS, REB, AST = 1, 2, 3
QUANTILES = igm.QUANTILES
Q_NAMES = igm.Q_NAMES
N_Q = len(QUANTILES)
I10, I50, I90 = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)
FOLDS = {
    "main": {"train": (2021, 2022, 2023, 2024), "held": 2025},
    "dev": {"train": (2021, 2022, 2023), "held": 2024},
    # code test only (with --smoke): the saved GRU has seen 2023's fit games, so its scores
    # mean nothing; it never reads 2023-24 or 2024-25 results
    "smoke": {"train": (2021, 2022), "held": 2023},
}
JOINT_PARTS = ("stop", "calib")  # training games no marginal model fitted on: the joint fold
WORK = "possjoint_work"  # data/tidy_long/possjoint_work/: refits and intermediate tables
DRAWS = 2000
U_CLIP = 1e-4
RHO_MAX = 0.95
PAIRS_IN = [(k, m) for k in range(NT) for m in range(k + 1, NT)]  # within a player: 10 pairs
PLAYER_MARKS = cj.FIXED_PLAYER_MARKS  # 9.5 ... 29.5 (final points)
TOTAL_MARKS = cj.FIXED_TOTAL_MARKS  # 215.5, 225.5, 235.5 (final game total)
MATE_MARKS = (9.5, 14.5, 19.5, 24.5)  # two teammates both over the same mark
METHODS = ("product", "link", "learned")
SERIES = {"pts+reb": (PTS, REB), "pts+reb+ast": (PTS, REB, AST)}
TEAM_MODELS = ("trees", "scaled", "pregame share", "pregame minus so far")
P_CLIP = 1e-3
N_TIER = 3  # bench / rotation / starters by pre-game predicted minutes (simulate.tier_of)
NK = NT * N_TIER  # (channel, tier) cells
TIER_NAMES = ["bench (under 15)", "rotation (15 to 28)", "starters (28 and over)"]
SMOKE = 0  # set by --smoke N: N games a season, outputs tagged _smoke (a test, not a result)


def tag() -> str:
    return "_smoke" if SMOKE else ""


def work_dir(tidy: Path) -> Path:
    d = tidy / WORK
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------
# GRU marginals: the saved possnet seeds for the main fold, a refit on 2021-2023 for dev


def gru_dir(tidy: Path, fold: str, seed: int) -> Path:
    """Where the GRU of a fold lives: the saved possnet weights (read only) for main, a refit
    under a new name for dev."""
    if fold in ("main", "smoke"):
        return pn.model_dir(tidy, f"gru_s{seed}")
    return work_dir(tidy) / f"gru_dev_s{seed}"


def gru_setup(tidy: Path, seasons, device):
    """possnet.setup on the given seasons: the same split (possnet.split_ids, by game, seed
    42), sequences with a pre-game prediction, fit and stop parts, a scaler on the fit
    sequences only."""
    parts = pn.split_ids(tidy)
    loaded = [ps.load_season(tidy, s, mmap=True) for s in seasons]
    fit_pick, stop_pick = [], []
    for s in loaded:
        part = s.index.espn_game_id.astype(str).map(parts)
        has = s.index.has_pregame.to_numpy() == 1
        fit_pick.append(np.nonzero((part == "fit").to_numpy() & has)[0])
        stop_pick.append(np.nonzero((part == "stop").to_numpy() & has)[0])
    norm = pn.make_norm(ps.Scaler(loaded, fit_pick), device)
    picks = [np.concatenate([f, o]) for f, o in zip(fit_pick, stop_pick, strict=True)]
    pool = pn.build_pool(loaded, picks, norm, device)
    n_fit = np.array([len(f) for f in fit_pick])
    n_all = np.array([len(p) for p in picks])
    starts = np.concatenate([[0], np.cumsum(n_all)[:-1]])
    fit_ids = np.concatenate([starts[i] + np.arange(n_fit[i]) for i in range(len(loaded))])
    stop_ids = np.concatenate(
        [starts[i] + n_fit[i] + np.arange(n_all[i] - n_fit[i]) for i in range(len(loaded))]
    )
    t = torch.from_numpy
    return pool, t(fit_ids).to(device), t(stop_ids).to(device), norm


def train_dev_gru(tidy: Path, seed: int, device_name: str = "auto") -> dict:
    """possnet's GRU (model A, its Config) refitted on 2021-2023 only, for the second-season
    check. Written under possjoint_work/gru_dev_s<seed>; the saved possnet models are not
    touched."""
    device = pick_device(device_name)
    cfg = replace(pn.Config(), kind="gru", seed=seed, device=device_name)
    t0 = time.time()
    pool, fit_ids, stop_ids, norm = gru_setup(tidy, FOLDS["dev"]["train"], device)
    print(
        f"dev GRU seed {seed}: fit {len(fit_ids):,} stop {len(stop_ids):,} sequences, "
        f"{len(pool.X):,} steps, setup {time.time() - t0:.0f} s, {device}",
        flush=True,
    )
    model = pn.fit(pool, fit_ids, stop_ids, norm, cfg)
    d = gru_dir(tidy, "dev", seed)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.net.state_dict(), d / "model.pt")
    np.savez(d / "norm.npz", **{k: v.cpu().numpy() for k, v in vars(norm).items()})
    log = {
        "seed": seed,
        "kind": "gru",
        "seasons": list(FOLDS["dev"]["train"]),
        "best_epoch": model.best_epoch,
        "epochs_run": len(model.history),
        "seconds": model.seconds,
        "history": model.history,
        "n_fit": len(fit_ids),
        "n_stop": len(stop_ids),
        "device": str(device),
    }
    (d / "log.json").write_text(json.dumps(log))
    print(
        f"dev GRU seed {seed}: best epoch {model.best_epoch} of {len(model.history)}, "
        f"{model.seconds:.0f} s",
        flush=True,
    )
    return log


def load_gru(d: Path, device):
    log = json.loads((d / "log.json").read_text())
    net = pn.PossNet(replace(pn.Config(), kind=log["kind"])).to(device)
    net.load_state_dict(torch.load(d / "model.pt", map_location=device))
    z = np.load(d / "norm.npz")
    norm = pn.Norm(
        *[torch.tensor(z[k], device=device) for k in ["mean", "std", "smean", "sstd", "rest_std"]]
    )
    return net, norm


def gru_rest_at_checkpoints(tidy: Path, d: Path, keys: pd.DataFrame, device_name="auto"):
    """Rest-of-game quantiles (n, 7, 5, 19) and so far (n, 7, 5) of the GRU in `d` at the
    clock steps of the seven checkpoints, for the player-games `keys` (espn_game_id,
    espn_player_id, season), in that order; nan where a player-game has no sequence.
    Inference only."""
    device = pick_device(device_name)
    net, norm = load_gru(d, device)
    n = len(keys)
    rq = np.full((n, NC, NT, N_Q), np.nan, np.float32)
    so = np.full((n, NC, NT), np.nan, np.float32)
    for season in sorted(keys.season.unique()):
        ss = ps.load_season(tidy, int(season), mmap=True)
        ix = ss.index.assign(pos=np.arange(len(ss.index)))
        ix["espn_game_id"] = ix.espn_game_id.astype(str)
        ix["espn_player_id"] = ix.espn_player_id.astype(str)
        sel = np.flatnonzero(keys.season.to_numpy() == season)
        m = keys.iloc[sel][["espn_game_id", "espn_player_id"]].merge(
            ix[["espn_game_id", "espn_player_id", "pos"]], how="left", validate="one_to_one"
        )
        ok = m.pos.notna().to_numpy()
        pos = m.pos.to_numpy()[ok].astype(int)
        steps = pn.read_steps(ss, CK)[pos]
        if (steps < 0).any():
            raise SystemExit("a player-game has no clock step at a checkpoint")
        pool = pn.build_pool([ss], [pos], norm, device)
        ids = torch.arange(len(pos), device=device)
        rq[sel[ok]] = pn.predict_rest(net, pool, ids, steps, norm)
        so[sel[ok]] = pn.so_far_at(ss, pos, steps)
        del pool
    return rq, so


# ---------------------------------------------------------------------------------------
# Rows: player-games and games of a fold


@dataclass
class Rows:
    """The player-games and games of one fold. Player arrays are (n, 7, ...) by checkpoint;
    game arrays (G, 7, 2) by checkpoint and side (0 home, 1 away)."""

    keys: pd.DataFrame  # one row per player-game: ids, season, team, side, g, joint, held, top5
    games: pd.DataFrame  # one row per game: ids, season, part, home and away score
    so: np.ndarray  # (n, 7, 5) so far, from the checkpoint table
    final: np.ndarray  # (n, 5) finals (minutes = stint total, as ingamemodel)
    state: dict  # (n, 7) arrays: margin, on_floor, min, pf; (n,) started, pred_minutes, pred_pts
    team_so: np.ndarray  # (G, 7, 2) points so far
    team_poss: np.ndarray  # (G, 7, 2) possessions so far
    team_final: np.ndarray  # (G, 2) final points (games.parquet)


def checkpoint_frame(tidy: Path) -> pd.DataFrame:
    """ingamemodel's checkpoint table with its usual and ahead pre-game columns, seasons to
    2025 (the read filters), and the game split of possnet / ingamemodel (seed 42)."""
    d = igm.add_pregame(igm.add_usual(igm.load_checkpoints(tidy)), tidy, False)
    games = d[d.season <= igm.TRAIN_THROUGH].espn_game_id.unique()
    return d.assign(part=d.espn_game_id.map(igm.split_games(games)))


def team_score_frame(tidy: Path, seasons) -> pd.DataFrame:
    """Points so far by game, team and checkpoint from the checkpoint table (every player
    row, not only the scored ones)."""
    ck = pd.read_parquet(
        tidy / "ingame_checkpoints.parquet",
        columns=[
            "espn_game_id",
            "team",
            "home",
            "season",
            "season_type",
            "checkpoint",
            "team_score",
        ],
        filters=[("season", "<=", igm.MAX_SEASON)],
    )
    ck = ck[ck.season.isin(seasons) & ck.season_type.isin(igm.SEASON_TYPES)]
    ck = ck[~ck.espn_game_id.isin(igm.BAD_GAMES)]
    return ck.drop_duplicates(["espn_game_id", "team", "checkpoint"])


def possessions_so_far(tidy: Path, game_ids: list[str]) -> pd.DataFrame:
    """Possessions ended by each checkpoint clock (ingame's period rule) by game and side."""
    p = pd.read_parquet(
        tidy / "possessions.parquet",
        columns=["espn_game_id", "season", "period", "end_seconds", "offense_home"],
        filters=[("season", "<=", igm.MAX_SEASON)],
    )
    p = p[p.espn_game_id.isin(set(game_ids))]
    out = []
    for c in CK:
        cut = c * 60.0
        m = (p.end_seconds <= cut) & (p.period <= int(np.ceil(cut / PERIOD_SECONDS)))
        n = p[m].groupby(["espn_game_id", "offense_home"]).size().rename("poss").reset_index()
        out.append(n.assign(checkpoint=c))
    return pd.concat(out, ignore_index=True)


def build_rows(tidy: Path, fold: str, d: pd.DataFrame | None = None) -> Rows:
    """Player-games of the joint fold (stop and calib games of the training seasons) and of
    the held season, with a pre-game prediction and a usual (ingamemodel's validation rule),
    seven checkpoints each; and every game of the training and held seasons (the team model
    is fitted on the fit games)."""
    f = FOLDS[fold]
    seasons = (*f["train"], f["held"])
    d = checkpoint_frame(tidy) if d is None else d
    d = d[d.season.isin(seasons)]
    g = pd.read_parquet(
        tidy / "games.parquet",
        columns=[
            "espn_game_id",
            "season",
            "season_type",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
        ],
        filters=[("season", "<=", igm.MAX_SEASON)],
    )
    g = g[g.season.isin(seasons) & g.espn_game_id.isin(set(d.espn_game_id))]
    ts = team_score_frame(tidy, seasons)
    full = ts.groupby("espn_game_id").size()
    g = g[g.espn_game_id.isin(full[full == 2 * NC].index)].sort_values("espn_game_id")
    g = g.reset_index(drop=True)
    g["part"] = np.where(
        g.season == f["held"],
        "held",
        g.espn_game_id.map(d.drop_duplicates("espn_game_id").set_index("espn_game_id").part),
    )
    gi = pd.Index(g.espn_game_id)
    team_so = np.zeros((len(g), NC, 2))
    hs = ts.assign(
        gpos=gi.get_indexer(ts.espn_game_id),
        c=ts.checkpoint.map(CK.index),
        side=np.where(ts.home, 0, 1),
    )
    hs = hs[hs.gpos >= 0]
    team_so[hs.gpos, hs.c, hs.side] = hs.team_score
    team_final = g[["home_score", "away_score"]].to_numpy(float)
    po = possessions_so_far(tidy, list(g.espn_game_id))
    po = po.assign(
        gpos=gi.get_indexer(po.espn_game_id),
        c=po.checkpoint.map(CK.index),
        side=np.where(po.offense_home, 0, 1),
    )
    po = po[po.gpos >= 0]
    team_poss = np.zeros((len(g), NC, 2))
    team_poss[po.gpos, po.c, po.side] = po.poss
    # player-games
    keep = d.pred_minutes.notna() & d.usual_minutes.notna() & d.espn_game_id.isin(set(gi))
    joint = d.season.isin(f["train"]) & d.part.isin(JOINT_PARTS)
    held = d.season == f["held"]
    p = d[keep & (joint | held)].sort_values(["espn_game_id", "espn_player_id", "checkpoint"])
    n7 = p.groupby(["espn_game_id", "espn_player_id"]).checkpoint.transform("size")
    p = p[n7 == NC].reset_index(drop=True)
    first = p[p.checkpoint == CK[0]].reset_index(drop=True)
    n = len(first)

    def by_ck(col):
        return p[col].to_numpy(float).reshape(n, NC)

    so = np.stack([by_ck(igm.so_far_name(t)) for t in TARGETS], axis=-1)
    final = np.stack([first[igm.final_name(t)].to_numpy(float) for t in TARGETS], axis=-1)
    keys = first[["espn_game_id", "espn_player_id", "season", "team"]].copy()
    keys["g"] = gi.get_indexer(keys.espn_game_id)
    keys["side"] = np.where(keys.team.to_numpy() == g.home_team.to_numpy()[keys.g], 0, 1)

    keys["held"] = (keys.season == f["held"]).to_numpy()
    keys["pred_minutes"] = first.pred_minutes.to_numpy(float)
    keys["tier"] = tier_of(keys.pred_minutes.to_numpy())
    keys = keys.sort_values(
        ["g", "side", "pred_minutes", "espn_player_id"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    order = keys.index.to_numpy()
    keys = keys.reset_index(drop=True)
    keys["top5"] = keys.groupby(["g", "side"]).cumcount().to_numpy() < cj.TOP
    state = {c: by_ck(c)[order] for c in ("margin", "on_floor", "min", "pf")}
    state["started"] = first.started.to_numpy(float)[order]
    state["pred_pts"] = first.pred_pts.to_numpy(float)[order]
    return Rows(keys, g, so[order], final[order], state, team_so, team_poss, team_final)


# ---------------------------------------------------------------------------------------
# Checkpoint trees as a second set of marginals (ingamemodel's boosted trees, refitted)


def ck_trees(d: pd.DataFrame, train_seasons, keys: pd.DataFrame) -> np.ndarray:
    """ingamemodel's boosted trees and ranges, fitted exactly as run_models fits them but on
    `train_seasons` only (fit games, trees counted on stop games, ranges from calib games).
    Returns rest quantiles (n, 7, 5, 19) for the player-games `keys`."""
    t = d[d.season.isin(train_seasons)]
    has_pre, has_usual = t.pred_minutes.notna(), t.usual_minutes.notna()
    calib = t[(t.part == "calib") & has_pre & has_usual]
    fit, stop = t[(t.part == "fit") & has_pre], t[(t.part == "stop") & has_pre]
    want = d.merge(
        keys[["espn_game_id", "espn_player_id"]].assign(r=np.arange(len(keys))),
        on=["espn_game_id", "espn_player_id"],
    )
    x_fit = igm.make_features(fit).to_numpy(np.float32)
    x_stop = igm.make_features(stop).to_numpy(np.float32)
    x_cal = igm.make_features(calib).to_numpy(np.float32)
    x_want = igm.make_features(want).to_numpy(np.float32)
    out = np.full((len(keys), NC, NT, N_Q), np.nan, np.float32)
    r, c = want.r.to_numpy(), want.checkpoint.map(CK.index).to_numpy()
    for j, target in enumerate(TARGETS):
        t0 = time.time()
        model = igm.fit_trees(
            x_fit,
            fit[igm.rest_name(target)].to_numpy(float),
            x_stop,
            stop[igm.rest_name(target)].to_numpy(float),
        )
        ranges = igm.fit_ranges(
            calib.checkpoint.to_numpy(),
            igm.predict_trees(model, x_cal),
            calib[igm.rest_name(target)].to_numpy(float),
        )
        rq = igm.apply_ranges(ranges, want.checkpoint.to_numpy(), igm.predict_trees(model, x_want))
        out[r, c, j] = rq
        print(f"  trees {target}: {model.n_iter_} trees, {time.time() - t0:.0f} s", flush=True)
    return out


# ---------------------------------------------------------------------------------------
# K1: the team rest-of-game forecast


TEAM_FEATURES = [
    "checkpoint",
    "so_own",
    "so_opp",
    "margin",
    "abs_margin",
    "poss_own",
    "poss_opp",
    "ppp_own",
    "ppp_opp",
    "pre_own",
    "pre_opp",
    "pre_own_left",
    "pre_opp_left",
    "pp240_own",
    "pp240_opp",
    "reg_own",
    "reg_opp",
    "home",
    "playoff",
]


def team_pregame(tidy: Path, fold: str, games: pd.DataFrame) -> pd.DataFrame:
    """Pre-game team points without a line, as nbaprops.gamesim's team forecast: least
    squares of a team's points on chainteams' plain regression and the players' predicted
    points per 240 predicted minutes (walkforward_ahead.parquet rows, the players who
    appeared), fitted on the training seasons. For games the regression does not cover
    (playoffs, games short of four periods) a fit on the players per 240 alone. Returns per
    game and side: reg, pp240, pre (nan reg kept for the trees)."""
    from nbaprops import gamesim as gs

    f = FOLDS[fold]
    wf = pd.read_parquet(
        tidy / "walkforward_ahead.parquet", filters=[("season", "<=", igm.MAX_SEASON)]
    )
    wf = wf[wf.season <= f["held"]].copy()
    wf["espn_game_id"] = wf.espn_game_id.astype(str)
    reg_games, t = gs.team_inputs(tidy, wf, tuple(f["train"]), f["held"])
    t = t.assign(espn_game_id=reg_games.espn_game_id.to_numpy()[t.g])
    pp = wf.groupby(["espn_game_id", "team"]).agg(p=("pred_pts", "sum"), m=("pred_minutes", "sum"))
    pp = (pp.p * 240.0 / pp.m.clip(lower=1.0)).rename("pp240").reset_index()
    out = []
    for side, col in ((0, "home_team"), (1, "away_team")):
        x = games[["espn_game_id", col]].rename(columns={col: "team"}).assign(side=side)
        x = x.merge(pp, on=["espn_game_id", "team"], how="left")
        x = x.merge(t[["espn_game_id", "side", "reg"]], on=["espn_game_id", "side"], how="left")
        out.append(x)
    x = pd.concat(out, ignore_index=True)
    x["score"] = np.where(
        x.side == 0,
        x.espn_game_id.map(games.set_index("espn_game_id").home_score),
        x.espn_game_id.map(games.set_index("espn_game_id").away_score),
    )
    x["season"] = x.espn_game_id.map(games.set_index("espn_game_id").season)
    tr = x.season.isin(f["train"]) & x.pp240.notna()
    both = tr & x.reg.notna()
    a = np.linalg.lstsq(
        np.column_stack([np.ones(both.sum()), x.reg[both], x.pp240[both]]),
        x.score[both].to_numpy(float),
        rcond=None,
    )[0]
    b = np.linalg.lstsq(
        np.column_stack([np.ones(tr.sum()), x.pp240[tr]]), x.score[tr].to_numpy(float), rcond=None
    )[0]
    pre_b = b[0] + b[1] * x.pp240
    pre_a = a[0] + a[1] * x.reg + a[2] * x.pp240
    lg = float(x.score[tr].mean())
    x["pre"] = np.where(
        x.reg.notna() & x.pp240.notna(), pre_a, np.where(x.pp240.notna(), pre_b, lg)
    )
    return x


def team_frame(rows: Rows, pre: pd.DataFrame) -> pd.DataFrame:
    """One row per game, checkpoint and side: the state at the checkpoint and the rest of the
    game's points (final minus so far, clipped at 0)."""
    g = rows.games
    G = len(g)
    pre_m = np.full((G, 2), np.nan)
    gi = pd.Index(g.espn_game_id)
    for col, name in (("pre", "pre"), ("pp240", "pp240"), ("reg", "reg")):
        a = np.full((G, 2), np.nan)
        a[gi.get_indexer(pre.espn_game_id), pre.side.to_numpy()] = pre[col].to_numpy(float)
        if name == "pre":
            pre_m = a
        elif name == "pp240":
            pp = a
        else:
            reg = a
    out = []
    for ci, c in enumerate(CK):
        left = (48.0 - c) / 48.0
        for side in (0, 1):
            o = 1 - side
            so_own, so_opp = rows.team_so[:, ci, side], rows.team_so[:, ci, o]
            po_own, po_opp = rows.team_poss[:, ci, side], rows.team_poss[:, ci, o]
            out.append(
                pd.DataFrame(
                    {
                        "g": np.arange(G),
                        "ci": ci,
                        "side": side,
                        "checkpoint": float(c),
                        "so_own": so_own,
                        "so_opp": so_opp,
                        "margin": so_own - so_opp,
                        "abs_margin": np.abs(so_own - so_opp),
                        "poss_own": po_own,
                        "poss_opp": po_opp,
                        "ppp_own": so_own / np.maximum(po_own, 1),
                        "ppp_opp": so_opp / np.maximum(po_opp, 1),
                        "pre_own": pre_m[:, side],
                        "pre_opp": pre_m[:, o],
                        "pre_own_left": pre_m[:, side] * left,
                        "pre_opp_left": pre_m[:, o] * left,
                        "pp240_own": pp[:, side],
                        "pp240_opp": pp[:, o],
                        "reg_own": reg[:, side],
                        "reg_opp": reg[:, o],
                        "home": float(side == 0),
                        "playoff": (g.season_type.to_numpy() == 3).astype(float),
                        "rest": np.clip(rows.team_final[:, side] - so_own, 0.0, None),
                        "part": g.part.to_numpy(),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def team_middles(tf: pd.DataFrame, model) -> dict:
    """Middle of the rest of the game's points for each team model (trees and yardsticks)."""
    c = tf.checkpoint.to_numpy(float)
    so = tf.so_own.to_numpy(float)
    pre = tf.pre_own.to_numpy(float)
    return {
        "trees": igm.predict_trees(model, tf[TEAM_FEATURES].to_numpy(np.float32)),
        "scaled": so * (48.0 - c) / c,
        "pregame share": pre * (48.0 - c) / 48.0,
        "pregame minus so far": np.clip(pre - so, 0.0, None),
    }


def fit_team(tf: pd.DataFrame, train_seasons, games: pd.DataFrame):
    """Team trees (ingamemodel's recipe: poisson boosted trees, rest of the game as target,
    trees counted on the stop games) on the fit games of the training seasons; each team
    model's ranges from the calib games' misses per checkpoint and fifth of the middle.
    Returns (model, {name: ranges})."""
    season = games.season.to_numpy()[tf.g.to_numpy()]
    tr = np.isin(season, train_seasons)
    fit = tf[tr & (tf.part == "fit").to_numpy()]
    stop = tf[tr & (tf.part == "stop").to_numpy()]
    cal = tf[tr & (tf.part == "calib").to_numpy()]
    model = igm.fit_trees(
        fit[TEAM_FEATURES].to_numpy(np.float32),
        fit.rest.to_numpy(float),
        stop[TEAM_FEATURES].to_numpy(np.float32),
        stop.rest.to_numpy(float),
    )
    mids = team_middles(cal, model)
    ranges = {
        k: igm.fit_ranges(cal.checkpoint.to_numpy(), v, cal.rest.to_numpy(float))
        for k, v in mids.items()
    }
    return model, ranges


def team_quantiles(tf: pd.DataFrame, model, ranges) -> dict:
    """{team model: (mid (rows,), rest quantiles (rows, 19))} for the rows of tf."""
    mids = team_middles(tf, model)
    return {
        k: (v, igm.apply_ranges(ranges[k], tf.checkpoint.to_numpy(), v)) for k, v in mids.items()
    }


def to_game_array(tf: pd.DataFrame, values: np.ndarray, G: int) -> np.ndarray:
    """Rows of tf (g, ci, side) into (G, 7, 2, ...)."""
    out = np.full((G, NC, 2, *values.shape[1:]), np.nan, np.float32)
    out[tf.g.to_numpy(), tf.ci.to_numpy(), tf.side.to_numpy()] = values
    return out


# ---------------------------------------------------------------------------------------
# Normal scores and the link baseline (K2)


def pit(q: np.ndarray, y: np.ndarray, integer: bool, rng: np.random.Generator) -> np.ndarray:
    """Normal score of results y under rest quantiles q (rows, 19), read as
    chainjoint.quantile_draws reads them; counts randomised over [y - 0.5, y + 0.5]."""
    if integer:
        below = np.where(y <= 0, 0.0, igm.cdf_at(q, y - 0.5))
        above = igm.cdf_at(q, y + 0.5)
        u = below + rng.random(len(y)) * (above - below)
    else:
        u = igm.cdf_at(q, y)
    return special.ndtri(np.clip(u, U_CLIP, 1 - U_CLIP))


def normal_scores(rq: np.ndarray, so: np.ndarray, final: np.ndarray, seed: int) -> np.ndarray:
    """(n, 7, 5) normal scores of each player-game's real rest of game under its rest
    quantiles rq (n, 7, 5, 19); so (n, 7, 5) and final (n, 5)."""
    rng = np.random.default_rng([seed, 11])
    n = len(rq)
    z = np.zeros((n, NC, NT))
    for ci in range(NC):
        for j in range(NT):
            y = final[:, j] - so[:, ci, j]
            z[:, ci, j] = pit(rq[:, ci, j].astype(float), y, j > 0, rng)
    return z


def team_normal_scores(tq: np.ndarray, rest: np.ndarray, seed: int) -> np.ndarray:
    """(G, 7, 2) normal scores of the teams' real rest-of-game points; tq (G, 7, 2, 19)."""
    rng = np.random.default_rng([seed, 12])
    G = len(tq)
    q = tq.reshape(-1, N_Q).astype(float)
    return pit(q, rest.reshape(-1), True, rng).reshape(G, NC, 2)


@dataclass
class Links:
    """Correlations of normal scores fitted per checkpoint on the joint fold, as
    nbaprops.gamesim's G: cells are (channel, tier), index channel * 3 + tier, tiers bench /
    rotation / starters by the pre-game predicted minutes (simulate.tier_of). The two teams;
    a player's cell with his own team's and with the opponents' points; within a player (by
    tier); two players' cells as teammates and as opponents. Unit diagonal within a player."""

    tt: np.ndarray  # (7,)
    own: np.ndarray  # (7, 15)
    opp: np.ndarray  # (7, 15)
    within: np.ndarray  # (7, 3, 5, 5)
    mate: np.ndarray  # (7, 15, 15)
    oppo: np.ndarray  # (7, 15, 15)

    @classmethod
    def zero(cls) -> Links:
        eye = np.broadcast_to(np.eye(NT), (NC, N_TIER, NT, NT)).copy()
        z = np.zeros
        return cls(z(NC), z((NC, NK)), z((NC, NK)), eye, z((NC, NK, NK)), z((NC, NK, NK)))

    def table(self) -> pd.DataFrame:
        out = []
        for ci, c in enumerate(CK):
            out.append({"checkpoint": c, "kind": "team with team", "a": "points", "tier a": "",
                        "b": "points", "tier b": "", "rho": self.tt[ci]})  # fmt: skip
            for k, t in enumerate(TARGETS):
                for ti, tn in enumerate(TIER_NAMES):
                    cell = k * N_TIER + ti
                    for kind, v in (("player with own team", self.own[ci, cell]),
                                    ("player with opponents", self.opp[ci, cell])):  # fmt: skip
                        out.append({"checkpoint": c, "kind": kind, "a": t, "tier a": tn,
                                    "b": "team points", "tier b": "", "rho": v})  # fmt: skip
                    for m, u in enumerate(TARGETS):
                        if m > k:
                            out.append({"checkpoint": c, "kind": "within a player", "a": t,
                                        "tier a": tn, "b": u, "tier b": tn,
                                        "rho": self.within[ci, ti, k, m]})  # fmt: skip
                        for tj, tm in enumerate(TIER_NAMES):
                            cb = m * N_TIER + tj
                            if cb < cell:
                                continue
                            for kind, tab in (("teammates", self.mate), ("opponents", self.oppo)):
                                rec = {"checkpoint": c, "kind": kind, "a": t, "tier a": tn}
                                rec.update({"b": u, "tier b": tm, "rho": tab[ci, cell, cb]})
                                out.append(rec)
        return pd.DataFrame(out)


def standardise(z: np.ndarray, axis=0) -> np.ndarray:
    return (z - z.mean(axis=axis, keepdims=True)) / z.std(axis=axis, keepdims=True)


def standardise_by_tier(z: np.ndarray, tier: np.ndarray) -> np.ndarray:
    """Each (checkpoint, channel, tier) cell to mean 0, sd 1, as gamesim.fit_links."""
    zs = np.zeros_like(z)
    for t in range(N_TIER):
        m = tier == t
        if m.any():
            zs[m] = standardise(z[m])
    return zs


def tier_of(pred_minutes: np.ndarray) -> np.ndarray:
    """bench (under 15) / rotation (15 to 28) / starters (28 and over): simulate.tier_of."""
    return np.searchsorted(np.array([15.0, 28.0]), pred_minutes, side="right")


def game_pairs(g: np.ndarray, side: np.ndarray):
    """(i, j, same side) for every pair i < j of rows in the same game (rows sorted by g)."""
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    ii, jj = [], []
    for s, e in zip(starts, ends, strict=True):
        a, b = np.triu_indices(e - s, 1)
        ii.append(a + s)
        jj.append(b + s)
    i, j = np.concatenate(ii), np.concatenate(jj)
    return i, j, side[i] == side[j]


def fit_links(z: np.ndarray, tz: np.ndarray, keys: pd.DataFrame) -> Links:
    """Pooled correlations on the joint-fold rows: z (n, 7, 5) players, tz (G, 7, 2) teams
    (games of those rows), keys with g, side and tier. As gamesim.fit_links: each player
    score is standardised within its (checkpoint, channel, tier) cell, each team score per
    checkpoint; pairs count both orders, so the tables are symmetric."""
    lk = Links.zero()
    g, side, tier = keys.g.to_numpy(), keys.side.to_numpy(), keys.tier.to_numpy()
    zs = standardise_by_tier(z, tier)
    used = np.unique(g)
    ts = np.full_like(tz, np.nan)
    ts[used] = (tz[used] - tz[used].mean(axis=(0, 2), keepdims=True)) / tz[used].std(
        axis=(0, 2), keepdims=True
    )
    cell = np.arange(NT)[None, :] * N_TIER + tier[:, None]  # (n, 5)
    cnt = np.bincount(cell.ravel(), minlength=NK)
    i, j, same = game_pairs(g, side)
    for ci in range(NC):
        lk.tt[ci] = np.corrcoef(ts[used, ci, 0], ts[used, ci, 1])[0, 1]
        for w, sd in ((lk.own, side), (lk.opp, 1 - side)):
            t_ = ts[g, ci, sd]
            w[ci] = np.bincount(cell.ravel(), (zs[:, ci] * t_[:, None]).ravel(), NK) / np.maximum(
                cnt, 1)  # fmt: skip
        for t in range(N_TIER):
            m = tier == t
            wt = np.einsum("nk,nm->km", zs[m, ci], zs[m, ci]) / max(m.sum(), 1)
            np.fill_diagonal(wt, 1.0)
            lk.within[ci, t] = wt
        for sel, tab in ((same, lk.mate), (~same, lk.oppo)):
            a, b = i[sel], j[sel]
            acc, c = np.zeros(NK * NK), np.zeros(NK * NK)
            for p, q in ((a, b), (b, a)):
                for k in range(NT):
                    for m in range(NT):
                        idx = cell[p, k] * NK + cell[q, m]
                        acc += np.bincount(idx, zs[p, ci, k] * zs[q, ci, m], NK * NK)
                        c += np.bincount(idx, None, NK * NK)
            tab[ci] = (acc / np.maximum(c, 1)).reshape(NK, NK)
    return lk


def game_matrix(
    lk: Links, ci: int, side: np.ndarray, tier: np.ndarray, over: dict | None = None
) -> np.ndarray:
    """Correlation matrix of one game at checkpoint ci over [home points, away points, then
    five channels per player], the players' tiers given. `over` (learned joint) replaces
    entries row by row: tt (scalar), own and opp (n, 5), within (n, 5, 5), mate (n, n, 5) for
    same-channel teammates; everything else stays the link's."""
    n = len(side)
    d = 2 + NT * n
    s = np.zeros((d, d))
    tt = lk.tt[ci] if over is None else over["tt"]
    s[0, 0] = s[1, 1] = 1.0
    s[0, 1] = s[1, 0] = tt
    ch = np.tile(np.arange(NT), n)
    pl = np.repeat(np.arange(n), NT)
    cell = ch * N_TIER + tier[pl]
    sd = side[pl]
    same = sd[:, None] == sd[None, :]
    block = np.where(
        same, lk.mate[ci][cell[:, None], cell[None, :]], lk.oppo[ci][cell[:, None], cell[None, :]]
    )
    if over is not None:
        mm = over["mate"][pl[:, None], pl[None, :], ch[:, None]]  # same channel only
        block = np.where(same & (ch[:, None] == ch[None, :]), mm, block)
        wb = over["within"][pl[:, None], ch[:, None], ch[None, :]]
    else:
        wb = lk.within[ci][tier[pl][:, None], ch[:, None], ch[None, :]]
    block = np.where(pl[:, None] == pl[None, :], wb, block)
    np.fill_diagonal(block, 1.0)
    s[2:, 2:] = block
    own = lk.own[ci][cell] if over is None else over["own"][pl, ch]
    opp = lk.opp[ci][cell] if over is None else over["opp"][pl, ch]
    s[0, 2:] = s[2:, 0] = np.where(sd == 0, own, opp)
    s[1, 2:] = s[2:, 1] = np.where(sd == 1, own, opp)
    return s


def nearest_corr(s: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, float]:
    """s if positive definite, else its eigenvalues clipped at floor and the diagonal put back
    to 1 (as nbaprops.gamesim.nearest_corr). Returns the matrix and the largest change."""
    w, v = np.linalg.eigh(s)
    if w.min() >= floor:
        return s, 0.0
    a = v @ np.diag(np.clip(w, floor, None)) @ v.T
    dd = np.sqrt(np.diag(a))
    a = a / np.outer(dd, dd)
    return a, float(np.abs(a - s).max())


# ---------------------------------------------------------------------------------------
# K3: the learned joint (correlations that depend on the state)


def player_features(rows: Rows, rq: np.ndarray, tq: np.ndarray) -> np.ndarray:
    """(n, 7, F) state of each player-game at each checkpoint, raw (standardised later)."""
    st, n = rows.state, len(rows.keys)
    c = np.broadcast_to(np.array(CK, float), (n, NC))
    g, side = rows.keys.g.to_numpy(), rows.keys.side.to_numpy()
    med = rq[..., I50]
    wid = rq[..., I90] - rq[..., I10]
    t_own = tq[g, :, side, I50]
    t_opp = tq[g, :, 1 - side, I50]
    cols = [
        (48.0 - c) / 48.0,
        st["margin"],
        np.abs(st["margin"]),
        st["on_floor"],
        st["min"] / c,
        np.broadcast_to(st["started"][:, None], (n, NC)),
        st["pf"],
        np.broadcast_to(rows.keys.pred_minutes.to_numpy()[:, None], (n, NC)),
        np.broadcast_to(st["pred_pts"][:, None], (n, NC)),
        rows.so[..., 0],
        rows.so[..., 1],
        *[med[..., j] for j in range(NT)],
        *[wid[..., j] for j in range(NT)],
        t_own,
        t_opp,
    ]
    return np.stack(cols, axis=-1).astype(np.float32)


def team_features(rows: Rows, tq: np.ndarray) -> np.ndarray:
    """(G, 7, 2, F) state of each team at each checkpoint, raw, from that side."""
    G = len(rows.games)
    c = np.broadcast_to(np.array(CK, float)[None, :, None], (G, NC, 2))
    so = rows.team_so
    marg = so - so[:, :, ::-1]
    med, wid = tq[..., I50], tq[..., I90] - tq[..., I10]
    home = np.broadcast_to(np.array([1.0, 0.0])[None, None, :], (G, NC, 2))
    cols = [(48.0 - c) / 48.0, marg, np.abs(marg), med, med[:, :, ::-1], wid, wid[:, :, ::-1], home]
    return np.stack(cols, axis=-1).astype(np.float32)


class Scale:
    def __init__(self, x: np.ndarray) -> None:
        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        self.m = np.nanmean(flat, axis=0)
        s = np.nanstd(flat, axis=0)
        self.s = np.where(s > 1e-9, s, 1.0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num(np.clip((x - self.m) / self.s, -8, 8)).astype(np.float32)


class RhoNet(nn.Module):
    """A shift of the Fisher z of a correlation from the state; its last layer starts at 0,
    so the learned joint starts as the link baseline exactly."""

    def __init__(self, width: int, hidden: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x)).squeeze(-1)


def bvn_nll(rho: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Negative log likelihood of standard bivariate normal pairs (a, b) with correlation rho
    (the constant left out)."""
    q = 1.0 - rho * rho
    return (
        0.5 * torch.log(q) + (a * a + b * b - 2.0 * rho * a * b) / (2.0 * q) - 0.5 * (a * a + b * b)
    )


@dataclass
class RelData:
    """Training pairs of one relation: features (or two feature blocks for a symmetric
    pair), base Fisher z (the link's), the two normal scores, and the game of each pair."""

    x: np.ndarray
    x2: np.ndarray | None
    base: np.ndarray
    a: np.ndarray
    b: np.ndarray
    game: np.ndarray


def rho_of(net: RhoNet, d: RelData, idx=None, size: int = 65536) -> np.ndarray:
    idx = np.arange(len(d.base)) if idx is None else idx
    out = []
    net.eval()
    with torch.no_grad():
        for lo in range(0, len(idx), size):
            k = idx[lo : lo + size]
            z = torch.from_numpy(d.base[k]) + net(torch.from_numpy(d.x[k]))
            if d.x2 is not None:
                z = 0.5 * (z + torch.from_numpy(d.base[k]) + net(torch.from_numpy(d.x2[k])))
            out.append(torch.tanh(z).clamp(-RHO_MAX, RHO_MAX).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def fit_rel(
    d: RelData,
    seed: int,
    log: dict,
    name: str,
    max_epochs: int = 30,
    patience: int = 3,
    batch: int = 8192,
) -> RhoNet:
    """Fit a RhoNet on the pairs of one relation: 80% of the joint-fold games to fit, 20% to
    stop (by game, seeded), AdamW lr 1e-3, weight decay 1e-4, best stop-loss weights kept.
    Logged: stop loss of the link (epoch 0) and of the best epoch."""
    torch.manual_seed(seed)
    games = np.unique(d.game)
    rng = np.random.default_rng([seed, 21])
    stop_g = set(rng.choice(games, size=max(1, len(games) // 5), replace=False).tolist())
    is_stop = np.array([g in stop_g for g in d.game])
    tr, va = np.flatnonzero(~is_stop), np.flatnonzero(is_stop)
    net = RhoNet(d.x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    tens = {k: torch.from_numpy(getattr(d, k)) for k in ("x", "base", "a", "b")}
    x2 = torch.from_numpy(d.x2) if d.x2 is not None else None

    def loss_on(idx, train: bool):
        k = torch.from_numpy(idx)
        z = tens["base"][k] + net(tens["x"][k])
        if x2 is not None:
            z = 0.5 * (z + tens["base"][k] + net(x2[k]))
        r = torch.tanh(z).clamp(-RHO_MAX, RHO_MAX)
        return bvn_nll(r, tens["a"][k], tens["b"][k]).mean()

    def stop_loss() -> float:
        net.eval()
        with torch.no_grad():
            tot = 0.0
            for lo in range(0, len(va), 65536):
                k = va[lo : lo + 65536]
                tot += float(loss_on(k, False)) * len(k)
        return tot / max(len(va), 1)

    base_loss = stop_loss()
    best, best_state, best_epoch, hist = base_loss, None, 0, []
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = tr[torch.randperm(len(tr), generator=gen).numpy()]
        for lo in range(0, len(order), batch):
            loss = loss_on(order[lo : lo + batch], True)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = stop_loss()
        hist.append(round(v, 6))
        if v < best - 1e-7:
            best, best_epoch = v, epoch
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    else:  # nothing beat the link on the stop games: the link itself
        nn.init.zeros_(net.out.weight)
        nn.init.zeros_(net.out.bias)
    log[name] = {
        "pairs": len(d.base),
        "fit pairs": len(tr),
        "stop pairs": len(va),
        "stop loss, link": base_loss,
        "stop loss, learned": best,
        "gain per pair": base_loss - best,
        "best epoch": best_epoch,
        "history": hist,
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  {name}: {len(d.base):,} pairs, stop loss link {base_loss:.6f} learned {best:.6f}"
        f" (epoch {best_epoch}), {time.time() - t0:.0f} s",
        flush=True,
    )
    return net


def atanh(r) -> np.ndarray:
    return np.arctanh(np.clip(np.asarray(r, float), -RHO_MAX, RHO_MAX)).astype(np.float32)


def onehot(k: np.ndarray, n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float32)[k]


def rel_player_team(xp, xt, z, tz, keys, lk: Links, sel) -> RelData:
    """Player channel with his own team's (flag 1) or the opponents' (0) points."""
    g, side = keys.g.to_numpy()[sel], keys.side.to_numpy()[sel]
    tier = keys.tier.to_numpy()[sel]
    xs, bs, aa, bb, gg = [], [], [], [], []
    for ci in range(NC):
        for own in (1, 0):
            ts = side if own else 1 - side
            tfe = xt[g, ci, ts]
            for k in range(NT):
                xs.append(
                    np.hstack(
                        [
                            xp[sel, ci],
                            onehot(np.full(len(g), k), NT),
                            np.full((len(g), 1), own, np.float32),
                            tfe,
                        ]
                    )
                )
                bs.append(atanh((lk.own if own else lk.opp)[ci, k * N_TIER + tier]))
                aa.append(z[sel, ci, k])
                bb.append(tz[g, ci, ts])
                gg.append(g)
    return RelData(
        np.vstack(xs),
        None,
        np.concatenate(bs),
        *(np.concatenate(v).astype(np.float32) for v in (aa, bb)),
        np.concatenate(gg),
    )


def rel_within(xp, z, keys, lk: Links, sel) -> RelData:
    g = keys.g.to_numpy()[sel]
    tier = keys.tier.to_numpy()[sel]
    xs, bs, aa, bb, gg = [], [], [], [], []
    for ci in range(NC):
        for p, (k, m) in enumerate(PAIRS_IN):
            xs.append(np.hstack([xp[sel, ci], onehot(np.full(len(g), p), len(PAIRS_IN))]))
            bs.append(atanh(lk.within[ci, tier, k, m]))
            aa.append(z[sel, ci, k])
            bb.append(z[sel, ci, m])
            gg.append(g)
    return RelData(
        np.vstack(xs),
        None,
        np.concatenate(bs),
        *(np.concatenate(v).astype(np.float32) for v in (aa, bb)),
        np.concatenate(gg),
    )


def rel_mates(xp, z, keys, lk: Links, sel) -> RelData:
    """Two teammates, the same channel (both orders of the pair averaged: symmetric)."""
    rows = np.flatnonzero(sel)
    i, j, same = game_pairs(keys.g.to_numpy()[rows], keys.side.to_numpy()[rows])
    i, j = rows[i[same]], rows[j[same]]
    g = keys.g.to_numpy()[i]
    ti, tj = keys.tier.to_numpy()[i], keys.tier.to_numpy()[j]
    xs, x2s, bs, aa, bb, gg = [], [], [], [], [], []
    for ci in range(NC):
        for k in range(NT):
            oh = onehot(np.full(len(i), k), NT)
            xs.append(np.hstack([xp[i, ci], xp[j, ci], oh]))
            x2s.append(np.hstack([xp[j, ci], xp[i, ci], oh]))
            bs.append(atanh(lk.mate[ci, k * N_TIER + ti, k * N_TIER + tj]))
            aa.append(z[i, ci, k])
            bb.append(z[j, ci, k])
            gg.append(g)
    return RelData(
        np.vstack(xs),
        np.vstack(x2s),
        np.concatenate(bs),
        *(np.concatenate(v).astype(np.float32) for v in (aa, bb)),
        np.concatenate(gg),
    )


def rel_teams(xt, tz, games_used, lk: Links) -> RelData:
    xs, bs, aa, bb, gg = [], [], [], [], []
    g = games_used
    for ci in range(NC):
        xs.append(np.hstack([xt[g, ci, 0], xt[g, ci, 1]]))
        bs.append(np.full(len(g), atanh(lk.tt[ci])))
        aa.append(tz[g, ci, 0])
        bb.append(tz[g, ci, 1])
        gg.append(g)
    return RelData(
        np.vstack(xs),
        None,
        np.concatenate(bs),
        *(np.concatenate(v).astype(np.float32) for v in (aa, bb)),
        np.concatenate(gg),
    )


@dataclass
class Learned:
    pt: RhoNet
    within: RhoNet
    mate: RhoNet
    tt: RhoNet
    log: dict


def fit_learned(xp, xt, z, tz, keys, lk: Links, seed: int) -> Learned:
    """The four relation nets on the joint-fold rows (keys.held False). The players' and
    teams' normal scores are standardised as for the link (per cell and tier)."""
    torch.set_num_threads(8)
    sel = ~keys.held.to_numpy()
    zs = np.zeros_like(z)
    zs[sel] = standardise_by_tier(z[sel], keys.tier.to_numpy()[sel])
    used = np.unique(keys.g.to_numpy()[sel])
    ts = np.full_like(tz, np.nan)
    ts[used] = (tz[used] - tz[used].mean(axis=(0, 2), keepdims=True)) / tz[used].std(
        axis=(0, 2), keepdims=True
    )
    log: dict = {}
    nets = []
    for name, build in (
        ("player with team", lambda: rel_player_team(xp, xt, zs, ts, keys, lk, sel)),
        ("within a player", lambda: rel_within(xp, zs, keys, lk, sel)),
        ("teammates, same channel", lambda: rel_mates(xp, zs, keys, lk, sel)),
        ("team with team", lambda: rel_teams(xt, ts, used, lk)),
    ):
        d = build()
        nets.append(fit_rel(d, seed, log, name))
        del d
    return Learned(*nets, log)


def learned_over(
    lr: Learned,
    xp_g: np.ndarray,
    xt_g: np.ndarray,
    side: np.ndarray,
    tier: np.ndarray,
    ci: int,
    lk: Links,
) -> dict:
    """Row-specific correlations of one game at checkpoint ci: xp_g (n, F) its players'
    scaled features, xt_g (2, Ft) the two teams'."""
    n = len(side)
    with torch.no_grad():

        def rho_at(net, x, base):
            return (
                torch.tanh(torch.from_numpy(base) + net(torch.from_numpy(x)))
                .clamp(-RHO_MAX, RHO_MAX)
                .numpy()
            )

        k = np.tile(np.arange(NT), n)
        p = np.repeat(np.arange(n), NT)
        out = {}
        for own, key in ((1, "own"), (0, "opp")):
            ts = side[p] if own else 1 - side[p]
            x = np.hstack([xp_g[p], onehot(k, NT), np.full((len(p), 1), own, np.float32), xt_g[ts]])
            base = atanh((lk.own if own else lk.opp)[ci][k * N_TIER + tier[p]])
            out[key] = rho_at(lr.pt, x, base).reshape(n, NT)
        w = np.broadcast_to(np.eye(NT), (n, NT, NT)).copy()
        pp = np.repeat(np.arange(n), len(PAIRS_IN))
        pi = np.tile(np.arange(len(PAIRS_IN)), n)
        x = np.hstack([xp_g[pp], onehot(pi, len(PAIRS_IN))])
        pa = np.array([a for a, _ in PAIRS_IN])[pi]
        pb = np.array([b for _, b in PAIRS_IN])[pi]
        base = atanh(lk.within[ci][tier[pp], pa, pb])
        r = rho_at(lr.within, x, base)
        for q, (a, b) in enumerate(PAIRS_IN):
            w[:, a, b] = w[:, b, a] = r[pi == q]
        out["within"] = w
        ii, jj = np.nonzero((side[:, None] == side[None, :]) & ~np.eye(n, dtype=bool))
        mate = np.zeros((n, n, NT))
        if len(ii):
            kk = np.repeat(np.arange(NT), len(ii))
            i2, j2 = np.tile(ii, NT), np.tile(jj, NT)
            oh = onehot(kk, NT)
            base = atanh(lk.mate[ci][kk * N_TIER + tier[i2], kk * N_TIER + tier[j2]])
            z1 = base + lr.mate(torch.from_numpy(np.hstack([xp_g[i2], xp_g[j2], oh]))).numpy()
            z2 = base + lr.mate(torch.from_numpy(np.hstack([xp_g[j2], xp_g[i2], oh]))).numpy()
            mate[i2, j2, kk] = np.clip(np.tanh(0.5 * (z1 + z2)), -RHO_MAX, RHO_MAX)
        out["mate"] = mate
        x = np.hstack([xt_g[0], xt_g[1]])[None, :]
        out["tt"] = float(rho_at(lr.tt, x, atanh(np.array([lk.tt[ci]]))).item())
    return out


def shrink_to_psd(s_link: np.ndarray, s_le: np.ndarray, floor: float = 1e-6, steps: int = 12):
    """The learned matrix if positive definite; else link + lam (learned - link) with the
    largest lam in [0, 1] that is (bisection; the link matrix is positive definite, and the set
    of such matrices is convex). Clipping eigenvalues instead would move every entry of a
    learned matrix (found on the joint fold: 82% to 99% of games, entries up to 0.25), so the
    state-dependence is shrunk toward the link, never distorted. Returns (matrix, lam)."""
    if np.linalg.eigvalsh(s_le)[0] >= floor:
        return s_le, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if np.linalg.eigvalsh(s_link + mid * (s_le - s_link))[0] >= floor:
            lo = mid
        else:
            hi = mid
    return s_link + lo * (s_le - s_link), lo


# ---------------------------------------------------------------------------------------
# Draws: one game at one checkpoint, three ways


def draw_game(qall: np.ndarray, so_all: np.ndarray, lmats: dict, eps: np.ndarray) -> dict:
    """Final-total draws (d, N) of every variable of a game for each method: x = L eps,
    u = Phi(x), rest = the variable's rest quantiles read at u (chainjoint.quantile_draws),
    final = so far + rest. lmats: {method: Cholesky factor or None (independent: x = eps)}.
    With L the identity this is the independent draw, number for number; with any L of a unit
    diagonal matrix each variable keeps its own law exactly."""
    out = {}
    for name, lm in lmats.items():
        x = eps if lm is None else lm @ eps
        out[name] = so_all[:, None] + cj.quantile_draws(qall, special.ndtr(x))
    return out


def platt_fit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic recalibration: logit p' = a + b logit p (Newton, a little ridge)."""
    lp = special.logit(np.clip(p, P_CLIP, 1 - P_CLIP))
    x = np.column_stack([np.ones(len(lp)), lp])
    w = np.array([0.0, 1.0])
    for _ in range(50):
        mu = special.expit(x @ w)
        grad = x.T @ (y - mu) - 1e-6 * w
        h = (x * (mu * (1 - mu))[:, None]).T @ x + 1e-6 * np.eye(2)
        step = np.linalg.solve(h, grad)
        w = w + step
        if np.abs(step).max() < 1e-10:
            break
    return w


def platt_apply(w: np.ndarray, p: np.ndarray) -> np.ndarray:
    return special.expit(w[0] + w[1] * special.logit(np.clip(p, P_CLIP, 1 - P_CLIP)))


def plackett(pa, pb, pab, pa2, pb2, n_draws: int) -> np.ndarray:
    """The joint chance with the single chances moved to (pa2, pb2) and the odds ratio of
    (pa, pb, pab) kept (counts from n_draws with half a count added to each cell)."""
    n11 = pab * n_draws + 0.5
    n10 = (pa - pab) * n_draws + 0.5
    n01 = (pb - pab) * n_draws + 0.5
    n00 = n_draws - (pa + pb - pab) * n_draws + 0.5
    psi = n11 * n00 / (n10 * n01)
    s = 1.0 + (pa2 + pb2) * (psi - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p11 = (s - np.sqrt(np.maximum(s * s - 4.0 * psi * (psi - 1.0) * pa2 * pb2, 0.0))) / (
            2.0 * (psi - 1.0)
        )
    return np.where(np.abs(psi - 1.0) < 1e-9, pa2 * pb2, p11)


def sim_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation across draws, row by row (a, b (rows, N))."""
    am, bm = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (am * bm).sum(axis=1) / np.sqrt((am * am).sum(axis=1) * (bm * bm).sum(axis=1))


Z_CLIP = 4.0  # review addition: standardised misses clipped here for the robust correlations


def clipped_corr(za: np.ndarray, zb: np.ndarray) -> float:
    """Correlation of standardised misses clipped at +-Z_CLIP. A row whose range is almost a
    point (a player not expected back) with a result far outside it has a standardised miss
    in the tens or hundreds, and a handful of those decide a plain correlation."""
    return float(np.corrcoef(np.clip(za, -Z_CLIP, Z_CLIP), np.clip(zb, -Z_CLIP, Z_CLIP))[0, 1])


def zreal(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A real result standardised by its draws (the miss the correlations are read on)."""
    s = draws.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (y - draws.mean(axis=1)) / s


@dataclass
class RunInput:
    rows: Rows
    rq: np.ndarray  # (n, 7, 5, 19) players' rest quantiles of the source
    so: np.ndarray  # (n, 7, 5) the source's so far
    tq: np.ndarray  # (G, 7, 2, 19) teams' rest quantiles (team trees)
    xp: np.ndarray  # (n, 7, F) scaled player features
    xt: np.ndarray  # (G, 7, 2, Ft) scaled team features


def draw_and_score(
    inp: RunInput, lk: Links, lr: Learned | None, seed: int, n_draws: int = DRAWS
) -> dict:
    """Draw every held game at every checkpoint with no links (independent), the link
    baseline and the learned joint, and collect what the scores need."""
    rows, keys = inp.rows, inp.rows.keys
    held = keys.held.to_numpy()
    g_all, side_all, top = keys.g.to_numpy(), keys.side.to_numpy(), keys.top5.to_numpy()
    tier_all = keys.tier.to_numpy()
    methods = ["independent", "link"] + (["learned"] if lr is not None else [])
    acc: dict = {
        "fixed": [],
        "mates": [],
        "corr": [],
        "comb": [],
        "team": [],
        "single": [],
        "repair": [],
    }
    hg = np.unique(g_all[held])
    t0 = time.time()
    torch.set_num_threads(4)
    for ng, g in enumerate(hg):
        r = np.flatnonzero(held & (g_all == g))
        side = side_all[r]
        tier = tier_all[r]
        n = len(r)
        tr = np.flatnonzero(top[r])
        y_fin = rows.final[r]
        y_tot = rows.team_final[g].sum()
        for ci in range(NC):
            qall = np.concatenate([inp.tq[g, ci], inp.rq[r, ci].reshape(n * NT, N_Q)]).astype(float)
            so_all = np.concatenate([rows.team_so[g, ci], inp.so[r, ci].reshape(-1)]).astype(float)
            s_link, ch_link = nearest_corr(game_matrix(lk, ci, side, tier))
            lmats = {"independent": None, "link": np.linalg.cholesky(s_link)}
            rep = {"g": g, "ci": ci, "d": len(qall), "link change": ch_link}
            if lr is not None:
                over = learned_over(lr, inp.xp[r, ci], inp.xt[g, ci], side, tier, ci, lk)
                s_le, lam = shrink_to_psd(s_link, game_matrix(lk, ci, side, tier, over))
                lmats["learned"] = np.linalg.cholesky(s_le)
                rep["learned lambda"] = lam
            acc["repair"].append(rep)
            eps = np.random.default_rng([seed, int(g), ci]).standard_normal((len(qall), n_draws))
            dr = draw_game(qall, so_all, lmats, eps)
            for mth in methods:
                x = dr[mth]
                th, ta = x[0], x[1]
                tot, mar = th + ta, th - ta
                pl = x[2:].reshape(n, NT, n_draws)
                pts = pl[:, PTS]
                # team: game total and margin, team points (marginal check)
                acc["team"].append(
                    {
                        "method": mth,
                        "g": g,
                        "ci": ci,
                        "q_total": np.quantile(tot, QUANTILES),
                        "q_margin": np.quantile(mar, QUANTILES),
                    }
                )
                # single-stat check: quantiles of the draws (law of the marginal)
                acc["single"].append(
                    {
                        "method": mth,
                        "ci": ci,
                        "r": r,
                        "q_pts": np.quantile(pts, QUANTILES, axis=1).T,
                        "q_min": np.quantile(pl[:, 0], QUANTILES, axis=1).T,
                    }
                )
                # combined totals, every row
                acc["comb"].append(
                    {
                        "method": mth,
                        "ci": ci,
                        "r": r,
                        **{
                            s: np.quantile(sum(pl[:, k] for k in ks), QUANTILES, axis=1).T
                            for s, ks in SERIES.items()
                        },
                    }
                )
                if mth == "independent":
                    continue
                # fixed marks: a top-five player's final points with the final game total
                over_p = np.stack([pts[tr] > a for a in PLAYER_MARKS], axis=1)  # (m, 5, N)
                over_t = np.stack([tot > b for b in TOTAL_MARKS])  # (3, N)
                pa = over_p.mean(axis=2)
                pb = over_t.mean(axis=1)
                pab = (
                    np.einsum("mkn,bn->mkb", over_p.astype(np.float32), over_t.astype(np.float32))
                    / n_draws
                )
                acc["fixed"].append(
                    {
                        "method": mth,
                        "ci": ci,
                        "r": r[tr],
                        "pa": pa,
                        "pb": pb,
                        "pab": pab,
                        "y": y_fin[tr, PTS],
                        "ytot": y_tot,
                        "so": inp.so[r[tr], ci, PTS].astype(float),
                        "so_tot": float(rows.team_so[g, ci].sum()),
                    }
                )
                # two top-five teammates both over the same mark
                for s_ in (0, 1):
                    ts_ = tr[side[tr] == s_]
                    ii, jj = np.triu_indices(len(ts_), 1)
                    if len(ii) == 0:
                        continue
                    a_, b_ = ts_[ii], ts_[jj]
                    oa = np.stack([pts[a_] > m for m in MATE_MARKS], axis=1)
                    ob = np.stack([pts[b_] > m for m in MATE_MARKS], axis=1)
                    acc["mates"].append(
                        {
                            "method": mth,
                            "ci": ci,
                            "ra": r[a_],
                            "rb": r[b_],
                            "pa": oa.mean(axis=2),
                            "pb": ob.mean(axis=2),
                            "pab": (oa & ob).mean(axis=2),
                            "ya": y_fin[a_, PTS],
                            "yb": y_fin[b_, PTS],
                            "soa": inp.so[r[a_], ci, PTS].astype(float),
                            "sob": inp.so[r[b_], ci, PTS].astype(float),
                        }
                    )
                # correlations of rest-of-game misses: simulated against real
                rest = x - so_all[:, None]
                rp = rest[2:].reshape(n, NT, n_draws)
                rt = rest[0] + rest[1]
                y_rest = y_fin[tr] - inp.so[r[tr], ci]
                t_rest = rows.team_final[g] - rows.team_so[g, ci]
                own = np.where(side[tr][:, None] == 0, rest[0][None, :], rest[1][None, :])
                opp = np.where(side[tr][:, None] == 0, rest[1][None, :], rest[0][None, :])
                y_own = np.where(side[tr] == 0, t_rest[0], t_rest[1])
                y_opp = np.where(side[tr] == 0, t_rest[1], t_rest[0])
                zp = zreal(rp[tr, PTS], y_rest[:, PTS])
                zm = zreal(rp[tr, 0], y_rest[:, 0])
                rows_c = {
                    "with the game total": (
                        sim_corr(rp[tr, PTS], np.broadcast_to(rt, (len(tr), n_draws))),
                        zp,
                        np.full(len(tr), zreal(rt[None], np.array([t_rest.sum()]))[0]),
                    ),
                    "with his team's points": (sim_corr(rp[tr, PTS], own), zp, zreal(own, y_own)),
                    "with the opponents' points": (
                        sim_corr(rp[tr, PTS], opp),
                        zp,
                        zreal(opp, y_opp),
                    ),
                    "minutes with his team's points": (
                        sim_corr(rp[tr, 0], own),
                        zm,
                        zreal(own, y_own),
                    ),
                }
                i2, j2 = np.triu_indices(len(tr), 1)
                same = side[tr][i2] == side[tr][j2]
                for what, sel, k in (
                    ("teammates' points", same, PTS),
                    ("opponents' points", ~same, PTS),
                    ("teammates' minutes", same, 0),
                    ("opponents' minutes", ~same, 0),
                ):
                    a_, b_ = tr[i2[sel]], tr[j2[sel]]
                    za = zreal(rp[a_, k], y_fin[a_, k] - inp.so[r[a_], ci, k])
                    zb = zreal(rp[b_, k], y_fin[b_, k] - inp.so[r[b_], ci, k])
                    rows_c[what] = (sim_corr(rp[a_, k], rp[b_, k]), za, zb)
                for what, (sc, za, zb) in rows_c.items():
                    acc["corr"].append(
                        {"method": mth, "ci": ci, "what": what, "sim": sc, "za": za, "zb": zb}
                    )
        if ng % 100 == 0:
            print(f"  game {ng + 1:,} of {len(hg):,}, {time.time() - t0:.0f} s", flush=True)
    return acc


# ---------------------------------------------------------------------------------------
# Scores


def chance_rows(p, y) -> dict:
    return cj.chance_scores(np.asarray(p, float), np.asarray(y, float))


def fixed_tables(
    acc: dict, rows: Rows, platt: dict, n_draws: int = DRAWS, open_only: bool = False
) -> pd.DataFrame:
    """Log loss of the fixed-mark joint events (player final points with final game total,
    and two teammates both over a mark): product of single chances (from the link's draws),
    link joint, learned joint; raw and with single chances recalibrated on the joint fold.
    With open_only (review addition) only the row-events still open at the checkpoint: the
    player's points so far not yet over his mark and the score so far not yet over the total's
    mark (for two teammates: neither yet over). Where one half is already decided the joint
    chance is the other half's single chance under every method, so those row-events add the
    same loss to the product and to the joint and only dilute the comparison."""
    out = []
    for fam in ("player and game total", "two teammates"):
        recs = [a for a in acc["fixed" if fam.startswith("player") else "mates"]]
        for mth in ("link", "learned"):
            sub = [a for a in recs if a["method"] == mth]
            if not sub:
                continue
            for ci in [*range(NC), None]:
                s = [a for a in sub if ci is None or a["ci"] == ci]
                P = {
                    k: []
                    for k in (
                        "joint",
                        "product",
                        "joint_recal",
                        "product_recal",
                        "pa",
                        "pb",
                        "ha",
                        "hb",
                        "pa_r",
                        "pb_r",
                        "open",
                    )
                }
                for a in s:
                    c = a["ci"]
                    if fam.startswith("player"):
                        m_ = len(a["y"])
                        pa = np.repeat(a["pa"][:, :, None], len(TOTAL_MARKS), axis=2)
                        pb = np.broadcast_to(a["pb"][None, None, :], pa.shape)
                        pab = a["pab"]
                        ha = np.stack([a["y"] > mk for mk in PLAYER_MARKS], axis=1)
                        ha = np.repeat(ha[:, :, None], len(TOTAL_MARKS), axis=2)
                        hb = np.broadcast_to(
                            np.array([a["ytot"] > b for b in TOTAL_MARKS])[None, None, :], pa.shape
                        )
                        wa, wb = platt["player"][c], platt["total"][c]
                        del m_
                        da = np.stack([a["so"] > mk for mk in PLAYER_MARKS], axis=1)
                        db = np.array([a["so_tot"] > b for b in TOTAL_MARKS])
                        still = ~da[:, :, None] & ~db[None, None, :]
                    else:
                        pa, pb, pab = a["pa"], a["pb"], a["pab"]
                        ha = np.stack([a["ya"] > mk for mk in MATE_MARKS], axis=1)
                        hb = np.stack([a["yb"] > mk for mk in MATE_MARKS], axis=1)
                        wa = wb = platt["player"][c]
                        still = ~np.stack(
                            [(a["soa"] > mk) | (a["sob"] > mk) for mk in MATE_MARKS], axis=1
                        )
                    pa2, pb2 = platt_apply(wa, pa), platt_apply(wb, pb)
                    P["joint"].append(pab.ravel())
                    P["product"].append((pa * pb).ravel())
                    P["joint_recal"].append(plackett(pa, pb, pab, pa2, pb2, n_draws).ravel())
                    P["product_recal"].append((pa2 * pb2).ravel())
                    for k, v in (
                        ("pa", pa),
                        ("pb", pb),
                        ("ha", ha),
                        ("hb", hb),
                        ("pa_r", pa2),
                        ("pb_r", pb2),
                        ("open", still),
                    ):
                        P[k].append(np.asarray(v, float).ravel())
                P = {k: np.concatenate(v) for k, v in P.items()}
                n_all = len(P["open"])
                if open_only:
                    keep = P["open"] > 0
                    P = {k: v[keep] for k, v in P.items()}
                hit = P["ha"] * P["hb"]
                for cal, jk, pk, (xa, xb) in (
                    ("raw", "joint", "product", ("pa", "pb")),
                    ("recalibrated", "joint_recal", "product_recal", ("pa_r", "pb_r")),
                ):
                    dep = cj.dependence(P[jk], P[xa], P[xb], P["ha"], P["hb"])
                    base = {
                        "family": fam,
                        "draws": mth,
                        "checkpoint": "all" if ci is None else CK[ci],
                        "singles": cal,
                    }
                    if open_only:
                        base["share of row-events open"] = len(hit) / max(n_all, 1)
                    out.append({**base, "method": "product", **chance_rows(P[pk], hit)})
                    out.append(
                        {
                            **base,
                            "method": mth,
                            **chance_rows(P[jk], hit),
                            "joint minus product": dep["chain: joint minus product"],
                            "real covariance": dep["real: covariance around the single chances"],
                        }
                    )
    t = pd.DataFrame(out)
    # the product is the same events from the link's draws: keep the link's, drop the learned's
    return t[~((t.method == "product") & (t.draws == "learned"))].reset_index(drop=True)


def corr_table(acc: dict) -> pd.DataFrame:
    out = []
    for what in dict.fromkeys(a["what"] for a in acc["corr"]):
        for mth in dict.fromkeys(a["method"] for a in acc["corr"]):
            for ci in [*range(NC), None]:
                s = [
                    a
                    for a in acc["corr"]
                    if a["what"] == what and a["method"] == mth and (ci is None or a["ci"] == ci)
                ]
                sc = np.concatenate([a["sim"] for a in s])
                za = np.concatenate([a["za"] for a in s])
                zb = np.concatenate([a["zb"] for a in s])
                ok = np.isfinite(sc) & np.isfinite(za) & np.isfinite(zb)
                rec = {
                    "what": what,
                    "method": mth,
                    "checkpoint": "all" if ci is None else CK[ci],
                    "n": int(ok.sum()),
                    "simulated": float(sc[ok].mean()),
                    "real": float(np.corrcoef(za[ok], zb[ok])[0, 1]),
                }
                if mth == "learned" and ok.sum() > 500:  # does the row-level spread show?
                    edges = np.quantile(sc[ok], [0, 0.2, 0.8, 1])
                    lo, hi = sc[ok] <= edges[1], sc[ok] >= edges[2]
                    rec.update(
                        {
                            "simulated, lowest fifth": float(sc[ok][lo].mean()),
                            "real, lowest fifth": float(np.corrcoef(za[ok][lo], zb[ok][lo])[0, 1]),
                            "simulated, highest fifth": float(sc[ok][hi].mean()),
                            "real, highest fifth": float(np.corrcoef(za[ok][hi], zb[ok][hi])[0, 1]),
                        }
                    )
                rec["real, misses clipped at 4"] = clipped_corr(za[ok], zb[ok])
                rec["largest miss in sds"] = float(max(np.abs(za[ok]).max(), np.abs(zb[ok]).max()))
                out.append(rec)
    t = pd.DataFrame(out)
    last = ["real, misses clipped at 4", "largest miss in sds"]  # review additions, kept last
    return t[[c for c in t.columns if c not in last] + last]


def state_table(acc: dict) -> pd.DataFrame:
    """Review addition: is the learned joint's row-by-row correlation more than the spread the
    link already has (its cells by checkpoint and tier, and the coarseness of small counts,
    which lowers a simulated correlation on the value scale)? Held rows of the correlation
    table, each relation: fifths of the rows by the learned simulated correlation, by the
    link's, and by learned minus link, with the mean simulated correlation of both and the
    real correlation of the misses in each fifth (misses standardised by the link's draws;
    plain, and with the misses clipped at +-4 standard deviations).
    If what the nets add is real, the real correlation rises across the fifths by learned
    minus link while the link's simulated correlation stays about flat."""
    out = []
    for what in dict.fromkeys(a["what"] for a in acc["corr"]):
        lk_, le_ = (
            [a for a in acc["corr"] if a["what"] == what and a["method"] == m]
            for m in ("link", "learned")
        )
        if not le_:
            continue
        sl, se = (np.concatenate([a["sim"] for a in v]) for v in (lk_, le_))
        za = np.concatenate([a["za"] for a in lk_])
        zb = np.concatenate([a["zb"] for a in lk_])
        ok = np.isfinite(sl) & np.isfinite(se) & np.isfinite(za) & np.isfinite(zb)
        sl, se, za, zb = sl[ok], se[ok], za[ok], zb[ok]
        for name, key in (
            ("learned simulated", se),
            ("link simulated", sl),
            ("learned minus link", se - sl),
        ):
            b = np.searchsorted(np.quantile(key, [0.2, 0.4, 0.6, 0.8]), key, side="right")
            for f in range(5):
                m = b == f
                out.append(
                    {
                        "what": what,
                        "rows by": name,
                        "fifth": f + 1,
                        "n": int(m.sum()),
                        "link simulated": float(sl[m].mean()),
                        "learned simulated": float(se[m].mean()),
                        "real": float(np.corrcoef(za[m], zb[m])[0, 1]),
                        "real, misses clipped at 4": clipped_corr(za[m], zb[m]),
                    }
                )
    return pd.DataFrame(out)


def comb_table(acc: dict, rows: Rows, so: np.ndarray) -> pd.DataFrame:
    """Combined totals (final): pinball and inside 10-90 (randomised position), every row,
    for the independent convolution, the link and the learned joint."""
    out = []
    for s, ks in SERIES.items():
        for mth in dict.fromkeys(a["method"] for a in acc["comb"]):
            for ci in [*range(NC), None]:
                sub = [
                    a for a in acc["comb"] if a["method"] == mth and (ci is None or a["ci"] == ci)
                ]
                q = np.concatenate([a[s] for a in sub])
                r = np.concatenate([a["r"] for a in sub])
                y = sum(rows.final[r, k] for k in ks)
                out.append(
                    {
                        "series": s,
                        "method": mth,
                        "checkpoint": "all" if ci is None else CK[ci],
                        "n": len(y),
                        "pinball": igm.pinball(y, q),
                        "inside 10-90": igm.cover80_random(y, q, True),
                    }
                )
    return pd.DataFrame(out)


def single_table(acc: dict, inp: RunInput) -> pd.DataFrame:
    """Marginals unchanged: the source's own quantiles of final points and minutes, and the
    draws' quantiles under each method, scored on the same rows."""
    rows = inp.rows
    out = []
    for k, tgt, key in ((PTS, "pts", "q_pts"), (0, "minutes", "q_min")):
        for ci in [*range(NC), None]:
            sub = [a for a in acc["single"] if ci is None or a["ci"] == ci]
            for mth in [None, *dict.fromkeys(a["method"] for a in sub)]:
                first = sub[0]["method"]
                s = [a for a in sub if a["method"] == (first if mth is None else mth)]
                r = np.concatenate([a["r"] for a in s])
                cis = np.concatenate([np.full(len(a["r"]), a["ci"]) for a in s])
                if mth is None:
                    q = inp.so[r, cis, k][:, None] + inp.rq[r, cis, k]
                else:
                    q = np.concatenate([a[key] for a in s])
                y = rows.final[r, k]
                out.append(
                    {
                        "stat": tgt,
                        "method": "source quantiles" if mth is None else f"draws, {mth}",
                        "checkpoint": "all" if ci is None else CK[ci],
                        "n": len(y),
                        "median miss": float(np.abs(y - q[:, I50]).mean()),
                        "pinball": igm.pinball(y, q),
                    }
                )
    t = pd.DataFrame(out)
    return t.drop_duplicates(["stat", "method", "checkpoint"]).reset_index(drop=True)


def cover80_signed(actual, quantiles, seed: int = SEED) -> float:
    """Share inside the 10%-90% range with a randomised position, for a whole number that can
    be negative (the margin). ingamemodel.cover80_random puts the lower end of a result <= 0
    at 0, which is right for a count (nothing lies below 0) and wrong for a margin: every home
    loss or tie would land at a random place below its own cdf value, and the share inside
    came out 6 to 16 points too low (review fix, 2026-12-06)."""
    y = np.asarray(actual, float)
    below, above = igm.cdf_at(quantiles, y - 0.5), igm.cdf_at(quantiles, y + 0.5)
    pos = below + np.random.default_rng(seed).uniform(size=len(y)) * (above - below)
    return float(((pos >= 0.1) & (pos < 0.9)).mean())


def team_draw_table(acc: dict, rows: Rows) -> pd.DataFrame:
    out = []
    for mth in dict.fromkeys(a["method"] for a in acc["team"]):
        for ci in [*range(NC), None]:
            s = [a for a in acc["team"] if a["method"] == mth and (ci is None or a["ci"] == ci)]
            g = np.array([a["g"] for a in s])
            for what, key, y in (
                ("game total", "q_total", rows.team_final[g].sum(axis=1)),
                ("margin", "q_margin", rows.team_final[g, 0] - rows.team_final[g, 1]),
            ):
                q = np.stack([a[key] for a in s])
                out.append(
                    {
                        "what": what,
                        "method": mth,
                        "checkpoint": "all" if ci is None else CK[ci],
                        "n": len(y),
                        "median miss": float(np.abs(y - q[:, I50]).mean()),
                        "pinball": igm.pinball(y, q),
                        "inside 10-90": cover80_signed(y, q)
                        if what == "margin"
                        else igm.cover80_random(y, q, True),
                    }
                )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------
# Stages


def subset_rows(rows: Rows, keep: np.ndarray) -> Rows:
    return Rows(
        rows.keys[keep].reset_index(drop=True),
        rows.games,
        rows.so[keep],
        rows.final[keep],
        {k: v[keep] for k, v in rows.state.items()},
        rows.team_so,
        rows.team_poss,
        rows.team_final,
    )


def prep_path(tidy: Path, fold: str) -> Path:
    return work_dir(tidy) / f"prep_{fold}{tag()}.pkl"


def prepare(tidy: Path, fold: str, seeds=(42, 43), device: str = "auto") -> dict:
    """Rows of the fold, the GRU rest quantiles (two seeds; inference), the checkpoint trees
    (refitted on the fold's training seasons), the team model (K1 is scored by the `team`
    stage). Saved to
    possjoint_work/prep_<fold>.pkl."""
    import pickle

    t0 = time.time()
    f = FOLDS[fold]
    d = checkpoint_frame(tidy)
    if SMOKE:
        first = d.drop_duplicates("espn_game_id").sort_values("espn_game_id")
        d = d[d.espn_game_id.isin(first.groupby("season").head(SMOKE).espn_game_id)]
    rows = build_rows(tidy, fold, d)
    print(
        f"{fold}: {len(rows.keys):,} player-games ({int(rows.keys.held.sum()):,} held), "
        f"{len(rows.games):,} games, {time.time() - t0:.0f} s",
        flush=True,
    )
    gru = {}
    for s in seeds:
        gd = gru_dir(tidy, fold, s)
        if not (gd / "model.pt").exists():
            print(f"  GRU seed {s} for {fold} not trained yet: skipped")
            continue
        gru[s] = gru_rest_at_checkpoints(tidy, gd, rows.keys, device)
        print(f"  GRU seed {s}: inference done, {time.time() - t0:.0f} s", flush=True)
    keep = np.logical_and.reduce([np.isfinite(v[0]).all(axis=(1, 2, 3)) for v in gru.values()])
    print(f"  player-games without a sequence (dropped): {int((~keep).sum())}", flush=True)
    rows = subset_rows(rows, keep)
    gru = {s: (v[0][keep], v[1][keep]) for s, v in gru.items()}
    print("  checkpoint trees, refitted on", f["train"], flush=True)
    rq_trees = ck_trees(d, f["train"], rows.keys)
    if fold == "main":
        trees_check(tidy, rows, rq_trees)
    pre = team_pregame(tidy, fold, rows.games)
    tf = team_frame(rows, pre)
    model, ranges = fit_team(tf, f["train"], rows.games)
    print(f"  team trees: {model.n_iter_} trees, {time.time() - t0:.0f} s", flush=True)
    tqs = team_quantiles(tf, model, ranges)
    tq = {k: to_game_array(tf, v[1], len(rows.games)) for k, v in tqs.items()}
    tmid = {k: to_game_array(tf, v[0][:, None], len(rows.games))[..., 0] for k, v in tqs.items()}
    prep = {
        "fold": fold,
        "rows": rows,
        "gru": gru,
        "trees": rq_trees,
        "tq": tq,
        "tmid": tmid,
        "pre": pre,
        "seconds": time.time() - t0,
    }
    with open(prep_path(tidy, fold), "wb") as fh:
        pickle.dump(prep, fh)
    print(f"  saved {prep_path(tidy, fold)}, {time.time() - t0:.0f} s", flush=True)
    return prep


def load_prep(tidy: Path, fold: str) -> dict:
    import pickle

    class Unpickler(pickle.Unpickler):  # saved from `python -m`: classes live in __main__
        def find_class(self, module, name):
            if module == "__main__":
                module = __name__
            return super().find_class(module, name)

    with open(prep_path(tidy, fold), "rb") as fh:
        prep = Unpickler(fh).load()
    keys = prep["rows"].keys
    if "tier" not in keys:
        keys["tier"] = tier_of(keys.pred_minutes.to_numpy())
    return prep


def trees_check(tidy: Path, rows: Rows, rq: np.ndarray) -> float:
    """The refitted trees against the saved ingame_predictions boosted columns (2025): the
    refit is the same model if the final quantiles agree."""
    cols = [f"boosted__{t}__{q}" for t in TARGETS for q in Q_NAMES]
    p = pd.read_parquet(
        tidy / "ingame_predictions.parquet",
        columns=["espn_game_id", "espn_player_id", "season", "checkpoint", *cols],
        filters=[("season", "<=", igm.MAX_SEASON)],
    )
    p = p[p.season == FOLDS["main"]["held"]]
    k = rows.keys[rows.keys.held].reset_index().rename(columns={"index": "r"})
    m = k.merge(p, on=["espn_game_id", "espn_player_id"])
    r, c = m.r.to_numpy(), m.checkpoint.map(CK.index).to_numpy()
    saved = m[cols].to_numpy(float).reshape(len(m), NT, N_Q)
    mine = rows.so[r, c][:, :, None] + rq[r, c]
    diff = float(np.nanmax(np.abs(saved - mine)))
    print(
        f"  trees refit against saved ingame_predictions (2025, {len(m):,} rows): largest "
        f"difference of a final quantile {diff:.2e}",
        flush=True,
    )
    return diff


def team_scores(tidy: Path, fold: str, prep: dict, seed: int = SEED) -> pd.DataFrame:
    """K1: each team model on the held games (those of the held player-games): team points
    (mean miss of its middle, median miss, pinball, inside 10-90), and the game total and
    margin from the two teams drawn independently or with the joint fold's team link."""
    rows = prep["rows"]
    keys = rows.keys
    hg = np.unique(keys.g[keys.held])
    jg = np.unique(keys.g[~keys.held])
    rest = np.clip(rows.team_final[:, None, :] - rows.team_so, 0.0, None)
    out = []
    rng = np.random.default_rng([seed, 31])
    for name in TEAM_MODELS:
        tq, mid = prep["tq"][name], prep["tmid"][name]
        tz = team_normal_scores(tq, rest, seed)
        r_tt = [float(np.corrcoef(tz[jg, ci, 0], tz[jg, ci, 1])[0, 1]) for ci in range(NC)]
        for ci in range(NC):
            y = rows.team_final[hg].reshape(-1)
            so = rows.team_so[hg, ci].reshape(-1)
            q = so[:, None] + tq[hg, ci].reshape(-1, N_Q)
            mm = so + mid[hg, ci].reshape(-1)
            sc = igm.score_rows(y, mm, q, True)
            out.append(
                {
                    "fold": fold,
                    "model": name,
                    "what": "team points",
                    "checkpoint": CK[ci],
                    "n": sc["n"],
                    "mean miss": sc["miss"],
                    "median miss": sc["median_miss"],
                    "pinball": sc["pinball"],
                    "inside 10-90": sc["cover80_random"],
                    "team link": np.nan,
                }
            )
            for link, r in (("independent", 0.0), ("link", r_tt[ci])):
                e = rng.standard_normal((len(hg), 2, 4000))
                x = np.stack([e[:, 0], r * e[:, 0] + np.sqrt(1 - r * r) * e[:, 1]], axis=1)
                dh = rows.team_so[hg, ci, 0][:, None] + cj.quantile_draws(
                    tq[hg, ci, 0].astype(float), special.ndtr(x[:, 0])
                )
                da = rows.team_so[hg, ci, 1][:, None] + cj.quantile_draws(
                    tq[hg, ci, 1].astype(float), special.ndtr(x[:, 1])
                )
                for what, v, yy in (
                    ("game total", dh + da, rows.team_final[hg].sum(axis=1)),
                    ("margin", dh - da, rows.team_final[hg, 0] - rows.team_final[hg, 1]),
                ):
                    qq = np.quantile(v, QUANTILES, axis=1).T
                    mmid = v.mean(axis=1)
                    s2 = igm.score_rows(yy, mmid, qq, True)
                    if what == "margin":  # a margin can be negative: no floor at 0
                        s2["cover80_random"] = cover80_signed(yy, qq)
                    out.append(
                        {
                            "fold": fold,
                            "model": f"{name}, {link}",
                            "what": what,
                            "checkpoint": CK[ci],
                            "n": s2["n"],
                            "mean miss": s2["miss"],
                            "median miss": s2["median_miss"],
                            "pinball": s2["pinball"],
                            "inside 10-90": s2["cover80_random"],
                            "team link": r,
                        }
                    )
    return pd.DataFrame(out)


def run_inputs(prep: dict, source: str, seed: int) -> RunInput:
    rows = prep["rows"]
    if source == "gru":
        if seed not in prep["gru"]:
            raise SystemExit(f"GRU seed {seed} missing from the {prep['fold']} preparation")
        rq, so = prep["gru"][seed]
    else:
        rq, so = prep["trees"], rows.so.astype(np.float32)
    return RunInput(
        rows, rq.astype(np.float32), so.astype(np.float32), prep["tq"]["trees"], None, None
    )


def platt_maps(inp: RunInput, lk: Links, seed: int) -> dict:
    """Recalibration of the single chances, fitted on the joint fold (never the held season):
    per checkpoint, a player's final points over each fixed mark (the five marks pooled; the
    teammates' marks are among them) and the final game total over each fixed mark (drawn with
    the team link)."""
    rows, keys = inp.rows, inp.rows.keys
    sel = np.flatnonzero(~keys.held.to_numpy() & keys.top5.to_numpy())
    jg = np.unique(keys.g[~keys.held])
    out = {"player": {}, "total": {}}
    rng = np.random.default_rng([seed, 41])
    for ci in range(NC):
        q = inp.rq[sel, ci, PTS].astype(float)
        so = inp.so[sel, ci, PTS].astype(float)
        y = rows.final[sel, PTS]
        ps_, hs_ = [], []
        for a in PLAYER_MARKS:
            ps_.append(np.where(a - so < 0, 1.0, cj.cdf_above(q, a - so)))
            hs_.append((y > a).astype(float))
        out["player"][ci] = platt_fit(np.concatenate(ps_), np.concatenate(hs_))
        r = lk.tt[ci]
        e = rng.standard_normal((len(jg), 2, DRAWS))
        x = np.stack([e[:, 0], r * e[:, 0] + np.sqrt(1 - r * r) * e[:, 1]], axis=1)
        tot = rows.team_so[jg, ci].sum(axis=1)[:, None]
        for sd in (0, 1):
            tot = tot + cj.quantile_draws(inp.tq[jg, ci, sd].astype(float), special.ndtr(x[:, sd]))
        yt = rows.team_final[jg].sum(axis=1)
        pt = np.concatenate([(tot > b).mean(axis=1) for b in TOTAL_MARKS])
        ht = np.concatenate([(yt > b).astype(float) for b in TOTAL_MARKS])
        out["total"][ci] = platt_fit(pt, ht)
    return out


def fit_look(inp: RunInput, lk: Links, lr: Learned | None, seed: int, pre: str,
             tidy: Path) -> dict:  # fmt: skip
    """Development look on the joint fold only (training seasons; nothing held is drawn): the
    fitted links, the learned nets' stop losses, and how often a game's matrix needs repair
    (joint-fold games)."""
    keys = inp.rows.keys
    sel = ~keys.held.to_numpy()
    g_all, side_all = keys.g.to_numpy(), keys.side.to_numpy()
    tier_all = keys.tier.to_numpy()
    rep = []
    for g in np.unique(g_all[sel])[:300]:
        r = np.flatnonzero(sel & (g_all == g))
        for ci in range(NC):
            _, a = nearest_corr(game_matrix(lk, ci, side_all[r], tier_all[r]))
            rec = {"g": g, "ci": ci, "link change": a}
            if lr is not None:
                tr_ = tier_all[r]
                over = learned_over(lr, inp.xp[r, ci], inp.xt[g, ci], side_all[r], tr_, ci, lk)
                s_l, _ = nearest_corr(game_matrix(lk, ci, side_all[r], tr_))
                _, b = shrink_to_psd(s_l, game_matrix(lk, ci, side_all[r], tr_, over))
                rec["learned lambda"] = b
                rec["learned own pts sd"] = float(over["own"][:, PTS].std())
            rep.append(rec)
    rep = pd.DataFrame(rep)
    lt = lk.table()
    lt.to_csv(tidy / f"{pre}_fitlook_links.csv", index=False)
    pd.set_option("display.width", 250)
    show = lt[lt.a.isin(["minutes", "pts"]) & (lt.b.isin(["minutes", "pts", "team points"]))]
    print(show.pivot_table(index=["kind", "a", "b"], columns="checkpoint", values="rho")
          .round(3).to_string())  # fmt: skip
    print("matrices repaired (joint-fold games, first 300):",
          rep.groupby("ci")[[c for c in rep if "change" in c]].agg(lambda v: (v > 0).mean())
          .round(3).to_string())  # fmt: skip
    print("largest link change:", round(float(rep["link change"].max()), 3))
    if "learned lambda" in rep:
        lam = rep.groupby("ci")["learned lambda"].agg(["mean", "min", lambda v: (v < 1).mean()])
        print("learned lambda by checkpoint (mean, lowest, share shrunk):")
        print(lam.round(3).to_string())
    if lr is not None:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in
                          lr.log.items()}, indent=1, default=float))  # fmt: skip
    return {"links": lt, "repair": rep}


def run(
    tidy: Path,
    fold: str,
    source: str,
    seed: int,
    n_draws: int = DRAWS,
    learned: bool = True,
    fit_only: bool = False,
) -> dict:
    """One run: normal scores, link, learned joint (fitted on the joint fold), draws of the
    held season, scores. Writes possjoint_<fold>_<source>_s<seed>_*.csv."""
    t0 = time.time()
    prep = load_prep(tidy, fold)
    inp = run_inputs(prep, source, seed)
    rows, keys = inp.rows, inp.rows.keys
    sel = ~keys.held.to_numpy()
    rest_t = np.clip(rows.team_final[:, None, :] - rows.team_so, 0.0, None)
    z = normal_scores(inp.rq, inp.so, rows.final, seed)
    tz = team_normal_scores(inp.tq, rest_t, seed)
    lk = fit_links(z[sel], tz, keys[sel].reset_index(drop=True))
    print(
        f"{fold} {source} s{seed}: {int(sel.sum()):,} joint-fold player-games in "
        f"{keys.g[sel].nunique():,} games; held {int((~sel).sum()):,} in "
        f"{keys.g[~sel].nunique():,} games; links fitted, {time.time() - t0:.0f} s",
        flush=True,
    )
    xp_raw, xt_raw = player_features(rows, inp.rq, inp.tq), team_features(rows, inp.tq)
    jg = np.unique(keys.g[sel])
    sp, st = Scale(xp_raw[sel]), Scale(xt_raw[jg])
    inp.xp, inp.xt = sp(xp_raw), st(xt_raw)
    lr = fit_learned(inp.xp, inp.xt, z, tz, keys, lk, seed) if learned else None
    if fit_only:
        return fit_look(inp, lk, lr, seed, f"possjoint_{fold}_{source}_s{seed}{tag()}", tidy)
    platt = platt_maps(inp, lk, seed)
    t1 = time.time()
    acc = draw_and_score(inp, lk, lr, seed, n_draws)
    print(f"  draws {time.time() - t1:.0f} s", flush=True)
    rep = pd.DataFrame(acc["repair"])
    res = {
        "fixed": fixed_tables(acc, rows, platt, n_draws),
        "fixed_open": fixed_tables(acc, rows, platt, n_draws, open_only=True),
        "state": state_table(acc),
        "corr": corr_table(acc),
        "comb": comb_table(acc, rows, inp.so),
        "single": single_table(acc, inp),
        "teamdraw": team_draw_table(acc, rows),
        "links": lk.table(),
    }
    notes = {
        "fold": fold,
        "source": source,
        "seed": seed,
        "draws": n_draws,
        "joint-fold player-games": int(sel.sum()),
        "held player-games": int((~sel).sum()),
        "held games": int(keys.g[~sel].nunique()),
        "game matrices": len(rep),
        "link: matrices repaired": int((rep["link change"] > 0).sum()),
        "link: largest change": float(rep["link change"].max()),
        "learned: matrices shrunk toward the link": int(
            (rep.get("learned lambda", pd.Series([1.0])) < 1).sum()
        ),
        "learned: mean lambda": float(rep.get("learned lambda", pd.Series([1.0])).mean()),
        "learned: lowest lambda": float(rep.get("learned lambda", pd.Series([1.0])).min()),
        "learned nets": lr.log if lr is not None else None,
        "platt": {k: {CK[c]: w.round(4).tolist() for c, w in v.items()} for k, v in platt.items()},
        "seconds": round(time.time() - t0, 1),
    }
    pre = f"possjoint_{fold}_{source}_s{seed}{tag()}"
    for k, v in res.items():
        v.to_csv(tidy / f"{pre}_{k}.csv", index=False)
    (tidy / f"{pre}_notes.json").write_text(json.dumps(notes, indent=1, default=float))
    print(f"  wrote {pre}_*.csv, {time.time() - t0:.0f} s", flush=True)
    return {"res": res, "notes": notes}


def report(tidy: Path) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    fmt = "{:.4f}".format
    for fold in FOLDS:
        p = tidy / f"possjoint_{fold}_team.csv"
        if p.exists():
            t = pd.read_csv(p)
            print(f"\nK1 team rest of game, {fold}")
            for what in ("team points", "game total", "margin"):
                s = t[t.what == what]
                print(what)
                print(
                    s.pivot(index="checkpoint", columns="model", values="pinball").to_string(
                        float_format=fmt
                    )
                )
        for f in sorted(tidy.glob(f"possjoint_{fold}_*_fixed.csv")):
            t = pd.read_csv(f)
            print(f"\n{f.name}")
            print(
                t.pivot_table(
                    index=["family", "singles", "checkpoint"], columns="method", values="log loss"
                ).to_string(float_format=fmt)
            )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m nbaprops.possjoint",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("stage", choices=["devgru", "prepare", "team", "run", "report"])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--fold", choices=list(FOLDS), default="main")
    ap.add_argument("--source", choices=["gru", "trees"], default="gru")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--fit-only",
        action="store_true",
        help="development look: fit on the joint fold, draw nothing held",
    )
    ap.add_argument("--smoke", type=int, default=0, help="test: N games a season, _smoke files")
    args = ap.parse_args(argv)
    tidy = args.tidy_dir
    global SMOKE
    SMOKE = args.smoke
    if args.stage == "devgru":
        d = gru_dir(tidy, "dev", args.seed)
        if (d / "model.pt").exists():
            print(f"{d} exists: skipped")
            return 0
        train_dev_gru(tidy, args.seed, args.device)
    elif args.stage == "prepare":
        prepare(tidy, args.fold, device=args.device)
    elif args.stage == "team":
        t = team_scores(tidy, args.fold, load_prep(tidy, args.fold))
        t.to_csv(tidy / f"possjoint_{args.fold}_team{tag()}.csv", index=False)
        print(f"wrote possjoint_{args.fold}_team{tag()}.csv")
    elif args.stage == "run":
        run(tidy, args.fold, args.source, args.seed, args.draws, fit_only=args.fit_only)
    else:
        report(tidy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
