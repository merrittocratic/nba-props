"""Entry point: python -m nbaprops.possnet --tidy-dir data/tidy_long [--only NAME ...] [--smoke]

The possession network (step 4 of the possessions plan). One network reads the
possessions of a game in order, for one player, and after every possession predicts the REST
of the game for that player (minutes, pts, reb, ast, fg3m) as 19 quantiles (5% ... 95%, the
grid of nbaprops.torchmodel). Final = so far + rest. The sequences are built by
nbaprops.possseq (read its docstring: the prediction at step k is made AFTER possession k).

    uv run --group model --group torch python -m nbaprops.possnet --tidy-dir data/tidy_long \
        --only gru_s42            # one training at a time
    uv run --group model --group torch python -m nbaprops.possnet --tidy-dir data/tidy_long
        # everything not yet done, in order, then the predictions file and the sanity table

Models (named as in the predictions file):
    gru_s42, gru_s43, gru_s44  model A: unidirectional GRU over the whole sequence, three seeds.
    gru_ens                    the average of the three seeds' quantiles.
    nohist                     model B: the same layers with the GRU replaced by a per-step
                               feed-forward layer of the same width, trained the same way
                               (seed 42). The inputs of a step already hold the running totals,
                               floor time and stretch columns, so this is "history hidden".
    gru_reset                  diagnostic only: model A (seed 42) read with its hidden state
                               reset to zero at every step. Not a trained model.
    attn                       model C: two causal self-attention layers, seed 42, only run if
                               one seed of A trained in 20 minutes or less (see below).

Rules kept (also tested in tests/test_possnet.py):
- Reads forwards only. A unidirectional GRU, or attention under a causal mask. No bidirectional
  layer, no pooling or normalisation over the time axis (layer norm is over features), and
  neither the length of the sequence nor the padding mask is an input. The output at step t
  depends on steps <= t: perturbing later steps leaves earlier outputs unchanged (tested for
  all three kinds); padded steps change neither the loss nor its gradients (tested).
- Nothing after 2024-25 is read: possseq.load_season stops above 2025, and 2025 is only used to
  predict and score. Train 2021 to 2024 (the seasons that have a pre-game prediction, from
  walkforward_ahead.parquet only: models that had not seen the game). Train games are cut by
  game into fit 80% / stop 10% / calib 10% with ingamemodel.split_games (seed 42, the games
  of ingamemodel's checkpoint table up to 2024, as nbaprops.ingameseq does). The network fits
  on 'fit' and stops early on 'stop'; 'calib' is unused. No betting line is an input.
- Inputs at a step (60): the 47 possseq columns standardised with the mean and standard
  deviation of the FIT steps only and clipped to +-8; the 8 per-sequence columns (pre-game
  predictions, has_pregame, home, started) standardised the same way and repeated at every
  step; and five "left" forms, pre-game prediction x game minutes left / 48 / the fit standard
  deviation of that rest amount (as ingamemodel's left_pred_* features). Targets are the rest
  amounts divided by their fit standard deviation (Scaler.rest_std), so the five targets weigh
  alike in the loss.
- Network: Linear(60, 96) -> GELU -> core -> dropout 0.1 -> [core, embedding] ->
  Linear(224, 128) -> GELU -> head of 5 targets x 19 quantiles. Core: GRU(96, 128) for A,
  Linear(96, 128) + GELU for B, two causal attention layers (4 heads, width 96, feed-forward
  192, pre-norm, projected to 128) for C. Each target's quantiles are the lowest value plus
  non-negative softplus steps added up, so they are ordered by construction. Read out: times
  the target's fit standard deviation, clipped at 0, sorted.
- Training: pinball loss over all real steps of the batch's sequences (the GRU reads whole
  sequences, the loss uses every step; no sample of steps was needed unless the log line
  "loss steps" says otherwise), AdamW (lr 2e-3, weight decay 0.01), gradient norm clipped at
  1, batches of 128 sequences, early stopping on the 'stop' games' pinball loss over all their
  steps (best weights kept, patience 4), a wall-clock cap, MPS via torchmodel.pick_device.
- Like-for-like read (the orchestrator's rule): at read minute M the prediction is read at the
  last step with t_k <= M x 60 that also meets ingame's period rule, so a possession may be in
  progress at M; the possession models are slightly behind the checkpoint models in
  information (about 9 seconds at minute 18 on average, see possseq). Not adjusted. The step's
  time t_k is recomputed exactly here (possseq stores it in half precision); the seven
  checkpoint reads are checked against possseq's own ck columns. So far = the sequence's final
  minus its rest at that step (exact), the final of the score is the checkpoint file's final_*.

Writes data/tidy_long/possnet/<model>/ (weights, log, rest quantiles at the read steps) and
data/tidy_long/possession_predictions.parquet (2025 only, the 27,515 player-games of
ingame_predictions.parquet, read minutes 3, 6, ... 45). Columns: espn_game_id, espn_player_id,
team, season, read_minute, step (position in the sequence, -1 if none), fallback (True when no
step existed: pre-game rule, so far 0, every quantile the pre-game prediction), so_minutes,
so_pts, so_reb, so_ast, so_fg3m (so far at the step), final_min, final_pts, final_reb,
final_ast, final_fg3m (the checkpoint file's finals, the truth), then for each model in
gru_s42, gru_s43, gru_s44, gru_ens, nohist, gru_reset (and attn if run) and target in
minutes, pts, reb, ast, fg3m: <model>__<target>__q05 ... __q95, FINAL totals (so far + rest
quantile, sorted, not below so far). Not rerun: nbaprops.ingamemodel, ingameseq; their saved
predictions are only read here, for the sanity table.

Expected (written 2026-12-04, before the first real run). Model A (GRU, every possession)
against the checkpoint trees, on the 27,515 player-games and the seven checkpoints: pinball
loss 1% to 3% lower on minutes and points at 24, 30, 36 and 42 minutes, level (within 1%) at
6 and 12; rebounds, assists and threes within 2% of the trees at every checkpoint, level
rather than ahead (small counts, little for the path to add). The possession models are read
slightly behind the checkpoint clock, which costs them a little at mid-quarter checkpoints
(6, 18, 30, 42), so the gain, if any, shows most at 24 and 36. Median miss moves with pinball,
the share inside the 10%-90% range 78% to 84% (randomised position). Seed spread: the three
seeds' pinball loss within 0.5% of each other in every cell; the average of the three
quantiles (gru_ens) 0.3% to 1% better than the average single seed. History hidden (nohist):
level with A within 1% at most checkpoints, because the current step already holds the running
totals, floor time and stretch columns; if the path matters it shows as 1% to 2% worse on
minutes in the second half; I expect level more than worse. gru_reset (diagnostic): worse than
A by 2% to 10% everywhere after minute 12, since the network never saw a zero state in the
middle of a game, and worse than nohist. Attention (C), if run: within 1% of A. One seed of A
trains in 10 to 25 minutes on MPS with early stopping before the cap. If the network only ties
the trees, that is what is reported.

Observed (2026-12-04; 86,735 fit and 10,782 stop sequences from 2021-2024, 19.2 million steps
on the device, loss over every step, batches of 128 sequences, MPS). Training: gru_s42 best
epoch 12 of 16, 1201 s; gru_s43 best epoch 19 of 23, 1712 s; gru_s44 best epoch 21 of 25,
1838 s; nohist best epoch 12 of 16, 139 s; all stopped early on the stop games, none at the
cap. Attention not run: gru_s42 took 1201 s, one second over the 1200 s limit set for it.
Scores on 27,515 player-games, pinball loss of the final total, ensemble (gru_ens) against the
saved boosted trees: minutes -0.4% (6), -0.6% (12), -0.8% (18), -0.5% (24), -2.2% (30), -2.7%
(36), +0.7% (42); points -0.3%, -0.2%, -0.5%, -0.5%, -0.9%, -1.4%, -0.7%; rebounds, assists
level within 0.5%; threes 0.3% to 1.7% lower. Against the saved checkpoint network the ensemble
is level (within 0.5%, minutes -0.4% to +0.5%). Single seeds are level with the trees or a
little behind on minutes (gru_s42 +0.3% to +3% at 6 to 42 except 30 and 36 where it is 1.3% and
1.7% ahead). Seed spread: pinball within 0.5% across seeds for points, rebounds, assists and
threes; for minutes up to 1% at 6 to 36 and 4% at 42 (gru_s44 0.483, gru_s43 0.464). nohist:
points within 1.7% of gru_s42 everywhere, minutes level at 6 to 24 and 1.5%, 3.4% and 4.3%
worse at 30, 36 and 42. gru_reset: worse than gru_s42 on minutes by 9% at minute 6, 111% at
24 (2.468 against 1.169) and 221% at 42 (1.500 against 0.467); 1.8 times the points loss at 36.
Against expectation: the gain over the trees is smaller than the 1% to 3% expected; it
appears only for the ensemble and for minutes at 30 and 36 (2.2% and 2.7%) and points at 36
(1.4%); single seeds do not clearly beat the trees. Level in the first quarter and level on
rebounds, assists held. The guessed worse read behind the checkpoint clock at mid-quarter
checkpoints is not visible in this table (the review below finds it at 42). Seed spread was
larger than guessed on minutes. nohist was as
expected level on points, worse than guessed (not just 1% to 2%) on minutes late in the game,
so the path helps minutes there. gru_reset was far worse than guessed (2% to 10%). Training
took 20 to 31 minutes a seed, longer than 10 to 25 expected, and the seeds differed by 50% in
time. The network at best ties the trees on points, rebounds and assists.

Review (2026-12-04, after the runs; the expectation above was not changed, nothing was
retrained). Two sentences of Observed were corrected: gru_reset is up to 221% worse on minutes
(the text said up to 111%), and the cost of reading behind the clock is visible (below). No
leak found. On the saved weights of all three seeds and nohist, 150 real 2024-25 sequences
were cut after a read step or had every later step replaced by noise: outputs at steps <= k
moved by at most 2e-6, later outputs moved, and the saved read quantiles were reproduced from
the cut sequence alone (tests/test_possnet.py now holds this test on the saved weights). The
standardisation is the fit sequences' own (checked against norm.npz), no 2025 game is in the
fit/stop split, and the pre-game inputs equal walkforward_ahead.parquet and the ones the
checkpoint models used. The scores were recomputed with separate code from the two predictions
files and match eda/possession_scores.py. What the tables above do not say:
- gru_ens is an average of three networks, set against single checkpoint models. The two saved
  checkpoint models averaged the same way (ck_ens in eda/possession_scores.py) are 1.7% and
  2.2% ahead of the trees on minutes at 30 and 36 by themselves. Against that average gru_ens is
  level at 6 to 24 on minutes (within 0.25%), 0.6% and 0.5% ahead at 30 and 36 and 2.0% behind
  at 42; on points level to 30, then 0.6% and 1.0% ahead; on threes 0.4% to 2.6% ahead at every
  checkpoint. So most of the ensemble's lead on minutes is averaging, not possessions.
- The read handicap is more than seconds. At 6, 18, 30 and 42 the step read is 8.5 to 9.3
  seconds behind the clock on average (0.7 to 0.8 at 12, 24, 36), and substitutions come at
  dead balls just after a possession ends: in 2.9% to 4.0% of player-games at those four
  checkpoints the step has the player on the floor and the checkpoint table has him off, or
  the reverse (0.3% to 0.5% at quarter ends). On those rows at 42 the possession models' minutes
  loss is about 1.0 against 0.39 for the trees; on the other 96.9% gru_ens is 3.1% ahead of the
  trees at 42 (0.440 against 0.455) and the seed mean is level. So the minute-42 deficit on
  minutes is this handicap, not a weaker model.
- Sampling noise is smaller than seed noise: resampling the 2024-25 games 1,000 times puts a
  single seed's minutes difference from the trees within about plus or minus 0.3 to 0.5
  points of a percent (1.0 at 42), while the seeds differ from each other by 0.7 to 2.2 (4.1 at
  42). gru_s44 is behind the trees at six checkpoints and level at one; the other two are ahead
  at 30 and 36 only.
- nohist has one seed. Seed 42 against seed 42 the GRU is 1.5%, 3.2% and 4.2% better on minutes
  at 30, 36 and 42 and 0.4%, 1.4%, 1.2% on points; gru_s44 against the same nohist is level at
  30 and 1.1% and 1.0% better at 36 and 42. The step trees, also one step at a time and with no
  seed, agree with nohist within 0.7% to minute 36.

Second round (2026-12-05), at Steve's request: everything above was run on sequences read at
the last possession ended by the read minute. possseq now adds a step at each clock mark (3,
6, ..., 45 minutes) holding the game at that clock, and every model here is refitted on those
sequences (48 step inputs, 61 network inputs) and read AT the clock step (index columns clk3
... clk45), so the read handicap above is gone by construction. Also new: the history-hidden
network has three seeds (nohist = seed 42, nohist_s43, nohist_s44), and attention (attn) is
run without the 20-minute rule, under its 30-minute cap. The first round's models, sequences
and predictions are kept as possnet_v1, possseq_v1 and possession_predictions_v1.parquet.
Expected (written before these runs). GRU seed mean against the first round, pinball of the
final total on the same 27,515 player-games: minutes at 42 from 0.471 to 0.445 to 0.455 (level
with the checkpoint trees' 0.453 or just ahead); minutes 0.3% to 1% better at 6, 18 and 30
and unchanged within 0.3% at 12, 24 and 36 (the old read was already within a second of the
clock there); points 0.5% to 1% better at 42 and within 0.3% elsewhere. Against the checkpoint
trees: one seed within 1% on minutes at 6 to 24 and 0.5% to 2.5% ahead at 30, 36 and 42; the
seed average 2% to 3.5% ahead at 30 to 42; points, rebounds and assists level as before,
threes ahead as before. Seed spread on minutes still up to 2%. nohist: its three seeds within
0.5% of each other, and the GRU still 1.5% to 4% better than their mean on minutes at 30 to
42. Attention: within 1% of a GRU seed at every checkpoint, level or slightly behind; it may
stop at the time cap and not by early stopping. One GRU seed 22 to 34 minutes.
Observed (2026-12-05; scores from eda/possession_scores.py, 27,515 player-games of 2024-25,
pinball of the final total). Best epochs: gru 12, 10 and 9 (1,390, 1,455 and 1,144 s), nohist
12, 19 and 26, attention 12 of 16 (796 s, inside its cap). Step trees with the 4,000 cap:
minutes 2,577 trees (1,498 at the old cap), points 1,142, rebounds 1,235, assists 573, threes
588. BEFORE AND AFTER, GRU seed mean: minutes at 42 from 0.471 to 0.455 (3.3% better; the
checkpoint trees are 0.453, so level), minutes 0.3% to 1.0% better at every other mark, all
marks 0.7%; points 0.2% better, rebounds 0.2%, assists 0.2%, threes 0.2% worse; one seed moves
by up to 1% between rounds, so only the minute-42 change is clear of seed noise. Step trees:
minutes 4.5% better at 42, 0.5% over all marks. AGAINST THE CHECKPOINT TREES, seed mean:
minutes 1.2% ahead at 30 and 1.7% at 36 (all three seeds), level at 42 (+0.6%, seed range
2.5%), 0.5% behind at 24; points 0.5% ahead at 30 and 0.8% at 36; threes 0.5% to 2.6% ahead at
every mark (all seeds); rebounds and assists level. ATTENTION (one seed): 0.7% behind the same
GRU seed on minutes over all marks (1.4% at 36), 0.2% behind on points, level with the
checkpoint trees; no gain. PATH CHECK with three no-history seeds: the GRU is 0.4% ahead of
their mean on minutes over all marks, 2.7% at 36 and 0.7% at 30, level elsewhere; 0.4% ahead
on points. Against expectation: the minute-42 figure landed in the expected band and the
handicap is gone; I expected the seed average 2% to 3.5% ahead of the trees on minutes at 30
to 42 and it is 1.2%, 1.7% and level; attention was expected level or a little ahead and is a
little behind; the higher tree cap was used (2,577) but bought under 0.5% outside minute 42.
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
from torch import nn

from nbaprops import ingamemodel as igm
from nbaprops import possseq as ps
from nbaprops.ingame import CHECKPOINT_MINUTES
from nbaprops.torchmodel import pick_device

SEED = 42
CLIP = 8.0
QUANTILES = igm.QUANTILES
Q_NAMES = igm.Q_NAMES
TARGETS = igm.TARGETS  # minutes, pts, reb, ast, fg3m
N_T, N_Q = len(TARGETS), len(QUANTILES)
READ_MINUTES = list(range(3, 46, 3))
GL = ps.COL["game_left_min"]
N_FEAT = ps.N_IN + len(ps.STATIC_COLUMNS) + len(ps.PRE)  # 48 + 8 + 5 = 61
TRAIN_SEASONS = [2021, 2022, 2023, 2024]
MAX_SECONDS = 1800.0
ATTN_MAX_SECONDS = 1800.0
MODELS_TRAINED = ["gru_s42", "gru_s43", "gru_s44", "nohist", "nohist_s43", "nohist_s44", "attn"]
KIND = {"gru_s42": "gru", "gru_s43": "gru", "gru_s44": "gru", "nohist": "ff", "nohist_s43": "ff",
        "nohist_s44": "ff", "attn": "attn"}  # fmt: skip
SEEDS = {"gru_s42": 42, "gru_s43": 43, "gru_s44": 44, "nohist": 42, "nohist_s43": 43,
         "nohist_s44": 44, "attn": 42}  # fmt: skip
SEED_NAMES = ["gru_s42", "gru_s43", "gru_s44"]
NOHIST_NAMES = ["nohist", "nohist_s43", "nohist_s44"]


@dataclass(frozen=True)
class Config:
    embed: int = 96
    hidden: int = 128
    dropout: float = 0.1
    weight_decay: float = 0.01
    lr: float = 2e-3
    batch_size: int = 128
    max_epochs: int = 40
    patience: int = 4
    max_seconds: float = MAX_SECONDS
    seed: int = SEED
    kind: str = "gru"  # gru, ff or attn
    device: str = "auto"
    loss_steps: int = 0  # 0 = every real step; k = random k steps per sequence in the loss


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------------------
# Data on the device


@dataclass
class Pool:
    """Whole seasons on the device: X float16 (n_steps, 47), Y float32 rest amounts divided
    by the fit standard deviation, S float32 raw per-sequence inputs, and per sequence its
    first step and length."""

    X: torch.Tensor
    Y: torch.Tensor
    S: torch.Tensor
    off: torch.Tensor
    length: torch.Tensor
    season: np.ndarray  # per sequence
    seq: np.ndarray  # per sequence: position in its season's index


@dataclass
class Norm:
    mean: torch.Tensor
    std: torch.Tensor
    smean: torch.Tensor
    sstd: torch.Tensor
    rest_std: torch.Tensor


def make_norm(scaler: ps.Scaler, device) -> Norm:
    def t(a):
        return torch.tensor(np.asarray(a, np.float32), device=device)

    return Norm(t(scaler.mean), t(scaler.std), t(scaler.smean), t(scaler.sstd), t(scaler.rest_std))


def build_pool(seasons: list[ps.SeqSeason], picks: list[np.ndarray], norm: Norm, device) -> Pool:
    """The chosen sequences of each season, their steps copied to the device."""
    xs, ys, ss, offs, lens, sea, seq = [], [], [], [], [], [], []
    base = 0
    rs = norm.rest_std.cpu().numpy()
    for s, ids in zip(seasons, picks, strict=True):
        o = s.index.offset.to_numpy()[ids]
        n = s.index.length.to_numpy()[ids]
        # copy exactly the steps of the chosen sequences (they are contiguous per sequence)
        steps = np.concatenate([np.arange(a, a + b) for a, b in zip(o, n, strict=True)])
        xs.append(torch.from_numpy(np.ascontiguousarray(s.X[steps])))
        ys.append(torch.from_numpy(ps.rest_float(s.Y[steps]) / rs))
        ss.append(torch.from_numpy(s.S[ids].astype(np.float32)))
        new_off = base + np.concatenate([[0], np.cumsum(n)[:-1]])
        offs.append(new_off)
        lens.append(n)
        sea.append(np.full(len(ids), s.season))
        seq.append(np.asarray(ids))
        base += int(n.sum())
    return Pool(
        torch.cat(xs).to(device),
        torch.cat(ys).to(device),
        torch.cat(ss).to(device),
        torch.from_numpy(np.concatenate(offs)).to(device),
        torch.from_numpy(np.concatenate(lens)).to(device),
        np.concatenate(sea),
        np.concatenate(seq),
    )


def assemble(xraw: torch.Tensor, sraw: torch.Tensor, norm: Norm) -> torch.Tensor:
    """(B, T, 60) network input from raw step columns (B, T, 47) and raw statics (B, 8).
    Elementwise per step, so a step's row reads nothing from other steps."""
    z = ((xraw - norm.mean) / norm.std).clamp(-CLIP, CLIP)
    st = ((sraw - norm.smean) / norm.sstd).clamp(-CLIP, CLIP)
    left = sraw[:, None, : len(ps.PRE)] * xraw[:, :, GL : GL + 1] / 48.0 / norm.rest_std
    return torch.cat(
        [z, st[:, None, :].expand(-1, xraw.shape[1], -1), left.clamp(-CLIP, CLIP)], dim=-1
    )


def gather_batch(pool: Pool, ids: torch.Tensor, norm: Norm):
    """x (B, T, 60), y (B, T, 5) scaled rest, mask (B, T) for the sequences `ids`."""
    off, ln = pool.off[ids], pool.length[ids]
    T = int(ln.max())
    ar = torch.arange(T, device=ids.device)
    mask = ar[None, :] < ln[:, None]
    idx = torch.where(mask, off[:, None] + ar[None, :], off[:, None])
    xraw = pool.X[idx].float()
    x = assemble(xraw, pool.S[ids], norm) * mask[..., None]
    y = pool.Y[idx] * mask[..., None]
    return x, y, mask


# ---------------------------------------------------------------------------------------
# Network


class PossNet(nn.Module):
    def __init__(self, cfg: Config, width: int = N_FEAT) -> None:
        super().__init__()
        self.kind = cfg.kind
        self.embed = nn.Sequential(nn.Linear(width, cfg.embed), nn.GELU())
        if cfg.kind == "gru":
            self.core = nn.GRU(cfg.embed, cfg.hidden, batch_first=True)  # unidirectional
        elif cfg.kind == "ff":
            self.core = nn.Sequential(nn.Linear(cfg.embed, cfg.hidden), nn.GELU())
        elif cfg.kind == "attn":
            layer = nn.TransformerEncoderLayer(
                cfg.embed, 4, 192, dropout=cfg.dropout, activation="gelu", batch_first=True,
                norm_first=True,
            )  # fmt: skip
            self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.proj = nn.Linear(cfg.embed, cfg.hidden)
        else:
            raise ValueError(cfg.kind)
        self.drop = nn.Dropout(cfg.dropout)
        self.mix = nn.Sequential(nn.Linear(cfg.hidden + cfg.embed, cfg.hidden), nn.GELU())
        self.head = nn.Linear(cfg.hidden, N_T * N_Q)

    def trunk(self, x: torch.Tensor):
        """(core output, embedding), both (B, T, .). Each step reads steps <= itself only."""
        e = self.embed(x)
        if self.kind == "gru":
            h, _ = self.core(e)
        elif self.kind == "ff":
            h = self.core(e)
        else:
            T = e.shape[1]
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=e.device), 1)
            h = self.proj(self.core(e, mask=causal))
        return h, e

    def readout(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        z = self.mix(self.drop(torch.cat([h, e], dim=-1)))
        raw = self.head(z).reshape(*z.shape[:-1], N_T, N_Q)
        steps = nn.functional.softplus(raw[..., 1:])
        return torch.cat([raw[..., :1], raw[..., :1] + steps.cumsum(dim=-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 5, 19) scaled rest quantiles, non-decreasing in the last axis."""
        return self.readout(*self.trunk(x))

    def forward_at(self, x: torch.Tensor, steps: torch.Tensor, reset: bool = False):
        """Outputs only at `steps` (B, R) long. reset=True (GRU only): the hidden state is
        zero at each of those steps, so the network sees that step alone."""
        rows = torch.arange(x.shape[0], device=x.device)[:, None]
        if not reset:
            h, e = self.trunk(x)
            return self.readout(h[rows, steps], e[rows, steps])
        assert self.kind == "gru"
        e = self.embed(x)[rows, steps]  # (B, R, E)
        h, _ = self.core(e.reshape(-1, 1, e.shape[-1]))
        return self.readout(h.reshape(e.shape[0], e.shape[1], -1), e)


def pinball_loss(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss over real steps, targets and quantiles (scaled units). Padded steps
    are replaced before any arithmetic, so what sits in them cannot reach the loss or the
    gradients."""
    taus = torch.tensor(QUANTILES, dtype=pred.dtype, device=pred.device)
    m = mask[..., None, None]
    p = torch.where(m, pred, torch.zeros_like(pred))
    t = torch.where(mask[..., None], y, torch.zeros_like(y))
    diff = t.unsqueeze(-1) - p
    loss = torch.maximum(taus * diff, (taus - 1) * diff)
    loss = torch.where(m, loss, torch.zeros_like(loss))
    return loss.sum() / (mask.sum() * N_T * N_Q).clamp(min=1)


def sample_mask(mask: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """Keep k random real steps per sequence in the loss (0 = all)."""
    if k <= 0:
        return mask
    r = torch.rand(mask.shape, generator=gen).to(mask.device)
    r = torch.where(mask, r, torch.full_like(r, 2.0))
    kth = r.kthvalue(min(k, mask.shape[1]), dim=1, keepdim=True).values
    return mask & (r <= kth)


# ---------------------------------------------------------------------------------------
# Training


@dataclass
class Fitted:
    net: PossNet
    cfg: Config
    history: list
    best_epoch: int
    seconds: float


def stop_loss(net: PossNet, pool: Pool, ids: torch.Tensor, norm: Norm, size: int = 256) -> float:
    net.eval()
    tot, cnt = 0.0, 0.0
    with torch.no_grad():
        for lo in range(0, len(ids), size):
            b = ids[lo : lo + size]
            x, y, m = gather_batch(pool, b, norm)
            k = float(m.sum())
            tot += float(pinball_loss(net(x), y, m)) * k
            cnt += k
    return tot / max(cnt, 1.0)


def fit(train: Pool, fit_ids: torch.Tensor, stop_ids: torch.Tensor, norm: Norm, cfg: Config,
        log=print) -> Fitted:  # fmt: skip
    seed_everything(cfg.seed)
    device = fit_ids.device
    net = PossNet(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    n = len(fit_ids)
    history, best, best_state, best_epoch = [], np.inf, None, 1
    t0 = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        order = fit_ids[torch.randperm(n, generator=gen).to(device)]
        run, seen = 0.0, 0.0
        for lo in range(0, n, cfg.batch_size):
            x, y, m = gather_batch(train, order[lo : lo + cfg.batch_size], norm)
            lm = sample_mask(m, cfg.loss_steps, gen)
            loss = pinball_loss(net(x), y, lm)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            k = float(lm.sum())
            run += loss.item() * k
            seen += k
            if cfg.max_seconds and time.time() - t0 > cfg.max_seconds * 1.5:
                break
        v = stop_loss(net, train, stop_ids, norm)
        elapsed = time.time() - t0
        history.append((epoch, run / max(seen, 1.0), v, elapsed))
        log(f"epoch {epoch:3d}  train {run / max(seen, 1.0):.4f}  stop {v:.4f}  {elapsed:6.0f} s",
            flush=True)  # fmt: skip
        if v < best:
            best, best_epoch = v, epoch
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            log(f"early stop: no gain for {cfg.patience} epochs")
            break
        if elapsed > cfg.max_seconds:
            log(f"time cap of {cfg.max_seconds:.0f} s reached")
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return Fitted(net, cfg, history, best_epoch, time.time() - t0)


# ---------------------------------------------------------------------------------------
# Prediction at read steps


def predict_rest(net: PossNet, pool: Pool, ids: torch.Tensor, steps: np.ndarray, norm: Norm,
                 reset: bool = False, size: int = 256) -> np.ndarray:  # fmt: skip
    """Rest quantiles in real units at the given steps: (len(ids), R, 5, 19), clipped at 0 and
    sorted. steps (len(ids), R): position within each sequence (a negative one reads step 0;
    the caller overrides those rows)."""
    net.eval()
    out = []
    st = torch.from_numpy(np.maximum(steps, 0).astype(np.int64)).to(ids.device)
    rs = norm.rest_std.cpu().numpy()
    with torch.no_grad():
        for lo in range(0, len(ids), size):
            x, _, _ = gather_batch(pool, ids[lo : lo + size], norm)
            q = net.forward_at(x, st[lo : lo + size], reset=reset)
            out.append(q.float().cpu().numpy())
    q = np.concatenate(out) * rs[None, None, :, None]
    return np.sort(np.clip(q, 0.0, None), axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------------------
# Data setup


def read_steps(ss: ps.SeqSeason, minutes: list[int]) -> np.ndarray:
    """(n_seq, len(minutes)) step of the read at each minute: the clock step possseq put at
    that game minute (it holds the game as it stands at the clock)."""
    return ss.index[[f"clk{m}" for m in minutes]].to_numpy(np.int64)


def checkpoint_rows(tidy: Path) -> pd.DataFrame:
    """One row per 2025 player-game of ingame_predictions.parquet, with its finals and
    pre-game predictions (the like-for-like set)."""
    cols = ["espn_game_id", "espn_player_id", "season", "checkpoint", *ps.FINAL_COLUMNS]
    p = pd.read_parquet(
        tidy / "ingame_predictions.parquet", columns=cols, filters=[("season", "<=", 2025)]
    )
    p = p[p.season <= 2025]
    one = p.drop_duplicates(["espn_game_id", "espn_player_id"]).drop(columns="checkpoint")
    return one.assign(
        espn_game_id=one.espn_game_id.astype(str), espn_player_id=one.espn_player_id.astype(str)
    ).reset_index(drop=True)


def split_ids(tidy: Path) -> pd.Series:
    """fit / stop / calib by game, over the games of ingamemodel's checkpoint table to 2024
    (the same set ingameseq draws from)."""
    d = igm.load_checkpoints(tidy)
    games = d[d.season <= igm.TRAIN_THROUGH].espn_game_id.unique()
    s = igm.split_games(games)
    s.index = s.index.astype(str)
    return s


def setup(tidy: Path, device, smoke: int = 0):
    """Train pool, fit/stop ids, norm, plus the validation sequences' positions."""
    parts = split_ids(tidy)
    seasons = [ps.load_season(tidy, s, mmap=True) for s in TRAIN_SEASONS]
    fit_pick, stop_pick = [], []
    for s in seasons:
        ix = s.index
        part = ix.espn_game_id.astype(str).map(parts)
        has = ix.has_pregame.to_numpy() == 1
        f = np.nonzero((part == "fit").to_numpy() & has)[0]
        o = np.nonzero((part == "stop").to_numpy() & has)[0]
        if smoke:
            f, o = f[: smoke * 21], o[: smoke * 4]
        fit_pick.append(f)
        stop_pick.append(o)
    scaler = ps.Scaler(seasons, fit_pick)
    norm = make_norm(scaler, device)
    picks = [np.concatenate([f, o]) for f, o in zip(fit_pick, stop_pick, strict=True)]
    pool = build_pool(seasons, picks, norm, device)
    n_fit = np.array([len(f) for f in fit_pick])
    n_all = np.array([len(p) for p in picks])
    starts = np.concatenate([[0], np.cumsum(n_all)[:-1]])
    fit_ids = np.concatenate([starts[i] + np.arange(n_fit[i]) for i in range(len(seasons))])
    stop_ids = np.concatenate(
        [starts[i] + n_fit[i] + np.arange(n_all[i] - n_fit[i]) for i in range(len(seasons))]
    )
    return pool, torch.from_numpy(fit_ids).to(device), torch.from_numpy(stop_ids).to(device), norm


def validation_rows(tidy: Path, ss: ps.SeqSeason) -> pd.DataFrame:
    """The like-for-like player-games with their sequence position `pos` and team."""
    rows = checkpoint_rows(tidy)
    ix = ss.index.assign(pos=np.arange(len(ss.index)))
    ix["espn_game_id"] = ix.espn_game_id.astype(str)
    ix["espn_player_id"] = ix.espn_player_id.astype(str)
    keys = ["espn_game_id", "espn_player_id"]
    return rows.merge(ix[[*keys, "pos", "team"]], on=keys, how="left", validate="one_to_one")


def so_far_at(ss: ps.SeqSeason, pos: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """(n, R, 5) so far at each read step: the sequence's final minus its rest there (exact);
    0 where there is no step."""
    off = ss.index.offset.to_numpy()[pos]
    fin = ss.index.loc[pos, ps.FINAL_COLUMNS].to_numpy(np.float64)
    so = np.zeros((len(pos), steps.shape[1], N_T), np.float32)
    for r in range(steps.shape[1]):
        k = steps[:, r]
        has = k >= 0
        rest = np.zeros((len(pos), N_T))
        rest[has] = ps.rest_float(ss.Y[off[has] + k[has]])
        so[:, r, :] = np.where(has[:, None], fin - rest, 0.0)
    return so


def validation_setup(tidy: Path, norm: Norm, device, smoke: int = 0):
    """2025 pool of the like-for-like sequences, their rows (finals) and read steps."""
    ss = ps.load_season(tidy, 2025, mmap=True)
    m = validation_rows(tidy, ss)
    if m.pos.isna().any():
        raise SystemExit(f"{int(m.pos.isna().sum())} validation player-games have no sequence")
    if smoke:
        m = m.iloc[: smoke * 21]
    pos = m.pos.to_numpy(int)
    steps = read_steps(ss, READ_MINUTES)[pos]
    pool = build_pool([ss], [pos], norm, device)
    ids = torch.arange(len(pos), device=device)
    so = so_far_at(ss, pos, steps)
    return pool, ids, m, steps, so


# ---------------------------------------------------------------------------------------
# One model: train, save, predict


def model_dir(tidy: Path, name: str) -> Path:
    return tidy / "possnet" / name


def run_one(tidy: Path, name: str, device_name: str, smoke: int = 0, max_epochs: int | None = None):
    device = pick_device(device_name)
    cfg = replace(Config(), kind=KIND[name], seed=SEEDS[name], device=device_name)
    if name == "attn":
        cfg = replace(cfg, max_seconds=ATTN_MAX_SECONDS)
    if max_epochs:
        cfg = replace(cfg, max_epochs=max_epochs)
    print(f"{name}: kind {cfg.kind}, seed {cfg.seed}, device {device}", flush=True)
    t0 = time.time()
    pool, fit_ids, stop_ids, norm = setup(tidy, device, smoke)
    print(f"fit sequences {len(fit_ids):,}, stop {len(stop_ids):,}, steps in pool "
          f"{len(pool.X):,}; loss steps {'all' if cfg.loss_steps <= 0 else cfg.loss_steps}; "
          f"setup {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    model = fit(pool, fit_ids, stop_ids, norm, cfg)
    print(f"{name}: best epoch {model.best_epoch} of {len(model.history)} run, "
          f"{model.seconds:.0f} s of training on {device}", flush=True)  # fmt: skip
    if smoke:
        print("smoke run: nothing written")
        return model
    d = model_dir(tidy, name)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.net.state_dict(), d / "model.pt")
    np.savez(d / "norm.npz", **{k: v.cpu().numpy() for k, v in vars(norm).items()})
    log = {"name": name, "kind": cfg.kind, "seed": cfg.seed, "best_epoch": model.best_epoch,
           "epochs_run": len(model.history), "seconds": model.seconds,
           "history": model.history, "n_fit": len(fit_ids), "n_stop": len(stop_ids),
           "loss_steps": cfg.loss_steps, "device": str(device)}  # fmt: skip
    (d / "log.json").write_text(json.dumps(log))
    del pool
    predict_validation(tidy, name, model.net, norm, device)
    return model


def predict_validation(tidy: Path, name: str, net: PossNet, norm: Norm, device, reset=False,
                       save_as: str | None = None, smoke: int = 0):  # fmt: skip
    vpool, ids, rows, steps, so = validation_setup(tidy, norm, device, smoke)
    q = predict_rest(net, vpool, ids, steps, norm, reset=reset)
    d = model_dir(tidy, save_as or name)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "rest_q.npy", q)
    print(f"{save_as or name}: rest quantiles at {q.shape[1]} read minutes saved, {q.shape[0]:,}"
          " player-games", flush=True)  # fmt: skip
    return q


def load_net(tidy: Path, name: str, device):
    log = json.loads((model_dir(tidy, name) / "log.json").read_text())
    cfg = replace(Config(), kind=log["kind"])
    net = PossNet(cfg).to(device)
    net.load_state_dict(torch.load(model_dir(tidy, name) / "model.pt", map_location=device))
    z = np.load(model_dir(tidy, name) / "norm.npz")
    norm = Norm(*[torch.tensor(z[k], device=device) for k in
                  ["mean", "std", "smean", "sstd", "rest_std"]])  # fmt: skip
    return net, norm, log


# ---------------------------------------------------------------------------------------
# The predictions file and the sanity table


def final_quantiles(rest_q: np.ndarray, so: np.ndarray) -> np.ndarray:
    """(n, R, 5, 19) FINAL totals: so far + rest quantile (rest >= 0, so not below so far)."""
    return so[..., None] + rest_q


def build_predictions(tidy: Path, names: list[str]) -> pd.DataFrame:
    """Predictions file for the models whose rest_q.npy exist, in the order given."""
    ss = ps.load_season(tidy, 2025, mmap=True)
    m = validation_rows(tidy, ss)
    pos = m.pos.to_numpy(int)
    steps = read_steps(ss, READ_MINUTES)[pos]
    pre = ss.S[pos][:, : len(ps.PRE)].astype(np.float64)
    R = len(READ_MINUTES)
    so = so_far_at(ss, pos, steps)
    none = steps < 0
    print(f"read steps missing (pre-game fallback): {int(none.sum())} of {none.size}")
    n = len(pos)
    base = {
        "espn_game_id": np.repeat(m.espn_game_id.to_numpy(), R),
        "espn_player_id": np.repeat(m.espn_player_id.to_numpy(), R),
        "team": np.repeat(m.team.to_numpy(), R),
        "season": np.full(n * R, 2025, dtype=np.int16),
        "read_minute": np.tile(np.array(READ_MINUTES, dtype=np.int16), n),
        "step": steps.reshape(-1).astype(np.int32),
        "fallback": none.reshape(-1),
    }
    for j, t in enumerate(TARGETS):
        base[f"so_{t}"] = so[:, :, j].reshape(-1)
    for c in ps.FINAL_COLUMNS:
        base[c] = np.repeat(m[c].to_numpy(np.float32), R)
    cols = dict(base)
    for name in names:
        if name == "gru_ens":
            rq = np.mean([np.load(model_dir(tidy, s) / "rest_q.npy") for s in SEED_NAMES], axis=0)
            rq = np.sort(rq, axis=-1)
        else:
            rq = np.load(model_dir(tidy, name) / "rest_q.npy")
        fq = final_quantiles(rq, so)
        # fallback rows: pre-game rule, every quantile the pre-game prediction
        fq = np.where(none[:, :, None, None], pre[:, None, :, None], fq)
        for j, t in enumerate(TARGETS):
            for qi, qn in enumerate(Q_NAMES):
                cols[f"{name}__{t}__{qn}"] = fq[:, :, j, qi].reshape(-1).astype(np.float32)
    return pd.DataFrame(cols)


def sanity_table(tidy: Path, pred: pd.DataFrame, names: list[str]) -> str:
    """Median miss and pinball loss at the seven checkpoints on the ingame_predictions rows,
    the possession models beside the saved boosted trees and checkpoint network."""
    old = pd.read_parquet(
        tidy / "ingame_predictions.parquet",
        columns=["espn_game_id", "espn_player_id", "season", "checkpoint",
                 *[c for c in pd.read_parquet(tidy / "ingame_predictions.parquet").columns
                   if c.startswith(("boosted__", "network__")) and "__mid" not in c]],
        filters=[("season", "<=", 2025)],
    )  # fmt: skip
    old = old[old.season <= 2025]
    old["espn_game_id"] = old.espn_game_id.astype(str)
    old["espn_player_id"] = old.espn_player_id.astype(str)
    key = ["espn_game_id", "espn_player_id"]
    p = pred[pred.read_minute.isin(CHECKPOINT_MINUTES)].rename(
        columns={"read_minute": "checkpoint"}
    )
    p = p.merge(old, on=[*key, "checkpoint"], how="inner", validate="one_to_one")
    lines = [f"rows per checkpoint: {len(p) // len(CHECKPOINT_MINUTES):,}"]
    models = [*names, "boosted", "network"]
    for target in TARGETS:
        actual = p[igm.final_name(target)].to_numpy(float)
        for metric, label in [("median_miss", "median miss"), ("pinball", "pinball loss")]:
            tab = {}
            for mod in models:
                q = p[[f"{mod}__{target}__{qn}" for qn in Q_NAMES]].to_numpy(float)
                vals = []
                for c in CHECKPOINT_MINUTES:
                    k = (p.checkpoint == c).to_numpy()
                    sc = igm.score_rows(actual[k], q[k][:, 9], q[k], target in igm.STATS)
                    vals.append(sc[metric])
                tab[mod] = vals
            t = pd.DataFrame(tab, index=CHECKPOINT_MINUTES)
            t.index.name = "checkpoint"
            lines += ["", f"{label}, {target} (final total; boosted and network are the saved "
                          "checkpoint models):", t.round(3).to_string()]  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Command line


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--device", default="auto")
    p.add_argument("--only", nargs="*", help="train just these (gru_s42 gru_s43 gru_s44 "
                   "nohist attn), or 'reset', or 'assemble'")  # fmt: skip
    p.add_argument("--force", action="store_true", help="retrain even if saved")
    p.add_argument("--smoke", type=int, default=0, help="smoke run: about N games, no writes")
    p.add_argument("--max-epochs", type=int, default=None)
    return p.parse_args(argv)


def do_reset(tidy: Path, device_name: str) -> None:
    device = pick_device(device_name)
    net, norm, _ = load_net(tidy, "gru_s42", device)
    predict_validation(tidy, "gru_s42", net, norm, device, reset=True, save_as="gru_reset")


def do_assemble(tidy: Path) -> None:
    names = ["gru_s42", "gru_s43", "gru_s44", "gru_ens", "nohist", "gru_reset"]
    for extra in ["nohist_s43", "nohist_s44", "attn"]:
        if (model_dir(tidy, extra) / "rest_q.npy").exists():
            names.append(extra)
    for n in names:
        if n != "gru_ens" and not (model_dir(tidy, n) / "rest_q.npy").exists():
            raise SystemExit(f"{n} has no saved predictions yet")
    pred = build_predictions(tidy, names)
    pred.to_parquet(tidy / "possession_predictions.parquet", index=False)
    print(f"wrote possession_predictions.parquet: {len(pred):,} rows, {pred.shape[1]} columns")
    pd.set_option("display.width", 220)
    print(sanity_table(tidy, pred, names))


def main(argv=None) -> int:
    args = parse(argv)
    tidy = Path(args.tidy_dir)
    todo = args.only
    if todo is None:
        todo = [*MODELS_TRAINED, "reset", "assemble"]
    for name in todo:
        if name in MODELS_TRAINED:
            done = (model_dir(tidy, name) / "rest_q.npy").exists()
            if done and not args.force and not args.smoke:
                print(f"{name}: already trained, skipped (use --force)")
                continue
            run_one(tidy, name, args.device, args.smoke, args.max_epochs)
        elif name == "reset":
            do_reset(tidy, args.device)
        elif name == "assemble":
            do_assemble(tidy)
        else:
            raise SystemExit(f"unknown step {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
