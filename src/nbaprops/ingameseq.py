"""Entry point: python -m nbaprops.ingameseq [--tidy-dir data/tidy_long]

In-game sequence network (work plan step 3). A small GRU reads the checkpoints of one
player-game in order (game minutes 6, 12, ..., 42: up to seven steps) and at every step
predicts the REST-of-game amount of pts, reb, ast, fg3m and minutes as 19 quantiles
(5% ... 95%, the grid of nbaprops.torchmodel). Final = so far + rest.

    uv run --group model --group torch python -m nbaprops.ingameseq --tidy-dir data/tidy_long

Same data, rows, split, inputs and scoring as nbaprops.ingamemodel (imported, not copied):
- season labels are end years; rows with season > 2025 are dropped in the parquet read.
  Train through 2024, validate on 2025. Pre-game predictions come ONLY from
  walkforward_ahead.parquet (the ahead model, no night-of-game inputs), so the network
  trains on 2021-2024 player-games that have one.
- Inputs at a step are ingamemodel.FEATURES (so far, last stretch, fouls, margin, floor
  time, the pre-game predictions and their share-left forms, the checkpoint), built from
  checkpoint-time columns only. rest_ and final_ columns are targets only.
- Train games are cut by game into fit 80% / stop 10% / calib 10% (ingamemodel.split_games,
  seed 42). The network fits on 'fit', stops early on 'stop' (a held-out slice of TRAIN
  games, never 2025), and does not use 'calib' (it learns its ranges from quantile loss).
  All checkpoints of a game share one part, and one sequence is one player-game.
- Inputs are standardised with the mean and standard deviation of the fit rows only,
  clipped to +-8; blanks (none expected) are set to 0 after standardising.

Network: Linear -> GELU -> one-layer unidirectional GRU -> [GRU state, input embedding]
-> Linear -> GELU -> one head of 5 targets x 19 quantiles. The output at step t depends on
steps <= t only (unidirectional GRU, the skip connection reads step t itself): tested. Each
target's quantiles are the lowest value plus non-negative softplus steps added up, so they
are ordered by construction; they are also sorted and clipped at 0 when read out. Targets
are rest amounts divided by their fit standard deviation. Pinball loss over the steps that
exist. AdamW, seed 42, early stopping on the 'stop' games' pinball loss (best weights
kept), a wall-clock cap of 30 minutes of training. Device: MPS if available (torchmodel's
pick_device).

Writes: network columns (network__<target>__mid = so far + median rest, __q05 ... __q95,
FINAL totals) into data/tidy_long/ingame_predictions.parquet (the tree columns are read
from the existing file, the trees are not refitted) and rescored ingame_scores.parquet
with the same ingamemodel.score_table. The network's "mid" is the median.

Expected (written 2026-12-03, before the first real run): trees and network within about 1%
of each other on average miss of the final total at every checkpoint and target (the
network a little worse or level; it has about 90,000 sequences against the trees' 600,000
rows, but sees the path); both beat the straight line at every checkpoint. Share inside
the 10%-90% range 78% to 82%, a little more scatter than the trees' (no calibration slice).
The path should help most at 12 to 30 minutes and for minutes; at 42 the trees' lead
(17.8% over the line on points) may not be matched. No claim that the network wins.

Observed (2026-12-03, ahead pre-game predictions, 2025 validation, 192,605 rows): 86,735 fit
sequences, 10,782 stop sequences; best epoch 31 of 37 run (early stop, patience 6), 40 s of
training on MPS. The scores table's "miss" is the miss of each model's own middle, which is the
MEAN for the trees and the line (poisson / least squares) but the MEDIAN for the network, so
for counts it flatters the network (points at 42 minutes: 1.209 against the trees' 1.338; fg3m
0.159 against 0.234). On the same footing, the median of each model's 19 quantiles, the trees
and the network are level: points 4.239 / 4.255 at 6, 3.067 / 3.066 at 24, 2.075 / 2.072 at 36,
1.199 / 1.209 at 42; minutes 4.441 / 4.436 at 6, 2.452 / 2.427 at 36, 1.202 / 1.211 at 42
(trees / network). Pinball loss (the like-for-like score of a range) is within 1% for most
cells (points 1.086 / 1.084 over all checkpoints), the network a little lower from 18 to 36
and a little higher at 42 for points and minutes. Inclusive cover80 in ingame_scores is not
comparable for the network (its quantiles are continuous, the counts are whole numbers: points
at 42 shows 0.601); with torchmodel's randomised position the network's share inside the
10%-90% range is 0.79 to 0.86 over targets and checkpoints (trees 0.77 to 0.83).

Rerun order: nbaprops.ingamemodel rewrites the predictions and scores files from scratch and
drops the network columns, so run nbaprops.ingameseq after it. The scores file now also has
median_miss and cover80_random (ingamemodel.score_rows), the like-for-like columns for the
network; eda/ingame_scores.py draws its tables and chart from those.

Against expectation: the within-1% match held on pinball and on median miss; the network
was not worse, as guessed, but level. Both beat the line at every checkpoint. Not tested:
whether the path matters (no ablation with only the last step).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from nbaprops import ingamemodel as igm
from nbaprops.ingame import CHECKPOINT_MINUTES
from nbaprops.torchmodel import pick_device

SEED = 42
CLIP = 8.0
QUANTILES = igm.QUANTILES
TARGETS = igm.TARGETS
N_STEPS = len(CHECKPOINT_MINUTES)
STEP_OF = {c: i for i, c in enumerate(CHECKPOINT_MINUTES)}
NAME = "network"
MAX_SECONDS = 1800.0


@dataclass(frozen=True)
class Config:
    embed: int = 96
    hidden: int = 128
    dropout: float = 0.1
    weight_decay: float = 0.01
    lr: float = 2e-3
    batch_size: int = 512
    max_epochs: int = 80
    patience: int = 6
    max_seconds: float = MAX_SECONDS
    seed: int = SEED
    device: str = "auto"


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------- data


class Scaler:
    """Mean and standard deviation from the fit rows only."""

    def __init__(self, x: pd.DataFrame) -> None:
        a = x[igm.FEATURES].to_numpy(np.float32)
        with np.errstate(all="ignore"):
            mean, std = np.nanmean(a, axis=0), np.nanstd(a, axis=0)
        self.mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        self.std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        a = x[igm.FEATURES].to_numpy(np.float32)
        z = np.clip((a - self.mean) / self.std, -CLIP, CLIP)
        z[np.isnan(a)] = 0.0
        return z.astype(np.float32)


@dataclass
class Seqs:
    x: np.ndarray  # (n_seq, steps, features), scaled
    mask: np.ndarray  # (n_seq, steps) True where the checkpoint row exists
    y: np.ndarray | None  # (n_seq, steps, targets) rest amounts, real units (0 where absent)
    seq: np.ndarray  # per source row: its sequence
    step: np.ndarray  # per source row: its step


def build_sequences(d: pd.DataFrame, scaler: Scaler, with_targets: bool = True) -> Seqs:
    """Arrange rows (one per player per game per checkpoint) into padded sequences."""
    x_rows = scaler.transform(igm.make_features(d))
    key = d.espn_game_id.astype(str) + "_" + d.espn_player_id.astype(str)
    seq, _ = pd.factorize(key)
    step = d.checkpoint.map(STEP_OF).to_numpy()
    n = int(seq.max()) + 1 if len(seq) else 0
    x = np.zeros((n, N_STEPS, x_rows.shape[1]), np.float32)
    mask = np.zeros((n, N_STEPS), bool)
    x[seq, step] = x_rows
    mask[seq, step] = True
    y = None
    if with_targets:
        y = np.zeros((n, N_STEPS, len(TARGETS)), np.float32)
        y[seq, step] = d[[igm.rest_name(t) for t in TARGETS]].to_numpy(np.float32)
    return Seqs(x, mask, y, seq, step)


# ---------------------------------------------------------------------- network


class SeqNet(nn.Module):
    def __init__(self, width: int, cfg: Config) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(width, cfg.embed), nn.GELU())
        self.gru = nn.GRU(cfg.embed, cfg.hidden, batch_first=True)  # unidirectional: causal
        self.drop = nn.Dropout(cfg.dropout)
        self.mix = nn.Sequential(nn.Linear(cfg.hidden + cfg.embed, cfg.hidden), nn.GELU())
        self.head = nn.Linear(cfg.hidden, len(TARGETS) * len(QUANTILES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, steps, targets, quantiles) in scaled units, non-decreasing in quantiles."""
        e = self.embed(x)
        h, _ = self.gru(e)
        z = self.mix(self.drop(torch.cat([h, e], dim=-1)))
        raw = self.head(z).reshape(x.shape[0], x.shape[1], len(TARGETS), len(QUANTILES))
        steps = nn.functional.softplus(raw[..., 1:])
        return torch.cat([raw[..., :1], raw[..., :1] + steps.cumsum(dim=-1)], dim=-1)


def pinball(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, taus) -> torch.Tensor:
    """Mean pinball loss over existing steps, targets and quantiles."""
    diff = y.unsqueeze(-1) - pred
    loss = torch.maximum(taus * diff, (taus - 1) * diff).mean(dim=-1).mean(dim=-1)
    m = mask.to(loss.dtype)
    return (loss * m).sum() / m.sum().clamp(min=1.0)


@dataclass
class Fitted:
    net: SeqNet
    scaler: Scaler
    scale: np.ndarray
    cfg: Config
    device: torch.device
    history: list  # (epoch, train loss, stop loss, seconds)
    best_epoch: int
    seconds: float


def fit(train: Seqs, stop: Seqs, scaler: Scaler, cfg: Config, log=print) -> Fitted:
    """Train on `train`; keep the weights of the epoch with the lowest `stop` loss."""
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    obs = train.y[train.mask]
    scale = np.maximum(obs.std(axis=0), 1e-3).astype(np.float32)

    def tensors(s: Seqs):
        return (
            torch.from_numpy(s.x).to(device),
            torch.from_numpy(s.y / scale).to(device),
            torch.from_numpy(s.mask).to(device),
        )

    x, y, m = tensors(train)
    vx, vy, vm = tensors(stop)
    net = SeqNet(x.shape[2], cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    taus = torch.tensor(QUANTILES, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(cfg.seed)
    n = len(x)
    history, best, best_state, best_epoch = [], np.inf, None, 1
    t0 = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        order = torch.randperm(n, generator=gen).to(device)
        run = 0.0
        for lo in range(0, n, cfg.batch_size):
            b = order[lo : lo + cfg.batch_size]
            loss = pinball(net(x[b]), y[b], m[b], taus)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            tot, cnt = 0.0, 0.0
            for lo in range(0, len(vx), 2048):
                sl = slice(lo, lo + 2048)
                k = float(vm[sl].sum())
                tot += float(pinball(net(vx[sl]), vy[sl], vm[sl], taus)) * k
                cnt += k
            v = tot / max(cnt, 1.0)
        elapsed = time.time() - t0
        history.append((epoch, run / n, v, elapsed))
        log(f"epoch {epoch:3d}  train {run / n:.4f}  stop {v:.4f}  {elapsed:6.0f} s", flush=True)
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
    return Fitted(net, scaler, scale, cfg, device, history, best_epoch, time.time() - t0)


def predict_rest(model: Fitted, s: Seqs) -> np.ndarray:
    """(sequences, steps, targets, 19) rest quantiles, real units, sorted, not below 0."""
    model.net.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(s.x), 4096):
            xb = torch.from_numpy(s.x[lo : lo + 4096]).to(model.device)
            out.append(model.net(xb).cpu().numpy())
    q = np.concatenate(out) if out else np.zeros((0, N_STEPS, len(TARGETS), len(QUANTILES)))
    q = np.clip(q * model.scale[None, None, :, None], 0.0, None)
    return np.sort(q, axis=-1)


# ---------------------------------------------------------------------- the run


def network_columns(model: Fitted, d: pd.DataFrame) -> dict:
    """network__<target>__mid / __qNN as FINAL totals, aligned to the rows of `d`."""
    s = build_sequences(d, model.scaler, with_targets=False)
    q = predict_rest(model, s)
    rows = q[s.seq, s.step]  # (rows, targets, 19)
    cols = {}
    med = QUANTILES.index(0.5)
    for i, target in enumerate(TARGETS):
        so = d[igm.so_far_name(target)].to_numpy(float)
        cols[f"{NAME}__{target}__mid"] = (so + rows[:, i, med]).astype("float32")
        for j, qn in enumerate(igm.Q_NAMES):
            cols[f"{NAME}__{target}__{qn}"] = (so + rows[:, i, j]).astype("float32")
    return cols


def prepare(tidy: Path, sample_games: int = 0):
    d = igm.load_checkpoints(tidy)
    d = igm.add_pregame(igm.add_usual(d), tidy, tip_off=False)
    if sample_games:
        keep = d.drop_duplicates("espn_game_id").groupby("season").head(sample_games)
        d = d[d.espn_game_id.isin(keep.espn_game_id)]
    games = d[d.season <= igm.TRAIN_THROUGH].espn_game_id.unique()
    parts = igm.split_games(games)
    d = d.assign(part=d.espn_game_id.map(parts))
    train = d[d.season <= igm.TRAIN_THROUGH]
    has_pre = train.pred_minutes.notna()
    fit_rows = train[(train.part == "fit") & has_pre]
    stop_rows = train[(train.part == "stop") & has_pre]
    valid = d[(d.season == igm.VALIDATION) & d.pred_minutes.notna() & d.usual_minutes.notna()]
    return fit_rows, stop_rows, valid


def merge_into_predictions(pred: pd.DataFrame, valid: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """Add the network columns to the tree predictions, matched on game, player, checkpoint."""
    key = ["espn_game_id", "espn_player_id", "checkpoint"]
    new = pd.concat([valid[key].reset_index(drop=True), pd.DataFrame(cols)], axis=1)
    pred = pred[[c for c in pred.columns if not c.startswith(f"{NAME}__")]]
    out = pred.merge(new, on=key, how="left", validate="one_to_one")
    assert len(out) == len(pred)
    assert out[f"{NAME}__pts__mid"].notna().all(), "validation rows do not match the file"
    return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tidy-dir", default="data/tidy_long")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--dev",
        action="store_true",
        help="dev fold (train through 2022-23, score 2023-24); reads and writes "
        "<out-dir>/ingame_predictions_dev.parquet (run ingamemodel --dev first)",
    )
    p.add_argument("--out-dir", default=None, help="default: tidy dir; --dev: data/ingame_dev")
    p.add_argument("--max-epochs", type=int, default=Config.max_epochs)
    p.add_argument("--sample-games", type=int, default=0, help="smoke run: N games per season")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse(argv)
    tidy = Path(args.tidy_dir)
    if args.dev:
        igm.set_dev_fold()
    out_dir = Path(args.out_dir or (igm.DEV_OUT_DIR if args.dev else args.tidy_dir))
    suffix = igm.output_names(args.dev)
    cfg = replace(Config(), device=args.device, max_epochs=args.max_epochs)
    fit_rows, stop_rows, valid = prepare(tidy, args.sample_games)
    print(
        "pre-game predictions from walkforward_ahead.parquet (ahead model); seasons "
        f"{fit_rows.season.min()} to {valid.season.max()}; device {pick_device(cfg.device)}",
        flush=True,
    )
    scaler = Scaler(igm.make_features(fit_rows))
    tr, st = build_sequences(fit_rows, scaler), build_sequences(stop_rows, scaler)
    print(f"sequences: fit {len(tr.x):,}, stop {len(st.x):,}, validation rows {len(valid):,}")
    model = fit(tr, st, scaler, cfg)
    print(
        f"\nbest epoch {model.best_epoch} of {len(model.history)} run, "
        f"{model.seconds:.0f} s of training on {model.device}"
    )
    cols = network_columns(model, valid)
    if args.sample_games:
        print("smoke run: nothing written")
        return
    pred = merge_into_predictions(
        pd.read_parquet(out_dir / f"ingame_predictions{suffix}.parquet"), valid, cols
    )
    scores = igm.score_table(pred)
    pd.set_option("display.width", 200)
    models = ["linear", "pregame", "boosted", NAME]
    for metric in ["miss", "median_miss", "pinball", "cover80", "cover80_random"]:
        for target in TARGETS:
            t = scores[scores.target == target].pivot(
                index="checkpoint", columns="model", values=metric
            )[models]
            print(f"\n{metric}, {target} (checkpoint 0 = all checkpoints):")
            print(t.round(3).to_string())
    pred.to_parquet(out_dir / f"ingame_predictions{suffix}.parquet", index=False)
    scores.to_parquet(out_dir / f"ingame_scores{suffix}.parquet", index=False)
    print(f"\nwrote ingame_predictions{suffix} and ingame_scores{suffix} (with the network)")


if __name__ == "__main__":
    main()
