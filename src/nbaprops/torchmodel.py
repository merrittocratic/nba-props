"""PyTorch model 1: one network for minutes, points, rebounds, assists and threes.

    uv run --group model --group torch python -m nbaprops.torchmodel --tidy-dir data/tidy_long
    ... --features names.txt          one feature name per line (default: the whole dictionary)
    ... --compare-boosted             boosted trees with each range shape vs the network
    ... --smoke                       2 epochs on 30,000 training rows, timing only

The network reads the standardised features (blanks filled after standardising, plus a
missing-value indicator for every feature that has blanks in training), a learned vector
for the player, shared layers, and one head per target. Each head outputs 19 quantiles
(5%, 10%, ... 95%) of the result, trained with pinball loss, so the width of the range
depends on the features instead of on a fixed shape.

Choices:
- Quantile crossing: each head predicts the lowest quantile plus non-negative steps
  (softplus), added up. The quantiles are therefore ordered by construction, so the loss is
  always computed on a valid range and nothing has to be sorted afterwards. Results cannot
  be negative, so predictions are clipped at 0 (clipping keeps the order).
- Targets are divided by their training standard deviation so the five pinball losses are
  comparable and no head dominates the shared layers. Reported numbers are in real units.
- Players: a vector per espn_player_id seen in training. Slot 0 is "unknown"; a small share
  of training rows is mapped to it at random so it learns, and players unseen in training
  use it at prediction time.
- Epochs: fit on seasons <= 2023, early-stop on 2024 by pinball loss, refit on seasons
  <= 2024 for that many epochs, score once on 2025. THERE IS NO TEST-SEASON CODE PATH:
  rows with season > 2025 are dropped right after loading.

Expected (written before any training, 2026-12-02): about level with the boosted trees on
the average miss, not better (boosted validation miss on the 765-feature table: minutes
4.340, points 4.406, rebounds 1.837, assists 1.292, threes 0.877). Any gain shows in the
ranges (share of results inside the 10% to 90% range closer to 80%, lower pinball loss),
because the EDA found features that change how far results spread without moving the
average (catalog D1, D2, D4, D6) and the current range shapes cannot use them.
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

from nbaprops import statmodel
from nbaprops.statmodel import COMBOS, STATS, TARGETS, TRAIN_THROUGH, VALIDATION

QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]  # 5%, 10%, ... 95%
MEDIAN = QUANTILES.index(0.5)
KEYS = ["espn_game_id", "espn_player_id", "player_name", "player_key", "team", "opponent",
        "tip_utc", "season", "season_type"]  # fmt: skip
INTEGER_TARGETS = set(STATS)  # minutes is a decimal
UNKNOWN = 0  # the "unknown player" slot
CLIP = 8.0  # standardised values are clipped to +-CLIP
SEED = 42


@dataclass(frozen=True)
class Config:
    hidden: tuple[int, ...] = (512, 256, 256)
    dropout: float = 0.2
    weight_decay: float = 0.01
    lr: float = 1e-3
    batch_size: int = 1024
    player_dim: int = 24
    unknown_share: float = 0.03  # share of training rows mapped to the unknown slot
    max_epochs: int = 40
    patience: int = 5
    seed: int = SEED
    device: str = "auto"


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------- data


def load_table(tidy: Path, features: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    """The wide table without any season after the validation season, and the feature list."""
    table = pd.read_parquet(tidy / "features_wide.parquet")
    table = table[table.season <= VALIDATION].reset_index(drop=True)  # no test-season rows
    if features is None:
        features = list(pd.read_parquet(tidy / "features_wide_dictionary.parquet").name)
    missing = [f for f in features if f not in table.columns]
    if missing:
        raise SystemExit(f"{len(missing)} features not in the table, e.g. {missing[:5]}")
    return table, features


def read_features(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


class Preprocessor:
    """Standardise, fill blanks with 0 after standardising, flag blanks. Fitted on train."""

    def __init__(self, train: pd.DataFrame, features: list[str]) -> None:
        self.features = list(features)
        x = train[self.features].to_numpy(np.float32)
        with np.errstate(all="ignore"):
            mean = np.nanmean(x, axis=0)
            std = np.nanstd(x, axis=0)
        self.mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        self.std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
        self.flagged = np.flatnonzero(np.isnan(x).any(axis=0))  # blanks seen in training

    @property
    def width(self) -> int:
        return len(self.features) + len(self.flagged)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.features].to_numpy(np.float32)
        blank = np.isnan(x)
        z = np.clip((x - self.mean) / self.std, -CLIP, CLIP)
        z[blank] = 0.0
        return np.hstack([z, blank[:, self.flagged].astype(np.float32)])


# ---------------------------------------------------------------------- network


class QuantileNet(nn.Module):
    def __init__(self, width: int, n_players: int, cfg: Config, n_targets: int = len(TARGETS)):
        super().__init__()
        self.players = nn.Embedding(n_players + 1, cfg.player_dim)  # slot 0 is unknown
        layers, size = [], width + cfg.player_dim
        for h in cfg.hidden:
            layers += [nn.Linear(size, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(cfg.dropout)]
            size = h
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(size, len(QUANTILES)) for _ in range(n_targets)])

    def forward(self, x: torch.Tensor, player: torch.Tensor) -> torch.Tensor:
        """(rows, targets, quantiles), in scaled units, non-decreasing along the last axis."""
        h = self.trunk(torch.cat([x, self.players(player)], dim=1))
        out = []
        for head in self.heads:
            raw = head(h)
            steps = nn.functional.softplus(raw[:, 1:])  # lowest quantile + non-negative steps
            out.append(torch.cat([raw[:, :1], raw[:, :1] + steps.cumsum(dim=1)], dim=1))
        return torch.stack(out, dim=1)


def pinball(pred: torch.Tensor, y: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """Pinball loss per row and target, averaged over quantiles. pred (n,T,Q), y (n,T)."""
    diff = y.unsqueeze(2) - pred
    return torch.maximum(taus * diff, (taus - 1) * diff).mean(dim=2)


@dataclass
class Fitted:
    net: QuantileNet
    prep: Preprocessor
    player_index: dict
    scale: np.ndarray  # per-target training standard deviation
    cfg: Config
    device: torch.device
    history: list  # (epoch, train loss, validation loss or nan)
    best_epoch: int


def player_ids(df: pd.DataFrame, index: dict) -> np.ndarray:
    return df.espn_player_id.map(index).fillna(UNKNOWN).to_numpy(np.int64).copy()


def fit(
    train: pd.DataFrame,
    features: list[str],
    cfg: Config,
    epochs: int | None = None,
    valid: pd.DataFrame | None = None,
) -> Fitted:
    """Train on `train`. With `valid`, track its pinball loss and keep the best epoch's
    weights (stopping after `cfg.patience` epochs without improvement). With `epochs`,
    train exactly that many epochs. All statistics come from `train` only."""
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    prep = Preprocessor(train, features)
    index = {p: i + 1 for i, p in enumerate(sorted(train.espn_player_id.unique()))}
    scale = np.maximum(train[TARGETS].to_numpy(np.float32).std(axis=0), 1e-3)

    def tensors(df):
        x = torch.from_numpy(prep.transform(df)).to(device)
        p = torch.from_numpy(player_ids(df, index)).to(device)
        y = torch.from_numpy(df[TARGETS].to_numpy(np.float32) / scale).to(device)
        return x, p, y

    x, p, y = tensors(train)
    vx = tensors(valid) if valid is not None else None
    net = QuantileNet(prep.width, len(index), cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    taus = torch.tensor(QUANTILES, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(cfg.seed)  # shuffling and unknown-player draws
    n, total = len(train), (epochs or cfg.max_epochs)
    history, best, best_state, best_epoch = [], np.inf, None, total
    for epoch in range(1, total + 1):
        net.train()
        order = torch.randperm(n, generator=gen).to(device)
        drop = (torch.rand(n, generator=gen) < cfg.unknown_share).to(device)
        run = 0.0
        for lo in range(0, n, cfg.batch_size):
            b = order[lo : lo + cfg.batch_size]
            pid = torch.where(drop[b], torch.zeros_like(p[b]), p[b])
            loss = pinball(net(x[b], pid), y[b], taus).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item() * len(b)
        v = float("nan")
        if vx is not None:
            net.eval()
            with torch.no_grad():
                v = float(_batched_loss(net, vx, taus, cfg.batch_size * 4))
        history.append((epoch, run / n, v))
        if vx is not None and epochs is None:
            if v < best:
                best, best_epoch = v, epoch
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            elif epoch - best_epoch >= cfg.patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    elif epochs is None:
        best_epoch = len(history)
    return Fitted(net, prep, index, scale, cfg, device, history, best_epoch)


def _batched_loss(net, data, taus, size: int) -> torch.Tensor:
    x, p, y = data
    total = torch.zeros((), device=x.device)
    for lo in range(0, len(x), size):
        total += pinball(net(x[lo : lo + size], p[lo : lo + size]), y[lo : lo + size], taus).sum()
    return total / (len(x) * y.shape[1])


def predict(model: Fitted, df: pd.DataFrame) -> np.ndarray:
    """Quantiles in real units, shape (rows, targets, 19), ordered and not below 0."""
    model.net.eval()
    x = torch.from_numpy(model.prep.transform(df)).to(model.device)
    p = torch.from_numpy(player_ids(df, model.player_index)).to(model.device)
    out = []
    with torch.no_grad():
        for lo in range(0, len(df), 4096):
            out.append(model.net(x[lo : lo + 4096], p[lo : lo + 4096]).cpu().numpy())
    q = np.concatenate(out) if out else np.zeros((0, len(TARGETS), len(QUANTILES)), np.float32)
    return np.clip(q * model.scale[None, :, None], 0, None)


# ---------------------------------------------------------------------- scoring


def pinball_np(actual, quantiles: np.ndarray) -> float:
    """Pinball loss averaged over rows and the 19 quantiles. quantiles (rows, 19)."""
    diff = np.asarray(actual, float)[:, None] - quantiles
    taus = np.array(QUANTILES)[None, :]
    return float(np.maximum(taus * diff, (taus - 1) * diff).mean())


def cdf_at(quantiles: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(result <= x) read off the 19 quantiles by straight lines between them.

    Level 0 and level 1 get knots one adjacent-spacing beyond the 5% and 95% points, so
    each outer 5% of probability spreads over a width like its neighbour's. A run of tied
    quantiles is a jump in the cdf."""
    q = np.asarray(quantiles, float)
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], QUANTILES, [1.0]])
    x = np.asarray(x, float)
    idx = np.clip((knots <= x[:, None]).sum(axis=1), 1, len(levels) - 1)
    rows = np.arange(len(x))
    lo_v, hi_v = knots[rows, idx - 1], knots[rows, idx]
    width = hi_v - lo_v
    frac = np.where(width > 0, (x - lo_v) / np.where(width > 0, width, 1.0), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    return levels[idx - 1] + frac * (levels[idx] - levels[idx - 1])


def quantile_report(actual, quantiles: np.ndarray, integer: bool, seed: int = SEED) -> dict:
    """Same measures as statmodel.range_report, from a 19-quantile table.

    A count result y takes the whole stretch of the cdf between y - 0.5 and y + 0.5 and
    lands at a random place in it (the randomised position of range_report); a decimal
    result lands at its cdf value."""
    y = np.asarray(actual, float)
    if integer:
        below, above = cdf_at(quantiles, y - 0.5), cdf_at(quantiles, y + 0.5)
        below = np.where(y <= 0, 0.0, below)
        pos = below + np.random.default_rng(seed).uniform(size=len(y)) * (above - below)
    else:
        pos = cdf_at(quantiles, y)
    return {
        "miss (50% point)": float(np.abs(y - quantiles[:, MEDIAN]).mean()),
        "pinball loss": pinball_np(y, quantiles),
        "below 10%": float((pos < 0.1).mean()),
        "below 50%": float((pos < 0.5).mean()),
        "below 90%": float((pos < 0.9).mean()),
        "inside 80% range": float(((pos >= 0.1) & (pos < 0.9)).mean()),
    }


def report(df: pd.DataFrame, q: np.ndarray) -> pd.DataFrame:
    """One row per target, plus the mean-of-quantiles miss and the two combined totals."""
    rows = {}
    for i, t in enumerate(TARGETS):
        rows[t] = quantile_report(df[t].to_numpy(), q[:, i, :], t in INTEGER_TARGETS)
        rows[t]["miss (mean of quantiles)"] = float(
            np.abs(df[t].to_numpy() - q[:, i, :].mean(axis=1)).mean()
        )
    for name, parts in COMBOS.items():
        actual = df[parts].sum(axis=1).to_numpy()
        med = sum(q[:, TARGETS.index(p), MEDIAN] for p in parts)
        mean = sum(q[:, TARGETS.index(p), :].mean(axis=1) for p in parts)
        rows[f"{name} (sum of medians)"] = {
            "miss (50% point)": float(np.abs(actual - med).mean()),
            "miss (mean of quantiles)": float(np.abs(actual - mean).mean()),
        }
    return pd.DataFrame(rows).T


def quantile_frame(df: pd.DataFrame, q: np.ndarray) -> pd.DataFrame:
    cols = {
        f"{t}_q{round(tau * 100):02d}": q[:, i, j]
        for i, t in enumerate(TARGETS)
        for j, tau in enumerate(QUANTILES)
    }
    keys = [c for c in KEYS if c in df.columns]
    return pd.concat([df[keys + TARGETS].reset_index(drop=True), pd.DataFrame(cols)], axis=1)


# ---------------------------------------------------------------------- the run


def split(table: pd.DataFrame):
    """(inner train <= 2023, early-stop 2024, train <= 2024, validation 2025)."""
    s = table.season
    return (
        table[s <= TRAIN_THROUGH - 1],
        table[s == TRAIN_THROUGH],
        table[s <= TRAIN_THROUGH],
        table[s == VALIDATION],
    )


def run_network(table, features, cfg: Config, log=print) -> tuple[pd.DataFrame, np.ndarray, Fitted]:
    """Choose the epoch count inside the training seasons, refit, predict validation."""
    inner, stop, train, valid = split(table)
    first = fit(inner, features, cfg, valid=stop)
    log(f"epochs chosen on {TRAIN_THROUGH}: {first.best_epoch} of {len(first.history)} run")
    if first.best_epoch >= cfg.max_epochs:
        log("the loss was still falling at the epoch cap: raise --max-epochs")
    final = fit(train, features, cfg, epochs=first.best_epoch)
    return valid, predict(final, valid), final


def first_half_mask(valid: pd.DataFrame) -> np.ndarray:
    """True for the first half of the validation season (as statmodel.final_predictions)."""
    return (valid.tip_utc.rank(method="first") <= len(valid) / 2).to_numpy()


def compare_boosted(table, features, cfg: Config, log=print, net_q=None) -> pd.DataFrame:
    """Boosted means with each range shape, and the network, on the same rows.

    Heavy: five boosted fits and two network fits. The range shapes are fitted on the
    first half of the validation season and scored on the second half, as in
    statmodel.compare_shapes. Each shape's cdf is turned into the 19 quantiles (smallest k
    with cdf >= q) and every row of the output is scored by quantile_report, so the
    measures are identical. The network's quantiles for the same second-half rows are
    scored the same way."""
    _, _, train, valid = split(table)
    valid = valid.reset_index(drop=True)
    if net_q is None:
        _, net_q, _ = run_network(table, features, cfg, log)
    mean = {t: statmodel.fit_predict("boosted", t, train, valid, features) for t in TARGETS}
    first = first_half_mask(valid)
    a, b = first, ~first
    rows = {}
    for stat in STATS:
        actual = valid[stat].to_numpy(float)
        top = int(actual.max()) + 2
        for shape in statmodel.RANGE_SHAPES:
            cdf = statmodel.range_cdf(
                shape, actual[a], mean[stat][a], mean["minutes"][a],
                mean[stat][b], mean["minutes"][b], top,
            )  # fmt: skip
            top = cdf.shape[1] - 1  # a quantile the grid never reaches sits at its top
            q = np.stack(
                [
                    np.where(cdf[:, -1] >= tau, (cdf >= tau).argmax(axis=1), top)
                    for tau in QUANTILES
                ],
                axis=1,
            ).astype(float)
            rows[(stat, f"boosted, {shape}")] = quantile_report(actual[b], q, True)
        i = TARGETS.index(stat)
        rows[(stat, "network")] = quantile_report(actual[b], net_q[b, i, :], True)
    out = pd.DataFrame(rows).T
    out.index.names = ["target", "model"]
    return out


def smoke(table, features, cfg: Config, rows: int = 30000, epochs: int = 2, log=print) -> None:
    """Timing only: a few epochs on a sample of training-season rows. Prints no scores."""
    train = table[table.season <= TRAIN_THROUGH]
    train = train.sample(min(rows, len(train)), random_state=SEED).reset_index(drop=True)
    t0 = time.time()
    model = fit(train, features, cfg, epochs=epochs)
    sec = (time.time() - t0) / epochs
    log(f"smoke: {len(train)} rows, {epochs} epochs, {sec:.1f} s per epoch on {model.device}")
    log(f"estimated full epoch (~190000 rows): {sec * 190000 / len(train):.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--features", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compare-boosted", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    d = Config()
    ap.add_argument("--hidden", type=int, nargs="+", default=list(d.hidden))
    ap.add_argument("--dropout", type=float, default=d.dropout)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--player-dim", type=int, default=d.player_dim)
    ap.add_argument("--unknown-share", type=float, default=d.unknown_share)
    ap.add_argument("--max-epochs", type=int, default=d.max_epochs)
    ap.add_argument("--patience", type=int, default=d.patience)
    args = ap.parse_args()
    cfg = replace(
        d, hidden=tuple(args.hidden), dropout=args.dropout, weight_decay=args.weight_decay,
        lr=args.lr, batch_size=args.batch_size, player_dim=args.player_dim,
        unknown_share=args.unknown_share, max_epochs=args.max_epochs,
        patience=args.patience, device=args.device,
    )  # fmt: skip
    feats = read_features(args.features) if args.features else None
    table, feats = load_table(args.tidy_dir, feats)
    print(f"{len(table)} rows (seasons <= {VALIDATION}), {len(feats)} features, "
          f"device {pick_device(cfg.device)}")  # fmt: skip
    if args.smoke:
        smoke(table, feats, cfg)
        return
    valid, q, _ = run_network(table, feats, cfg)
    show = (
        "display.width",
        250,
        "display.max_columns",
        30,
        "display.float_format",
        "{:.4f}".format,
    )
    with pd.option_context(*show):
        print(f"\nvalidation {VALIDATION} ({len(valid)} player-games)")
        print(report(valid, q))
    out = args.tidy_dir / "torchmodel_validation.parquet"
    quantile_frame(valid, q).to_parquet(out)
    print(f"wrote {out}")
    if args.compare_boosted:
        compared = compare_boosted(table, feats, cfg, net_q=q)
        with pd.option_context(*show):
            print("\nsecond half of the validation season: boosted range shapes and the network")
            print(compared)
        compared.reset_index().to_parquet(args.tidy_dir / "torchmodel_compare.parquet")


if __name__ == "__main__":
    main()
