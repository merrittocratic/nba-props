"""The 19-quantile grid (5%, 10%, ... 95%) and its scoring helpers, with no torch import.

Moved here unchanged from nbaprops.torchmodel (2026-12-11) so that the forecast path
(nbaprops.simulate, forecast, weeksheet, daily) runs with the `model` dependency group alone:
torchmodel imports torch at module load. torchmodel re-exports every name below, so code and
tests that use torchmodel.QUANTILES, quantile_report and the rest are unchanged.
"""

from __future__ import annotations

import numpy as np

QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]  # 5%, 10%, ... 95%
MEDIAN = QUANTILES.index(0.5)
SEED = 42  # the randomised position's seed (torchmodel.SEED, the same number)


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
