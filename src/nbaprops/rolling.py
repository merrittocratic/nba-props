"""Small helpers shared by the feature modules: statistics over EARLIER rows only."""

from __future__ import annotations

import pandas as pd


def prior(df, keys, cols, window=None, how="mean", min_periods=1, halflife=None) -> pd.DataFrame:
    """A statistic over each group's earlier rows only (the row itself is never used).

    window=None means every earlier row; halflife gives an exponentially weighted mean.
    df must be sorted by time within each group.
    """
    shifted = df.groupby(keys, sort=False)[cols].shift(1)
    grouped = shifted.groupby([df[k] for k in keys], sort=False)
    if halflife is not None:
        out = grouped.ewm(halflife=halflife, min_periods=min_periods).mean()
    elif window is None:
        out = grouped.expanding(min_periods).agg(how)
    else:
        out = grouped.rolling(window, min_periods=min_periods).agg(how)
    return out.reset_index(level=list(range(len(keys))), drop=True).reindex(df.index)


def ratio(top, bottom, floor: float = 0.0):
    """top / bottom, blank where the bottom is not above the floor."""
    return (top / bottom.where(bottom > floor)).astype(float)
