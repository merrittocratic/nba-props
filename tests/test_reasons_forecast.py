"""Tests for reasons.forecast_reasons on a tiny synthetic table."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")

from nbaprops import reasons  # noqa: E402

COLS = ["f0", "f1", "f2"]
AS_OF = date(2025, 1, 6)


def _frame(n_days: int, start: str, rng, poison: float | None = None) -> pd.DataFrame:
    days = pd.date_range(start, periods=n_days, freq="D", tz="UTC") + pd.Timedelta(hours=1)
    recs = []
    for k in range(8):
        for d in days:
            recs.append({"player_key": f"p{k}", "tip_utc": d})
    df = pd.DataFrame(recs)
    n = len(df)
    df["player_name"] = df.player_key
    df["espn_player_id"] = df.player_key.str[1:].astype(int)
    df["espn_game_id"] = np.arange(n)
    df["team"], df["opponent"], df["season"] = "AAA", "BBB", 2025
    for c in COLS:
        df[c] = rng.normal(size=n)
    df["minutes"] = np.exp(3 + 0.2 * df.f0) + rng.normal(size=n)
    for s in ("pts", "reb", "ast", "fg3m"):
        df[s] = rng.poisson(np.exp(1 + 0.3 * df.f1))
    if poison is not None:
        for c in COLS:
            df[c] = poison
    return df


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(1)
    past = _frame(60, "2024-11-01", rng)  # 2024-11-01 .. 2024-12-30
    past = past[past.tip_utc < pd.Timestamp("2025-01-06", tz="UTC")]
    # games on and after the as-of day, with absurd features: must never reach a fit
    later = _frame(5, "2025-01-05 20:00", rng, poison=999.0)
    later["tip_utc"] = later.tip_utc + pd.Timedelta(hours=18)  # 2025-01-06 19:00 UTC and later
    wide = pd.concat([past, later], ignore_index=True)
    rows = _frame(2, "2025-01-07", rng).assign(days_ahead=1)
    dictionary = pd.DataFrame(
        {"name": COLS, "group": ["form", "role", "team"], "meaning": [f"m {c}" for c in COLS]}
    )
    lists = {m: COLS for m in ["minutes", "onestep_pts", "onestep_reb"]}
    return wide, rows, dictionary, lists


def _run(setup, monkeypatch=None, seen=None):
    wide, rows, dictionary, lists = setup
    if seen is not None:
        real = reasons.boosted

        class Spy:
            def __init__(self, **kw):
                self.model = real(**kw)

            def fit(self, x, y):
                seen.append(np.asarray(x))
                self.model.fit(x, y)
                return self.model

        monkeypatch.setattr(reasons, "boosted", lambda name=None: Spy(name=name))
    return reasons.forecast_reasons(
        wide, rows, AS_OF, lists, dictionary, stats=["minutes", "pts"], top=2, jobs=1
    )


def test_fit_sees_no_game_on_or_after_the_as_of_day(setup, monkeypatch):
    seen = []
    _run(setup, monkeypatch, seen)
    wide = setup[0]
    day = wide.tip_utc.dt.tz_convert("America/New_York").dt.date
    n_before = int((day < AS_OF).sum())
    assert len(seen) == 2
    for x in seen:
        assert len(x) == n_before < len(wide)
        assert x.max() < 100  # the poisoned rows (999) are absent


def test_contributions_add_up_to_the_explained_prediction(setup):
    groups, feats = _run(setup)
    assert set(groups.as_of) == {str(AS_OF)}
    assert groups.actual.isna().all()
    keys = ["espn_game_id", "espn_player_id", "stat"]
    total = groups.groupby(keys).contribution.sum()
    one = groups.drop_duplicates(keys).set_index(keys)
    assert (total + one.baseline - one.prediction).abs().max() < 1e-6
    assert len(one) == 2 * len(setup[1])
    assert (one.n_background > 0).all()
    # background games are earlier played games only
    assert feats.groupby(keys).contribution.apply(lambda s: np.isfinite(s).all()).all()


def test_rerun_repeats(setup):
    a = _run(setup)
    b = _run(setup)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])


def test_attach_forecast_gap(setup):
    groups, _ = _run(setup)
    rows = setup[1]
    fc = pd.concat(
        [
            rows[["espn_game_id", "espn_player_id"]].assign(series=s, pred_mean=10.0, cur_q50=9)
            for s in ("minutes", "pts")
        ]
    )
    out = reasons.attach_forecast(groups, fc)
    assert len(out) == len(groups)
    assert np.allclose(out.gap_to_forecast, out.prediction - 10.0)
    assert "avg abs gap" in reasons.gap_summary(out)


def test_attach_forecast_on_feature_rows(setup):
    _, feats = _run(setup)
    rows = setup[1]
    fc = rows[["espn_game_id", "espn_player_id"]].assign(series="pts", pred_mean=5.0, cur_q50=5)
    out = reasons.attach_forecast(feats, fc)
    assert len(out) == len(feats)
    assert (out[out.stat == "pts"].forecast_pred_mean == 5.0).all()
