"""Tests for nbaprops.reasons on a small fake table."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from nbaprops import reasons  # noqa: E402

NAMES = ["f0", "f1", "f2", "noise", "const"]


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 5))
    x[:, 4] = 3.0  # a constant column: no tree can split on it
    x[rng.random(1500) < 0.05, 1] = np.nan
    mean = np.exp(1.0 + 0.5 * x[:, 0] - 0.3 * np.nan_to_num(x[:, 1]) + 0.2 * x[:, 2])
    y = rng.poisson(mean)
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=60, max_leaf_nodes=8, random_state=42
    ).fit(x, y)
    dictionary = pd.DataFrame(
        {
            "name": NAMES,
            "group": ["form", "form", "role", "team", "team"],
            "meaning": [f"meaning of {n}" for n in NAMES],
        }
    )
    return model, x, dictionary


@pytest.mark.parametrize("use_background", [False, True])
def test_contributions_add_up(fitted, use_background):
    model, x, _ = fitted
    for i in (0, 7, 100):
        bg = x[200:230] if use_background else None
        parts = reasons.decompose(model, x[i], bg)
        assert parts["units"].sum() == pytest.approx(
            parts["prediction"] - parts["baseline"], abs=1e-6
        )
        assert parts["prediction"] == pytest.approx(parts["model_prediction"], rel=1e-6)
        assert np.all(np.sign(parts["units"]) == np.sign(parts["phi"]))


def test_unusable_feature_gets_zero(fitted):
    model, x, _ = fitted
    for bg in (None, x[200:230]):
        parts = reasons.decompose(model, x[3], bg)
        assert parts["units"][NAMES.index("const")] == 0.0


def test_same_prediction_as_baseline_is_all_zero(fitted):
    model, x, _ = fitted
    parts = reasons.decompose(model, x[5], x[5:6])
    assert abs(parts["units"]).max() < 1e-9


def test_table_groups_and_features_add_up_and_rerun_is_identical(fitted):
    model, x, dictionary = fitted

    def run():
        parts = reasons.decompose(model, x[9], x[300:320])
        return parts, reasons.table(parts, NAMES, x[9], dictionary, top=2)

    parts, t1 = run()
    gap = parts["prediction"] - parts["baseline"]
    assert t1[t1.kind == "group"].contribution.sum() == pytest.approx(gap, abs=1e-6)
    assert t1[t1.kind == "feature"].contribution.sum() == pytest.approx(gap, abs=1e-6)
    g = t1[t1.kind == "group"]
    assert np.all(np.diff(g.gross.to_numpy()) <= 1e-12)  # largest total movement first
    assert (g.up + g.down).to_numpy() == pytest.approx(g.contribution.to_numpy())
    _, t2 = run()
    pd.testing.assert_frame_equal(t1, t2)


def test_log_mean():
    assert reasons.log_mean(5.0, 5.0) == 5.0
    assert reasons.log_mean(8.0, 2.0) == pytest.approx(6.0 / np.log(4.0))
    assert reasons.log_mean(2.0, 8.0) == pytest.approx(reasons.log_mean(8.0, 2.0))


def test_interventional_gives_zero_to_unchanged_feature_and_blank_falls_back():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 5))
    x[:, 4] = 3.0
    x[rng.random(1500) < 0.05, 1] = np.nan  # blanks in a feature the target does not use
    y = rng.poisson(np.exp(1.0 + 0.5 * x[:, 0] + 0.2 * x[:, 2]))
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=60, max_leaf_nodes=8, random_state=42
    ).fit(x, y)
    clean = x[~np.isnan(x).any(axis=1)]
    row, bg = clean[0].copy(), clean[10:30].copy()
    bg[:, 2] = row[2]  # feature f2 identical in the row and all background games
    parts = reasons.decompose(model, row, bg)
    assert parts["method"] == "interventional"
    assert parts["units"][2] == pytest.approx(0.0, abs=1e-9)
    assert parts["units"].sum() == pytest.approx(parts["prediction"] - parts["baseline"], abs=1e-6)
    assert parts["arith_baseline"] >= parts["baseline"] - 1e-9  # geometric <= arithmetic
    blank = row.copy()
    blank[1] = np.nan
    fallback = reasons.decompose(model, blank, bg)
    assert fallback["method"].startswith("path-dependent")
    assert fallback["units"].sum() == pytest.approx(
        fallback["prediction"] - fallback["baseline"], abs=1e-6
    )


@pytest.fixture(scope="module")
def tidy(tmp_path_factory):
    d = tmp_path_factory.mktemp("tidy")
    rng = np.random.default_rng(1)
    n = 3000
    names = ["a_form", "b_rate", "c_late", "d_noise"]
    dictionary = pd.DataFrame(
        {
            "name": names,
            "group": ["form", "rates", "availability", "role"],
            "meaning": [f"meaning of {c}" for c in names],
        }
    )
    dictionary.to_parquet(d / "features_wide_dictionary.parquet")
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=names)
    df["player_key"] = np.repeat([f"p{i}" for i in range(30)], n // 30)
    df["player_name"] = df.player_key.str.upper()
    df["season"] = np.tile([2023, 2024, 2025, 2026, 2027], n // 5)
    df["season_type"] = 2
    df["tip_utc"] = pd.Timestamp("2023-10-20 23:00", tz="UTC") + pd.to_timedelta(
        np.arange(n) % 100, unit="D"
    )
    lam = np.exp(2.0 + 0.4 * df.a_form + 0.4 * df.b_rate + 0.3 * df.c_late)
    df["minutes"] = 20.0 + 5 * df.a_form
    for st in ("pts", "reb", "ast", "fg3m"):
        df[st] = rng.poisson(lam)
        df[f"{st}_avg5"] = df[st].mean()
        df[f"{st}_season"] = df[st].mean()
    df.to_parquet(d / "features_wide.parquet")
    for m in ("minutes", *(f"rate_{s}" for s in ("pts", "reb", "ast", "fg3m"))):
        (d / f"kept_features_{m}.txt").write_text("a_form b_rate c_late d_noise\n")
    return d


def test_explain_adds_up_rerun_identical_and_season_filter(tidy):
    first = reasons.explain(tidy, "P3", "2024-01-05", "pts")
    again = reasons.explain(tidy, "P3", "2024-01-05", "pts")
    pd.testing.assert_frame_equal(first, again)
    gap = (
        first.query("kind == 'prediction'").value.iloc[0]
        - first.query("kind == 'baseline'").value.iloc[0]
    )
    assert first[first.kind == "group"].contribution.sum() == pytest.approx(gap, abs=1e-6)
    with pytest.raises(SystemExit) as e:  # a 2026 game is never loaded
        rows = pd.read_parquet(tidy / "features_wide.parquet")
        late = rows[rows.season == 2026].iloc[0]
        reasons.explain(tidy, late.player_name, str(late.tip_utc.date()), "pts")
    assert "deliberately not loaded" in str(e.value) or "no game" in str(e.value)


def test_ahead_leaves_out_late_groups_and_find_row(tidy):
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    lists, note = reasons.feature_lists(tidy, dictionary, ahead=True)
    assert "PROVISIONAL" in note
    assert all("c_late" not in v for v in lists.values())
    out = reasons.explain(tidy, "P3", "2024-01-05", "pts", ahead=True)
    assert "c_late" not in set(out.name)
    df = pd.read_parquet(tidy / "features_wide.parquet")
    df = df[df.season <= 2025].reset_index(drop=True)
    at = reasons.find_row(df, "p3", "2024-01-05")
    assert df.loc[at].player_key == "p3"


def test_season_frames_match_decompose(fitted):
    """Every row of the season table is the split decompose gives for that row."""
    model, x, dictionary = fitted
    n = 120
    df = pd.DataFrame(x[:n], columns=NAMES)
    df["player_key"] = np.repeat(["a", "b", "c"], n // 3)
    df["tip_utc"] = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(
        np.tile(np.arange(n // 3), 3), "D"
    )
    df["season"] = np.where(np.tile(np.arange(n // 3), 3) < 30, 2024, 2025)
    df.loc[df.player_key == "c", "season"] = 2025  # c has no earlier games at the start
    for key in reasons.KEYS:
        if key not in df:
            df[key] = np.arange(n) if key.startswith("espn") else "x"
    df["pts"] = 1.0
    groups, feats = reasons.season_frames(df, model, NAMES, "pts", dictionary, top=2, season=2025)
    one = groups.drop_duplicates(["espn_game_id"]).set_index("espn_game_id")
    assert set(one.method.str.split(" (", regex=False).str[0]) == {
        "interventional",
        "path-dependent difference",
        "league average",
    }
    net = groups.groupby("espn_game_id").contribution.sum()
    assert np.allclose(net, one.prediction - one.baseline, atol=1e-6)
    for i in one.index[:: max(1, len(one) // 25)]:
        same = df[(df.player_key == df.player_key[i]) & (df.tip_utc < df.tip_utc[i])]
        bg = same.sort_values("tip_utc").tail(reasons.BACKGROUND_GAMES)[NAMES].to_numpy(float)
        parts = reasons.decompose(model, x[i], bg if len(bg) >= reasons.MIN_BACKGROUND else None)
        assert parts["method"] == one.method[i]
        assert parts["prediction"] == pytest.approx(one.prediction[i], rel=1e-9)
        assert parts["baseline"] == pytest.approx(one.baseline[i], rel=1e-9)
        got = groups[groups.espn_game_id == i].set_index("group").contribution
        assert got["form"] == pytest.approx(parts["units"][:2].sum(), abs=1e-9)
        assert got["role"] == pytest.approx(parts["units"][2], abs=1e-9)
    assert feats.groupby("espn_game_id").size().eq(2).all()
    assert (feats["rank"] <= 2).all()
