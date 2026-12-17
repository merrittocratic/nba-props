"""Tests for nbaprops.ingamemodel on tiny synthetic frames."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import ingamemodel as im  # noqa: E402
from nbaprops.ingame import CHECKPOINT_MINUTES  # noqa: E402


def synthetic(n_games: int = 40, players: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        season = 2022 + g % 4
        for p in range(players):
            total_min = float(rng.uniform(10, 36))
            total = {s: int(rng.integers(0, 25)) for s in im.STATS}
            for c in CHECKPOINT_MINUTES:
                share = c / 48
                row = {
                    "espn_game_id": f"g{g:03d}",
                    "espn_player_id": f"p{p}",
                    "player_name": f"P{p}",
                    "team": "T",
                    "season": season,
                    "season_type": 2,
                    "tip_utc": pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=g),
                    "checkpoint": c,
                    "started": bool(p < 2),
                    "on_floor": bool(rng.integers(0, 2)),
                    "margin": int(rng.integers(-25, 25)),
                    "min": total_min * share,
                    "pf": int(rng.integers(0, 4)),
                    "last_pf": int(rng.integers(0, 2)),
                    "rest_min": total_min * (1 - share),
                    "final_min": total_min,
                }
                for col in im.SO_FAR:
                    row[col] = int(rng.integers(0, 10))
                for col in im.LAST:
                    row[col] = float(rng.uniform(0, 3))
                for s in im.STATS:
                    row[f"rest_{s}"] = int(total[s] * (1 - share))
                    row[f"final_{s}"] = total[s]
                row["pred_minutes"] = float(rng.uniform(10, 36))
                for s in im.STATS:
                    row[f"pred_{s}"] = float(rng.uniform(1, 20))
                rows.append(row)
    return pd.DataFrame(rows)


def test_features_have_no_rest_or_final_column():
    d = synthetic()
    x = im.make_features(d)
    assert list(x.columns) == im.FEATURES
    assert not [c for c in im.FEATURES if c.startswith(("rest_", "final_"))]
    assert not [c for c in x.columns if c.startswith(("rest_", "final_"))]
    assert not [c for c in im.RAW_COLUMNS if c in im.FEATURES and c.startswith("rest_")]


def test_post_checkpoint_columns_change_nothing():
    d = synthetic()
    other = d.copy()
    rng = np.random.default_rng(1)
    for col in [c for c in d if c.startswith(("rest_", "final_"))]:
        other[col] = rng.uniform(0, 99, len(d))
    pd.testing.assert_frame_equal(im.make_features(d), im.make_features(other))
    # the middle estimates of the line fit (fitted on rest_ of train rows only) and the
    # pre-game rule read nothing after the checkpoint at prediction time
    assert np.array_equal(im.predict_pregame(d, "pts"), im.predict_pregame(other, "pts"))
    coef = np.array([0.5, 0.1, 0.2, 0.05])
    d = d.assign(usual_pts=5.0)
    other = other.assign(usual_pts=5.0)
    assert np.array_equal(im.predict_line(coef, d, "pts"), im.predict_line(coef, other, "pts"))


def test_trees_predict_the_same_when_post_checkpoint_columns_change():
    d = synthetic()
    other = d.copy()
    other["rest_pts"] = 0
    other["final_pts"] = 999
    x, y = im.make_features(d).to_numpy(np.float32), d.rest_pts.to_numpy(float)
    model = im.fit_trees(x[:800], y[:800], x[800:], y[800:])
    a = im.predict_trees(model, x)
    b = im.predict_trees(model, im.make_features(other).to_numpy(np.float32))
    assert np.array_equal(a, b)


def test_games_do_not_straddle_the_split():
    d = synthetic(n_games=100)
    parts = im.split_games(d.espn_game_id.unique())
    labelled = d.assign(part=d.espn_game_id.map(parts))
    assert labelled.groupby("espn_game_id").part.nunique().max() == 1
    assert set(parts) == {"fit", "stop", "calib"}
    share = parts.value_counts(normalize=True)
    assert abs(share["fit"] - 0.8) < 0.02
    # same seed, same split
    again = im.split_games(d.espn_game_id.unique())
    assert (parts == again).all()


def test_validation_rows_come_from_the_validation_season_only():
    d = synthetic(n_games=60)
    d = d.assign(usual_minutes=20.0, usual_pts=10.0)
    parts = im.split_games(d[d.season <= im.TRAIN_THROUGH].espn_game_id.unique())
    train_games = set(d[d.season <= im.TRAIN_THROUGH].espn_game_id)
    valid_games = set(d[d.season == im.VALIDATION].espn_game_id)
    assert not train_games & valid_games
    assert set(parts.index) == train_games


def test_clean_drops_bad_rows():
    d = synthetic(n_games=4)
    d.loc[d.espn_game_id == "g000", "season_type"] = 1
    d.loc[d.espn_game_id == "g001", "espn_game_id"] = "401838140"
    d.loc[d.espn_game_id == "g002", ["min", "rest_min"]] = 0.0
    d.loc[d.espn_game_id == "g003", "season"] = 2026
    assert clean_ids(d) == set()


def clean_ids(d):
    return set(im.clean(d).espn_game_id)


def test_usual_uses_earlier_games_only():
    d = synthetic(n_games=12, players=1)
    d = im.add_usual(d)
    first = d[d.checkpoint == 6].sort_values("tip_utc")
    assert first.usual_pts.iloc[:5].isna().all()
    expected = first.final_pts.iloc[:5].mean()
    assert np.isclose(first.usual_pts.iloc[5], expected)
    # changing the last game's result moves no earlier usual
    d2 = d.copy()
    last = d2.espn_game_id == first.espn_game_id.iloc[-1]
    d2.loc[last, "final_pts"] = 500
    d2 = im.add_usual(d2.drop(columns=[c for c in d2 if c.startswith("usual_")]))
    pd.testing.assert_series_equal(
        d2[~last].usual_pts.reset_index(drop=True), d[~last].usual_pts.reset_index(drop=True)
    )


def test_ranges_are_monotone_and_not_below_zero():
    rng = np.random.default_rng(0)
    cp = np.repeat(CHECKPOINT_MINUTES, 400)
    mid = rng.uniform(0, 10, len(cp))
    rest = rng.poisson(mid).astype(float)
    ranges = im.fit_ranges(cp, mid, rest)
    q = im.apply_ranges(ranges, cp, mid)
    assert q.shape == (len(cp), 19)
    assert (np.diff(q, axis=1) >= 0).all()
    assert (q >= 0).all()
    cover = ((rest >= q[:, 1]) & (rest <= q[:, 17])).mean()
    assert 0.7 < cover < 0.95


def test_scores_and_columns_layout():
    d = synthetic(n_games=6)
    rng = np.random.default_rng(0)
    cols = {}
    for target in im.TARGETS:
        mid = rng.uniform(0, 3, len(d))
        rest_q = np.sort(rng.uniform(0, 6, (len(d), 19)), axis=1)
        cols.update(im.prediction_columns("boosted", target, d, mid, rest_q))
    pred = im.predictions_frame(d, cols)
    scores = im.score_table(pred)
    assert set(scores.columns) == {
        "model",
        "target",
        "checkpoint",
        "n",
        "miss",
        "median_miss",
        "pinball",
        "cover80",
        "cover80_random",
    }
    assert set(scores.model) == {"boosted"}
    assert (scores[scores.checkpoint == 0].n == len(d)).all()
    assert len(scores) == len(im.TARGETS) * (len(CHECKPOINT_MINUTES) + 1)
    # final quantiles never fall below the stat so far
    assert (pred["boosted__pts__q05"] >= pred["pts"] - 1e-4).all()


def test_run_models_end_to_end_ignores_validation_outcomes(monkeypatch):
    monkeypatch.setattr(im, "MAX_ITER", 15)
    d = im.add_usual(im.clean(synthetic(n_games=80)))
    u = [c for c in d if c.startswith("usual_")]
    d[u] = d[u].fillna(10.0)

    def run(frame):
        parts = im.split_games(frame[frame.season <= im.TRAIN_THROUGH].espn_game_id.unique())
        return im.run_models(frame, parts, verbose=False)

    res = run(d)
    assert (res["valid"].season == im.VALIDATION).all()
    assert len(res["valid"]) > 0
    other = d.copy()
    m = other.season == im.VALIDATION
    rng = np.random.default_rng(3)
    for col in [c for c in d if c.startswith(("rest_", "final_"))]:
        other[col] = other[col].astype(float)
        other.loc[m, col] = rng.uniform(0, 99, int(m.sum()))
    res2 = run(other)
    assert res["columns"].keys() == res2["columns"].keys()
    for k, v in res["columns"].items():
        assert np.array_equal(v, res2["columns"][k]), k


def test_final_minutes_is_stint_total():
    d = synthetic(n_games=4)
    d["final_min"] = np.round(d["final_min"])  # box score whole numbers
    c = im.clean(d)
    assert np.allclose(c["final_min"], c["min"] + c["rest_min"])


def test_dev_fold_changes_constants_only_when_called(monkeypatch):
    """--dev moves the three season constants to 2023 / 2024 / 2024; the defaults stay."""
    assert (im.TRAIN_THROUGH, im.VALIDATION, im.MAX_SEASON) == (2024, 2025, 2025)
    monkeypatch.setattr(im, "TRAIN_THROUGH", im.TRAIN_THROUGH)
    monkeypatch.setattr(im, "VALIDATION", im.VALIDATION)
    monkeypatch.setattr(im, "MAX_SEASON", im.MAX_SEASON)
    im.set_dev_fold()
    assert (im.TRAIN_THROUGH, im.VALIDATION, im.MAX_SEASON) == (2023, 2024, 2024)
    assert im.output_names(True) == "_dev"
    assert im.output_names(False, True) == "_tipoff"
    assert im.output_names(False) == ""


def test_dev_fold_reads_nothing_later_and_writes_elsewhere(tmp_path, monkeypatch):
    """With --dev: seasons after 2023-24 are not read into the table, the validation rows are
    all 2023-24, no training row is later than 2022-23, and the outputs are new files in the
    out dir (the tidy dir is not written)."""
    for name in ("TRAIN_THROUGH", "VALIDATION", "MAX_SEASON"):
        monkeypatch.setattr(im, name, getattr(im, name))
    d = synthetic(n_games=120, players=3)
    d["season"] = 2021 + d.espn_game_id.str[1:].astype(int) % 5  # 2021 .. 2025
    d["tip_utc"] = pd.Timestamp("2020-01-01", tz="UTC") + pd.to_timedelta(
        d.espn_game_id.str[1:].astype(int) + 400 * (d.season - 2021), unit="D"
    )
    raw = d[im.RAW_COLUMNS]
    tidy = tmp_path / "tidy"
    tidy.mkdir()
    raw.to_parquet(tidy / "ingame_checkpoints.parquet", index=False)
    w = d.drop_duplicates(im.KEYS)[[*im.KEYS, "season", *im.PRE]]
    w.to_parquet(tidy / "walkforward_ahead.parquet", index=False)
    im.set_dev_fold()
    loaded = im.load_checkpoints(tidy)
    assert loaded.season.max() == 2024
    loaded = im.add_pregame(im.add_usual(loaded), tidy, False)
    parts = im.split_games(loaded[loaded.season <= im.TRAIN_THROUGH].espn_game_id.unique())
    assert not set(parts.index) & set(loaded[loaded.season > 2023].espn_game_id)
    assert set(loaded[loaded.season == im.VALIDATION].season) == {2024}
    assert not (tidy / "ingame_predictions_dev.parquet").exists()
