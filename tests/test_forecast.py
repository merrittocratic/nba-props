"""Forecast: nothing from the as-of day onward is used; reruns repeat; draws and tuned settings."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import forecast as fc  # noqa: E402
from nbaprops import simulate as sim  # noqa: E402
from nbaprops import statmodel, walkforward  # noqa: E402
from nbaprops.importance import fit_model  # noqa: E402
from nbaprops.statmodel import STATS  # noqa: E402

AS_OF = date(2025, 4, 1)
KEPT = {name: ["x", "z"] for name in ["minutes", *fc.RATE_MODELS]}


def wide_frame(rng, n, start, season) -> pd.DataFrame:
    x, z = rng.normal(size=n), rng.normal(size=n)
    minutes = np.clip(np.rint(22 + 6 * x + rng.normal(0, 4, n)), 0, 46)
    d = pd.DataFrame(
        {
            "espn_game_id": [f"g{season}-{start}-{i // 3}" for i in range(n)],
            "espn_player_id": [f"p{i % 3}-{i}" for i in range(n)],
            "player_name": "n",
            "team": "A",
            "opponent": "B",
            "tip_utc": pd.Timestamp(f"{start} 18:00", tz="UTC")
            + pd.to_timedelta(np.arange(n) // 6, "D"),
            "season": season,
            "minutes": minutes,
            "x": x,
            "z": z,
        }
    )
    for stat, rate in zip(STATS, [16, 7, 5, 2.5], strict=True):
        d[stat] = rng.poisson(rate * minutes / 36 * np.exp(0.2 * z))
    return d


def oos_frame(rng) -> pd.DataFrame:
    parts = [wide_frame(rng, 2000, "2022-11-01", 2023), wide_frame(rng, 2000, "2023-11-01", 2024)]
    d = pd.concat(parts, ignore_index=True)
    d["pred_minutes"] = np.clip(22 + 6 * d.x, 2, None)
    for stat, rate in zip(STATS, [16, 7, 5, 2.5], strict=True):
        d[f"pred_rate36_{stat}"] = rate * np.exp(0.2 * d.z)
        d[f"pred_{stat}"] = d[f"pred_rate36_{stat}"] * d.pred_minutes / 36
    return d


def upcoming_rows(rng, n=12) -> pd.DataFrame:
    d = wide_frame(rng, n, "2025-04-01", 2025)[["espn_game_id", "espn_player_id", "player_name"]]
    d = d.assign(team="A", opponent="B", season=2025, as_of=AS_OF, x=rng.normal(size=n))
    d["z"] = rng.normal(size=n)
    d["tip_utc"] = pd.Timestamp("2025-04-02 18:00", tz="UTC") + pd.to_timedelta(
        np.arange(n) // 4, "D"
    )
    d["game_date"] = d.tip_utc.dt.date
    d["days_ahead"] = [(g - AS_OF).days for g in d.game_date]
    return d


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    before = wide_frame(rng, 900, "2024-11-01", 2025)  # about 150 days: to late March
    after = wide_frame(rng, 300, "2025-04-01", 2025)  # games on or after the as-of day
    return {
        "wide": pd.concat([before, after], ignore_index=True),
        "oos": oos_frame(rng),
        "rows": upcoming_rows(rng),
    }


def run(wide_rows, walk, rows, draws=100):
    table, preds, info = fc.make_forecast(wide_rows, rows, walk, KEPT, AS_OF, draws)
    return table, preds, info


def test_before_and_after_days_are_split_as_expected(data):
    wide_rows = data["wide"]
    assert (wide_rows.tip_utc.dt.date >= AS_OF).any()
    train = fc.training_frame(wide_rows, AS_OF)
    assert len(train) < len(wide_rows)
    assert (train.tip_utc.dt.date < AS_OF).all()


def test_no_game_on_or_after_as_of_is_fitted_on(data, monkeypatch):
    seen = []
    real = fc.fit_model

    def spy(name, train, cols, tuned=False):
        seen.append(train.tip_utc.max())
        return real(name, train, cols, tuned)

    monkeypatch.setattr(fc, "fit_model", spy)
    run(data["wide"], data["oos"], data["rows"])
    assert len(seen) == 5
    assert all(t.date() < AS_OF for t in seen)


def test_forecast_unchanged_if_the_game_or_later_games_change(data):
    base, _, _ = run(data["wide"], data["oos"], data["rows"])
    wide_rows = data["wide"].copy()
    late = wide_rows.tip_utc.dt.date >= AS_OF
    for c in ["minutes", *STATS, "x", "z"]:
        wide_rows.loc[late, c] = wide_rows.loc[late, c] * 3 + 40
    walk = data["oos"].copy()
    walk_late = walk.tip_utc.dt.date >= AS_OF
    walk.loc[walk_late, "pts"] += 99  # none of these exist in the fake; the test is the 2025 row
    walk = pd.concat([walk, wide_rows[late].assign(season=2024)], ignore_index=True)  # junk
    for c in ["pred_minutes", *[f"pred_rate36_{s}" for s in STATS], *[f"pred_{s}" for s in STATS]]:
        walk[c] = walk[c].fillna(5.0)
    again, _, _ = run(wide_rows, walk, data["rows"])
    pd.testing.assert_frame_equal(base, again)


def test_forecast_does_change_with_an_earlier_result(data):
    base, _, _ = run(data["wide"], data["oos"], data["rows"])
    wide_rows = data["wide"].copy()
    early = wide_rows.tip_utc.dt.date < AS_OF
    wide_rows.loc[early, "minutes"] = wide_rows.loc[early, "minutes"] * 0.5
    other, _, _ = run(wide_rows, data["oos"], data["rows"])
    assert not base.pred_mean.equals(other.pred_mean)


def test_rerun_repeats_and_ranges_are_ordered(data):
    a, pa, info = run(data["wide"], data["oos"], data["rows"])
    b, pb, _ = run(data["wide"], data["oos"], data["rows"])
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(pa, pb)
    assert info["oos_seasons"] == [2023, 2024] and info["calibration_season"] == 2024
    assert set(a.series) == set(fc.SERIES) and len(a) == len(data["rows"]) * len(fc.SERIES)
    for m in fc.METHODS:
        q = a[[f"{m}_{n}" for n in fc.LEVEL_NAMES]].to_numpy()
        assert (np.diff(q, axis=1) >= 0).all()
    assert (a.days_ahead >= 0).all()


def test_oos_rows_use_only_earlier_days_and_seasons(data):
    walk = data["oos"].copy()
    walk.loc[walk.index[:5], "tip_utc"] = pd.Timestamp("2025-05-01 18:00", tz="UTC")
    out = fc.oos_rows(walk, AS_OF, 2025)
    assert len(out) == len(walk) - 5
    assert fc.oos_rows(walk, AS_OF, 2024).season.max() == 2023


def test_iter_draws_match_simulate_and_fixed_minutes_replace(data):
    params = sim.fit_params(data["oos"].assign(fold="walk"))
    d = data["oos"].tail(30)
    rate = d[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    pm = d.pred_minutes.to_numpy(float)
    ref = sim.simulate(params, d, 50, True)
    got = fc.simulate_quantiles(params, d, 50, "B")
    for k in ref:
        assert np.array_equal(ref[k], got[k])
    fixed = np.full(len(d), 30.0)
    m1, c1 = fc.draws(params, pm, rate, 50, "B", fixed)
    m2, c2 = fc.draws(params, pm, rate, 50, "B", np.tile(fixed[:, None], (1, 50)))
    assert (m1 == 30).all() and np.array_equal(m1, m2) and np.array_equal(c1, c2)
    free, _ = fc.draws(params, pm, rate, 50, "A")
    assert free.std() > 0


def test_tuned_settings_reach_the_fit(tmp_path, monkeypatch, data):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"minutes": {"best_params": {"max_iter": 7, "max_depth": 3}}}))
    monkeypatch.setattr(statmodel, "TUNED", {})
    statmodel.load_tuned(path)
    train = data["wide"].head(300)
    tuned = fit_model("minutes", train, ["x", "z"], tuned=True)
    plain = fit_model("minutes", train, ["x", "z"])
    assert tuned.max_iter == 7 and tuned.max_depth == 3
    assert plain.max_iter == statmodel.BOOSTED["max_iter"]
    other = fit_model("rate_pts", train, ["x", "z"], tuned=True)  # no entry: fixed settings
    assert other.max_iter == statmodel.BOOSTED["max_iter"]


def test_tuned_default_choice_and_output_names(tmp_path):
    assert fc.choose_tuned(tmp_path, None) is None
    (tmp_path / fc.TUNED_DEFAULT).write_text("{}")
    assert fc.choose_tuned(tmp_path, None) == tmp_path / fc.TUNED_DEFAULT
    assert fc.choose_tuned(tmp_path, tmp_path / "x.json") == tmp_path / "x.json"
    assert walkforward.output_name(True, False) == "walkforward_ahead.parquet"
    assert walkforward.output_name(False, False) == "walkforward.parquet"
    assert walkforward.output_name(True, True) == "walkforward_ahead_tuned.parquet"


def test_score_forecast_buckets():
    rows = []
    for i, day in enumerate([0, 1, 2, 3, 5, 7]):
        for series in fc.SERIES:
            r = {
                "espn_game_id": f"g{i}",
                "espn_player_id": "p",
                "series": series,
                "days_ahead": day,
            }
            for m in fc.METHODS:
                r |= {f"{m}_q10": 1, f"{m}_q25": 2, f"{m}_q50": 3, f"{m}_q75": 4, f"{m}_q90": 5}
            rows.append(r)
    table = pd.DataFrame(rows)
    actual = pd.DataFrame(
        {"espn_game_id": [f"g{i}" for i in range(6)], "espn_player_id": "p"}
    ).assign(minutes=3, pts=3, reb=3, ast=3, fg3m=3)
    score = fc.score_forecast(table, actual)
    pts = score.loc["pts"]
    assert set(pts.index.get_level_values(0)) == {"0", "1", "2", "3", "4-7"}
    assert pts.loc[("4-7", "cur"), "n"] == 2 and pts.loc[("4-7", "cur"), "miss"] == 0
    assert score.loc[("pts+reb", "0", "cur"), "miss"] == 3  # 6 against the middle 3


def test_as_of_after_2025_stops_before_anything_is_built(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("upcoming.build must not be reached")

    monkeypatch.setattr(fc.upcoming, "build", boom)
    monkeypatch.setattr(statmodel, "load_tuned", boom)
    code = fc.main(["--tidy-dir", str(tmp_path), "--as-of", "2025-11-03"])
    assert code == 2 and "STOP" in capsys.readouterr().out
    assert fc.main(["--tidy-dir", str(tmp_path), "--as-of", "2026-12-03"]) == 2


def test_cur_minutes_use_similar_predictions_and_the_rest_are_chosen(data):
    table, preds, info = run(data["wide"], data["oos"], data["rows"])
    assert info["range_shapes"]["minutes"] == "similar predictions"


def test_choose_walk_name_follows_the_tuned_file(tmp_path, capsys):
    assert fc.choose_walk_name(tmp_path, False) == "walkforward_ahead.parquet"
    assert fc.choose_walk_name(tmp_path, True) == "walkforward_ahead.parquet"  # no tuned file yet
    (tmp_path / "walkforward_ahead_tuned.parquet").write_text("x")
    assert fc.choose_walk_name(tmp_path, True) == "walkforward_ahead_tuned.parquet"
    assert fc.choose_walk_name(tmp_path, False) == "walkforward_ahead.parquet"
