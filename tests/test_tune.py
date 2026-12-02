"""Tests for deploy/databricks/tune.py on a small fake table (a tmp dir stands in for the
volume, MLflow writes to a local file store)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("optuna")
pytest.importorskip("mlflow")

PATH = Path(__file__).resolve().parents[1] / "deploy" / "databricks" / "tune.py"
spec = importlib.util.spec_from_file_location("tune", PATH)
tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune)

FEATURES = [f"f{i}" for i in range(8)]
MARK_2025, MARK_LATER = 5e8, 1e9  # marker values in f0, to see which seasons reach a fit


def make_volume(tmp_path, lists=True):
    rng = np.random.default_rng(0)
    frames = []
    for season in range(2022, 2027):
        n = 120
        x = rng.normal(size=(n, len(FEATURES)))
        minutes = np.clip(20 + 6 * x[:, 0] + rng.normal(0, 3, n), 0, 46)
        df = pd.DataFrame(x, columns=FEATURES)
        df["season"] = season
        df["minutes"] = minutes
        for stat, scale in (("pts", 0.5), ("reb", 0.2), ("ast", 0.15), ("fg3m", 0.08)):
            df[stat] = rng.poisson(np.clip(scale * minutes * np.exp(0.1 * x[:, 1]), 0.1, None))
        if season == 2025:
            df["f0"] = MARK_2025
        if season == 2026:
            df["f0"] = MARK_LATER
        frames.append(df)
    stat_dir = tmp_path / "stat_model"
    stat_dir.mkdir()
    pd.concat(frames).to_parquet(stat_dir / "features_wide.parquet")
    pd.DataFrame({"name": FEATURES}).to_parquet(stat_dir / "features_wide_dictionary.parquet")
    if lists:
        (stat_dir / "kept_features_minutes.txt").write_text("f4\nf0\nf1\n")
        for s in tune.STATS:
            (stat_dir / f"kept_features_rate_{s}.txt").write_text("f6\nf1\nf2\n")
    return stat_dir


@pytest.fixture(autouse=True)
def local_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")


def run(tmp_path, model, *extra):
    return tune.main(
        ["--model", model, "--volume", str(tmp_path), "--trials", "2", "--ridge-trials", "2",
         "--timeout-minutes", "5", "--experiment", "test-tune", *extra]
    )  # fmt: skip


def test_minutes_study_end_to_end_and_result_fields(tmp_path):
    stat_dir = make_volume(tmp_path)
    result = run(tmp_path, "minutes")
    saved = json.loads((stat_dir / "tuned" / "minutes.json").read_text())
    for key in ("best_params", "trees_used", "inner_miss_best", "inner_miss_fixed",
                "valid_miss_best", "valid_miss_fixed", "trials_completed", "seconds",
                "feature_count", "timeout_cut_short"):  # fmt: skip
        assert key in saved, key
    assert saved["trials_completed"] == 2 and saved["timeout_cut_short"] is False
    assert saved["feature_count"] == 3
    assert saved["best_params"]["max_iter"] == 2000
    # the search starts at the fixed setting, so it can only match or beat it on the inner split
    assert result["inner_miss_best"] <= result["inner_miss_fixed"] + 1e-9


def test_rate_model_reports_both_misses(tmp_path):
    stat_dir = make_volume(tmp_path)
    result = run(tmp_path, "rate_pts")
    assert result["feature_count"] == 3
    assert "valid_miss_stat_minutes_x_rate_best" in result
    assert "valid_miss_stat_minutes_x_rate_fixed" in result
    assert "fixed" in result["minutes_model_settings"]  # no tuned minutes yet
    # now a tuned minutes file exists and is used
    run(tmp_path, "minutes")
    again = run(tmp_path, "rate_reb")
    assert again["minutes_model_settings"].startswith("tuned")
    assert (stat_dir / "tuned" / "rate_reb.json").exists()


def test_onestep_model_uses_union_of_lists(tmp_path):
    make_volume(tmp_path)
    result = run(tmp_path, "onestep_ast")
    assert result["feature_count"] == 5  # f0 f1 f2 f4 f6


def test_ridge_all_targets(tmp_path):
    stat_dir = make_volume(tmp_path)
    run(tmp_path, "ridge")
    saved = json.loads((stat_dir / "tuned" / "ridge.json").read_text())
    assert set(saved["targets"]) == {"minutes", "pts", "reb", "ast", "fg3m"}
    one = saved["targets"]["pts"]
    assert 1 <= one["best_params"]["alpha"] <= 30000
    assert one["trials_completed"] == 2 and one["feature_count"] == 5
    assert one["inner_miss_best"] <= one["inner_miss_fixed"] + 1e-9


def test_feature_union_and_missing_list_fallback(tmp_path, capsys):
    kept = {"minutes": ["f4", "f0"], "rate_pts": ["f6", "f0"]}
    dictionary = FEATURES
    assert tune.resolve_features("onestep_pts", kept, dictionary) == ["f0", "f4", "f6"]
    assert tune.resolve_features("rate_pts", kept, dictionary) == ["f0", "f6"]
    kept_missing = {"minutes": None, "rate_pts": None}
    assert tune.resolve_features("minutes", kept_missing, dictionary) == FEATURES
    assert "MISSING" in capsys.readouterr().out
    # end to end with no list files
    make_volume(tmp_path, lists=False)
    assert run(tmp_path, "minutes")["feature_count"] == len(FEATURES)


def test_later_seasons_never_reach_a_fit_and_search_scores_2024_only(tmp_path, monkeypatch):
    stat_dir = make_volume(tmp_path)
    cols = ["f0", "f1"]
    table = tune.load_table(str(stat_dir), cols)
    assert table.season.max() == 2025  # 2026 dropped on load

    seen = {"fit": [], "predict": []}
    cls = tune.make_hgb(tune.FIXED_PARAMS, 5).__class__
    orig_fit, orig_predict = cls.fit, cls.predict

    def spy_fit(self, X, y, *a, **k):
        seen["fit"].append((float(np.max(X["f0"])), len(X)))
        return orig_fit(self, X, y, *a, **k)

    def spy_predict(self, X):
        seen["predict"].append((float(np.max(X["f0"])), len(X)))
        return orig_predict(self, X)

    monkeypatch.setattr(cls, "fit", spy_fit)
    monkeypatch.setattr(cls, "predict", spy_predict)
    mlflow = tune.setup_mlflow("test-tune")
    study = tune.run_study("onestep", "pts", table, cols, 2, 5, mlflow)
    assert len(tune.complete(study)) == 2
    # during the search nothing from 2025 or 2026 is fitted or scored
    assert max(m for m, _ in seen["fit"] + seen["predict"]) < 1e8
    # fit rows are seasons <= 2023 (2 seasons x 120 rows), scored rows are season 2024 only
    assert {n for _, n in seen["fit"]} == {240}
    assert {n for _, n in seen["predict"]} == {120}


def test_trial_zero_is_the_fixed_setting(tmp_path):
    stat_dir = make_volume(tmp_path)
    table = tune.load_table(str(stat_dir), ["f0", "f1"])
    study = tune.run_study("minutes", "minutes", table, ["f0", "f1"], 2, 5, tune.setup_mlflow("t"))
    assert study.trials[0].params == tune.FIXED_PARAMS
    assert tune.FIXED_PARAMS["learning_rate"] == 0.04
    assert tune.FIXED_MAX_ITER == 600


def test_smoke_writes_to_a_separate_file(tmp_path):
    stat_dir = make_volume(tmp_path)
    run(tmp_path, "minutes", "--smoke")
    assert (stat_dir / "tuned" / "smoke_minutes.json").exists()
    assert not (stat_dir / "tuned" / "minutes.json").exists()


def _collect():
    path = Path(__file__).resolve().parents[1] / "deploy" / "databricks" / "collect.py"
    sp = importlib.util.spec_from_file_location("collect", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def test_collect_output_round_trips_through_load_tuned_shape(tmp_path):
    stat_dir = make_volume(tmp_path)
    run(tmp_path, "ridge")
    run(tmp_path, "minutes")
    collect = _collect()
    flat = collect.flatten(collect.read_all(stat_dir / "tuned"))
    assert "ridge" not in flat
    tuned = {name: dict(entry["best_params"]) for name, entry in flat.items()}  # as load_tuned
    assert "alpha" in tuned["ridge_pts"] and "learning_rate" in tuned["minutes"]
    assert len(collect.rows(flat)) >= 6


def test_result_saved_before_final_validation_and_flags(tmp_path):
    make_volume(tmp_path)
    result = run(tmp_path, "minutes")
    assert result["final_validation"] == "done"
    assert "trials_failed" in result and result["timeout_cut_short"] is False
