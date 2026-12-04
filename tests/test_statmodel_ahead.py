"""statmodel: the --ahead feature set, load_tuned clearing, and the unchanged default path."""

import json

import pandas as pd
import pytest

pytest.importorskip("sklearn")  # nbaprops.statmodel needs the `model` dependency group

from nbaprops import statmodel  # noqa: E402

GROUPS = {
    "form": ["f1", "f2"],
    "availability": ["a1"],
    "teammates out": ["t1"],
    "game market": ["m1"],
}


def dictionary() -> pd.DataFrame:
    rows = [(n, g) for g, names in GROUPS.items() for n in names]
    return pd.DataFrame(rows, columns=["name", "group"])


def write_lists(tidy, tag, names):
    for model in ["minutes", *[f"rate_{s}" for s in statmodel.STATS]]:
        (tidy / f"kept_features_{tag}{model}.txt").write_text("\n".join(names))


def test_default_path_is_the_whole_dictionary_and_the_tip_off_lists(tmp_path):
    d = dictionary()
    write_lists(tmp_path, "", ["f1", "a1", "m1"])
    write_lists(tmp_path, "ahead_", ["f2"])
    out_dict, cols = statmodel.feature_columns(tmp_path, d, kept=False, ahead=False)
    assert out_dict is d and cols == d.name.tolist()
    out_dict, cols = statmodel.feature_columns(tmp_path, d, kept=True, ahead=False)
    assert out_dict is d
    assert cols == statmodel.load_kept(tmp_path, d)  # exactly what run did before --ahead
    assert cols["minutes"] == ["f1", "a1", "m1"]


def test_ahead_leaves_out_late_groups_and_reads_the_ahead_lists(tmp_path):
    d = dictionary()
    write_lists(tmp_path, "", ["f1", "a1", "m1"])
    write_lists(tmp_path, "ahead_", ["f2", "f1"])
    out_dict, cols = statmodel.feature_columns(tmp_path, d, kept=False, ahead=True)
    assert out_dict.name.tolist() == ["f1", "f2"] and cols == ["f1", "f2"]
    for late in statmodel.LATE_GROUPS:
        assert late not in set(out_dict.group)
    out_dict, cols = statmodel.feature_columns(tmp_path, d, kept=True, ahead=True)
    assert cols == statmodel.load_kept(tmp_path, out_dict, ahead=True)
    assert cols["minutes"] == ["f1", "f2"]
    assert cols["onestep_pts"] == ["f1", "f2"]


def test_load_tuned_clears_the_previous_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(statmodel, "TUNED", {})
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    one.write_text(json.dumps({"minutes": {"best_params": {"max_iter": 7}}}))
    two.write_text(json.dumps({"rate_pts": {"best_params": {"max_iter": 9}}}))
    statmodel.load_tuned(one)
    statmodel.load_tuned(two)
    assert set(statmodel.TUNED) == {"rate_pts"}
    assert statmodel.boosted(name="minutes").max_iter == statmodel.BOOSTED["max_iter"]
