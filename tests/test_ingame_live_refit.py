"""eda/ingame_live_refit.py: a refit training row carries the reader's believed clock and counts,
and its target is the rest of the game after those counts."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[1]


def load():
    sys.path.insert(0, str(ROOT / "eda"))
    spec = importlib.util.spec_from_file_location(
        "ingame_live_refit", ROOT / "eda" / "ingame_live_refit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_live_frame_replaces_counts_and_rebuilds_the_target():
    m = load()
    from ingame_live_inputs import LIVE

    base = pd.DataFrame(
        {"espn_game_id": ["1", "1"], "espn_player_id": ["a", "b"], "checkpoint": [18, 18],
         "final_min": [30.0, 20.0], "final_pts": [20.0, 10.0], "final_reb": [5.0, 5.0],
         "final_ast": [4.0, 4.0], "final_fg3m": [2.0, 2.0]}
    )  # fmt: skip
    for c in LIVE:
        base[c] = 1.0
    rows = base[["espn_game_id", "espn_player_id"]].copy()
    rows["cp"], rows["believed"], rows["version"] = 18, 17.5, "stale"
    for c in LIVE:
        rows[c] = 2.0
    rows["pts"] = [25.0, 3.0]  # more than final for one player: the target is clipped at 0
    out = m.live_frame(base, rows)
    assert (out.checkpoint == 17.5).all()
    assert np.allclose(out.rest_pts, [0.0, 7.0])
    assert np.allclose(out.rest_min, [28.0, 18.0])
    assert (out.pts == [25.0, 3.0]).all()


def test_usual_clocks_drops_rows_after_the_checkpoint_or_far_before_it():
    m = load()
    rows = pd.DataFrame({"cp": [6, 6, 6, 42, 42], "believed": [5.6, 6.0, 48.0, 36.0, 40.5]})
    kept = m.usual_clocks(rows)
    assert kept.believed.tolist() == [5.6, 6.0, 40.5]
