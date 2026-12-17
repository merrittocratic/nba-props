"""eda/possession_live_inputs.py: the rebuilt steps of a cut game equal the stored ones at quarter
ends, and stale versions exist only at the mid-quarter checkpoints. Skipped without the data."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
TIDY = ROOT / "data" / "tidy_long"
DELAYS = ROOT / "data" / "ingame_live" / "delays.json"

pytestmark = pytest.mark.skipif(
    not (TIDY / "possseq" / "2025").exists() or not DELAYS.exists(),
    reason="needs data/tidy_long and data/ingame_live",
)


def load():
    sys.path.insert(0, str(ROOT / "eda"))
    spec = importlib.util.spec_from_file_location(
        "possession_live_inputs", ROOT / "eda" / "possession_live_inputs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cut_equals_stored_at_quarter_ends():
    m = load()
    ss, rows, plays, box, ids = m.setup(TIDY, 2)
    delays = json.loads(DELAYS.read_text())
    jobs, _ = m.make_jobs(ss, rows, plays, box, ids, delays, m.SEED, TIDY)
    assert jobs
    for job in jobs:
        _, players, out = m.one_game(job)
        assert len(players) > 0
        seen = {(v, c) for v, c, *_ in out}
        assert not any(v == "stale" and c in (12, 24, 36) for v, c in seen)
        for version, c, believed, x, so, exact, _ in out:
            assert x.shape[0] == len(players) and so.shape == (len(players), 5)
            if version == "cut" and c in (12, 24, 36):
                assert np.all(exact == 1.0)
            if version == "stale":
                assert believed < c
