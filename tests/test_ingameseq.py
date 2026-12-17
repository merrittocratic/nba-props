"""Tests for nbaprops.ingameseq on tiny synthetic data (CPU, seconds)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")  # nbaprops.ingameseq needs the `torch` dependency group
pytest.importorskip("sklearn")  # needs the `model` dependency group

import torch  # noqa: E402
from test_ingamemodel import synthetic  # noqa: E402

from nbaprops import ingamemodel as igm  # noqa: E402
from nbaprops import ingameseq as sq  # noqa: E402

CFG = replace(sq.Config(), embed=8, hidden=8, max_epochs=3, patience=3, device="cpu")


def tiny_frame():
    d = igm.add_usual(igm.clean(synthetic(n_games=20)))
    return d


def tiny_seqs(frame, scaler):
    return sq.build_sequences(frame, scaler)


def test_causal_output_ignores_later_steps():
    torch.manual_seed(0)
    net = sq.SeqNet(len(igm.FEATURES), CFG).eval()
    x = torch.randn(5, sq.N_STEPS, len(igm.FEATURES))
    base = net(x)
    for t in range(sq.N_STEPS):
        x2 = x.clone()
        x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :]) * 5
        out = net(x2)
        assert torch.allclose(out[:, : t + 1], base[:, : t + 1], atol=1e-6), t
    x3 = x.clone()
    x3[:, 0] += 1.0  # changing an early step does change later outputs
    assert not torch.allclose(net(x3)[:, -1], base[:, -1])


def test_quantiles_non_decreasing_and_not_negative():
    d = tiny_frame()
    scaler = sq.Scaler(igm.make_features(d))
    tr = tiny_seqs(d, scaler)
    model = sq.fit(tr, tr, scaler, CFG, log=lambda *a, **k: None)
    q = sq.predict_rest(model, tr)
    assert q.shape[1:] == (sq.N_STEPS, len(sq.TARGETS), 19)
    assert (np.diff(q, axis=-1) >= 0).all()
    assert (q >= 0).all()
    cols = sq.network_columns(model, d)
    names = [f"network__pts__{n}" for n in igm.Q_NAMES]
    arr = pd.DataFrame(cols)[names].to_numpy()
    assert (np.diff(arr, axis=1) >= 0).all()
    assert len(arr) == len(d)


def test_rerun_with_seed_repeats():
    d = tiny_frame()
    scaler = sq.Scaler(igm.make_features(d))
    tr = tiny_seqs(d, scaler)
    a = sq.predict_rest(sq.fit(tr, tr, scaler, CFG, log=lambda *a, **k: None), tr)
    b = sq.predict_rest(sq.fit(tr, tr, scaler, CFG, log=lambda *a, **k: None), tr)
    assert np.array_equal(a, b)


def test_scaler_uses_the_frame_it_is_given_and_sequences_line_up():
    d = tiny_frame()
    scaler = sq.Scaler(igm.make_features(d[d.season <= 2024]))
    s = sq.build_sequences(d, scaler)
    assert s.mask.sum() == len(d)
    assert (s.x[~s.mask] == 0).all()
    rest = d[[igm.rest_name(t) for t in sq.TARGETS]].to_numpy(np.float32)
    assert np.array_equal(s.y[s.seq, s.step], rest)
    assert not any(c.startswith(("rest_", "final_")) for c in igm.FEATURES)


def test_dev_option_parses_and_defaults_stay(monkeypatch):
    """--dev is off by default, and the season constants it moves are restored here."""
    for name in ("TRAIN_THROUGH", "VALIDATION", "MAX_SEASON"):
        monkeypatch.setattr(igm, name, getattr(igm, name))
    assert not sq.parse([]).dev
    args = sq.parse(["--dev", "--out-dir", "x"])
    assert args.dev and args.out_dir == "x"
    assert (igm.TRAIN_THROUGH, igm.VALIDATION) == (2024, 2025)
    igm.set_dev_fold()
    assert (igm.TRAIN_THROUGH, igm.VALIDATION, igm.MAX_SEASON) == (2023, 2024, 2024)
    assert igm.output_names(True) == "_dev"
