"""Possession network: reads forwards only, padding changes nothing, quantiles ordered.

Small random tensors, no data files, except the last two tests (skipped when data/tidy_long
is absent): the exact read steps against possseq's own checkpoint columns, and the saved
weights on real 2024-25 sequences cut or scrambled after a step."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")

from nbaprops import possnet as pn  # noqa: E402
from nbaprops import possseq as ps  # noqa: E402

KINDS = ["gru", "ff", "attn"]


def make(kind: str) -> pn.PossNet:
    torch.manual_seed(0)
    cfg = replace(pn.Config(), kind=kind, dropout=0.0)
    return pn.PossNet(cfg).eval()


def rand_x(b=3, t=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, pn.N_FEAT, generator=g)


@pytest.mark.parametrize("kind", KINDS)
def test_output_at_step_t_ignores_later_steps(kind):
    net, x = make(kind), rand_x()
    base = net(x)
    k = 5
    x2 = x.clone()
    x2[:, k + 1 :] += torch.randn_like(x2[:, k + 1 :]) * 5.0  # change everything after step k
    out = net(x2)
    assert torch.allclose(base[:, : k + 1], out[:, : k + 1], atol=1e-5)
    assert not torch.allclose(base[:, k + 1 :], out[:, k + 1 :], atol=1e-5)  # later ones move


@pytest.mark.parametrize("kind", KINDS)
def test_quantiles_are_ordered(kind):
    q = make(kind)(rand_x())
    assert q.shape == (3, 12, pn.N_T, pn.N_Q)
    assert (q[..., 1:] >= q[..., :-1]).all()


def test_no_bidirectional_layer_and_no_length_input():
    net = make("gru")
    assert not net.core.bidirectional
    assert net.embed[0].in_features == pn.N_FEAT == 61  # steps' own columns, no length/mask
    names = ps.INPUT_COLUMNS + ps.STATIC_COLUMNS
    assert not any("mask" in c or c == "n_steps" for c in names)


def test_padded_steps_change_neither_loss_nor_gradients():
    net = make("gru")
    x = rand_x()
    y = torch.randn(3, 12, pn.N_T)
    mask = torch.arange(12)[None, :] < torch.tensor([12, 9, 5])[:, None]
    grads = []
    for junk in (0.0, 123.0):
        xx, yy = x.clone(), y.clone()
        xx[~mask] = junk
        yy[~mask] = -junk
        net.zero_grad()
        loss = pn.pinball_loss(net(xx), yy, mask)
        loss.backward()
        grads.append((loss.item(), [p.grad.clone() for p in net.parameters()]))
    assert grads[0][0] == pytest.approx(grads[1][0], abs=1e-6)
    for a, b in zip(grads[0][1], grads[1][1], strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_padded_nan_cannot_reach_the_loss():
    net = make("gru")
    x, y = rand_x(), torch.randn(3, 12, pn.N_T)
    mask = torch.arange(12)[None, :] < torch.tensor([12, 9, 5])[:, None]
    base = pn.pinball_loss(net(x), y, mask)
    y2 = y.clone()
    y2[~mask] = float("nan")
    assert pn.pinball_loss(net(x), y2, mask).item() == pytest.approx(base.item(), abs=1e-7)


def test_loss_matches_possseq_masked_pinball_in_scaled_units():
    net = make("gru")
    x, y = rand_x(), torch.randn(3, 12, pn.N_T)
    mask = torch.arange(12)[None, :] < torch.tensor([12, 9, 5])[:, None]
    pred = net(x)
    assert pn.pinball_loss(pred, y, mask).item() == pytest.approx(
        ps.masked_pinball(pred, y, mask).item(), rel=1e-5
    )


def test_assemble_is_per_step_and_static_is_repeated():
    g = torch.Generator().manual_seed(3)
    norm = pn.Norm(torch.zeros(ps.N_IN), torch.ones(ps.N_IN), torch.zeros(8), torch.ones(8),
                   torch.ones(5) * 2.0)  # fmt: skip
    xraw = torch.randn(2, 6, ps.N_IN, generator=g)
    sraw = torch.randn(2, 8, generator=g)
    a = pn.assemble(xraw, sraw, norm)
    assert a.shape == (2, 6, pn.N_FEAT)
    x2 = xraw.clone()
    x2[:, 4:] += 3.0
    b = pn.assemble(x2, sraw, norm)
    assert torch.equal(a[:, :4], b[:, :4])
    assert torch.equal(a[:, 0, ps.N_IN : ps.N_IN + 8], a[:, 5, ps.N_IN : ps.N_IN + 8])


def test_reset_reads_the_step_alone():
    net, x = make("gru"), rand_x()
    steps = torch.tensor([[2, 7], [0, 11], [5, 5]])
    out = net.forward_at(x, steps, reset=True)
    for i in range(3):
        for j in range(2):
            one = net(x[i : i + 1, steps[i, j] : steps[i, j] + 1])  # a one-step sequence
            assert torch.allclose(out[i, j], one[0, 0], atol=1e-5)
    full = net.forward_at(x, steps, reset=False)
    assert torch.allclose(full[0, 0], net(x)[0, 2], atol=1e-6)


def test_sample_mask_keeps_k_real_steps():
    mask = torch.arange(12)[None, :] < torch.tensor([12, 9, 5])[:, None]
    gen = torch.Generator().manual_seed(0)
    s = pn.sample_mask(mask, 4, gen)
    assert (s.sum(1) == 4).all() and not (s & ~mask).any()
    assert torch.equal(pn.sample_mask(mask, 0, gen), mask)


def test_final_quantiles_never_below_so_far():
    rest = np.abs(np.random.default_rng(0).normal(size=(4, 3, 5, 19))).astype(np.float32)
    rest = np.sort(rest, axis=-1)
    so = np.random.default_rng(1).uniform(0, 30, size=(4, 3, 5)).astype(np.float32)
    f = pn.final_quantiles(rest, so)
    assert (f >= so[..., None]).all() and (f[..., 1:] >= f[..., :-1]).all()


@pytest.mark.skipif(
    not Path("data/tidy_long/possseq/2025/index.parquet").exists(), reason="no data"
)
def test_read_steps_are_the_clock_steps():
    tidy = Path("data/tidy_long")
    ss = ps.load_season(tidy, 2025)
    steps = pn.read_steps(ss, [6, 24, 42])
    rows = ss.index.offset.to_numpy()[:2000, None] + steps[:2000]
    x = np.asarray(ss.X[rows.reshape(-1)], np.float32).reshape(2000, 3, -1)
    assert np.all(x[:, :, ps.COL["is_clock"]] == 1.0)
    assert np.allclose(x[:, :, ps.COL["t_min"]], [6.0, 24.0, 42.0])
    assert np.all(steps[:2000] > ss.index[["ck6", "ck24", "ck42"]].to_numpy()[:2000])


@pytest.mark.skipif(
    not Path("data/tidy_long/possnet/gru_s42/model.pt").exists()
    or not Path("data/tidy_long/possseq/2025/index.parquet").exists(),
    reason="no trained network or no data",
)
@pytest.mark.parametrize("name", ["gru_s42", "nohist"])
def test_trained_weights_ignore_the_future_on_a_real_2025_sequence(name):
    """The saved network on real 2024-25 sequences: cutting the game after step k, or
    replacing every later step with noise, leaves the outputs at steps <= k unchanged."""
    tidy = Path("data/tidy_long")
    net, norm, _ = pn.load_net(tidy, name, torch.device("cpu"))
    net.eval()
    ss = ps.load_season(tidy, 2025)
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for i in rng.choice(len(ss.index), 5, replace=False):
            x, _, s = ss.sequence(int(i))
            xr = torch.from_numpy(np.asarray(x, np.float32))[None]
            sr = torch.from_numpy(np.asarray(s, np.float32))[None]
            full = net(pn.assemble(xr, sr, norm))[0]
            for k in rng.choice(xr.shape[1] - 1, 4, replace=False):
                cut = net(pn.assemble(xr[:, : k + 1], sr, norm))[0]
                assert torch.allclose(cut, full[: k + 1], atol=1e-5)
                x2 = xr.clone()
                x2[:, k + 1 :] = torch.randn_like(x2[:, k + 1 :]) * 50.0
                noisy = net(pn.assemble(x2, sr, norm))[0]
                assert torch.allclose(noisy[: k + 1], full[: k + 1], atol=1e-5)
                assert not torch.allclose(noisy[k + 1 :], full[k + 1 :], atol=1e-5)
