"""In-game joint layer (nbaprops.possjoint): with no links the draws are the independent draws
number for number; with links every variable keeps its own law; the link fit reads a known
correlation; the learned nets start as the link exactly and can learn a correlation that
depends on the state; the recalibration helpers behave. Synthetic data only."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")  # nbaprops.ingamemodel needs the `model` dependency group

import torch  # noqa: E402
from scipy import special  # noqa: E402

from nbaprops import possjoint as pj  # noqa: E402

NT, NC, NQ = pj.NT, pj.NC, pj.N_Q


def some_links(seed: int = 0) -> pj.Links:
    rng = np.random.default_rng(seed)
    lk = pj.Links.zero()
    nk = pj.NK
    lk.tt[:] = 0.2
    lk.own[:] = rng.uniform(0.0, 0.4, (NC, nk))
    lk.opp[:] = rng.uniform(-0.05, 0.1, (NC, nk))
    for ci in range(NC):
        w = np.eye(NT)
        w[0, 1:] = w[1:, 0] = 0.4
        w[1, 4] = w[4, 1] = 0.5
        lk.within[ci] = w
        m = np.full((nk, nk), -0.02)
        m[:3, :3] = -0.08
        lk.mate[ci] = m
        lk.oppo[ci] = np.full((nk, nk), 0.01)
    return lk


def test_no_links_is_identity_and_draws_equal_independent():
    side = np.array([0, 0, 0, 1, 1])
    s = pj.game_matrix(pj.Links.zero(), 3, side, np.array([2, 1, 0, 2, 2]))
    assert np.array_equal(s, np.eye(2 + NT * len(side)))
    rng = np.random.default_rng(1)
    d = 2 + NT * len(side)
    q = np.sort(rng.gamma(2.0, 3.0, (d, NQ)), axis=1)
    so = rng.integers(0, 20, d).astype(float)
    eps = rng.standard_normal((d, 300))
    out = pj.draw_game(q, so, {"independent": None, "link": np.linalg.cholesky(s)}, eps)
    assert np.array_equal(out["independent"], out["link"])


def test_links_keep_each_variable_standard_normal():
    side = np.array([0, 0, 0, 0, 1, 1, 1])
    tier = np.array([2, 2, 1, 0, 2, 1, 0])
    s, _ = pj.nearest_corr(pj.game_matrix(some_links(), 2, side, tier))
    assert np.allclose(np.diag(s), 1.0)
    lm = np.linalg.cholesky(s)
    assert np.allclose((lm * lm).sum(axis=1), 1.0)  # x = L eps has unit variance, row by row
    rng = np.random.default_rng(2)
    d = len(s)
    q = np.sort(rng.gamma(2.0, 3.0, (d, NQ)), axis=1)
    eps = rng.standard_normal((d, 200_000))
    out = pj.draw_game(q, np.zeros(d), {"independent": None, "link": lm}, eps)
    qi = np.quantile(out["independent"], [0.1, 0.5, 0.9], axis=1)
    ql = np.quantile(out["link"], [0.1, 0.5, 0.9], axis=1)
    assert (np.abs(qi - ql) / (qi[2] - qi[0])).max() < 0.03


def test_game_matrix_entries():
    lk = some_links()
    side, tier = np.array([0, 0, 1]), np.array([2, 0, 1])
    s = pj.game_matrix(lk, 4, side, tier)
    p = lambda i, k: 2 + NT * i + k  # noqa: E731
    c = lambda i, k: k * pj.N_TIER + tier[i]  # noqa: E731
    assert s[0, 1] == lk.tt[4]
    assert s[0, p(0, 1)] == lk.own[4, c(0, 1)] and s[1, p(0, 1)] == lk.opp[4, c(0, 1)]
    assert s[1, p(2, 3)] == lk.own[4, c(2, 3)] and s[0, p(2, 3)] == lk.opp[4, c(2, 3)]
    assert s[p(0, 0), p(0, 1)] == lk.within[4, 2, 0, 1]
    assert s[p(0, 0), p(1, 0)] == lk.mate[4, c(0, 0), c(1, 0)]
    assert s[p(0, 2), p(2, 2)] == lk.oppo[4, c(0, 2), c(2, 2)]
    assert np.allclose(s, s.T)


def synthetic_scores(n_games=400, per_side=4, rho_team=0.4, seed=3):
    """Players' and teams' normal scores with a known player-with-own-team correlation for
    points (channel 1) and nothing else."""
    rng = np.random.default_rng(seed)
    rows = []
    tz = rng.standard_normal((n_games, NC, 2))
    z = []
    for g in range(n_games):
        for sd in (0, 1):
            for p in range(per_side):
                e = rng.standard_normal((NC, NT))
                e[:, 1] = rho_team * tz[g, :, sd] + np.sqrt(1 - rho_team**2) * e[:, 1]
                z.append(e)
                rows.append({"g": g, "side": sd, "tier": p % 3, "pid": f"{g}-{sd}-{p}"})
    return np.array(z), tz, pd.DataFrame(rows)


def test_fit_links_reads_a_known_correlation():
    z, tz, keys = synthetic_scores(n_games=1500, per_side=6)  # two players a tier and side
    lk = pj.fit_links(z, tz, keys)
    pts = slice(pj.N_TIER, 2 * pj.N_TIER)  # points cells, all three tiers
    assert np.abs(lk.own[:, pts] - 0.4).max() < 0.08
    other = np.r_[0:3, 6:15]
    assert np.abs(lk.own[:, other]).max() < 0.08
    assert np.abs(lk.opp).max() < 0.08
    assert np.abs(lk.mate[:, pts, pts] - 0.16).max() < 0.08  # through the shared team score
    assert np.abs(lk.tt).max() < 0.15


def test_learned_nets_start_at_the_link():
    lk = some_links()
    torch.manual_seed(0)
    fp, ft = 6, 4
    lr = pj.Learned(pj.RhoNet(fp + NT + 1 + ft), pj.RhoNet(fp + len(pj.PAIRS_IN)),
                    pj.RhoNet(2 * fp + NT), pj.RhoNet(2 * ft), {})  # fmt: skip
    side = np.array([0, 0, 1, 1, 1])
    rng = np.random.default_rng(4)
    xp = rng.standard_normal((len(side), fp)).astype(np.float32)
    xt = rng.standard_normal((2, ft)).astype(np.float32)
    tier = np.array([0, 2, 1, 2, 0])
    over = pj.learned_over(lr, xp, xt, side, tier, 5, lk)
    a = pj.game_matrix(lk, 5, side, tier)
    b = pj.game_matrix(lk, 5, side, tier, over)
    assert np.allclose(a, b, atol=1e-6)


def test_fit_rel_learns_a_state_dependent_correlation():
    rng = np.random.default_rng(5)
    n = 60_000
    x = rng.standard_normal((n, 1)).astype(np.float32)
    rho = np.where(x[:, 0] > 0, 0.6, -0.3)
    a = rng.standard_normal(n)
    b = rho * a + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    d = pj.RelData(x, None, np.zeros(n, np.float32), a.astype(np.float32),
                   b.astype(np.float32), np.arange(n) // 20)  # fmt: skip
    log: dict = {}
    net = pj.fit_rel(d, 42, log, "test", max_epochs=15)
    r = pj.rho_of(net, d)
    assert abs(r[x[:, 0] > 0.5].mean() - 0.6) < 0.1
    assert abs(r[x[:, 0] < -0.5].mean() + 0.3) < 0.1
    assert log["test"]["stop loss, learned"] < log["test"]["stop loss, link"]


def test_plackett_and_platt():
    pa, pb, pab = np.array([0.3, 0.5]), np.array([0.4, 0.5]), np.array([0.2, 0.25])
    back = pj.plackett(pa, pb, pab, pa, pb, 10**7)
    assert np.allclose(back, pab, atol=1e-4)
    ind = pj.plackett(pa, pb, pa * pb, np.array([0.1, 0.7]), np.array([0.2, 0.6]), 10**7)
    assert np.allclose(ind, [0.02, 0.42], atol=1e-4)
    rng = np.random.default_rng(6)
    p = rng.uniform(0.05, 0.95, 50_000)
    y = (rng.random(len(p)) < p).astype(float)
    w = pj.platt_fit(p, y)
    assert abs(w[0]) < 0.05 and abs(w[1] - 1) < 0.05
    w2 = pj.platt_fit(np.clip(p * 0.6, 0.01, 0.99), y)  # chances too low: moved up
    assert pj.platt_apply(w2, np.array([0.3]))[0] > 0.3


def test_pit_gives_normal_scores():
    """Results drawn from the quantiles themselves (whole numbers: rounded) give normal
    scores that are standard normal."""
    rng = np.random.default_rng(7)
    n = 40_000
    base = np.quantile(rng.gamma(3.0, 2.0, 200_000), pj.QUANTILES)
    q = np.tile(base, (n, 1))
    x = pj.cj.quantile_draws(q, rng.random((n, 1)))[:, 0]
    for y, integer in ((x, False), (np.round(x), True)):
        z = pj.pit(q, y, integer, rng)
        assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.03
        u = special.ndtr(z)
        assert 0.09 < (u < 0.1).mean() < 0.11


def test_shrink_keeps_unit_diagonal_and_is_positive_definite():
    """The learned matrix is used as it is when valid; otherwise it moves toward the link along
    a straight line, so the diagonal stays 1 (each variable keeps its own law)."""
    link = np.eye(3)
    link[0, 1] = link[1, 0] = 0.2
    good = np.eye(3)
    good[0, 2] = good[2, 0] = 0.5
    s, lam = pj.shrink_to_psd(link, good)
    assert lam == 1.0 and np.array_equal(s, good)
    bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    assert np.linalg.eigvalsh(bad)[0] < 0
    s, lam = pj.shrink_to_psd(link, bad)
    assert 0.0 < lam < 1.0
    assert np.allclose(np.diag(s), 1.0)
    assert np.linalg.eigvalsh(s)[0] >= 1e-6
    assert np.allclose(s, link + lam * (bad - link))
    lm = np.linalg.cholesky(s)
    assert np.allclose((lm * lm).sum(axis=1), 1.0)


def test_fixed_tables_open_events_only():
    """Row-events already decided at the checkpoint (points so far over the mark, score so far
    over the total's mark) are left out of the open table and counted in the full one."""
    rng = np.random.default_rng(8)
    n_p, n_t = len(pj.PLAYER_MARKS), len(pj.TOTAL_MARKS)
    pa = rng.uniform(0.2, 0.8, (2, n_p))
    pb = rng.uniform(0.2, 0.8, n_t)
    fixed = {
        "method": "link", "ci": 0, "r": np.arange(2), "pa": pa, "pb": pb,
        "pab": pa[:, :, None] * pb[None, None, :], "y": np.array([22.0, 8.0]), "ytot": 230.0,
        "so": np.array([16.0, 3.0]),  # the first player is already over 9.5 and 14.5
        "so_tot": 100.0,
    }  # fmt: skip
    qa, qb = rng.uniform(0.2, 0.8, (1, len(pj.MATE_MARKS))), rng.uniform(0.2, 0.8, (1, 4))
    mates = {
        "method": "link", "ci": 0, "ra": np.array([0]), "rb": np.array([1]), "pa": qa, "pb": qb,
        "pab": qa * qb, "ya": np.array([22.0]), "yb": np.array([8.0]),
        "soa": np.array([12.0]), "sob": np.array([0.0]),  # one of the two is already over 9.5
    }  # fmt: skip
    acc = {  # the same records at every checkpoint
        "fixed": [{**fixed, "ci": ci} for ci in range(NC)],
        "mates": [{**mates, "ci": ci} for ci in range(NC)],
    }
    same = np.array([0.0, 1.0])
    platt = {k: {ci: same for ci in range(NC)} for k in ("player", "total")}
    full = pj.fixed_tables(acc, None, platt)
    opened = pj.fixed_tables(acc, None, platt, open_only=True)
    assert "share of row-events open" not in full.columns

    def pick(t, fam):
        return t[(t.family == fam) & (t.checkpoint == pj.CK[0]) & (t.singles == "raw")]

    assert set(pick(full, "player and game total").rows) == {2 * n_p * n_t}
    assert set(pick(opened, "player and game total").rows) == {(2 * n_p - 2) * n_t}
    assert set(pick(full, "two teammates").rows) == {len(pj.MATE_MARKS)}
    assert set(pick(opened, "two teammates").rows) == {len(pj.MATE_MARKS) - 1}
    share = pick(opened, "player and game total")["share of row-events open"]
    assert np.allclose(share, (2 * n_p - 2) / (2 * n_p))


def test_clipped_corr_ignores_one_wild_miss():
    rng = np.random.default_rng(9)
    a = rng.standard_normal(5000)
    b = 0.3 * a + np.sqrt(1 - 0.09) * rng.standard_normal(5000)
    a[0], b[0] = 300.0, -5.0
    assert abs(np.corrcoef(a, b)[0, 1] - 0.3) > 0.15
    assert abs(pj.clipped_corr(a, b) - 0.3) < 0.05
