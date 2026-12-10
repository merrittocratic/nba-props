"""Game-linked draws (G) and resampled misses (R): the engine equals simulate.draw, G with no
links equals B exactly, links leave every score standard normal, the fit reads a known
correlation, R applies a past game's scores by rank. Synthetic rows only."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # nbaprops.simulate needs the `model` dependency group

from scipy import special  # noqa: E402

from nbaprops import gamesim as gs  # noqa: E402
from nbaprops import simulate as sm  # noqa: E402
from nbaprops.statmodel import STATS  # noqa: E402

CORR = np.array([[1.0, 0.1, 0.05, 0.5], [0.1, 1.0, 0.1, 0.05], [0.05, 0.1, 1.0, 0.1],
                 [0.5, 0.05, 0.1, 1.0]])  # fmt: skip


def params() -> sm.Params:
    grid = np.sort(np.random.default_rng(3).normal(0, 5, sm.GRID))
    return sm.Params(np.array([10.0, 20.0, 30.0]), np.tile(grid, (4, 1)),
                     np.array([[0.3] * 4, [0.15] * 4, [0.08] * 4]),
                     np.array([0.1, 0.02, 0.0, 0.12]), CORR)  # fmt: skip


def held(n_games: int = 4, per_team: int = 6, seed: int = 0) -> gs.Held:
    rng = np.random.default_rng(seed)
    games = pd.DataFrame({"espn_game_id": [str(100 + g) for g in range(n_games)],
                          "home_team": [f"H{g}" for g in range(n_games)],
                          "away_team": [f"A{g}" for g in range(n_games)],
                          "home_score": rng.integers(90, 130, n_games),
                          "away_score": rng.integers(90, 130, n_games)})  # fmt: skip
    rows = []
    for g in range(n_games):
        for side, team in ((0, f"H{g}"), (1, f"A{g}")):
            for p in range(per_team - (side == 1)):  # the sides differ in size
                pm = rng.uniform(4, 36)
                rows.append({"espn_game_id": str(100 + g), "espn_player_id": f"{g}{side}{p}",
                             "team": team, "pred_minutes": pm, "minutes": float(round(pm)),
                             **{f"pred_rate36_{s}": r for s, r in
                                zip(STATS, [18.0, 8.0, 5.0, 2.0], strict=True)},
                             **{s: float(rng.integers(0, 10)) for s in STATS}})  # fmt: skip
    r = gs.attach_games(pd.DataFrame(rows), games)
    return gs.Held(games, r, np.full((n_games, 2), 112.0))


def tfit() -> gs.TeamFit:
    resid = np.random.default_rng(4).normal(0, 12, 5000)
    return gs.TeamFit(np.array([0.0, 1.0, 0.0]), np.quantile(resid, (np.arange(1000) + 0.5)
                                                             / 1000), resid)  # fmt: skip


def links_some(r_ha: float = 0.3) -> gs.Links:
    lk = gs.Links.zero(r_ha)
    lk.team[0, :] = 0.15
    lk.team[1, :] = -0.05
    lk.pair[0, :, :] = -0.03
    lk.pair[1, :, :] = 0.02
    for k in range(3):  # minutes of teammates move together
        lk.pair[0, k, :3] = 0.2
        lk.pair[0, :3, k] = 0.2
    return lk


def test_engine_equals_simulate_draw():
    p = params()
    h = held()
    pm = h.rows.pred_minutes.to_numpy(float)
    rate = h.rows[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    m1, c1 = sm.draw(p, pm, rate, 300, np.random.default_rng(9), CORR)
    u, e = gs.base_noise(len(pm), 300, np.random.default_rng(9))
    m2, c2 = gs.draw_given(p, pm, rate, u, e @ np.linalg.cholesky(CORR).T)
    assert np.array_equal(m1, m2)
    assert np.array_equal(c1, c2)


def test_g_with_no_links_is_b_exactly():
    p, h = params(), held()
    b = gs.draw_version("B", h, p, gs.Links.zero(0.3), tfit(), None, 200, 42)
    g = gs.draw_version("G", h, p, links_some().scaled(0.0), tfit(), None, 200, 42)
    for c in [*gs.CHANNELS, "team"]:
        assert np.array_equal(b[c], g[c])
    g2 = gs.draw_version("G", h, p, links_some(), tfit(), None, 200, 42)
    assert not np.array_equal(b["pts"], g2["pts"])
    assert np.array_equal(b["team"], gs.draw_version("A", h, p, gs.Links.zero(0.3), tfit(), None,
                                                     200, 42)["team"])  # fmt: skip


def test_links_keep_each_score_standard_normal():
    h = held(n_games=1, per_team=8)
    lk = links_some()
    s = gs.game_corr(lk, CORR, h.rows.side.to_numpy(), h.rows.tier.to_numpy())
    assert np.allclose(np.diag(s), 1.0)
    rng = np.random.default_rng(5)
    n, big = len(h.rows), 40000
    u, e = gs.base_noise(n, big, rng)
    z = e @ np.linalg.cholesky(CORR).T
    a, b = rng.standard_normal((1, big)), rng.standard_normal((1, big))
    tt = np.stack([a, 0.3 * a + np.sqrt(1 - 0.09) * b], axis=2)
    stats = {"games": 0, "games made positive definite": 0, "largest change of an entry": 0.0}
    u2, z2, t2 = gs.link_block(lk, CORR, h.rows, u, e, z, tt, np.stack([a, b], axis=2), stats)
    x = np.concatenate([special.ndtri(u2)[..., None], z2], axis=2)
    assert np.abs(x.mean(axis=1)).max() < 0.03
    assert np.abs(x.std(axis=1) - 1).max() < 0.03
    assert np.abs(t2.std(axis=1) - 1).max() < 0.03
    # the links are there: two teammates' minutes and a player's points with his team's
    mates = np.flatnonzero(h.rows.side.to_numpy() == 0)[:2]
    assert np.corrcoef(x[mates[0], :, 0], x[mates[1], :, 0])[0, 1] > 0.1
    home = mates[0]
    assert np.corrcoef(x[home, :, 1], t2[0, :, 0])[0, 1] > 0.1


def test_fit_links_reads_a_known_correlation():
    h = held(n_games=400, per_team=5, seed=2)
    rows = h.rows
    rng = np.random.default_rng(6)
    n = len(rows)
    game = rng.standard_normal(400)
    x = rng.standard_normal((n, 5))
    x[:, 1] = np.sqrt(1 - 0.25) * x[:, 1] + 0.5 * game[rows.g.to_numpy()]  # points share a game
    tlat = rng.standard_normal((400, 2))
    lk = gs.fit_links(rows, x, tlat)
    cells = [3 + k for k in range(3)]  # points, every tier
    seen = lk.pair[1][np.ix_(cells, cells)]
    has = ~np.isnan(seen) & (seen != 0)
    assert np.abs(seen[has] - 0.25).max() < 0.08
    assert np.abs(lk.pair[1][0, 0]) < 0.08  # minutes: nothing shared
    assert np.allclose(lk.pair[0], lk.pair[0].T)


def test_r_applies_a_past_games_scores_by_rank():
    p, h = params(), held(n_games=2, per_team=5)
    pool = gs.Pool(np.array([[1.5, -1.0]]), np.full((1, 2, gs.RMAX, 5), np.nan),
                   np.array([224.0]), np.array([3.0]))  # fmt: skip
    pool.x[0, 0, :3] = 2.0  # the home team's top three had a big night; the rest: nobody
    d = gs.draw_version("R none", h, p, gs.Links.zero(0.3), tfit(), pool, 100, 42)
    b = gs.draw_version("B", h, p, gs.Links.zero(0.3), tfit(), None, 100, 42)
    rk, side = h.rows["rank"].to_numpy(), h.rows.side.to_numpy()
    top = (side == 0) & (rk < 3)
    # every draw of a matched player uses the same past scores, so it never changes
    assert (d["minutes"][top].std(axis=1) == 0).all()
    # players without a counterpart are drawn exactly as in B
    assert np.array_equal(d["pts"][~top], b["pts"][~top])
    # the teams' points come from the past game's scores: home high, away low
    assert (d["team"][:, 0] > 112).all() and (d["team"][:, 1] < 112).all()


def test_nearest_corr_and_team_scores():
    s, change = gs.nearest_corr(CORR)
    assert change == 0.0 and np.array_equal(s, CORR)
    bad = np.full((4, 4), -0.6) + np.eye(4) * 1.6
    fixed, change = gs.nearest_corr(bad)
    assert change > 0 and np.allclose(np.diag(fixed), 1.0)
    assert np.linalg.eigvalsh(fixed).min() > 0
    t = pd.DataFrame({"reg": np.full(2000, 110.0), "pp240": np.full(2000, 110.0),
                      "score": 110 + np.random.default_rng(8).normal(0, 12, 2000),
                      "season": 2022})  # fmt: skip
    f = gs.fit_team(t, (2022,))
    z = gs.team_scores(f, t)
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.03


def test_fixed_mark_events_are_the_same_for_every_method():
    from nbaprops import chainjoint as cj

    rng = np.random.default_rng(11)
    n, big = 40, 4000
    real_total = np.repeat(rng.integers(200, 250, n // 2), 2).astype(float)
    rows = pd.DataFrame({"g": np.repeat(np.arange(n // 2), 2), "top5": True,
                         "pts": rng.integers(5, 35, n).astype(float),
                         "real_total": real_total})  # fmt: skip
    game = rng.standard_normal((n // 2, big))
    own = rng.standard_normal((n, big))
    totals = 225 + 18 * game
    mask = np.ones((n, big), bool)
    linked = 18 + 7 * (0.6 * game[rows.g.to_numpy()] + 0.8 * own)
    unlinked = 18 + 7 * own
    a = cj.fixed_mark_events(rows, linked, mask, totals)
    b = cj.fixed_mark_events(rows, unlinked, mask, totals)
    assert len(a) == 2 * (len(cj.FIXED_PLAYER_MARKS) * len(cj.FIXED_TOTAL_MARKS) + 1)
    # the events do not depend on the draws: same rows and real rates for both methods
    assert np.array_equal(a["real rate"], b["real rate"]) and np.array_equal(a.rows, b.rows)
    pa = a[a["player mark"].isna()].set_index("method")["mean chance"]
    pb = b[b["player mark"].isna()].set_index("method")["mean chance"]
    assert pa["joint"] > pa["product of single chances"] + 0.01  # moving together shows
    assert abs(pb["joint"] - pb["product of single chances"]) < 0.003
    assert pa.loc["joint"] != pb.loc["joint"]
