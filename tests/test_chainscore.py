"""Step 3 of the chain: the score and the time left change the endings and the lengths."""

import numpy as np
import pandas as pd
from test_chain import toy_possessions

from nbaprops import chain
from nbaprops import chainscore as cs


def test_time_cells_and_margin_bands():
    period = [1, 2, 2, 3, 4, 4, 4, 4, 4, 5, 6]
    left = [10, 500, 120, 30, 400, 200, 61, 30, 24, 100, 5]
    assert chain.time_cell(period, left).tolist() == list(range(11))
    m = [-25, -20, -19, -13, -12, -3, -1, 0, 1, 3, 4, 5, 6, 12, 13, 19, 20, 40]
    got = chain.margin_band(m).tolist()
    assert got == [0, 0, 1, 1, 2, 5, 7, 8, 9, 11, 12, 12, 13, 14, 15, 15, 16, 16]
    assert [chain.MARGIN_LABELS[i] for i in chain.margin_band([-20, 0, 20])] == [
        "-20+",
        "0",
        "+20+",
    ]


def test_zero_score_effect_plays_exactly_as_before():
    t = chain.fit(toy_possessions())
    n = 80
    plain = chain.simulate(t, n, seed=5)
    assert plain.equals(chain.simulate(t, n, seed=5, by_score=chain.ScoreEffect.zero()))
    off = np.zeros((n, 2, len(chain.ENDINGS)))
    off[:, 0, chain.ENDINGS.index("made_three")] = 0.5
    pace = np.full((n, 2), 0.9)
    a = chain.simulate(t, n, seed=5, offset=off, pace=pace)
    b = chain.simulate(t, n, seed=5, offset=off, pace=pace, by_score=chain.ScoreEffect.zero())
    assert a.equals(b)


def test_leaders_easing_off_pull_margins_in():
    t = chain.fit(toy_possessions())
    n = 1500
    eff = chain.ScoreEffect.zero()
    ahead = np.array([-99] + chain.MARGIN_EDGES) > 0  # bands where the side with the ball leads
    for e in ("made_two", "made_three", "free_throws"):
        eff.off[:, ahead, chain.ENDINGS.index(e)] = -1.0
        eff.off[:, ~ahead, chain.ENDINGS.index(e)] = 0.3
    base = chain.simulate(t, n, seed=2)
    pulled = chain.simulate(t, n, seed=2, by_score=eff)
    sd = lambda g: (g.home_points - g.away_points).std()  # noqa: E731
    assert sd(pulled) < 0.8 * sd(base)
    s_base, s_pulled = chain.summary(base), chain.summary(pulled)
    assert s_pulled["margin slope, period 4 on before"] < s_base["margin slope, period 4 on before"]
    # slow possessions for every side: fewer of them
    slow = chain.ScoreEffect.zero()
    slow.pace[:] = np.log(1.5)
    assert (
        chain.simulate(t, n, seed=2, by_score=slow).home_poss.mean() < 0.8 * base.home_poss.mean()
    )


def test_effect_is_observed_over_expected_shrunk():
    cell = np.array([0, 0, 0, 0, 1, 1])
    ending = np.array([0, 0, 1, 2, 3, 4])
    p5 = np.full((6, 5), 0.2)
    obs, exp = np.full(6, 20.0), np.full(6, 10.0)
    cn = cs.count(cell, ending, p5, obs, exp)
    assert cn.o[0].tolist() == [2, 1, 1, 0, 0] and np.allclose(cn.e[0], 0.8)
    eff = cs.effect(cn, k=0.0, kp=0.0)
    assert np.isclose(eff.off[0, 0, 0], np.log(2 / 0.8))
    assert np.isclose(eff.pace[0, 0, 0], np.log(2.0))
    assert np.allclose(eff.off[0, 2], 0) and np.allclose(eff.pace[0, 2], 0)  # no possessions
    assert np.allclose(eff.off[..., chain.END_PERIOD], 0)
    big = cs.effect(cn, k=1e9, kp=1e9)
    assert np.abs(big.off).max() < 1e-6 and np.abs(big.pace).max() < 1e-6
    # the likelihood is better under the fitted offsets than under none
    assert cs.loglik(eff, cell, ending, p5) > cs.loglik(chain.ScoreEffect.zero(), cell, ending, p5)


def test_season_rates_leave_out_the_game():
    cols = [f"o_{c}" for c in ["c0", "c1", "c2", "c3", "c4", "obs", "exp"]]
    dcols = [c.replace("o_", "d_") for c in cols]
    rows = []
    games = [("A", "g0", True), ("B", "g0", False), ("A", "g1", True), ("B", "g1", False)]
    for team, gid, home in games:
        v = [10.0 + 50 * (team == "A" and gid == "g0"), 5, 20, 10, 5, 700, 700]
        row = {"team": team, "espn_game_id": gid, "home": home, "season": 2024}
        row.update(zip(cols, v, strict=True))
        row.update(zip(dcols, v, strict=True))
        rows.append(row)
    tg = pd.DataFrame(rows)
    st = type("S", (), {"k": 0.0, "kp": 0.0})()
    rates, league = cs.season_rates(tg, st, 14.0)
    # team A in g1 sees only g0, where it made many twos; in g0 it sees only g1
    assert rates["off"][2, 0] > 0.3 and rates["off"][0, 0] < 0
    assert set(league.index) == {"g0", "g1"} and np.isclose(league.lg_r.iloc[0], 1.0)


def test_summary_has_the_period_margin_slopes():
    g = chain.simulate(chain.fit(toy_possessions()), 300, seed=4)
    s = chain.summary(g)
    for q in (2, 3, 4):
        assert np.isfinite(s[f"margin slope, period {q} on before"])


def test_net_frame_takes_the_score_out_of_the_counts():
    import nbaprops.chainteams as ct

    toy = toy_possessions(n_games=2)
    t = chain.fit(toy)
    pf = ct.possession_frame(toy.assign(margin_start=0), t)
    same = cs.net_frame(pf, t, chain.ScoreEffect.zero())
    assert np.allclose(same[ct.SUMS].to_numpy(), pf[ct.SUMS].to_numpy())
    eff = chain.ScoreEffect.zero()
    eff.off[:, chain.margin_band(0), chain.ENDINGS.index("made_three")] = 1.0
    eff.pace[:, chain.margin_band(0), :] = np.log(2.0)
    net = cs.net_frame(pf, t, eff)
    three = pf.ending == chain.ENDINGS.index("made_three")
    j = ct.SHARE.index(chain.ENDINGS.index("made_three"))
    assert (net.loc[three, f"c{j}"] < 1).all() and (net.loc[~three, ct.CNT].sum(axis=1) > 1).all()
    assert np.allclose(net.obs, pf.obs / 2)
