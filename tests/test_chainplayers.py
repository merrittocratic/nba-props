"""Step 4 of the chain: who gets the stat, with real lineups laid on the simulated clock."""

import numpy as np
import pandas as pd
from test_chain import toy_possessions

from nbaprops import chain
from nbaprops import chainplayers as cp

E = len(chain.ENDINGS)


def toy_counts() -> cp.Counts:
    oreb = np.zeros((E, cp.MAX_OREB + 1))
    oreb[:, 0], oreb[:, 1] = 0.8, 0.2
    dreb = np.zeros((E, chain.MAX_POINTS + 1, cp.MAX_DREB + 1))
    dreb[:, :, 0] = 1.0
    dreb[chain.ENDINGS.index("miss_def_rebound"), :, :] = [0.0, 1.0, 0.0]
    return cp.Counts(oreb, dreb, 0.9, np.array([0.5, 0.8]), 0.1)


def toy_weights(n_games=2, n_slots=10):
    rng = np.random.default_rng(0)
    W = rng.uniform(0.05, 0.4, (n_games, n_slots + 1, len(cp.TYPES)))
    W[:, -1] = 0.0  # the dump slot is never drawn
    A = np.full((n_games, n_slots + 1, 2), 0.6)
    return W, A


def test_points_add_up_and_go_to_the_offense():
    W, A = toy_weights()
    m = 4000
    rng = np.random.default_rng(1)
    g = rng.integers(0, 2, m)
    unit = np.arange(m)
    off5 = np.tile(np.arange(5), (m, 1))
    def5 = np.tile(np.arange(5, 10), (m, 1))
    end = rng.integers(0, E, m)
    pts = np.where(end == cp.M2, 2, np.where(end == cp.M3, 3, rng.integers(0, 3, m)))
    pts = np.where(end == chain.ENDINGS.index("miss_def_rebound"), 0, pts)
    cr = cp.Credit(m, W, A, toy_counts(), seed=3)
    cr.credit(unit, g, off5, def5, end, pts, n_oreb=np.zeros(m, int))
    got = cr.acc[:, :, cp.STATS.index("pts")]
    assert (got.sum(axis=1) == pts).all()  # every point goes to someone
    assert got[:, 5:].sum() == 0  # and only to the side with the ball
    threes = cr.acc[:, :, cp.STATS.index("fg3m")].sum(axis=1)
    assert (threes == (end == cp.M3)).all()
    # one defensive rebound per miss and defensive rebound, to a defender
    reb = cr.acc[:, :, cp.STATS.index("reb")]
    miss = end == chain.ENDINGS.index("miss_def_rebound")
    assert (reb[:, 5:10].sum(axis=1) == miss).all() and reb[:, :5].sum() == 0
    # assists: never to the shooter, about the assisted rate of 0.6 on twos
    ast = cr.acc[:, :, cp.STATS.index("ast")]
    scorer = got.argmax(axis=1)
    assert ast[np.arange(m), scorer][end == cp.M2].sum() == 0
    assert abs(ast.sum(axis=1)[end == cp.M2].mean() - 0.6) < 0.05


def test_pick_follows_the_shares_and_skips_the_dump():
    W, A = toy_weights(1, 10)
    W[0, :5, cp.FG2] = [0.5, 0.25, 0.125, 0.125, 0.0]
    cr = cp.Credit(1, W, A, toy_counts(), seed=4)
    m = 40000
    five = np.tile(np.arange(5), (m, 1))
    who = cr.pick(np.zeros(m, int), five, cp.FG2)
    share = np.bincount(who, minlength=5) / m
    assert np.allclose(share, [0.5, 0.25, 0.125, 0.125, 0.0], atol=0.01)
    pad = five.copy()
    pad[:, 4] = 10  # the dump slot as a lineup pad
    assert (cr.pick(np.zeros(m, int), pad, cp.FG2) != 10).all()
    excl = cr.pick(np.zeros(m, int), five, cp.FG2, excl=np.zeros(m, int))
    assert (excl != 0).all()


def test_real_lineups_on_the_simulated_clock():
    # game 0 had overtime (5 periods), game 1 did not
    key = np.array([0.0, 1500.0, 2880.0]) + 0 * cp.GAP
    key = np.concatenate([key, cp.GAP + np.array([0.0, 2500.0])])
    lu = {"key": key, "home": np.arange(5)[:, None].repeat(5, 1),
          "away": np.arange(5)[:, None].repeat(5, 1), "periods": np.array([5, 4])}  # fmt: skip
    W, A = toy_weights()
    cb = cp.ChainCredit(1, lu, np.zeros((2, 2, E, 5)), W, A, toy_counts(), seed=0)
    g = np.array([0, 0, 0, 0, 1, 1, 1])
    period = np.array([1, 3, 5, 6, 1, 4, 5])
    clock = np.array([10.0, 60.0, 30.0, 30.0, 10.0, 600.0, 200.0])
    pos = cb.lineup_at(g, period, clock)
    # game 0: P1 -> stint 0; P3 at 1500 s -> stint 1; OT1 and a second OT -> its OT stint 2;
    # game 1: P1 -> stint 3; P4 at 2760 s -> stint 4; a simulated OT -> late P4, stint 4
    assert pos.tolist() == [0, 1, 2, 2, 3, 4, 4]
    assert cb.lineup_at(np.array([1]), np.array([4]), np.array([300.0])).tolist() == [3]


def test_callback_does_not_change_the_games():
    t = chain.fit(toy_possessions())
    seen = []
    a = chain.simulate(t, 60, seed=9)
    b = chain.simulate(t, 60, seed=9, on_possession=lambda *x: seen.append(len(x[0])))
    assert a.equals(b)
    assert sum(seen) == (a.home_poss + a.away_poss).sum()


def toy_credit_possessions() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.DataFrame({"espn_game_id": ["g1", "g2"], "season": [2024, 2024],
                          "date": pd.to_datetime(["2024-01-01", "2024-01-03"])})  # fmt: skip
    five_a, five_b = ["a1", "a2", "a3", "a4", "a5"], ["b1", "b2", "b3", "b4", "b5"]
    rows = []
    for _gid in ("g1", "g2"):
        rows += [
            dict(raw_ending="made_two", shooter_id="a1", assister_id="a2", fouled_id=None,
                 turnover_id=None),
            dict(raw_ending="made_two", shooter_id="a1", assister_id=None, fouled_id=None,
                 turnover_id=None),
            dict(raw_ending="made_three", shooter_id="a3", assister_id="a1", fouled_id=None,
                 turnover_id=None),
            dict(raw_ending="made_two", shooter_id="zz", assister_id=None, fouled_id=None,
                 turnover_id=None),  # the shooter is not in the five: not counted
        ]  # fmt: skip
    p = pd.DataFrame(rows)
    p["espn_game_id"] = ["g1"] * 4 + ["g2"] * 4
    p["season"] = 2024
    p["offense_players"] = [np.array(five_a)] * 8
    p["defense_players"] = [np.array(five_b)] * 8
    p["oreb_ids"] = [None] * 8
    p["dreb_ids"] = [["b1"]] + [None] * 7
    return p, games


def test_credit_counts_and_earlier_games_only():
    p, games = toy_credit_possessions()
    index = pd.Index(["a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "b5", "zz"])
    cr = cp.credits(p, games, index)
    pg = lambda pid, gid: cp.pg_lookup(cr.keys, index.get_indexer([pid]), [gid], 2)[0]  # noqa: E731
    a1, a2 = pg("a1", 0), pg("a2", 0)
    assert cr.hits[a1, cp.FG2] == 2 and cr.opps[a1, cp.FG2] == 2  # the zz shot is left out
    assert cr.opps[a2, cp.FG2] == 2 and cr.hits[a2, cp.FG2] == 0
    # assists: a1 assisted the three (four teammates of the shooter a3 had the chance)
    assert cr.hits[a1, cp.AST] == 1 and cr.opps[a1, cp.AST] == 1
    assert cr.opps[pg("a3", 0), cp.AST] == 1  # a3 could assist the two, not his own three
    assert cr.hits[pg("b1", 0), cp.DREB] == 1
    assert cr.made[a1].tolist() == [2, 0] and cr.assisted[a1].tolist() == [1, 0]
    prior = cp.prior_frame(cr, games, 10)
    # the first game has no earlier games; the second sees only the first, counted twice
    # (last N games plus season to date, the step 2 rule)
    assert prior.loc[a1, "h0"] == 0
    assert prior.loc[pg("a1", 1), "h0"] == 4 and prior.loc[pg("a1", 1), "o0"] == 4
    s = cp.shares(prior, np.full(len(cp.TYPES), 2.0))
    assert np.isclose(s[pg("a1", 1), cp.FG2], (4 + 2 * 0.2) / (4 + 2))
    assert np.isclose(s[a1, cp.FG2], 0.2)


def test_tilt_moves_offensive_rebounds_with_the_teams():
    prob = np.tile([0.85, 0.12, 0.02, 0.01, 0.0], (E, 1))
    t = cp.tilt(prob, np.array([[1.0, 1.5]]))
    assert np.allclose(t[0, 0], prob)
    mean = lambda q: (q * np.arange(5)).sum(axis=-1)  # noqa: E731
    assert (mean(t[0, 1]) > mean(t[0, 0])).all()
    assert np.allclose(t.sum(axis=-1), 1.0)


def test_score_rows_scores_mean_and_median_points_alike():
    # a skewed count: the median (1) misses by less than the mean (2) on absolute miss, so a
    # method scored on its median must not be compared with one scored on its mean
    rng = np.random.default_rng(5)
    x = rng.negative_binomial(1.0, 1 / 3, size=(20000, 400)).astype(float)
    y = rng.negative_binomial(1.0, 1 / 3, size=20000).astype(float)
    point, q = cp.from_draws(x)
    r = cp.score_rows(point, q, y, x.mean(axis=1))
    assert r["mean miss"] == r["mean miss, median point"]  # the chain's own point is its median
    assert r["mean miss, median point"] < r["mean miss, mean point"]
    assert np.isclose(r["mean miss, mean point"], np.abs(y - x.mean(axis=1)).mean())
    # a yardstick with a prediction and no draws: the mean point is the prediction itself
    pred = np.full(20000, 2.0)
    r2 = cp.score_rows(pred, q, y)
    assert r2["mean miss, mean point"] == r2["mean miss"]
    assert np.isclose(r2["root mean square miss, mean point"], np.sqrt(((y - 2.0) ** 2).mean()))
