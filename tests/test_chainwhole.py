"""Step 6 of the chain: the whole chain (team chain, substitution rule and credit together)."""

import numpy as np
import pandas as pd
import pytest
from test_chain import toy_possessions
from test_chainsubs import RS, toy_roster, toy_tables

from nbaprops import chain
from nbaprops import chainjoint as cj
from nbaprops import chainplayers as cp
from nbaprops import chainsubs as cs
from nbaprops import chainteams as ct
from nbaprops import chainwhole as cw


def toy_counts():
    e = len(chain.ENDINGS)
    oreb = np.zeros((e, cp.MAX_OREB + 1))
    oreb[:, 0] = 1.0
    dreb = np.zeros((e, chain.MAX_POINTS + 1, cp.MAX_DREB + 1))
    dreb[..., 1] = 1.0
    return cp.Counts(oreb, dreb, 1.0, np.array([0.5, 0.8]), 0.1)


def toy_inputs(n_games, n_slots, rates=None):
    W = np.zeros((n_games, 2 * n_slots + 1, len(cp.TYPES)))
    W[:, : 2 * n_slots] = 0.2
    PA = np.full((n_games, 2 * n_slots + 1, 2), 0.5)
    R = np.zeros((n_games, 2, n_slots, 2 * ct.NS + 2)) if rates is None else rates
    wgt = np.ones((n_games, 2, n_slots))
    return cw.Inputs(W, PA, R, wgt, n_slots)


def test_a_start_state_replays_tip_off_and_starts_later_games_where_told():
    tables = chain.fit(toy_possessions())
    n = 40
    plain = chain.simulate(tables, n, seed=5)
    tip = np.random.default_rng(5).random(n) < 0.5  # simulate's first draw
    st = {"period": np.ones(n, int), "clock": np.zeros(n), "tip": tip, "home_ball": tip.copy(),
          "start": np.full(n, chain.STARTS.index("period_start")),
          "score": np.zeros((n, 2), int)}  # fmt: skip
    pd.testing.assert_frame_equal(plain, chain.simulate(tables, n, seed=5, state=st))
    late = {**st, "period": np.full(n, 4), "score": np.tile([60, 50], (n, 1))}
    g = chain.simulate(tables, n, seed=5, state=late)
    assert (g.home_points >= 60).all() and (g.away_points >= 50).all()
    assert (g[["hp1", "hp2", "hp3", "ap1", "ap2", "ap3"]].to_numpy() == 0).all()
    assert (g.periods >= 4).all() and (g.home_points != g.away_points).all()


def test_whole_game_credits_every_point_and_leaves_games_and_minutes_alone():
    tables = chain.fit(toy_possessions())
    n_games, sims = 2, 30
    ro = toy_roster(n_games)
    S = ro.Q.shape[2]
    plain_rule = cs.SubRule(sims, ro, toy_tables(), RS, seed=3)
    plain = chain.simulate(tables, n_games * sims, seed=7, on_possession=plain_rule)
    rule = cs.SubRule(sims, ro, toy_tables(), RS, seed=3)
    oreb_prob = np.broadcast_to(toy_counts().oreb, (n_games, 2, *toy_counts().oreb.shape))
    cb = cw.WholeGame(rule, toy_inputs(n_games, S), toy_counts(), oreb_prob, sims, seed=1)
    games = chain.simulate(tables, n_games * sims, seed=7, on_possession=cb)
    pd.testing.assert_frame_equal(plain, games)  # the credit draws from its own generator
    assert np.array_equal(plain_rule.sec, rule.sec)  # and the rule's minutes are unchanged
    pts = cb.acc[:, :, cp.STATS.index("pts")].astype(int)
    assert np.array_equal(pts[:, :S].sum(axis=1), games.home_points.to_numpy())
    assert np.array_equal(pts[:, S : 2 * S].sum(axis=1), games.away_points.to_numpy())
    assert (pts[:, 2 * S] == 0).all()  # nothing to the dump slot when every share is positive


def toy_net(gids):
    lg = pd.DataFrame(np.tile([0.3, 0.12, 0.3, 0.13, 0.15], (len(gids), 1)),
                      columns=[f"lg{i}" for i in range(ct.NS)], index=gids)  # fmt: skip
    lg["lg_r"] = 1.0
    home = ct.Home(np.zeros((2, ct.NS)), np.zeros(2), np.array([0.3, 0.12, 0.3, 0.13, 0.15]))
    return {"league": lg, "home": home}


def test_team_inputs_follow_who_is_available():
    n_games, S, sims = 1, 6, 2
    R = np.zeros((n_games, 2, S, 2 * ct.NS + 2))
    R[0, 0, 0, 1] = 0.6  # the home side's slot 0 makes many threes
    R[0, 1, :, ct.NS + 1] = -0.1  # the away defense allows fewer threes
    inp = toy_inputs(n_games, S, R)
    held = pd.DataFrame({"espn_game_id": ["g0"]})
    on = np.ones((sims, 2, S), bool)
    on[1, 0, 0] = False  # in the second simulated game slot 0 is out
    off, pace = cw.team_inputs(inp, on, sims, held, toy_net(["g0"]))
    three = chain.ENDINGS.index("made_three")
    assert abs(off[0, 0, three] - (0.6 / 6 - 0.1)) < 1e-9
    assert abs(off[1, 0, three] - (0.0 - 0.1)) < 1e-9  # without him the home side shoots fewer
    assert abs(off[0, 1, three]) < 1e-12 and np.allclose(pace, 1.0)
    assert (off[:, :, chain.END_PERIOD] == 0).all()


def test_masked_correlation_and_chances():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 4000))
    y = 0.5 * x + np.sqrt(0.75) * rng.standard_normal((3, 4000))
    mask = np.ones(x.shape, bool)
    mask[1, :3990] = False  # only 10 draws: too few
    y[2] = -x[2]
    r = cj.masked_corr(x, y, mask)
    assert abs(r[0] - 0.5) < 0.05 and np.isnan(r[1]) and abs(r[2] + 1) < 1e-9
    ev = np.array([[True, False, True, True], [True, True, False, False]])
    m = np.array([[True, True, True, False], [False, False, False, False]])
    assert np.allclose(cj.masked_chance(ev, m), [2 / 3, 0.0])
    s = cj.chance_scores(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert s["Brier"] == 0 and s["log loss"] < 0.01


def test_quantile_draws_match_the_chance_above_a_mark():
    q = np.tile(np.linspace(2.0, 20.0, 19), (2, 1))
    u = np.random.default_rng(1).random((2, 200000))
    x = cj.quantile_draws(q, u)
    assert abs(np.median(x[0]) - q[0, 9]) < 0.05
    for mark in (3.5, 10.5, 19.5):
        p = cj.cdf_above(q, np.full(2, mark))
        assert abs((x[0] > mark).mean() - p[0]) < 0.01


def test_start_rule_puts_the_real_state_in():
    n_games, sims = 1, 4
    ro = toy_roster(n_games)
    keys = [f"p{j}|g0|{s}" for s in (0, 1) for j in range(ro.Q.shape[2])]
    ro.slots = pd.Series([j for _ in (0, 1) for j in range(ro.Q.shape[2])], index=keys)
    held = pd.DataFrame({"espn_game_id": ["g0"]})
    # the real five at the end of the period: bench players 4 to 8 at home, 0 to 4 away
    last = pd.DataFrame({"home_players": [[f"p{j}" for j in (4, 5, 6, 7, 8)]],
                         "away_players": [[f"p{j}" for j in range(5)]]})  # fmt: skip
    ck = pd.DataFrame({"espn_game_id": "g0", "espn_player_id": ["p0", "p5", "p1"],
                       "home": [True, True, False], "min": [20.0, 4.0, 18.0]})  # fmt: skip
    rule = cs.SubRule(sims, ro, toy_tables(), {**RS, "delta": 1e9}, seed=2)
    score = np.tile([50, 44], (sims, 1))
    cw.start_rule(rule, ro, held, last, ck, 24, sims, score)
    assert (rule.score == score).all()
    assert np.allclose(rule.sec[:, 0, 0], 1200.0) and np.allclose(rule.sec[:, 0, 5], 240.0)
    assert np.allclose(rule.sec[:, 1, 1], 1080.0) and np.array_equal(rule.tgt, rule.sec)
    # a huge delta: no change at the break, so the real fives stay on
    assert (rule.lineup[:, 0] == [4, 5, 6, 7, 8]).all() and (rule.lineup[:, 1] == range(5)).all()


def test_history_sums_any_columns():
    days = pd.to_datetime(["2023-01-01", "2023-01-03", "2023-01-05"])
    pg = pd.DataFrame({"pid": "p", "date": days, "season": 2023, "a": [1.0, 2.0, 4.0]})
    got = cs.History(pg, ["a"]).asof(["p"], pd.to_datetime(["2023-01-06"]), [2023], 1)
    assert got.tolist() == [[4.0 + 7.0, 4.0]]  # the last game plus the season to date, count


def toy_joint(p, mask, totals):
    n, sims = p.shape
    rows = pd.DataFrame({"g": 0, "side": [0] * (n // 2) + [1] * (n - n // 2), "pts": 12.0,
                         "pred_pts": 10.2, "real_total": 205.0})  # fmt: skip
    rows["top5"] = [True, True] + [False] * (n - 2)
    ranges = {("A", "pts"): np.tile(np.linspace(2.0, 20.0, 19), (n, 1))}
    return cj.joint_scores(rows, {"pts": p}, mask, totals, ranges, sims, 42)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # one pair: the bins are empty
def test_joint_against_product_differs_only_in_moving_together():
    rng = np.random.default_rng(3)
    n, sims = 4, 20000
    mask = np.ones((n, sims), bool)
    mask[1] = rng.random(sims) < 0.5  # the second teammate is out of half the games
    p = rng.poisson(10.0, (n, sims)).astype(np.float32)
    p[0] += 10 * ~mask[1]  # the first scores more when he is out, and no differently otherwise
    flat = rng.normal(200.0, 5.0, (1, sims))
    _, sums, ev, _, _ = toy_joint(p, mask, flat)
    two = ev[ev.event.str.startswith("two teammates")].set_index("method")
    joint, product = two.loc["chain (joint)"], two.loc["chain, product of single chances"]
    # with both in the game their points are independent: joint and product agree
    assert abs(joint["mean chance"] - product["mean chance"]) < 0.01
    assert abs(joint["chain: joint minus product"]) < 0.01
    s = sums.set_index("method")
    a, b = s.loc["chain (joint)"], s.loc["chain, one player's games shifted"]
    assert abs(a["mean miss, mean point"] - b["mean miss, mean point"]) < 0.05
    x, m = cj.shifted_sum(np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([[10.0, 20.0, 30.0, 40.0]]),
                          np.array([[True, False, True, True]]))  # fmt: skip
    assert x[0, :3].tolist() == [31.0, 43.0, 14.0] and m[0].tolist() == [True, True, True, False]
    # the game total is higher when the second teammate is out; his own chance with the total
    # is counted on the games he plays, so again joint and product agree
    totals = np.where(mask[1], flat, flat + 30.0)
    p2 = rng.poisson(10.0, (n, sims)).astype(np.float32)
    _, _, ev, _, _ = toy_joint(p2, mask, totals)
    tot = ev[ev.event.str.startswith("player clears")].set_index("method")
    assert abs(tot.loc["chain (joint)", "chain: joint minus product"]) < 0.02
    # and where two things do move together the measure shows it
    d = cj.dependence(np.full(1, 0.5), np.full(1, 0.5), np.full(1, 0.5), np.ones(1), np.ones(1))
    assert abs(d["chain: joint minus product"] - 0.25) < 1e-12
