"""Step 5 of the chain: substitutions, a rule that puts five a side on the floor."""

import numpy as np
import pandas as pd
from test_chain import toy_possessions

from nbaprops import chain
from nbaprops import chainsubs as cs

E, T = len(chain.ENDINGS), len(chain.TIME_CELLS)
RS = {"gamma": 1.0, "alpha": 3.0, "delta": 1.0, "tau": 0.5, "sigma": 0.3}


def toy_roster(n_games=3, n_slots=9, avail=1.0):
    """Starters on early and late, bench in the middle; slots ranked by minutes."""
    minutes = np.array([34, 33, 32, 30, 28, 22, 18, 13, 10][:n_slots], float)
    shape = np.zeros((n_slots, cs.MINUTES))
    t = np.arange(cs.MINUTES)
    starter = 0.55 + 0.4 * np.cos(2 * np.pi * t / 24) ** 2
    for i in range(n_slots):
        shape[i] = starter if i < 5 else 1.2 - starter
    q = cs.scale_to(shape, minutes)
    Q = np.broadcast_to(q, (n_games, 2, n_slots, cs.MINUTES)).astype(np.float32).copy()
    valid = np.ones((n_games, 2, n_slots), bool)
    rank = np.broadcast_to(np.arange(n_slots), valid.shape).copy()
    a = np.full(valid.shape, float(avail))
    return cs.Roster(Q, valid, a, rank, pd.Series(dtype=int), float(n_slots))


def toy_tables():
    rate = np.full((E, T, 2), 0.1)
    n_change = np.tile([0.7, 0.2, 0.05, 0.03, 0.02], (2, 1))
    blow = np.zeros((len(cs.P4_CELLS), len(cs.BLOW_EDGES) + 1, 2, cs.MAX_RANK))
    blow[..., 5:10] = 1.0  # in a blowout the bench plays
    return cs.SubTables(rate, n_change, blow)


def test_scale_to_hits_the_target_and_caps_at_one():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 1.0, (50, cs.MINUTES))
    target = rng.uniform(0, 47, 50)
    q = cs.scale_to(p, target)
    assert (q <= 1 + 1e-12).all() and (q >= 0).all()
    assert np.allclose(q.sum(axis=1), target, atol=1e-6)
    assert np.allclose(cs.scale_to(p, np.full(50, 60.0)), 1.0, atol=1e-6)  # capped at 48


def test_to_five_and_minutes():
    q = cs.to_five(np.array([[0.9, 0.9, 0.8, 0.5, 0.5, 0.4, 0.3, 0.2]]))
    assert abs(q.sum() - 5) < 1e-6 and (q <= 1).all()
    assert cs.minute_of([1, 1, 2, 4, 5, 5, 6], [0, 719, 0, 719, 0, 299, 61]).tolist() == [
        0, 11, 12, 47, 43, 47, 44,
    ]  # fmt: skip


def test_history_uses_earlier_games_only():
    days = pd.to_datetime(["2023-01-01", "2023-01-03", "2023-01-05", "2023-11-01", "2023-11-03"])
    pg = pd.DataFrame({"pid": "p", "date": days, "season": [2023, 2023, 2023, 2024, 2024]})
    for m in range(cs.MINUTES):
        pg[f"m{m}"] = np.arange(1, 6) * 10.0  # game i has 10 i seconds in every minute
    h = cs.History(pg)
    when = pd.to_datetime(["2023-01-05", "2023-11-03", "2023-01-01", "2023-11-03"])
    got = h.asof(["p", "p", "p", "q"], when, [2023, 2024, 2023, 2024], 2)
    # 2023-01-05: last two (10 + 20) plus the season to date (10 + 20); count 2 + 2
    assert got[0, 0] == 60 and got[0, cs.MINUTES] == 4
    # 2023-11-03: last two (30 + 40) plus the new season to date (40); count 3
    assert got[1, 0] == 110 and got[1, cs.MINUTES] == 3
    assert (got[2] == 0).all() and (got[3] == 0).all()  # no earlier game, unknown player


def test_rule_keeps_five_a_side_and_leaves_the_games_alone():
    tables = chain.fit(toy_possessions())
    n_games, sims = 3, 20
    plain = chain.simulate(tables, n_games * sims, seed=7)
    rule = cs.SubRule(sims, toy_roster(n_games), toy_tables(), RS, seed=3)
    seen = []

    def watch(idx, period, clock, side, end, pts, length):
        seen.append(np.sort(rule.lineup[idx], axis=2).copy())
        rule(idx, period, clock, side, end, pts, length)

    games = chain.simulate(tables, n_games * sims, seed=7, on_possession=watch)
    pd.testing.assert_frame_equal(plain, games)  # the rule draws from its own generator
    lu = np.concatenate(seen)
    assert (np.diff(lu, axis=2) > 0).all()  # five different players a side
    # every second of the game is credited to five players a side
    game_sec = 720.0 * 4 + 300.0 * (games.periods.to_numpy() - 4)
    assert np.allclose(rule.sec.sum(axis=2), 5 * game_sec[:, None], rtol=1e-4)
    # the starters (slots 0 to 4) play more than the bench, close to their targets
    mins = rule.sec.mean(axis=(0, 1)) / 60
    assert mins[:5].min() > mins[5:].max()
    assert rule.stats["new fives"] > 0


def test_a_big_delta_stops_changes_and_the_override_plays_the_bench():
    tables = chain.fit(toy_possessions())
    rule = cs.SubRule(10, toy_roster(2), toy_tables(), {**RS, "delta": 1e9}, seed=1)
    chain.simulate(tables, 20, seed=2, on_possession=rule)
    assert rule.stats["new fives"] == 0 and rule.stats["new fives at period starts"] == 0
    r = cs.SubRule(1, toy_roster(1), toy_tables(), RS, seed=1)
    r.score[:] = [[100, 70]]
    q = r.target(np.array([0]), np.array([4]), np.array([600.0]))
    assert np.allclose(q[0, :, 5:], 1.0) and np.allclose(q[0, :, :5], 0.0)
    r.score[:] = [[80, 75]]  # not a blowout: the pattern
    q = r.target(np.array([0]), np.array([4]), np.array([600.0]))
    assert q[0, 0, :5].sum() > q[0, 0, 5:].sum()


def test_availability_draws_and_masked_summaries():
    rule = cs.SubRule(400, toy_roster(1, avail=0.5), toy_tables(), RS, seed=4)
    on = rule.on.reshape(400, 2, -1)
    assert (on.sum(axis=2) >= 5).all()  # at least five a side
    assert 0.45 < on[:, :, 5:].mean() < 0.65  # the bench, about half the time
    d = np.array([[1.0, 2.0, 3.0, 100.0], [5.0, 5.0, 5.0, 5.0]])
    mask = np.array([[True, True, True, False], [False, False, False, False]])
    med, q, mean = cs.summarise(d, mask)
    assert med[0] == 2.0 and mean[0] == 2.0 and q[0].max() <= 3.0
    assert med[1] == 0.0 and mean[1] == 0.0  # never available: 0 minutes


def test_changes_count_players_swapped_between_possessions():
    pf = pd.DataFrame({
        "espn_game_id": ["g"] * 4, "period": [1, 1, 1, 2], "home": [True, False, True, False],
        "offense_players": [list("abcde"), list("vwxyz"), list("abcdf"), list("vwxyq")],
        "defense_players": [list("vwxyz"), list("abcdf"), list("vwxyz"), list("fghij")],
    })  # fmt: skip
    ch, first = cs.changes(pf)
    assert first.tolist() == [True, False, False, True]
    assert ch[:, 0].tolist() == [-1, 1, 0, 4]  # home: e -> f, then four new at period 2
    assert ch[:, 1].tolist() == [-1, 0, 0, 1]  # away: z -> q at period 2
    assert abs(cs.real_moves(pf)["new five at a period start, share"] - 1.0) < 1e-12


def test_appearance_table_follows_the_counts():
    tr = pd.DataFrame(
        {"bits": [1] * 10 + [0] * 10, "appeared": [True] * 9 + [False] + [False] * 10}
    )
    a = cs.appear_table(tr)
    assert a[1] > a.mean() > a[0]
    assert len(a) == 2**cs.LOOKBACK


def test_override_ranks_among_the_players_available():
    # slots 0 to 4 are never available here (chance 0), so slots 5 to 8 and one forced top slot
    # play; the override must rank the available players 0, 1, 2, ..., not by their slot
    ro = toy_roster(1)
    ro.avail[:, :, 1:5] = 0.0
    tabs = toy_tables()
    tabs.blow[:] = 0.0
    tabs.blow[..., 0:2] = 1.0  # in a blowout only ranks 0 and 1 play
    r = cs.SubRule(3, ro, tabs, RS, seed=1)
    assert r.on[0, 0].tolist() == [True, False, False, False, False, True, True, True, True]
    assert r.rank[0, 0, [0, 5, 6, 7, 8]].tolist() == [0, 1, 2, 3, 4]
    r.score[:] = [100, 70]
    q = r.target(np.array([0]), np.array([4]), np.array([600.0]))
    assert (q[0, 0, [0, 5]] > 0).all() and (q[0, 0, [1, 2, 3, 4, 6, 7, 8]] == 0).all()


def test_a_finished_game_is_not_counted_as_a_period_break():
    tables = chain.fit(toy_possessions())
    rule = cs.SubRule(10, toy_roster(2), toy_tables(), RS, seed=1)
    games = chain.simulate(tables, 20, seed=2, on_possession=rule)
    periods = games.periods.to_numpy()
    assert rule.stats["period starts"] == 2 * periods.sum()  # every period's first possession
    assert rule.stats["period breaks"] == 2 * (periods - 1).sum()  # breaks between periods
    assert rule.stats["new fives at period starts"] <= rule.stats["period breaks"]


def test_check_table_weighs_every_row_alike():
    rows = pd.DataFrame({"minutes": [30.0, 10.0], "blowout": [False, False]})
    d = np.array([[30.0, 30.0, 30.0, 30.0], [10.0, 99.0, 99.0, 99.0]])
    mask = np.array([[True, True, True, True], [True, False, False, False]])
    moves = {"new five": 0.1}
    t = cs.check_table(rows, {"sim": d}, {"sim": mask}, {"sim": np.zeros(d.shape)}, {"sim": moves},
                       moves, np.array([True, True]))  # fmt: skip
    # the second player is available in one simulated game of four and still counts as a row
    assert abs(t.loc["minutes per player-game", "sim"] - 20.0) < 1e-9
    assert abs(t.loc["minutes per player-game", "real 2024-25"] - 20.0) < 1e-9
    assert abs(t.loc["sd of minutes", "sim"] - 10.0) < 1e-9
