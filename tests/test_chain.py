"""The team chain: tables from possessions, and games played from the tables."""

import numpy as np
import pandas as pd

from nbaprops import chain


def toy_possessions(n_games=6, per_period=40, seed=0):
    """Whole games of 18-second possessions, sides alternating, endings in a fixed cycle."""
    rng = np.random.default_rng(seed)
    cycle = ["made_two", "miss_def_rebound", "made_three", "turnover", "free_throws"]
    after = dict(zip(cycle, ["after_make", "after_def_rebound", "after_make", "after_turnover",
                             "after_free_throws"], strict=True))  # fmt: skip
    pts = {"made_two": 2, "made_three": 3, "miss_def_rebound": 0, "turnover": 0, "free_throws": 2}
    rows = []
    for g in range(n_games):
        k, kind = 0, "period_start"
        for period in range(1, 5):
            for i in range(per_period):
                last = i == per_period - 1
                ending = "end_period" if last else cycle[int(rng.integers(0, 5))]
                k += 1
                rows.append({
                    "espn_game_id": f"g{g}", "possession": k, "period": period,
                    "start_seconds": (period - 1) * 720.0 + i * 18.0, "length": 18.0,
                    "offense_home": k % 2 == 0, "start_kind": kind, "ending": ending,
                    "points": 0 if last else pts[ending],
                })  # fmt: skip
                kind = "period_start" if last else after[ending]
    return pd.DataFrame(rows)


def test_tables_are_probabilities_and_follow_the_data():
    t = chain.fit(toy_possessions())
    assert np.allclose(t.ending.sum(axis=2), 1) and np.allclose(t.points.sum(axis=1), 1)
    assert np.allclose(t.next_start.sum(axis=1), 1)
    two, three = chain.ENDINGS.index("made_two"), chain.ENDINGS.index("made_three")
    assert t.points[two, 2] == 1 and t.points[three, 3] == 1
    assert t.next_start[two, chain.STARTS.index("after_make")] == 1
    assert t.next_start[chain.END_PERIOD, chain.STARTS.index("period_start")] == 1
    # every real length is 18 seconds
    assert all((v == 18.0).all() for v in t.lengths.values())


def test_band_edges_and_period_lengths():
    assert chain.band_of([0, 8, 8.1, 24, 30, 40, 41, 720]).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert chain.period_length([1, 4, 5, 6]).tolist() == [720, 720, 300, 300]
    assert chain.period_start_seconds([1, 2, 5, 6]).tolist() == [0, 720, 2880, 3180]


def test_simulated_games_are_whole_games():
    t = chain.fit(toy_possessions())
    g = chain.simulate(t, 500, seed=1)
    assert (g.home_points != g.away_points).all()  # no game ends level
    assert (g.periods >= 4).all()
    assert ((g.home_poss - g.away_poss).abs() <= 2 * g.periods).all()  # sides alternate
    by_period = sum(g[f"hp{q}"] + g[f"ap{q}"] for q in range(1, 5))
    regulation = g.periods == 4
    assert (by_period[regulation] == (g.home_points + g.away_points)[regulation]).all()
    assert (by_period[~regulation] < (g.home_points + g.away_points)[~regulation]).all()
    ends = g[[f"end_{e}" for e in chain.ENDINGS]].sum(axis=1)
    assert (ends == g.home_poss + g.away_poss).all()
    # 18-second possessions: 40 a period, as in the data
    assert abs((g.home_poss + g.away_poss)[regulation].mean() - 160) < 4


def test_same_seed_same_games():
    t = chain.fit(toy_possessions())
    a, b = chain.simulate(t, 50, seed=7), chain.simulate(t, 50, seed=7)
    assert a.equals(b) and not a.equals(chain.simulate(t, 50, seed=8))


def test_real_games_table_matches_the_possessions():
    p = toy_possessions(n_games=2)
    r = chain.real_games(p)
    assert len(r) == 2 and (r.periods == 4).all()
    assert (r.home_poss + r.away_poss == 160).all()
    assert r.home_points.sum() + r.away_points.sum() == p.points.sum()
