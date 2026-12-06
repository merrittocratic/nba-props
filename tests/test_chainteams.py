"""Step 2 of the chain: team rates from earlier games, offsets, and games played with them."""

import numpy as np
import pandas as pd
from test_chain import toy_possessions

from nbaprops import chain
from nbaprops import chainteams as ct


def test_adjust_ending_keeps_the_clock_and_moves_the_mix():
    t = chain.fit(toy_possessions())
    prob = t.ending[[0, 1, 2], [3, 3, 0]]
    zero = chain.adjust_ending(prob, np.zeros_like(prob))
    assert np.allclose(zero, prob)
    off = np.zeros_like(prob)
    off[:, chain.ENDINGS.index("made_three")] = 1.0
    moved = chain.adjust_ending(prob, off)
    assert np.allclose(moved.sum(axis=1), 1)
    assert np.allclose(moved[:, chain.END_PERIOD], prob[:, chain.END_PERIOD])
    three = chain.ENDINGS.index("made_three")
    assert (moved[:, three] > prob[:, three]).all()


def test_zero_offsets_play_exactly_as_step_one():
    t = chain.fit(toy_possessions())
    n = 60
    plain = chain.simulate(t, n, seed=3)
    same = chain.simulate(
        t, n, seed=3, offset=np.zeros((n, 2, len(chain.ENDINGS))), pace=np.ones((n, 2))
    )
    assert plain.equals(same)


def test_pace_and_offsets_change_the_games():
    t = chain.fit(toy_possessions())
    n = 400
    base = chain.simulate(t, n, seed=1)
    fast = chain.simulate(t, n, seed=1, pace=np.full((n, 2), 0.5))
    assert (fast.home_poss + fast.away_poss).mean() > 1.5 * (base.home_poss + base.away_poss).mean()
    off = np.zeros((n, 2, len(chain.ENDINGS)))
    off[:, 0, chain.ENDINGS.index("made_three")] = 1.5  # only the home offense
    hot = chain.simulate(t, n, seed=1, offset=off)
    assert hot.home_points.mean() > base.home_points.mean() + 5
    assert abs(hot.away_points.mean() - base.away_points.mean()) < 5


def test_prior_sums_use_only_earlier_rows():
    df = pd.DataFrame(
        {"team": ["A"] * 5 + ["B"] * 2, "season": [1, 1, 1, 2, 2, 1, 1],
         "x": [1.0, 2.0, 4.0, 8.0, 16.0, 100.0, 200.0]}
    )  # fmt: skip
    got = ct.prior_sums(df, "team", ["x"], n_last=2).x.tolist()
    # last 2 rows (any season) plus earlier rows of the same season
    assert got == [0.0, 1 + 1, 3 + 3, 6 + 0, 12 + 8, 0.0, 100 + 100]


def test_shrinkage_toward_the_league():
    lg = np.array([[0.3, 0.1, 0.35, 0.15, 0.1]])
    assert np.allclose(ct.shrunk(np.zeros((1, 5)), lg, 100), 0)
    counts = np.array([[30.0, 20.0, 30.0, 10.0, 10.0]])  # many threes
    small, big = ct.shrunk(counts, lg, 10), ct.shrunk(counts, lg, 1e6)
    assert small[0, 1] > 0.5 and abs(big[0, 1]) < 1e-3
    assert np.allclose(ct.shrunk_pace(0.0, 0.0, 1.1, 50, 14.0), 0)
    assert ct.shrunk_pace(1200.0, 1000.0, 1.0, 50, 14.0) > 0


def toy_games(n=6):
    return pd.DataFrame(
        {"espn_game_id": [f"g{i}" for i in range(n)],
         "date": pd.to_datetime("2024-01-01") + pd.to_timedelta([0, 0, 1, 2, 3, 4][:n], "D"),
         "season": [2024] * n, "home_team": ["H", "A"] * (n // 2),
         "away_team": ["A", "H"] * (n // 2), "home_score": [100] * n, "away_score": [90] * n}
    )  # fmt: skip


def test_league_window_excludes_the_same_day():
    games = toy_games()
    p = ct.possession_frame(toy_possessions(n_games=6), chain.fit(toy_possessions()))
    tg = ct.team_games(p, games)
    assert len(tg) == 12 and (tg.groupby("team").date.is_monotonic_increasing).all()
    lg = ct.league_recent(games, tg, np.full(5, 0.2))
    assert np.allclose(lg.loc[["g0", "g1"], [f"lg{j}" for j in range(5)]], 0.2)  # first day
    assert np.allclose(lg.loc[["g0", "g1"], "lg_r"], 1.0)
    first_two = tg[tg.espn_game_id.isin(["g0", "g1"])][[f"o_c{j}" for j in range(5)]].sum()
    assert np.allclose(lg.loc["g2", [f"lg{j}" for j in range(5)]], first_two / first_two.sum())


def test_game_offsets_add_the_opponents_defense():
    side = pd.DataFrame({"espn_game_id": ["g0", "g0"], "home": [True, False]})
    league = pd.DataFrame({**{f"lg{j}": [0.2] for j in range(5)}, "lg_r": [1.0]}, index=["g0"])
    home = ct.Home(off=np.zeros((2, 5)), pace=np.zeros(2), s_table=np.full(5, 0.2))
    rates = {"off": np.array([[0.1, 0, 0, 0, 0], [0, 0.2, 0, 0, 0]]),
             "def": np.array([[0, 0, 0.3, 0, 0], [0, 0, 0, 0.4, 0]]),
             "poff": np.log([1.1, 1.0]), "pdef": np.log([1.0, 0.9])}  # fmt: skip
    off, mult = ct.game_offsets(rates, side, league, home)
    assert np.allclose(off[0, :5], [0.1, 0, 0, 0.4, 0])  # home offense, away defense
    assert np.allclose(off[1, :5], [0, 0.2, 0.3, 0, 0])
    assert np.allclose(off[:, chain.END_PERIOD], 0)
    assert np.allclose(mult, [1.1 * 0.9, 1.0])


def test_player_games_count_each_possession_for_the_five():
    toy = toy_possessions(n_games=2)
    toy["offense_players"] = [np.array(["1", "2", "3", "4", "5"])] * len(toy)
    toy["defense_players"] = [np.array(["6", "7", "8", "9", "10"])] * len(toy)
    t = chain.fit(toy)
    p = ct.possession_frame(toy, t)
    pg = ct.player_games(p, toy_games(2))
    assert len(pg) == 20
    one = pg[(pg.pid == "1") & (pg.espn_game_id == "g0")].iloc[0]
    assert one.o_obs == p[p.espn_game_id == "g0"].obs.sum() and one.d_obs == 0


def test_per36_shift_sees_an_absence():
    games = toy_games(4)
    wf = pd.DataFrame(
        {"espn_game_id": ["g0", "g0", "g2", "g2", "g3"], "team": ["H"] * 5,
         "pid": ["s", "b", "s", "b", "b"], "season": [2024] * 5,
         "pred_minutes": [30.0, 20.0, 30.0, 20.0, 40.0],
         "pred_rate36_pts": [30.0, 10.0, 30.0, 10.0, 10.0],
         "pred_rate36_fg3m": [4.0, 1.0, 4.0, 1.0, 1.0]}
    )  # fmt: skip
    tg = pd.DataFrame({"espn_game_id": ["g0", "g2", "g3", "g1"], "team": ["H", "H", "H", "H"]})
    s = ct.per36_shift(wf, tg, games, n_last=5)
    assert np.allclose(s[0], 0) and np.allclose(s[1], 0)  # no history; same group as usual
    assert (s[2] < 0).all() and np.allclose(s[3], 0)  # star out lowers; no rows: zero


def test_pinball_and_residual_forecast():
    y = np.array([0.0, 10.0])
    q = np.tile(ct.QUANTILES * 10, (2, 1))
    assert np.isclose(
        ct.pinball(y, q), np.mean([ct.pinball(y[:1], q[:1]), ct.pinball(y[1:], q[1:])])
    )
    fc = ct.from_residuals(
        {k: np.array([-5.0, 0.0, 5.0]) for k in ct.TARGETS},
        {k: np.linspace(-10, 10, 201) for k in ct.TARGETS},
    )
    assert (np.diff(fc["win"]) > 0).all() and abs(fc["win"][1] - 0.5) < 0.01
    s = ct.score(fc, {k: np.array([-3.0, 1.0, 9.0]) for k in ct.TARGETS})
    assert s["games"] == 3 and 0 < s["win: Brier"] < 0.25


def test_closing_line_is_the_last_snapshot_before_tip(tmp_path):
    ts = pd.to_datetime(["2024-01-01 20:00", "2024-01-01 22:00", "2024-01-02 00:30"], utc=True)
    rows = [
        # g0 tips 23:00: an early look, its last look before tip (two books), an in-play look
        ("close", "g0", ts[0], 180.0, -3.0, 220.0, -150.0, 130.0),
        ("close", "g0", ts[1], 60.0, -5.0, 224.0, -200.0, 170.0),
        ("close", "g0", ts[1], 60.0, -6.0, 226.0, -200.0, 170.0),
        ("close", "g0", ts[2], -90.0, -20.5, 250.0, -5000.0, 1500.0),
        ("morning", "g0", ts[1], 30.0, -9.0, 230.0, -300.0, 250.0),
        ("close", "later", ts[1], 60.0, 2.0, 210.0, 110.0, -130.0),  # not in game_ids
        ("close", None, ts[1], 60.0, 2.0, 210.0, 110.0, -130.0),  # not matched to a game
    ]
    cols = ["kind", "espn_game_id", "snapshot_ts", "minutes_before_tip", "home_spread", "total",
            "home_ml", "away_ml"]  # fmt: skip
    pd.DataFrame(rows, columns=cols).to_parquet(tmp_path / "game_lines.parquet")
    got = ct.closing_lines(tmp_path, ["g0"])
    assert list(got.index) == ["g0"]
    assert got.loc["g0", "home_spread"] == -5.5 and got.loc["g0", "total"] == 225.0
    h, a = ct.implied([-200.0, 170.0])
    assert np.isclose(got.loc["g0", "win"], h / (h + a))
