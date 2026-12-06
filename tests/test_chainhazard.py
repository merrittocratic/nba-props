"""The hazard rule for substitutions in the chain (nbaprops.chainhazard)."""

import numpy as np
import pandas as pd
from test_chain import toy_possessions
from test_chainsubs import RS, toy_roster, toy_tables

from nbaprops import chain
from nbaprops import chainhazard as ch
from nbaprops import chainsubs as cs


def logit(beta) -> ch.Logit:
    b = np.asarray(beta, float)
    return ch.Logit(np.zeros(len(b)), np.ones(len(b)), b, 1, 0.0, 0.0)


def toy_model(team_intercept=-2.0, break_boost=4.0) -> ch.HazardModel:
    """Changes about one dead ball in nine and most period breaks; the pattern decides who."""
    t = np.zeros(len(ch.TEAM_COLS))
    t[0] = team_intercept
    for c in ("break into P2", "break into P3", "break into P4", "break into OT"):
        t[ch.TEAM_COLS.index(c)] = break_boost
    off = np.zeros(len(ch.PLAYER_COLS))
    off[ch.PLAYER_COLS.index("logit pattern")] = -1.5
    off[ch.PLAYER_COLS.index("stretch minutes")] = 0.1
    on = np.zeros(len(ch.PLAYER_COLS))
    on[ch.PLAYER_COLS.index("logit pattern")] = 1.5
    start = np.zeros(len(ch.START_COLS))
    start[1] = 3.0
    nc = np.tile([0.6, 0.25, 0.1, 0.03, 0.02], (2, 2, 1))
    return ch.HazardModel(logit(t), logit(off), logit(on), logit(start), nc)


def test_fit_logit_recovers_the_coefficients():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(200000), rng.normal(size=200000), rng.random(200000) < 0.3])
    beta = np.array([-1.0, 0.8, 1.5])
    y = rng.random(200000) < 1 / (1 + np.exp(-x @ beta))
    lg = ch.fit_logit(x, y, lam=0.0)
    assert np.allclose(lg.beta[1:] / lg.sd[1:], beta[1:], atol=0.05)  # slopes per raw unit
    assert abs(lg.beta[0] - (lg.mu[1:] * lg.beta[1:] / lg.sd[1:]).sum() - beta[0]) < 0.05
    assert abs(lg.prob(x).mean() - y.mean()) < 1e-3 and lg.loglik > lg.loglik0


def test_top_k_and_feature_shapes():
    s = np.array([[0.5, 2.0, -np.inf, 1.0], [3.0, 1.0, 2.0, 0.0]])
    got = ch.top_k(s, np.array([2, 1]))
    assert got.tolist() == [[False, True, False, True], [True, False, False, False]]
    assert ch.top_k(s, np.array([4, 0]))[0].tolist() == [True, True, False, True]
    px = ch.player_x(np.zeros((3, 7)), 1.0, 0.0, False, 10.0, np.zeros(7, int), True,
                     np.zeros((3, 1), int), False, 0, False)  # fmt: skip
    assert px.shape == (3, 7, len(ch.PLAYER_COLS))
    tx = ch.team_x(np.array([True, False]), np.zeros(2, int), np.array([2, 1]), np.zeros(2, int),
                   np.zeros(2, int), np.zeros(2, bool), np.zeros(2, int), np.zeros(2, bool),
                   np.ones((2, 5)), np.zeros(2), np.zeros(2), np.zeros(2))  # fmt: skip
    assert tx.shape == (2, len(ch.TEAM_COLS))
    assert tx[0, ch.TEAM_COLS.index("break into P2")] == 1 and tx[1, 1] == 1  # dead ball x P1


def test_rule_keeps_five_a_side_and_leaves_the_games_alone():
    tables = chain.fit(toy_possessions())
    n_games, sims = 3, 20
    plain = chain.simulate(tables, n_games * sims, seed=7)
    rule = ch.HazardRule(sims, toy_roster(n_games), toy_model(), seed=3)
    seen = []

    def watch(idx, period, clock, side, end, pts, length):
        seen.append(np.sort(rule.lineup[idx], axis=2).copy())
        rule(idx, period, clock, side, end, pts, length)

    games = chain.simulate(tables, n_games * sims, seed=7, on_possession=watch)
    pd.testing.assert_frame_equal(plain, games)  # the rule draws from its own generator
    lu = np.concatenate(seen)
    assert (np.diff(lu, axis=2) > 0).all()  # five different players a side, always
    game_sec = 720.0 * 4 + 300.0 * (games.periods.to_numpy() - 4)
    assert np.allclose(rule.sec.sum(axis=2), 5 * game_sec[:, None], rtol=1e-4)
    mins = rule.sec.mean(axis=(0, 1)) / 60
    assert mins[:5].min() > mins[5:].max()  # the pattern decides who plays
    st = rule.stats
    assert 0 < st["new fives"] and st["new fives at period starts"] <= st["period breaks"]
    assert st["period starts"] == 2 * games.periods.sum()
    # a rerun repeats exactly
    again = ch.HazardRule(sims, toy_roster(n_games), toy_model(), seed=3)
    chain.simulate(tables, n_games * sims, seed=7, on_possession=again)
    assert np.array_equal(again.sec, rule.sec)


def test_no_change_when_the_team_model_says_never_and_availability_matches_subrule():
    tables = chain.fit(toy_possessions())
    rule = ch.HazardRule(10, toy_roster(2), toy_model(-40.0, 0.0), seed=1)
    start = rule.lineup.copy()
    chain.simulate(tables, 20, seed=2, on_possession=rule)
    assert rule.stats["new fives"] == 0 and rule.stats["new fives at period starts"] == 0
    assert np.array_equal(rule.lineup, start)
    ro = toy_roster(1, avail=0.5)
    a, b = ch.HazardRule(200, ro, toy_model(), seed=4), cs.SubRule(200, ro, toy_tables(), RS, 4)
    assert np.array_equal(a.on, b.on) and np.array_equal(a.rank, b.rank)
    lu = a.lineup.reshape(-1, 5)
    assert np.take_along_axis(a.on.reshape(-1, a.on.shape[2]), lu.astype(int), axis=1).all()


def toy_real_game():
    """One game, home five a..e then f in for e after the second possession; away fixed."""
    sel = pd.DataFrame({"espn_game_id": ["g"], "date": pd.to_datetime(["2023-01-02"]),
                        "season": [2023]})  # fmt: skip
    pids = list("abcdefvwxyz")
    mem = pd.DataFrame(
        {
            "espn_game_id": "g",
            "side": [0] * 6 + [1] * 5,
            "pid": pids,
            "pred_minutes": [36, 34, 32, 30, 20, 18, 36, 34, 32, 30, 28.0],
        }
    )
    pg = pd.DataFrame({"pid": ["zz"], "date": pd.to_datetime(["2022-01-01"]), "season": [2022]})
    for m in range(cs.MINUTES):
        pg[f"m{m}"] = 30.0
    hist = cs.History(pg)
    shape = np.full((len(cs.BAND_EDGES) + 1, cs.MINUTES), 0.5)
    ro = cs.build_roster(mem, sel, hist, 5, 10.0, shape)
    home5, home5b, away5 = list("abcde"), list("abcdf"), list("vwxyz")
    p = pd.DataFrame({
        "espn_game_id": "g", "possession": [1, 2, 3, 4], "period": [1, 1, 1, 2],
        "start_seconds": [0.0, 20.0, 35.0, 720.0], "offense_home": [True, False, True, False],
        "ending": ["made_two", "turnover", "end_period", "made_three"],
        "length": [20.0, 15.0, 685.0, 25.0], "margin_start": [0, -2, 2, -2],
        "offense_players": [home5, away5, home5b, away5],
        "defense_players": [away5, home5, away5, home5b],
    })  # fmt: skip
    return p, sel, ro


def test_real_rows_count_seconds_stretches_and_changes():
    p, sel, ro = toy_real_game()
    r = ch.real_rows(p, sel, ro)
    se = ro.slots["e|g|0"]
    sf = ro.slots["f|g|0"]
    assert r["i"].tolist() == [0, 1, 2] and r["brk"].tolist() == [False, False, True]
    assert r["sec"][1, 0, se] == 35.0 and r["sec"][2, 0, se] == 35.0  # e off after two
    assert r["sec"][2, 0, sf] == 685.0
    assert r["stretch"][1, 0, se] == 35.0 and r["stretch"][2, 0, se] == 685.0  # off since 35
    assert r["stretch"][2, 0, sf] == 685.0 and r["stretch"][0, 0, sf] == 20.0  # never on yet
    d = ch.design(r, ro)
    assert d["yt"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # home changes after poss. 2
    assert d["yo"].sum() == 1 and d["yb"].sum() == 1 and len(d["yb"]) == 1
    assert d["kc"].tolist() == [1] and len(d["ys"]) == 11 and d["ys"].sum() == 10
    assert d["xt"].shape[1] == len(ch.TEAM_COLS) and d["xo"].shape[1] == len(ch.PLAYER_COLS)


def test_the_rule_sees_what_the_fit_saw(monkeypatch):
    """The same game through real_rows/design (the fit) and through HazardRule (the chain): the
    state kept after each possession and the columns handed to the models are the same."""
    p, sel, ro = toy_real_game()
    r = ch.real_rows(p, sel, ro)
    d = ch.design(r, ro)
    # a model that makes the real move for certain: the home five changes after the away
    # turnover (possession 2), one player, lowest pattern off (e), the only bench player on (f)
    t = np.zeros(len(ch.TEAM_COLS))
    t[0] = -40.0
    t[ch.TEAM_COLS.index("dead ball x turnover x defense")] = 80.0
    off = np.zeros(len(ch.PLAYER_COLS))
    off[ch.PLAYER_COLS.index("logit pattern")] = -50.0
    one = np.tile([1.0, 0.0, 0.0, 0.0, 0.0], (2, 2, 1))
    model = ch.HazardModel(logit(t), logit(off), logit(np.zeros(len(ch.PLAYER_COLS))),
                           logit(np.zeros(len(ch.START_COLS))), one)  # fmt: skip
    rule = ch.HazardRule(1, ro, model, seed=0)
    slot = {k.split("|")[0]: v for k, v in ro.slots.items()}
    rule.lineup[0, 0] = sorted(slot[x] for x in "abcde")
    rule.lineup[0, 1] = sorted(slot[x] for x in "vwxyz")
    seen_t, seen_p = {0: [], 1: []}, []
    real_team_x, real_player_x = ch.team_x, ch.player_x
    side_now = []

    def team_x(*a):
        out = real_team_x(*a)
        seen_t[side_now[-1]].append(out[0])
        return out

    def player_x(*a):
        out = real_player_x(*a)
        seen_p.append(out[0])
        return out

    real_decide = rule.decide

    state = []

    def decide(idx, s, *a, **k):
        if s == 0 and len(idx):  # the state after the possession, before either side's move
            state.append({n: getattr(rule, n)[0].copy() for n in ("sec", "tgt", "stretch")})
        side_now.append(s)
        return real_decide(idx, s, *a, **k)

    monkeypatch.setattr(ch, "team_x", team_x)
    monkeypatch.setattr(ch, "player_x", player_x)
    monkeypatch.setattr(rule, "decide", decide)
    end = pd.Categorical(p.ending, chain.ENDINGS).codes
    clock = p.start_seconds.to_numpy() - chain.period_start_seconds(p.period.to_numpy())
    pts = [2, 0, 0, 3]
    for k in range(len(p)):
        rule(np.array([0]), p.period.to_numpy()[k : k + 1], clock[k : k + 1],
             np.array([0 if p.offense_home[k] else 1]), end[k : k + 1], np.array([pts[k]]),
             p.length.to_numpy()[k : k + 1])  # fmt: skip
        for name in ("sec", "tgt", "stretch"):  # the state after possession k
            assert np.allclose(state[k][name], r[name][k], atol=1e-3), (name, k)
        if k + 1 < len(p):  # the five the rule has now is the real five of the next possession
            want = sorted(slot[x] for x in p.offense_players[k + 1] + p.defense_players[k + 1]
                          if x in "abcdef")  # fmt: skip
            assert rule.lineup[0, 0].tolist() == want
    n = len(r["i"])  # the fit's team rows: side 0 then side 1, one per decision point
    for s in (0, 1):
        assert np.allclose(np.array(seen_t[s][:n]), d["xt"][s * n : (s + 1) * n], atol=1e-4)
    on5 = sorted(slot[x] for x in "abcde")
    assert len(seen_p) == 1  # one change: the columns of the players who could go off and on
    assert np.allclose(seen_p[0][on5], d["xo"], atol=1e-4)
    assert np.allclose(seen_p[0][[slot["f"]]], d["xb"], atol=1e-4)


def test_real_runs_counted_as_the_rules_count():
    pf = pd.DataFrame({
        "espn_game_id": "g", "period": [1, 1, 1, 2], "home": [True, False, True, False],
        "offense_players": [list("abcde"), list("vwxyz"), list("abcdf"), list("vwxyz")],
        "defense_players": [list("vwxyz"), list("abcde"), list("vwxyz"), list("abcdf")],
    })  # fmt: skip
    # 8 team possessions, one new five (home, third possession): the rules count 8 / 1;
    # chainsubs.real_moves also counts each team's first five as a run start: 8 / 3
    assert ch.real_runs_changes_only(pf) == 8.0
    assert abs(cs.real_moves(pf)["run of one five (possessions)"] - 8 / 3) < 1e-9


def test_real_stretch_from_stints(tmp_path):
    ro = toy_roster(1)
    keys = [f"p{j}|g0|{s}" for s in (0, 1) for j in range(ro.Q.shape[2])]
    ro.slots = pd.Series([j for _ in (0, 1) for j in range(ro.Q.shape[2])], index=keys)
    five, five_b = [f"p{j}" for j in range(5)], [f"p{j}" for j in (0, 1, 2, 3, 5)]
    pd.DataFrame(
        {
            "espn_game_id": "g0",
            "start_seconds": [0.0, 300.0, 600.0],
            "home_players": [five, five_b, five_b],
            "away_players": [five, five, five],
        }
    ).to_parquet(tmp_path / "stints.parquet")
    st = ch.real_stretch(tmp_path, pd.DataFrame({"espn_game_id": ["g0"]}), ro, 12)
    assert st[0, 0, 0] == 720.0 and st[0, 1, 4] == 720.0  # on since the tip
    assert st[0, 0, 4] == 420.0 and st[0, 0, 5] == 420.0  # off / on since 300
    assert st[0, 0, 7] == 720.0  # never on
