"""Scenarios: only named rows change, starts raise a bench player's minutes, history stops at
the as-of day, reruns repeat, the teammates-out inputs set only the named player out."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import pairs, wide  # noqa: E402
from nbaprops import scenarios as sc  # noqa: E402
from nbaprops import simulate as sim  # noqa: E402
from nbaprops.statmodel import STATS  # noqa: E402

N = 200


def fake(n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    pm = rng.uniform(3, 36, n)
    d = pd.DataFrame({"season": np.where(np.arange(n) < n * 3 // 4, 2023, 2025)})
    d["fold"] = np.where(d.season == 2023, "walk", "validation")
    d["pred_minutes"] = pm
    d["minutes"] = np.clip(np.rint(pm + rng.normal(0, 5, n)), 0, 48)
    shared = rng.normal(size=n)
    for s, rate in zip(STATS, [18, 8, 5, 2.5], strict=True):
        d[f"pred_rate36_{s}"] = rate
        d[s] = rng.poisson(rate * d.minutes / 36 * np.exp(0.2 * shared))
    return d


@pytest.fixture(scope="module")
def world():
    d = fake()
    params = sim.fit_params(d)
    val = d[d.fold == "validation"].head(30)
    pm = val.pred_minutes.to_numpy(float)
    rate = val[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    plain, plain_minutes = sc.plain_run(params, pm, rate, N)
    return params, pm, rate, plain, plain_minutes


def same_rows(a: sc.Result, b: sc.Result, rows) -> bool:
    return all(
        np.array_equal(a.q[k][rows], b.q[k][rows])
        and np.array_equal(a.mean[k][rows], b.mean[k][rows])
        for k in sc.SERIES
    )


def test_a_minutes_scenario_changes_only_the_named_rows(world):
    params, pm, rate, plain, plain_minutes = world
    idx = np.array([3, 17])
    minutes = np.full((2, N), 38.0)
    res = sc.scenario_run(params, plain_minutes, pm, rate, N, idx, minutes=minutes)
    other = np.setdiff1d(np.arange(len(pm)), idx)
    assert same_rows(plain, res, other)
    assert (res.mean["minutes"][idx] == 38).all()
    assert not np.array_equal(res.q["pts"][idx], plain.q["pts"][idx])


def test_a_model_scenario_changes_only_the_named_rows(world):
    params, pm, rate, plain, plain_minutes = world
    idx = np.array([5, 6, 20])
    res = sc.scenario_run(
        params, plain_minutes, pm, rate, N, idx,
        new_pred_minutes=pm[idx] + 6, new_rate36=rate[idx] * 1.3,
    )  # fmt: skip
    other = np.setdiff1d(np.arange(len(pm)), idx)
    assert same_rows(plain, res, other)
    assert (res.mean["pts"][idx] > plain.mean["pts"][idx]).all()


def test_the_unchanged_scenario_equals_the_plain_run(world):
    params, pm, rate, plain, plain_minutes = world
    idx = np.arange(len(pm))
    res = sc.scenario_run(params, plain_minutes, pm, rate, N, idx, new_pred_minutes=pm)
    assert same_rows(plain, res, idx)


def test_minutes_draws_must_be_as_wide_as_n_draws(world):
    params, pm, rate, _, plain_minutes = world
    with pytest.raises(ValueError):
        sc.scenario_run(params, plain_minutes, pm, rate, N, np.array([1]), minutes=np.ones((1, 7)))
    with pytest.raises(ValueError):
        sc.reduce_draws(params, pm, rate, N, fixed=np.ones((len(pm), 7)))


def test_the_link_option_moves_the_rate_only_when_asked(world):
    params, pm, rate, _, plain_minutes = world
    idx = np.array([2])
    big = np.full((1, N), min(pm[2] + 20, 48.0))
    a = sc.scenario_run(params, plain_minutes, pm, rate, N, idx, minutes=big, link="scenario")
    b = sc.scenario_run(params, plain_minutes, pm, rate, N, idx, minutes=big, link="predicted")
    assert b.mean["pts"][2] > a.mean["pts"][2]  # the lift of the rate against the prediction
    with pytest.raises(ValueError):
        sc.scenario_run(params, plain_minutes, pm, rate, N, idx, minutes=big, link="x")


def role_rows() -> pd.DataFrame:
    """One player: bench for 30 games (12 minutes), then started 10 (33 minutes), then after
    the as-of day 10 starts of 60 minutes (which must not be seen)."""
    start = pd.Timestamp("2025-01-01 20:00", tz="UTC")
    n = 50
    started = np.r_[np.zeros(30), np.ones(20)]
    minutes = np.r_[np.full(30, 12.0), np.full(10, 33.0), np.full(10, 60.0)]
    return pd.DataFrame(
        {
            "espn_player_id": "p1",
            "tip_utc": start + pd.to_timedelta(np.arange(n), "D"),
            "minutes": minutes + np.tile([0.0, 1.0], n // 2),
            "starting": started,
        }
    )


def relation() -> sc.Relation:
    d = fake()
    d = d[d.fold == "walk"]
    return sc.fit_relation(
        d.pred_minutes.to_numpy(), d.minutes.to_numpy(), np.arange(len(d)) % 3 == 0
    )


AS_OF = date(2025, 2, 10)  # games on days 0..39 are before it: 30 bench, 10 starts


def test_starts_raises_a_bench_players_minutes_and_sits_lowers_them():
    hist, rel = sc.RoleHistory(role_rows()), relation()
    starts, src, n = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, True, 14.0, 500)
    sits, _, _ = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, False, 30.0, 500)
    assert src == "own" and n == 10
    assert starts.mean() > 14.0 + 10 and abs(starts.mean() - 33.5) < 2
    assert sits.mean() < 30.0 - 10 and abs(sits.mean() - 12.5) < 2
    assert starts.min() >= 0 and starts.max() <= sim.MAX_MINUTES


def test_scenario_minutes_use_only_games_before_the_as_of_day():
    rows, rel = role_rows(), relation()
    a, _, _ = sc.role_minutes(sc.RoleHistory(rows), rel, "p1", "g1", AS_OF, True, 14.0, 300)
    later = rows.copy()
    after = later.tip_utc.dt.date >= AS_OF
    later.loc[after, "minutes"] = 0.0  # everything on or after the as-of day changes
    b, _, _ = sc.role_minutes(sc.RoleHistory(later), rel, "p1", "g1", AS_OF, True, 14.0, 300)
    assert np.array_equal(a, b)
    hist = sc.RoleHistory(rows)
    assert hist.minutes_in_role("p1", AS_OF, True).max() < 40  # none of the 60-minute games
    assert len(hist.minutes_in_role("p1", date(2025, 1, 1), True)) == 0  # nothing before day 0
    assert len(hist.minutes_in_role("p1", AS_OF, False, window_days=5)) == 0  # old bench games


def test_default_rule_is_the_365_day_window_with_a_48_minute_cap_and_a_date_span():
    rows = role_rows()
    rows.loc[rows.starting == 1, "minutes"] = 46.0  # noise would push draws above 48
    hist, rel = sc.RoleHistory(rows), relation()
    kw = sc.MINUTES_RULES["default"]
    assert kw == {"window_days": 365, "cap": 48}
    m, src, n = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, True, 14.0, 2000, **kw)
    assert src == "own" and m.max() <= 48
    old, _, _ = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, True, 14.0, 2000)
    assert old.max() > 48  # the old rule has no cap below 60
    assert hist.span("p1", AS_OF, True) == "2025-01-31 to 2025-02-09"
    assert hist.span("p1", date(2025, 1, 1), True) == "none"


def test_few_games_in_the_role_fall_back_to_the_fitted_relation():
    rows = role_rows()
    hist, rel = sc.RoleHistory(rows), relation()
    m, src, n = sc.role_minutes(hist, rel, "p1", "g1", date(2025, 2, 3), True, 20.0, 400)
    assert n < sc.MIN_OWN_GAMES and src == "relation"  # only 3 starts before day 33
    m2, src2, _ = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, True, 20.0, 400, own=False)
    assert src2 == "relation" and m2.shape == (400,)


def test_scenario_minutes_repeat_and_ignore_other_rows():
    hist, rel = sc.RoleHistory(role_rows()), relation()
    a = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, True, 14.0, 300)[0]
    sc.role_minutes(hist, rel, "p2", "g9", AS_OF, False, 20.0, 300)  # another row in between
    b = sc.role_minutes(hist, rel, "p1", "g1", AS_OF, True, 14.0, 300)[0]
    c = sc.role_minutes(hist, rel, "p1", "g2", AS_OF, True, 14.0, 300)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_a_rerun_of_a_scenario_repeats(world):
    params, pm, rate, _, plain_minutes = world
    idx = np.array([4, 9])
    minutes = np.tile(np.arange(N) % 20 + 15.0, (2, 1))
    a = sc.scenario_run(params, plain_minutes, pm, rate, N, idx, minutes=minutes)
    b = sc.scenario_run(params, plain_minutes, pm, rate, N, idx, minutes=minutes)
    assert same_rows(a, b, np.arange(len(pm)))


# --------------------------------------------------------------------------- teammates out


def team_table(n_games: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    start = pd.Timestamp("2025-01-01 20:00", tz="UTC")
    for g in range(n_games):
        for k in range(6):
            minutes = 34.0 - 4 * k
            rows.append(
                {
                    "espn_game_id": f"g{g}", "espn_player_id": f"p{k}", "team": "A",
                    "opponent": "B", "tip_utc": start + pd.Timedelta(days=g), "season": 2025,
                    "season_type": 2, "post": 0, "team_game_no": g, "team_season_game_no": g,
                    "minutes": minutes, "pts": float(rng.poisson(20 - 3 * k)),
                    "reb": float(rng.poisson(5)), "ast": float(rng.poisson(4)),
                    "fg3m": float(rng.poisson(2)), "fg3a": float(rng.poisson(5)),
                    "fga": float(rng.poisson(15 - 2 * k)), "fta": float(rng.poisson(4)),
                    "starter": k < 3,
                }
            )  # fmt: skip
    p = pd.DataFrame(rows)
    return p.sort_values(["espn_player_id", "tip_utc"], kind="stable").reset_index(drop=True)


def test_scenario_rotation_sets_only_the_named_player_out():
    p = team_table()
    rotation = wide.expected_rotation(p, None)
    outs = pd.DataFrame({"team": ["A"], "team_game_no": [20], "espn_player_id": ["p0"]})
    rot, found = sc.scenario_rotation(rotation, outs)
    assert found.all() and len(rot) == len(rotation)
    out = rot[~rot.playing]
    assert len(out) == 1
    assert (out.team_game_no == 20).all() and (out.espn_player_id == "p0").all()
    ghost = pd.DataFrame({"team": ["A"], "team_game_no": [20], "espn_player_id": ["zz"]})
    assert not sc.scenario_rotation(rotation, ghost)[1].any()


def test_group_features_with_nobody_out_match_the_pairs_code():
    p = team_table()
    rotation = wide.expected_rotation(p, None).assign(playing=True)
    named_rot, _ = sc.scenario_rotation(
        rotation, pd.DataFrame({"team": ["A"], "team_game_no": [25], "espn_player_id": ["p0"]})
    )
    named = sc.group_features(p, named_rot, None, None)
    zero = sc.nobody_out_features(p, rotation, named.columns)
    direct = sc.group_features(p, rotation, None, None)
    pd.testing.assert_frame_equal(zero, direct, check_exact=False, atol=1e-6)
    # the named absence changes the pair features of his teammates in that game only
    game = (p.team_game_no == 25) & (p.espn_player_id != "p0")
    changed = (named - zero).abs().sum(axis=1) > 0
    assert changed[game].all() and not changed[~game].any()
    assert pairs.GROUP == "teammates out"


def test_the_scenario_inputs_use_only_earlier_games():
    p = team_table()
    rotation = wide.expected_rotation(p, None)
    outs = pd.DataFrame({"team": ["A"], "team_game_no": [20], "espn_player_id": ["p0"]})
    rot, _ = sc.scenario_rotation(rotation, outs)
    a = sc.group_features(p, rot, None, None)
    later = p.copy()
    after = later.team_game_no >= 20  # the game itself and everything after it
    for c in ["minutes", "pts", "reb", "ast", "fg3m", "fga", "fta", "fg3a"]:
        later.loc[after, c] = later.loc[after, c] * 5 + 30
    rotation2 = wide.expected_rotation(later, None)
    rot2, _ = sc.scenario_rotation(rotation2, outs)
    b = sc.group_features(later, rot2, None, None)
    row = (p.team_game_no == 20) & (p.espn_player_id == "p3")
    cols = [c for c in a.columns if "without" in c or "games_without" in c]
    pd.testing.assert_frame_equal(a.loc[row, cols], b.loc[row, cols])


def test_sits_default_is_relation_only_and_starts_keeps_own_games():
    assert sc.resolve_rule(None, False) == "relation only"
    assert sc.resolve_rule(None, True) == "default"
    assert sc.resolve_rule("default", False) == "default"  # a named rule always wins
    assert sc.MINUTES_RULES[sc.resolve_rule(None, False)] == {"own": False}
