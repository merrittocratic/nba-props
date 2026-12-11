"""Bayesian box-score model (nbaprops.boxbayes): the MCMC models' likelihoods, the in-season
grid posterior, the share split, the team scaling and the masked quantiles. Synthetic data
only."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numpyro")  # the `bayes` dependency group (MCMC)
pytest.importorskip("sklearn")  # nbaprops.simulate and ingamemodel need the `model` group

from scipy import stats as sst  # noqa: E402

from nbaprops import boxbayes as bb  # noqa: E402


def test_masked_quantiles_match_numpy_and_mask():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 30, size=(50, 400)).astype(float)
    full = np.ones(x.shape, bool)
    q = bb.masked_quantiles(x, full)
    ref = np.quantile(x, bb.QUANTILES, axis=1, method="inverted_cdf").T
    assert np.array_equal(q, ref)
    mask = rng.random(x.shape) < 0.3
    q2 = bb.masked_quantiles(x, mask)
    for i in range(5):
        r = np.quantile(x[i][mask[i]], bb.QUANTILES, method="inverted_cdf")
        assert np.array_equal(q2[i], r)
    mask[3] = False
    assert np.isnan(bb.masked_quantiles(x, mask)[3]).all()


def test_scale_team_sums_to_240():
    rng = np.random.default_rng(1)
    m = rng.integers(12, 33, size=(22, 300)).astype(float)
    team = np.repeat([0, 1], 11)
    s = bb.scale_team(m, team, 2)
    tot = np.zeros((2, 300))
    np.add.at(tot, team, s)
    assert np.abs(tot - 240).max() <= 6  # whole numbers: rounding only
    assert abs(tot.mean() - 240) < 0.5
    assert s.min() >= 0 and s.max() <= bb.sm.MAX_MINUTES


def test_dm_split_deals_out_the_whole_total():
    rng = np.random.default_rng(2)
    n_draws = 500
    team = np.repeat([0, 1, 2], 8)
    slot = np.tile(np.arange(8), 3)
    w = rng.gamma(2.0, 1.0, size=(24, n_draws))
    w[5] = 0.0  # not available: gets nothing
    total = rng.integers(80, 130, size=(3, n_draws)).astype(float)
    c, left = bb.dm_split(w, total, team, slot, 70.0, rng)
    assert left == 0
    assert (c[5] == 0).all()
    tot = np.zeros((3, n_draws))
    np.add.at(tot, team, c)
    assert np.array_equal(tot, total)
    # shares follow the weights on average
    share = c[:8].mean(axis=1) / total[0].mean()
    ws = (w[:8] / w[:8].sum(axis=0)).mean(axis=1)
    assert np.abs(share - ws).max() < 0.03


def test_dm_model_matches_scipy_dirichlet_multinomial():
    from numpyro.infer.util import log_density

    y = np.array([[3.0, 5.0, 0.0, 2.0], [10.0, 0.0, 1.0, 0.0]])
    w = np.array([[0.3, 0.4, 0.1, 0.2], [0.6, 0.2, 0.2, 0.0]])
    total = y.sum(axis=1)
    k = 25.0
    ld, _ = log_density(bb.dm_model, (), {"y": y, "w": w, "total": total}, {"log_kappa": np.log(k)})
    ref = 0.0
    for i in range(2):
        on = w[i] > 0
        ref += sst.dirichlet_multinomial.logpmf(y[i][on], k * w[i][on], total[i])
        # the model drops the multinomial coefficient (a constant in kappa)
        from scipy.special import gammaln

        ref -= gammaln(total[i] + 1) - gammaln(y[i][on] + 1).sum()
    # the prior on the log concentration: Normal(4, 2) kept between 0 and 10
    (m, sd), (lo, hi) = bb.KAPPA_LOG_PRIOR, bb.KAPPA_LOG_RANGE
    prior = sst.truncnorm.logpdf(np.log(k), (lo - m) / sd, (hi - m) / sd, m, sd)
    assert np.isclose(float(ld), ref + prior, atol=1e-6)


def test_dm_concentration_stays_inside_its_bounds():
    # the unbounded prior let one chain run off to 4e13, where the log-gamma differences are
    # noise; with the bounds every draw of a near-multinomial data set stays in range
    rng = np.random.default_rng(6)
    w = rng.dirichlet(np.full(8, 5.0), size=300)
    y = np.stack([rng.multinomial(45, wi) for wi in w]).astype(float)  # no extra spread at all
    fl, diag = bb.run_nuts(bb.dm_model, {"y": y, "w": w, "total": y.sum(axis=1)}, 43, 200, 200, 2)
    lk = np.asarray(fl["log_kappa"])
    assert lk.min() >= bb.KAPPA_LOG_RANGE[0] and lk.max() <= bb.KAPPA_LOG_RANGE[1]
    assert np.exp(lk).mean() > 100  # close to a plain multinomial, and finite


def test_nb_loglik_grid_matches_scipy():
    y = np.array([0.0, 3.0, 12.0])
    e = np.array([1.5, 4.0, 10.0])
    alpha = np.array([0.3, 0.1, 0.05])
    ce = np.array([0.0, 0.1, -0.2])
    grid = np.array([-0.5, 0.0, 0.3])
    ll = bb.nb_loglik_grid(y, e, alpha, ce, grid)
    for i in range(3):
        for g in range(3):
            mu = e[i] * np.exp(ce[i] + grid[g])
            r = 1 / alpha[i]
            assert np.isclose(ll[i, g], sst.nbinom.logpmf(y[i], r, r / (r + mu)))


def held_rows(n_games: int = 6):
    tip = pd.date_range("2024-11-01", periods=n_games, freq="2D", tz="UTC")
    rows = pd.DataFrame(
        {
            "pid": ["7"] * n_games,
            "tip_utc": tip,
            "cell": 11,
            "tier": 2,
            "minutes": [30.0, 34.0, 36.0, 28.0, 40.0, 33.0],
            "pm_scaled": [30.0] * n_games,
            "pred_minutes": [30.0] * n_games,
        }
    )
    return rows


def minutes_posterior(m0: float, s0: float, tau_v: float, sigma: float) -> bb.Posterior:
    hyper = {
        "mu_role": [0.0, 0.0, 0.0],
        "tau_u": [1.0],
        "tau_v": [tau_v],
        "cell": [0.0] * bb.N_CELLS,
        "sigma": [sigma] * 3,
    }
    players = pd.DataFrame(
        {"pid": ["7"], "role": [0], "u_mean": [m0], "u_sd": [s0], "n_rows": [40]}
    )
    return bb.Posterior(hyper, players)


def test_grid_posterior_uses_earlier_games_only_and_is_conjugate():
    rows = held_rows()
    post = minutes_posterior(m0=0.5, s0=0.4, tau_v=0.3, sigma=6.0)
    ins = bb.in_season(rows, post, "minutes", None, bb.DELTA_GRID)
    # before any held game: the prior (fit posterior plus a new season's part)
    p0 = bb.grid_posterior(ins, ["7"], [rows.tip_utc[0]], [0])[0]
    mean0 = (p0 * bb.DELTA_GRID).sum()
    sd0 = np.sqrt((p0 * (bb.DELTA_GRID - mean0) ** 2).sum())
    assert np.isclose(mean0, 0.5, atol=1e-3)
    assert np.isclose(sd0, np.sqrt(0.4**2 + 0.3**2), atol=2e-3)
    # at game 4: the first three games only, as the normal-normal formula
    p3 = bb.grid_posterior(ins, ["7"], [rows.tip_utc[3]], [0])[0]
    r = (rows.minutes - rows.pm_scaled).to_numpy()[:3]
    v0 = 0.4**2 + 0.3**2
    prec = 1 / v0 + 3 / 36.0
    mean = (0.5 / v0 + r.sum() / 36.0) / prec
    assert np.isclose((p3 * bb.DELTA_GRID).sum(), mean, atol=2e-3)
    # a later game does not move it: same posterior just after game 3's tip-off
    later = rows.tip_utc[2] + pd.Timedelta(hours=1)
    p3b = bb.grid_posterior(ins, ["7"], [later], [0])[0]
    assert np.allclose(p3, p3b)
    # an unknown player gets his role's prior
    pn = bb.grid_posterior(ins, ["99"], [rows.tip_utc[3]], [1])[0]
    assert np.isclose((pn * bb.DELTA_GRID).sum(), 0.0, atol=1e-3)


def stat_rows(n_games: int = 8):
    rng = np.random.default_rng(8)
    tip = pd.date_range("2024-11-01", periods=n_games, freq="2D", tz="UTC")
    rows = pd.DataFrame(
        {
            "pid": ["7"] * n_games + ["8"] * n_games,
            "tip_utc": list(tip) * 2,
            "cell": 11,
            "tier": 2,
            "minutes": rng.integers(20, 40, 2 * n_games).astype(float),
            "pm_scaled": 30.0,
            "pred_minutes": 30.0,
        }
    )
    for s_ in bb.STATS:
        rows[f"pred_rate36_{s_}"] = 12.0
        rows[s_] = rng.poisson(10.0, len(rows)).astype(float)
    return rows


def test_in_season_update_ignores_this_game_and_later_games():
    # the leak check: garble every outcome at or after a tip-off (both players, so a game at
    # the same moment too); the posterior at that tip-off must not move, on every channel
    rows = stat_rows()
    params = bb.sm.Params(
        np.array([15.0, 28.0]), np.zeros((3, 10)), np.full((3, 4), 0.2), np.zeros(4), np.eye(4)
    )
    cut = rows.tip_utc.sort_values().unique()[4]
    garbled = rows.copy()
    late = (garbled.tip_utc >= cut).to_numpy()
    for c in ("minutes", *bb.STATS):
        garbled.loc[late, c] = 55.0
    garbled.loc[late, "pm_scaled"] = 5.0
    for ch in bb.CHANNELS:
        post = minutes_posterior(m0=0.1, s0=0.2, tau_v=0.1, sigma=6.0)
        post.hyper["alpha"] = [0.2] * 3
        grid = bb.DELTA_GRID if ch == "minutes" else bb.THETA_GRID
        a = bb.in_season(rows, post, ch, params, grid)
        b = bb.in_season(garbled, post, ch, params, grid)
        pa = bb.grid_posterior(a, ["7", "8"], [cut, cut], [0, 0])
        pb = bb.grid_posterior(b, ["7", "8"], [cut, cut], [0, 0])
        # equal up to the rounding of one running sum over all players
        assert np.allclose(pa, pb, rtol=1e-9, atol=1e-12), ch
        # and the update is live: one tip-off later the garbled game has moved it
        nxt = rows.tip_utc.sort_values().unique()[5]
        qa = bb.grid_posterior(a, ["7"], [nxt], [0])
        qb = bb.grid_posterior(b, ["7"], [nxt], [0])
        assert not np.allclose(qa, qb), ch


def test_band_minutes_uses_the_latest_earlier_prediction_only():
    d = pd.to_datetime(["2024-11-01", "2024-11-03", "2024-11-05"])
    games = pd.DataFrame({"espn_game_id": ["g1", "g2", "g3"], "date": d})
    # player a appeared in all three (this game's prediction differs); b only in g1
    wf = pd.DataFrame(
        {
            "pid": ["a", "a", "a", "b"],
            "date": [d[0], d[1], d[2], d[0]],
            "pred_minutes": [12.0, 18.0, 31.0, 25.0],
        }
    )
    r = pd.DataFrame(
        {
            "espn_game_id": ["g3", "g3", "g1"],
            "pid": ["a", "b", "a"],
            "pred_minutes": [31.0, 25.0, 12.0],  # the roster's: this game's where he has a row
        }
    )
    out = bb.band_minutes(r, games, wf)
    # a in g3: his g2 prediction, not g3's; b: his g1 one; a in g1: nothing earlier, kept
    assert out.tolist() == [18.0, 25.0, 12.0]
    # changing this game's prediction changes nothing for a member with an earlier one
    r2 = r.assign(pred_minutes=[5.0, 25.0, 12.0])
    wf2 = wf.assign(pred_minutes=[12.0, 18.0, 5.0, 25.0])
    assert bb.band_minutes(r2, games, wf2).tolist() == [18.0, 25.0, 12.0]


def test_career_counts_games_strictly_before_and_reads_nothing_after_the_held_season(tmp_path):
    tips = pd.to_datetime(["2024-11-01 00:00", "2024-11-03 00:00", "2025-11-01 00:00"], utc=True)
    pd.DataFrame(
        {"espn_game_id": ["1", "2", "3"], "tip_utc": tips, "season": [2025, 2025, 2026]}
    ).to_parquet(tmp_path / "games.parquet")
    pd.DataFrame(
        {
            "espn_game_id": ["1", "2", "3", "2"],
            "espn_player_id": ["7", "7", "7", "9"],
            "minutes": [20.0, 25.0, 30.0, 0.0],
            "did_not_play": [False, False, False, True],
        }
    ).to_parquet(tmp_path / "box_scores.parquet")
    c = bb.Career(tmp_path, 2025)
    far = pd.Timestamp("2027-01-01", tz="UTC")
    got = c.before(["7", "7", "7", "9", "x"], [tips[0], tips[1], far, far, far])
    # the game at the same moment is not counted; the 2025-26 game is not kept at all;
    # a did-not-play row is not a game; an unknown player has none
    assert got.tolist() == [0, 1, 2, 0, 0]


def synthetic_model(n_games=2, per_side=9, avail=1.0):
    rng = np.random.default_rng(9)
    k = len(bb.STATS)
    params = bb.sm.Params(
        np.array([15.0, 28.0]),
        np.sort(rng.normal(0, 5, (3, bb.sm.GRID)), axis=1),
        np.full((3, k), 0.2),
        np.zeros(k),
        np.eye(k),
    )
    n = n_games * 2 * per_side
    tip = pd.Timestamp("2025-01-10", tz="UTC")
    mem = pd.DataFrame(
        {
            "g": np.repeat(np.arange(n_games), 2 * per_side),
            "side": np.tile(np.repeat([0, 1], per_side), n_games),
            "pid": [str(i) for i in range(n)],
            "pred_minutes": np.tile(np.linspace(34, 10, per_side), 2 * n_games),
            "avail": avail,
            "row": np.arange(n),
            "cell": 11,
            "role": 0,
            "tip_utc": tip,
        }
    )
    base = {"pts": 16.0, "reb": 7.0, "ast": 4.0, "fg3m": 2.0}
    for s_ in bb.STATS:
        mem[f"pred_rate36_{s_}"] = base[s_] * rng.uniform(0.6, 1.4, n)
    held = mem.assign(tier=2, minutes=20.0, pm_scaled=20.0, **{s_: 5.0 for s_ in bb.STATS})
    held["tip_utc"] = tip - pd.Timedelta(days=2)  # one earlier game each
    ro = bb.to_roster("appeared", mem, n_games, mem)
    resid = np.sort(rng.normal(0, 8, bb.TEAM_GRID))
    tt = bb.TeamTotals(
        {s_: np.array([5.0, 0.5, 0.0, 0.1, 0.0]) for s_ in bb.STATS if s_ != "pts"},
        {s_: resid * (1.0 if s_ == "pts" else 0.3) for s_ in bb.STATS},
        np.eye(2 * k),
        bb.gs.TeamFit(np.array([10.0, 0.5, 0.4]), resid, resid),
    )
    hyper = {
        "mu_role": [0.0] * 3,
        "tau_u": [0.05],
        "tau_v": [0.05],
        "cell": [0.0] * bb.N_CELLS,
        "sigma": [6.0] * 3,
        "alpha": [0.2] * 3,
    }
    post = bb.Posterior(
        hyper, pd.DataFrame({"pid": ["0"], "role": [0], "u_mean": 0.0, "u_sd": 0.02})
    )
    ins = {
        ch: bb.in_season(
            held, post, ch, params, bb.DELTA_GRID if ch == "minutes" else bb.THETA_GRID
        )
        for ch in bb.CHANNELS
    }
    kappa = {"nuts": np.array([70.0, 500.0, 300.0, 200.0])}
    mdl = bb.Model(params, tt, {"nuts": ins}, {}, kappa, {"nuts": params.alpha})
    reg = np.full((n_games, 2), 112.0)
    return mdl, ro, mem, reg


@pytest.mark.parametrize("avail", [1.0, 0.6])
def test_draws_add_up_to_the_team_in_every_draw(avail):
    # the model's promise: in every draw each team's minutes are 240 (whole-number rounding
    # aside) and its players' points, rebounds, assists and threes sum to the team's totals;
    # a player who is not available in a draw has no minutes and no counts
    mdl, ro, mem, reg = synthetic_model(per_side=9 if avail == 1.0 else 15, avail=avail)
    n_draws, n_games = 150, 2
    cache = {"mem": ro.members}
    out = {
        v: bb.draw_block(v, mdl, ro, 0, n_games, mem, reg, n_draws, 42, cache)
        for v in ("S", "P", "BB")
    }
    b = ro.members
    team = b.g.to_numpy() * 2 + b.side.to_numpy()
    av = out["BB"]["avail"]
    on = np.zeros((2 * n_games, n_draws))
    np.add.at(on, team, av.astype(float))
    assert on.min() >= bb.MIN_FIVE  # at least five a side in every draw
    for v in ("S", "P", "BB"):
        m = out[v]["minutes"]
        tot = np.zeros((2 * n_games, n_draws))
        np.add.at(tot, team, m)
        # each player is rounded to a whole minute; a draw falls short only where the cap
        # of 60 minutes a player binds (five or six available with uneven minutes)
        near = np.abs(tot - 240) <= 5
        assert near.all() if avail == 1.0 else near.mean() > 0.9, v
        assert tot.max() <= 245, v
        assert (m[~av] == 0).all() and (out[v]["counts"].transpose(0, 2, 1)[~av] == 0).all(), v
    c = out["BB"]["counts"]
    for j in range(len(bb.STATS)):
        tot = np.zeros((2 * n_games, n_draws))
        np.add.at(tot, team, c[:, j].astype(float))
        want = out["BB"]["totals"][:, :, j].reshape(2 * n_games, n_draws)
        assert np.array_equal(tot, want), bb.STATS[j]
    assert out["BB"]["left"] == 0
    # the same seed repeats
    again = bb.draw_block("BB", mdl, ro, 0, n_games, mem, reg, n_draws, 42, {"mem": ro.members})
    assert np.array_equal(again["counts"], c)


def test_grid_draws_follow_the_posterior():
    rng = np.random.default_rng(3)
    grid = bb.THETA_GRID
    p = np.exp(-0.5 * ((grid - 0.1) / 0.05) ** 2)
    p = (p / p.sum())[None, :]
    d = bb.grid_draws(p, grid, rng.random((1, 20000)))
    assert abs(d.mean() - 0.1) < 0.002
    assert abs(d.std() - 0.05) < 0.003


def test_appear_table_shrinks_toward_chainsubs():
    rng = np.random.default_rng(4)
    n = 3000
    tr = pd.DataFrame({"bits": rng.integers(0, 32, n), "pred_minutes": rng.uniform(0, 36, n)})
    tr["appeared"] = rng.random(n) < (0.2 + 0.02 * tr.pred_minutes)
    t = bb.appear_table(tr)
    assert t.shape == (32, len(bb.APPEAR_PM_EDGES) + 1)
    assert ((t > 0) & (t < 1)).all()
    # more predicted minutes, more likely to appear (within the same bits)
    assert (t[:, -1] > t[:, 0]).mean() > 0.8


def test_cover80_signed_counts_negative_margins():
    q = np.tile(np.linspace(-20, 20, 19), (4, 1))
    y = np.array([-30.0, -5.0, 0.0, 30.0])
    share = bb.cover80_signed(y, q)
    assert share == 0.5


def test_rate_model_recovers_a_player_spread():
    import jax

    rng = np.random.default_rng(5)
    n_p, per = 120, 3
    theta = rng.normal(0, 0.15, n_p)
    E = rng.uniform(200, 600, n_p * per)
    pidx = np.repeat(np.arange(n_p), per)
    Y = rng.poisson(E * np.exp(theta[pidx])).astype(float)
    kw = {
        "Y": Y,
        "E": E,
        "Q": np.column_stack([np.zeros_like(E), np.zeros_like(E), E**2 / 40]),
        "alpha": np.array([0.3, 0.15, 1e-6]),
        "cell": np.zeros(len(E), int),
        "pidx": pidx,
        "psidx": np.arange(len(E)),
        "prole": np.zeros(n_p, int),
        "n_p": n_p,
        "n_ps": len(E),
    }
    flat, diag = bb.run_nuts(bb.rate_model, kw, 0, 300, 300, 1)
    tau_u = float(np.asarray(flat["tau_u"]).mean())
    assert 0.09 < tau_u < 0.22
    assert diag["divergences"] < 30
    del jax


# --------------------------------------------------------------------------- outside availability


def _members():
    # player 7 sits on both teams' rosters of game 1 (a trade): the side tells them apart
    return pd.DataFrame(
        {
            "espn_game_id": ["1", "1", "1", "1", "2"],
            "side": [0, 0, 1, 1, 0],
            "pid": ["5", "7", "7", "9", "5"],
            "avail": [0.9, 0.8, 0.7, 0.6, 0.5],
            "other": [1, 2, 3, 4, 5],
        }
    )


def test_override_avail_joins_on_side_keeps_unmatched_and_clips():
    mem = _members()
    src = pd.DataFrame(
        {
            "espn_game_id": ["1", "1", "1", "1", "3"],
            "side": [0, 0, 1, 1, 0],
            "pid": ["5", "7", "7", "9", "5"],
            "avail_new": [0.0, 0.25, 0.4, 1.0, 0.3],
        }
    )
    out, notes = bb.override_avail(mem, src)
    assert out.drop(columns=["avail", "avail_counted"]).equals(mem.drop(columns="avail"))
    assert np.allclose(out.avail, [0.001, 0.25, 0.4, 0.999, 0.5])  # game 2 unmatched: kept
    assert np.allclose(out.avail_counted, mem.avail)
    assert notes["matched"] == 4
    assert notes["unmatched (kept the counted chance)"] == 1
    assert notes["source rows not on the roster"] == 1
    assert notes["clipped to [0.001, 0.999]"] == 2
    # a missing value keeps the counted chance too
    src.loc[1, "avail_new"] = np.nan
    out2, notes2 = bb.override_avail(mem, src)
    assert out2.avail[1] == 0.8 and notes2["unmatched (kept the counted chance)"] == 2


def test_override_avail_with_the_same_chance_changes_nothing():
    mem = _members()
    src = mem[bb.AVAIL_KEY].assign(avail_new=mem.avail)
    out, notes = bb.override_avail(mem, src)
    assert np.array_equal(out.avail.to_numpy(), mem.avail.to_numpy())
    assert notes["largest |source - counted| on matched rows (before clipping)"] == 0.0


def test_load_avail_refuses_duplicate_keys(tmp_path):
    a = _members().rename(columns={"avail": "trees"})
    f = tmp_path / "a.parquet"
    a.to_parquet(f)
    got = bb.load_avail(f, "trees")
    assert list(got.columns) == [*bb.AVAIL_KEY, "avail_new"]
    pd.concat([a, a.iloc[:1]]).to_parquet(f)
    with pytest.raises(ValueError, match="duplicate"):
        bb.load_avail(f, "trees")
    with pytest.raises(ValueError, match="duplicate"):
        bb.override_avail(pd.concat([_members(), _members().iloc[:1]]), got)


def test_default_run_names_and_files_are_unchanged(tmp_path):
    assert bb.run_name("dev", bb.SEED) == "boxbayes_dev"
    assert bb.run_name("main", 43) == "boxbayes_main_s43"
    assert bb.run_name("main", bb.SEED, "trees") == "boxbayes_main_ia_trees"
    df = pd.DataFrame({"a": [1]})
    keys = ("scores", "few", "teams", "joint", "fixed", "widths", "whatif", "yardsticks")
    res = {k: df for k in keys} | {"rows": df, "notes": {}}
    bb.write(res, tmp_path, "dev", bb.SEED)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [f"boxbayes_dev_{k}.csv" for k in keys] + ["boxbayes_dev_rows.parquet",
                                                   "boxbayes_dev_notes.json"]
    )  # fmt: skip
    bb.write(res | {"q": df}, tmp_path, "dev", bb.SEED, "x")
    assert (tmp_path / "boxbayes_dev_ia_x_q.parquet").exists()
    assert len(list(tmp_path.glob("boxbayes_dev_ia_x_*"))) == len(keys) + 3


def test_avail_file_needs_column_and_tag():
    with pytest.raises(SystemExit):
        bb.main(["run", "--avail-file", "x.parquet", "--avail-col", "trees"])
    with pytest.raises(SystemExit):
        bb.main(["run", "--tag", "../x"])


def test_injavail_flags_marks_teammates_of_an_expected_out_regular():
    q = pd.DataFrame(
        {
            "espn_game_id": ["1", "1", "1", "1", "2"],
            "side": [0, 0, 1, 1, 0],
            "pid": ["5", "6", "7", "8", "5"],
            "pred_minutes": [10.0, 30.0, 20.0, 15.0, 5.0],
        }
    )
    av = pd.DataFrame(
        {
            "espn_game_id": ["1", "1", "1", "1", "1"],
            "side": [0, 0, 0, 1, 1],
            "pid": ["5", "6", "4", "7", "8"],
            "band_pm": [10.0, 30.0, 25.0, 30.0, 15.0],
            "trees": [0.9, 0.1, 0.05, 0.9, 0.1],  # 6 and 4 expected out; 8 is under 20 minutes
            "b2b": [1, 1, 1, 0, 0],
        }
    )
    f = bb.injavail_flags(q, av)
    assert list(f["expected out"]) == [
        "teammate of a 20+ minute player expected out",
        "the expected-out player himself (appeared)",
        "no 20+ minute teammate expected out",
        "no 20+ minute teammate expected out",
        "team not on the roster file",
    ]
    assert (
        list(f["back-to-back"][:4])
        == ["second night of a back-to-back"] * 2 + ["not a second night"] * 2
    )
    assert list(f.tier) == [bb.TIER_LABELS[i] for i in (0, 2, 1, 1, 0)]


def test_injavail_flags_turned_out_keeps_only_players_the_report_moves():
    q = pd.DataFrame(
        {
            "espn_game_id": ["1", "1", "1"],
            "side": [0, 0, 1],
            "pid": ["5", "6", "7"],
            "pred_minutes": [10.0, 30.0, 20.0],
        }
    )
    av = pd.DataFrame(
        {
            "espn_game_id": ["1", "1", "1", "1"],
            "side": [0, 0, 1, 1],
            "pid": ["5", "4", "7", "8"],
            "band_pm": [10.0, 30.0, 30.0, 25.0],
            "current": [0.9, 0.8, 0.9, 0.1],  # 8 was already counted out: not "turned out"
            "trees": [0.9, 0.1, 0.9, 0.05],
            "trees_near": [0.9, 0.9, 0.9, 0.05],
            "b2b": [0, 0, 0, 0],
        }
    )
    f = bb.injavail_flags(q, av)
    assert list(f["turned out by the day-ahead report"]) == [
        "teammate of a 20+ minute player the report turns out",
        "teammate of a 20+ minute player the report turns out",
        "no such teammate",
    ]
    assert list(f["turned out by the near-tip report"]) == ["no such teammate"] * 3
    assert list(f["expected out"])[2] == "teammate of a 20+ minute player expected out"
