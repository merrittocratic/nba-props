"""Fast synthetic tests for nbaprops.gamenet (the learned game simulator; catalog Part N).

Everything here runs on a made-up fold of a few games with an untrained network, on the CPU:
the rules the sampler must keep whatever the weights are (five a side, team minutes, stats only
on the floor, exact repeats, the played part of an in-game start unchanged, pointers on the
floor) and the leak rule for the player descriptors and team inputs.
"""

import copy
import itertools
import json

import pytest

pytest.importorskip("torch")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from nbaprops import gamenet as gn  # noqa: E402

N_SLOTS = 9


def synthetic_steps(rng: np.random.Generator, n_slots: int = N_SLOTS) -> dict:
    """One made-up regulation game, by the module's step layout and rules."""
    rows = []
    five = [np.sort(rng.choice(n_slots, 5, replace=False)) for _ in (0, 1)]
    tip = int(rng.integers(2))
    for period in range(1, 5):
        clock = 720.0
        offense = tip if period in (1, 4) else 1 - tip
        while clock > 1e-3:
            for s in (0, 1):  # a change now and then
                if rng.random() < 0.15:
                    bench = np.setdiff1d(np.arange(n_slots), five[s])
                    out = rng.integers(5)
                    five[s] = np.sort(np.r_[np.delete(five[s], out), rng.choice(bench)])
            dur = float(min(clock, rng.uniform(6, 22)))
            ending = gn.END_PERIOD if dur >= clock - 1e-3 else int(rng.integers(5))
            if ending == gn.END_PERIOD:
                dur = clock
            pts = {0: 2, 1: 3, 2: 0, 3: 0, 4: int(rng.integers(3)), gn.END_PERIOD: 0}[ending]
            off5, def5 = five[offense], five[1 - offense]
            scorer = int(rng.choice(off5)) if pts > 0 else gn.NONE_CODE
            made = ending in gn.MADE
            assisted = int(rng.random() < 0.6) if made else gn.NONE_CODE
            assister = int(rng.choice(off5[off5 != scorer])) if assisted == 1 else gn.NONE_CODE
            n_oreb = int(rng.random() < 0.2)
            oreb0 = int(rng.choice(off5)) if n_oreb else gn.NONE_CODE
            dflag = int(ending == 2)
            dreb = int(rng.choice(def5)) if dflag else gn.NONE_CODE
            rows.append({"period": period, "offense": offense, "ending": ending, "points": pts,
                         "n_oreb": n_oreb, "scorer": scorer, "assisted": assisted,
                         "assister": assister, "oreb0": oreb0, "oreb1": gn.NONE_CODE,
                         "oreb2": gn.NONE_CODE, "dreb_flag": dflag, "dreb": dreb,
                         "clock": clock, "duration": dur, "home5": five[0].copy(),
                         "away5": five[1].copy()})  # fmt: skip
            clock -= dur
            offense = 1 - offense
        rows[-1]["last_in_period"] = 1
    out = {}
    for k in rows[0]:
        if k in ("home5", "away5"):
            out[k] = np.stack([r[k] for r in rows]).astype(np.int8)
        elif k in ("clock", "duration"):
            out[k] = np.array([r[k] for r in rows], np.float32)
        else:
            out[k] = np.array([r[k] for r in rows]).astype(np.int8)
    out["last_in_period"] = np.array([r.get("last_in_period", 0) for r in rows], np.int8)
    return out


def synthetic_fold(n_games: int = 3, seed: int = 0) -> gn.FoldData:
    rng = np.random.default_rng(seed)
    games = [synthetic_steps(rng) for _ in range(n_games)]
    steps = {k: np.concatenate([g[k] for g in games]) for k in games[0]}
    n = np.array([len(g["period"]) for g in games])
    gdf = pd.DataFrame({"espn_game_id": [f"g{i}" for i in range(n_games)],
                        "split": ["fit"] + ["held"] * (n_games - 1),
                        "offset": np.r_[0, np.cumsum(n)[:-1]], "n_steps": n})  # fmt: skip
    for c in gn.TEAM_CTX:
        gdf[c] = rng.normal(size=n_games)
    D = len(gn.DESC)
    desc = rng.normal(size=(n_games, 2, N_SLOTS + 2, D)).astype(np.float32)
    valid = np.zeros((n_games, 2, N_SLOTS + 2), bool)
    valid[:, :, :N_SLOTS] = True
    avail = valid.astype(np.float32) * 0.8
    allowed = np.zeros((gn.N_END, gn.N_PTS), bool)
    allowed[0, 2:4] = allowed[1, 3:5] = allowed[2, 0] = allowed[3, 0] = True
    allowed[4, 0:4] = allowed[gn.END_PERIOD, 0] = True
    meta = {"allowed_pts": allowed.tolist(), "dreb_mode": [0, 0, 1, 0, 2, 0]}
    rosters = {"appeared": (desc, valid, valid.astype(np.float32)),
               "earlier": (desc, valid, avail)}  # fmt: skip
    return gn.FoldData(gdf, steps, rosters, pd.DataFrame(), meta,
                       gdf[gn.TEAM_CTX].to_numpy(np.float32))  # fmt: skip


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    fd = synthetic_fold()
    net = gn.make_model(fd, gn.Config(emb=16, hidden=24)).eval()
    return fd, net


CPU = torch.device("cpu")


def test_team_minutes_and_five_a_side(setup):
    fd, net = setup
    seen = []

    def trace(t, st, before):
        seen.append(t)
        assert (st.on.sum(-1) == 5).all(), "five a side after every step"
        assert not (st.on & ~st.avail).any(), "only available players on the floor"

    o = gn.play(net, fd, "appeared", np.array([1, 2]), 6, 42, CPU, trace=trace)
    assert seen
    per = o["period"]  # the period after the last one played
    length = 48.0 + 5.0 * (per - 5)
    team_min = o["sec"].sum(-1) / 60.0  # (sims, 2)
    assert np.allclose(team_min, 5 * length[:, None], atol=0.02)
    assert (o["steps"] < gn.MAX_STEPS).all()


def test_stats_accrue_only_on_the_floor(setup):
    fd, net = setup

    def trace(t, st, before):
        on_now = st.on  # the five who played the possession just simulated
        for k in ("pts", "reb", "ast", "fg3m"):
            inc = getattr(st, k) - before[k]
            assert (inc >= 0).all()
            assert not ((inc > 0) & ~on_now).any(), f"{k} credited off the floor"
        sec_inc = st.sec - before["sec"]
        assert not ((sec_inc > 0) & ~on_now).any(), "minutes only on the floor"

    gn.play(net, fd, "earlier", np.array([1, 2]), 5, 7, CPU,
            avail=gn.draw_availability(fd.rosters["earlier"][2][[1, 2]],
                                       fd.rosters["earlier"][1][[1, 2]], 5, [1]),
            trace=trace)  # fmt: skip


def test_sampling_repeats_with_the_same_seed(setup):
    fd, net = setup
    a = gn.play(net, fd, "appeared", np.array([1, 2]), 4, 42, CPU)
    b = gn.play(net, fd, "appeared", np.array([1, 2]), 4, 42, CPU)
    c = gn.play(net, fd, "appeared", np.array([1, 2]), 4, 43, CPU)
    for k in ("sec", "pts", "reb", "ast", "fg3m", "score", "period", "steps"):
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["pts"], c["pts"])
    av1 = gn.draw_availability(np.full((2, 2, 11), 0.5), np.ones((2, 2, 11), bool), 10, [4, 2])
    av2 = gn.draw_availability(np.full((2, 2, 11), 0.5), np.ones((2, 2, 11), bool), 10, [4, 2])
    assert np.array_equal(av1, av2) and (av1.sum(-1) >= 5).all()


def test_ingame_start_keeps_the_played_part(setup):
    fd, net = setup
    g = 1
    off, n = int(fd.games.offset[g]), int(fd.games.n_steps[g])
    real = {k: v[off : off + n] for k, v in fd.steps.items()}
    k = int((real["period"] <= 1).sum())  # the possessions of period 1
    # expected stats after period 1 from the real credits (teacher forcing)
    exp = {s: np.zeros((2, N_SLOTS + 2)) for s in ("pts", "reb", "ast", "fg3m")}
    score = np.zeros(2)
    sec = np.zeros((2, N_SLOTS + 2))
    for t in range(k):
        o = int(real["offense"][t])
        score[o] += real["points"][t]
        for s, key in ((0, "home5"), (1, "away5")):
            sec[s, real[key][t]] += real["duration"][t]
        if real["points"][t] > 0 and real["scorer"][t] >= 0:
            exp["pts"][o, real["scorer"][t]] += real["points"][t]
            if real["ending"][t] == gn.THREE:
                exp["fg3m"][o, real["scorer"][t]] += 1
        if real["assisted"][t] == 1 and real["assister"][t] >= 0 and real["ending"][t] in gn.MADE:
            exp["ast"][o, real["assister"][t]] += 1
        if real["n_oreb"][t] > 0 and real["oreb0"][t] >= 0:
            exp["reb"][o, real["oreb0"][t]] += 1
        if real["dreb_flag"][t] == 1 and real["dreb"][t] >= 0:
            exp["reb"][1 - o, real["dreb"][t]] += 1
    snaps = {}

    def trace(t, st, before):
        if t == k - 1:
            snaps[len(snaps)] = {"on": st.on.numpy().copy(), "score": st.score.numpy().copy(),
                                 "period": st.period.numpy().copy(),
                                 "clock": st.clock.numpy().copy(),
                                 **{s: getattr(st, s).numpy().copy() for s in exp},
                                 "sec": st.sec.numpy().copy()}  # fmt: skip

    for seed in (42, 99):
        o = gn.play(net, fd, "appeared", np.array([g]), 3, seed, CPU, minute=12, trace=trace)
        assert "snap" in o
    S = snaps[0]["pts"].shape[-1]
    for i in (0, 1):
        sn = snaps[i]
        for s in exp:
            assert np.allclose(sn[s], exp[s][None, :, :S]), s
        assert np.allclose(sn["score"], score[None])
        assert np.allclose(sn["sec"], sec[None, :, :S], atol=1e-3)
        last_five = np.zeros((2, S), bool)
        last_five[0, real["home5"][k - 1]] = last_five[1, real["away5"][k - 1]] = True
        assert (sn["on"] == last_five[None]).all()
        assert (sn["period"] == 2).all() and np.allclose(sn["clock"], 720.0)
    # the played part is the same whatever the seed; the snapshot the sampler keeps equals it
    assert np.array_equal(snaps[0]["pts"], snaps[1]["pts"])
    assert np.allclose(o["snap"]["pts"], exp["pts"][None, :, :S])


def test_pointer_and_set_draws_stay_in_their_masks():
    d = gn.Draw(CPU, 3)
    R, S = 400, 9
    cand = torch.rand(R, S, generator=torch.Generator().manual_seed(1)) < 0.6
    cand[:, :5] = True
    scores = torch.randn(R, S)
    n = torch.randint(0, 6, (R,), generator=torch.Generator().manual_seed(2))
    n = torch.minimum(n, cand.sum(-1))
    chosen = d.topn(scores, cand, n)
    assert (chosen.sum(-1) == n).all() and not (chosen & ~cand).any()
    logits = scores.masked_fill(~cand, gn.NEG)
    for _ in range(20):
        pick = d.cat(logits)
        assert cand[torch.arange(R), pick].all()
    # the Plackett-Luce set term is a log-probability: below zero, and 0 for the empty set
    lp = gn.set_logprob(scores, cand, chosen)
    assert (lp <= 1e-6).all()
    assert torch.allclose(lp[n == 0], torch.zeros(int((n == 0).sum())))


def test_set_logprob_is_the_probability_of_the_set():
    """The exact chance that Draw.topn returns the set: every order summed, by brute force."""
    torch.manual_seed(3)
    S = 7
    scores = torch.randn(S, dtype=torch.float64)
    cand = torch.tensor([True, True, False, True, True, True, True])
    w = torch.exp(scores)
    ids = [i for i in range(S) if cand[i]]
    for n in (1, 2, 3, 5):
        total = 0.0
        for subset in itertools.combinations(ids, n):
            p = 0.0
            for order in itertools.permutations(subset):
                left, q = float(w[cand].sum()), 1.0
                for i in order:
                    q *= float(w[i]) / left
                    left -= float(w[i])
                p += q
            chosen = torch.zeros(S, dtype=torch.bool)
            chosen[list(subset)] = True
            lp = gn.set_logprob(scores[None].float(), cand[None], chosen[None])
            assert float(lp.exp()) == pytest.approx(p, rel=2e-4)
            total += float(lp.exp())
        assert total == pytest.approx(1.0, rel=1e-3)  # the sets of one size share the chance
    # and the sampler draws sets at those rates
    d = gn.Draw(CPU, 11)
    R = 40000
    got = d.topn(scores.float().expand(R, S), cand.expand(R, S), torch.full((R,), 2))
    target = torch.zeros(S, dtype=torch.bool)
    target[[0, 3]] = True
    rate = float((got == target).all(-1).float().mean())
    assert rate == pytest.approx(float(gn.set_logprob(scores[None].float(), cand[None],
                                                      target[None]).exp()), abs=0.01)  # fmt: skip


def test_rank_is_recomputed_among_the_available():
    rng = np.random.default_rng(8)
    N, S, D = 5, 12, len(gn.DESC)
    desc = torch.from_numpy(rng.normal(size=(N, 2, S, D)).astype(np.float32))
    pm = torch.sort(torch.rand(N, 2, S, generator=torch.Generator().manual_seed(1)),
                    descending=True).values  # fmt: skip
    desc[..., gn.DESC.index("pred_minutes")] = pm  # slots in the stored rank's order
    desc[..., gn.DESC.index("rank")] = torch.arange(S).float()
    desc[..., gn.DESC.index("top5")] = (torch.arange(S) < 5).float()
    everyone = torch.ones(N, 2, S, dtype=torch.bool)
    assert torch.equal(gn.rank_among_available(desc, everyone), desc)  # an appeared roster
    avail = torch.rand(N, 2, S, generator=torch.Generator().manual_seed(2)) < 0.6
    out = gn.rank_among_available(desc, avail)
    rank, top5 = out[..., gn.DESC.index("rank")], out[..., gn.DESC.index("top5")]
    for i in range(N):
        for sd in (0, 1):
            a = avail[i, sd]
            k = int(a.sum())
            assert rank[i, sd][a].tolist() == list(range(k))  # by predicted minutes
            assert int(top5[i, sd][a].sum()) == min(5, k)
    other = [c for c in range(D) if gn.DESC[c] not in ("rank", "top5")]
    assert torch.equal(out[..., other], desc[..., other])


def test_end_of_period_is_not_drawn_with_more_than_a_possession_left(setup):
    """An end of period takes the rest of the clock; with more than DUR_MAX seconds left it is
    masked, whatever the weights say (here they say always)."""
    fd, net0 = setup
    net = copy.deepcopy(net0)
    with torch.no_grad():
        net.end_head.bias[gn.END_PERIOD] = 60.0
    o = gn.play(net, fd, "appeared", np.array([1, 2]), 3, 42, CPU)
    # a period cannot be shorter than 720 / DUR_MAX possessions; unmasked it would be one
    assert o["steps"].min() >= 4 * int(720 // gn.DUR_MAX)
    team_min = o["sec"].sum(-1) / 60.0
    assert np.allclose(team_min, 5 * (48.0 + 5.0 * (o["period"] - 5))[:, None], atol=0.02)


def test_credit_pointer_never_leaves_the_five(setup):
    fd, net = setup
    gi = np.array([1])
    desc, valid, avail, ctx, S = gn.roster_tensors(net, fd, "appeared", gi, CPU)
    st = gn.new_state(desc.repeat(64, 1, 1, 1), valid.repeat(64, 1, 1), avail.repeat(64, 1, 1),
                      ctx.repeat(64, 1), net.cfg.hidden)  # fmt: skip
    d = gn.Draw(CPU, 5)
    with torch.no_grad():
        for _ in range(30):
            before = {k: getattr(st, k).clone() for k in ("pts", "reb", "ast")}
            st, _ = net.step(st, None, draw=d)
            for k in before:
                inc = getattr(st, k) - before[k]
                assert not ((inc > 0) & ~st.on).any()


def test_teacher_loss_is_finite_and_trains(setup):
    fd, _ = setup
    torch.manual_seed(0)
    net = gn.make_model(fd, gn.Config(emb=16, hidden=24))
    loss, parts, n = gn.teacher_loss(net, fd, np.array([0, 1]), CPU)
    assert torch.isfinite(loss) and n == int(fd.games.n_steps[:2].sum())
    assert all(np.isfinite(v) and v >= 0 for v in parts.values())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def awkward_fold() -> gn.FoldData:
    """The synthetic fold with the real data's awkward steps put in: a period that ends on a
    made shot at the buzzer (no end-of-period possession), an assist credited to the scorer
    (outside the assister's mask), a credit to the team, and a points value outside the mask."""
    fd = synthetic_fold(n_games=3, seed=5)
    s = {k: v.copy() for k, v in fd.steps.items()}
    off0 = int(fd.games.offset[0])
    last = off0 + int(np.flatnonzero(s["last_in_period"][off0:])[0])  # end of period 1, game 0
    five = s["home5"][last] if s["offense"][last] == 0 else s["away5"][last]
    s["ending"][last], s["points"][last], s["scorer"][last] = 0, 2, five[0]
    s["assisted"][last], s["assister"][last], s["dreb_flag"][last] = 1, five[0], 0
    made = np.flatnonzero((s["ending"] == 1) & (np.arange(len(s["ending"])) > last))
    s["scorer"][made[0]] = gn.TEAM_CODE
    s["points"][made[1]] = 1  # a made three worth one point: outside the mask
    return gn.FoldData(fd.games, s, fd.rosters, fd.rows, fd.meta, fd.ctx)


def test_teacher_loss_equals_the_step_by_step_loss():
    """The all-steps-at-once loss the fit uses is the loss of the loop the sampler runs."""
    fd = awkward_fold()
    torch.manual_seed(1)
    net = gn.make_model(fd, gn.Config(emb=16, hidden=24))
    g = np.array([0, 1, 2])  # games of different lengths, so the batch is padded
    assert len(set(fd.games.n_steps[g])) > 1
    slow, parts_slow, n_slow = gn.teacher_loss_steps(net, fd, g, CPU)
    slow.backward()
    grad_slow = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    net.zero_grad()
    fast, parts_fast, n_fast = gn.teacher_loss(net, fd, g, CPU)
    fast.backward()
    grad_fast = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    assert n_slow == n_fast
    assert float(fast.detach()) == pytest.approx(float(slow.detach()), rel=1e-5)
    assert parts_fast.keys() == parts_slow.keys()
    for k in parts_slow:
        assert parts_fast[k] == pytest.approx(parts_slow[k], rel=1e-4, abs=1e-6), k
    assert len(grad_slow) == len(grad_fast)
    for a, b in zip(grad_slow, grad_fast, strict=True):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)
    # the two awkward targets were left out and counted, and the loss stayed a likelihood
    assert parts_fast[gn.SKIPPED] == 2
    assert float(fast.detach()) < 100


def write_fold(fd: gn.FoldData, work, fold: str = "main") -> None:
    d = work / fold
    d.mkdir(parents=True)
    fd.games.to_parquet(d / "games.parquet", index=False)
    np.savez(d / "steps.npz", **fd.steps)
    (d / "meta.json").write_text(json.dumps(fd.meta))
    desc, valid, _ = fd.rosters["appeared"]
    g, sd, sl = np.nonzero(valid)
    ros = pd.DataFrame({"g": g, "side": sd, "slot": sl})
    for i, c in enumerate(gn.DESC):
        ros[c] = desc[g, sd, sl, i]
    ros.to_parquet(d / "roster_appeared.parquet", index=False)
    ros.assign(avail=0.8).to_parquet(d / "roster_earlier.parquet", index=False)
    pd.DataFrame({"g": [0]}).to_parquet(d / "rows.parquet", index=False)


def test_a_resumed_fit_equals_an_uninterrupted_one(tmp_path):
    fd = synthetic_fold(n_games=6, seed=2)
    fd.games["split"] = ["fit", "fit", "fit", "fit", "stop", "held"]
    for name in ("a", "b"):
        write_fold(fd, tmp_path / name)
    whole = gn.fit(tmp_path / "a", "main", device_name="cpu", epochs=3, batch=2)
    # cut off by the wall-clock cap after its first epoch, then run again
    cut = gn.fit(tmp_path / "b", "main", device_name="cpu", epochs=3, batch=2, max_minutes=0.0)
    assert len(cut["history"]) == 1
    resumed = gn.fit(tmp_path / "b", "main", device_name="cpu", epochs=3, batch=2)
    assert [h["stop nll per possession"] for h in whole["history"]] == [
        h["stop nll per possession"] for h in resumed["history"]]  # fmt: skip
    ma = torch.load(tmp_path / "a/main/fit_s42/model.pt", weights_only=False)["model"]
    mb = torch.load(tmp_path / "b/main/fit_s42/model.pt", weights_only=False)["model"]
    assert all(torch.equal(ma[k], mb[k]) for k in ma)
    # a rerun of a finished fit trains nothing more
    again = gn.fit(tmp_path / "b", "main", device_name="cpu", epochs=3, batch=2)
    assert len(again["history"]) == 3
    assert not list((tmp_path / "b/main/fit_s42").glob("*.part"))


def test_save_safely_leaves_one_whole_file(tmp_path):
    dest = tmp_path / "x.npz"
    gn.save_safely(lambda f: np.savez_compressed(f, a=np.arange(5)), dest)
    gn.save_safely(lambda f: np.savez_compressed(f, a=np.arange(7)), dest)  # overwrite
    with np.load(dest) as z:
        assert z["a"].tolist() == list(range(7))
    assert [f.name for f in tmp_path.iterdir()] == ["x.npz"]


# --------------------------------------------------------------------------- leak rule


def _pg(rng, pids, dates, season):
    rows = []
    for d in dates:
        for p in pids:
            on = rng.uniform(0, 60, size=48)
            rows.append({"pid": p, "date": d, "season": season, "espn_game_id": f"x{d.day}",
                         **{f"m{m}": on[m] for m in range(48)}, "ot": 0.0,
                         "minutes": on.sum() / 60})  # fmt: skip
    return pd.DataFrame(rows).sort_values(["pid", "date"], kind="stable").reset_index(drop=True)


def test_no_feature_from_the_game_leaks_into_the_descriptors():
    from nbaprops import chainsubs as cs

    rng = np.random.default_rng(4)
    pids = ["a", "b", "c", "d", "e", "f"]
    dates = pd.to_datetime([f"2024-01-{d:02d}" for d in range(1, 11)])
    pg = _pg(rng, pids, dates, 2024)
    wf = pd.DataFrame([{"espn_game_id": f"x{d.day}", "pid": p, "date": d,
                        **{c: rng.uniform(1, 30) for c in gn.PRED}}
                       for d in dates for p in pids])  # fmt: skip
    shape = np.full((len(cs.BAND_EDGES) + 1, 48), 0.5)
    game_day = dates[5]
    members = pd.DataFrame({"espn_game_id": "x6", "side": [0, 0, 0, 1, 1, 1], "pid": pids,
                            "date": game_day, "season": 2024})  # fmt: skip
    full = gn.descriptors(members, wf, cs.History(pg), shape)
    # remove the game itself and every later game from the history, and every later
    # forecast; keep the game's own walk-forward rows (forecasts made before the tip)
    cut_pg = pg[pg.date < game_day].reset_index(drop=True)
    cut_wf = wf[wf.date <= game_day]
    cut = gn.descriptors(members, cut_wf, cs.History(cut_pg), shape)
    pd.testing.assert_frame_equal(full, cut)
    # changing the game's own stints changes nothing either
    pg2 = pg.copy()
    pg2.loc[pg2.date == game_day, [f"m{m}" for m in range(48)]] = 0.0
    pd.testing.assert_frame_equal(full, gn.descriptors(members, wf, cs.History(pg2), shape))
    # without his own row a player takes his latest EARLIER forecast, never a later one
    no_row = gn.descriptors(members, wf[~((wf.date == game_day) & (wf.pid == "a"))],
                            cs.History(pg), shape)  # fmt: skip
    prev = wf[(wf.pid == "a") & (wf.date == dates[4])].iloc[0]
    assert no_row.loc[no_row.pid == "a", "pred_pts"].iloc[0] == pytest.approx(prev.pred_pts)
    # the strict roster's descriptors never read the game's own rows (which exist only for
    # players who appeared): the same with them removed, and every forecast is the day before's
    strict = gn.descriptors(members, wf, cs.History(pg), shape, own_row=False)
    pd.testing.assert_frame_equal(
        strict, gn.descriptors(members, wf[wf.date < game_day], cs.History(pg), shape,
                               own_row=False))  # fmt: skip
    day_before = wf[wf.date == dates[4]].set_index("pid").pred_pts.reindex(pids).to_numpy()
    assert np.allclose(strict.pred_pts.to_numpy(), day_before)
    assert not np.allclose(strict.pred_pts.to_numpy(), full.pred_pts.to_numpy())


def test_team_inputs_use_earlier_games_only():
    rng = np.random.default_rng(5)
    dates = pd.to_datetime([f"2024-02-{d:02d}" for d in range(1, 9)])
    games = pd.DataFrame({"espn_game_id": [f"t{i}" for i in range(8)], "date": dates,
                          "season": 2024, "home_team": ["A", "B"] * 4,
                          "away_team": ["B", "A"] * 4})  # fmt: skip
    prev = pd.DataFrame(
        {
            "espn_game_id": ["p0", "p1"],
            "date": pd.to_datetime(["2023-02-01", "2023-02-02"]),
            "season": 2023,
            "home_team": ["A", "B"],
            "away_team": ["B", "A"],
        }
    )
    games = pd.concat([prev, games], ignore_index=True)
    poss = pd.DataFrame({"espn_game_id": np.repeat(games.espn_game_id, 50),
                         "offense_home": np.tile([True, False], 25 * len(games)),
                         "points": rng.integers(0, 4, 50 * len(games))})  # fmt: skip
    full = gn.team_context(poss, games).set_index("espn_game_id")
    target = "t4"
    keep = set(games.espn_game_id[games.date < games.date[games.espn_game_id == target].iloc[0]])
    changed = poss.copy()
    later = ~changed.espn_game_id.isin(keep)
    changed.loc[later, "points"] = 9  # the game itself and every later one
    after = gn.team_context(changed, games).set_index("espn_game_id")
    pd.testing.assert_series_equal(full.loc[target], after.loc[target])
    assert not full.loc["t5"].equals(after.loc["t5"])  # t5's inputs read t4, which changed


# ----------------------------------------------------------------- second review (2026-12-10)


def test_length_within_bins_follows_the_given_possessions():
    # whole seconds 14 and 15 in the bin 14 to 16: positions 0 and 0.5, never the even 0 to 1
    n = 4 * gn.DUR_WITHIN_MIN
    dur = np.r_[np.tile([14.0, 15.0], n // 2), np.full(n, 3.0), [21.3] * 3]
    ending = np.zeros(len(dur), int)
    clock = np.full(len(dur), 300.0)
    # an end of period and a possession cut by the clock are not counted
    dur = np.r_[dur, np.full(n, 15.9), np.full(n, 15.9)]
    ending = np.r_[ending, np.full(n, gn.END_PERIOD), np.zeros(n, int)]
    clock = np.r_[clock, np.full(n, 15.9), np.full(n, 15.9)]
    w = gn.length_within_bins(dur, ending, clock)
    assert w.shape == (gn.N_DUR, gn.DUR_WITHIN_K)
    assert set(np.unique(w[7]).round(3)) == {0.0, 0.5} and abs(w[7].mean() - 0.25) < 0.01
    assert np.allclose(w[1], 0.5)  # 3 seconds in the bin 2 to 4
    even = (np.arange(gn.DUR_WITHIN_K) + 0.5) / gn.DUR_WITHIN_K
    assert np.allclose(w[10], even)  # three possessions: too few, drawn evenly
    assert np.allclose(w[0], even)  # none


def test_length_draw_is_even_unless_asked(setup):
    fd, net0 = setup
    net = copy.deepcopy(net0)
    assert net.length_draw == "even" and net.dur_within is not None
    a = gn.play(net, fd, "appeared", np.array([1]), 6, 42, CPU)
    net.dur_within = None  # the table is not read by the default draw
    b = gn.play(net, fd, "appeared", np.array([1]), 6, 42, CPU)
    assert np.array_equal(a["sec"], b["sec"]) and np.array_equal(a["pts"], b["pts"])
    # "fit" with every bin's place at its lower edge: lengths are bin edges or the clock's cut
    net.dur_within = torch.zeros((gn.N_DUR, 4))
    net.length_draw = "fit"
    durs = []

    def trace(t, st, before):
        durs.append(st.prev_dur[~before["done"]].numpy().copy())

    c = gn.play(net, fd, "appeared", np.array([1]), 6, 42, CPU, trace=trace)
    d = np.concatenate(durs)
    edges = gn.DUR_EDGES[:-1]
    on_edge = np.isclose(d[:, None], edges[None, :], atol=1e-4).any(1)
    assert on_edge.mean() > 0.8 and not np.array_equal(a["sec"], c["sec"])
    # the rest are possessions cut by the clock or an end of period: the game is still whole
    assert np.allclose(c["sec"].sum(-1) / 60, 5 * (48 + 5 * (c["period"][:, None] - 5)), atol=1e-2)


def test_seen_by_reads_only_the_periods_played(setup):
    fd, _ = setup
    n = fd.games.n_steps.to_numpy()
    S = N_SLOTS + 2
    for minute in (12, 36):
        seen, score = gn.seen_by(fd.steps, n, minute, S)
        for g in range(len(n)):
            off = int(fd.games.offset[g])
            real = {k: v[off : off + n[g]] for k, v in fd.steps.items()}
            pre = real["period"] <= minute // 12
            for s, key in ((0, "home5"), (1, "away5")):
                exp = np.zeros(S, bool)
                exp[np.unique(real[key][pre])] = True
                assert np.array_equal(seen[g, s], exp)
                assert score[g, s] == real["points"][pre & (real["offense"] == s)].sum()
    # a change to the steps after the checkpoint changes nothing
    later = {k: v.copy() for k, v in fd.steps.items()}
    late = later["period"] > 1
    later["home5"][late] = np.arange(5, dtype=np.int8)
    later["points"][late] = 4
    a, sa = gn.seen_by(fd.steps, n, 12, S)
    b, sb = gn.seen_by(later, n, 12, S)
    assert np.array_equal(a, b) and np.array_equal(sa, sb)


def test_late_table_counts_by_cell_and_shrinks_to_the_rate_without_the_margin():
    # one cell (pre-game chance 0.5, earlier forecast 10 minutes): 300 close games where 30
    # appear later, 100 blowouts where 50 do
    base = np.full(400, 0.5)
    pm = np.full(400, 10.0)
    margin = np.r_[np.full(300, 3.0), np.full(100, -25.0)]
    y = np.r_[np.ones(30), np.zeros(270), np.ones(50), np.zeros(50)]
    t = gn.late_table(base, pm, margin, y)
    assert t.shape == (5, 4, 3)
    b, m, k = gn.late_cells([0.5, 0.5, 0.5], [10.0] * 3, [3.0, 12.0, -25.0])
    assert (b == 2).all() and (m == 1).all() and list(k) == [0, 1, 2]
    pooled = 80 / 400
    assert np.isclose(t[2, 1, 0], (30 + gn.FAIR_PRIOR * pooled) / (300 + gn.FAIR_PRIOR))
    assert np.isclose(t[2, 1, 2], (50 + gn.FAIR_PRIOR * pooled) / (100 + gn.FAIR_PRIOR))
    assert np.isclose(t[2, 1, 1], pooled)  # an empty cell takes the rate without the margin
    assert t[0, 0, 0] == 0.0  # no rows at all


def test_ingame_start_on_a_roster_known_at_the_checkpoint(setup):
    """The fair in-game roster: slots with gaps, the played part as on the appeared roster, a
    listed player who is not drawn plays nothing, five a side for the rest of the game."""
    fd0, net = setup
    S = N_SLOTS + 2
    n = fd0.games.n_steps.to_numpy()
    seen, _ = gn.seen_by(fd0.steps, n, 12, S)
    desc, valid, _ = fd0.rosters["appeared"]
    fvalid = seen.copy()
    fvalid[:, :, N_SLOTS + 1] = True  # a listed player off the appeared roster; slot 9 is a gap
    favail = np.where(seen, 1.0, 0.0).astype(np.float32)
    favail[:, :, N_SLOTS + 1] = 0.5
    fd = copy.copy(fd0)
    fd.rosters = {**fd0.rosters, "fair12": (desc, fvalid, favail)}
    gi = np.array([1, 2])
    sims = 8
    av = gn.draw_availability(favail[gi], fvalid[gi], sims, [1, 2])
    assert av[:, :, N_SLOTS + 1].any() and not av[:, :, N_SLOTS + 1].all()
    assert (av[:, :, :N_SLOTS] == np.repeat(seen[gi], sims, axis=0)[:, :, :N_SLOTS]).all()
    o = gn.play(net, fd, "fair12", gi, sims, 42, CPU, minute=12, avail=av)
    k = gn.play(net, fd, "appeared", gi, sims, 42, CPU, minute=12)
    assert o["sec"].shape[-1] == S
    Sa = k["sec"].shape[-1]
    for s in ("sec", "pts", "reb", "ast", "fg3m"):  # the played part is the real one on both
        assert np.allclose(o["snap"][s][:, :, :Sa], k["snap"][s])
        assert not o["snap"][s][:, :, Sa:].any()
    assert not (o["sec"] * ~o["avail"]).any()  # not listed or not drawn: no minutes
    assert not o["sec"][:, :, N_SLOTS].any()
    assert np.array_equal(o["avail"], av & np.repeat(fvalid[gi], sims, axis=0))
    rest = (o["sec"] - o["snap"]["sec"]).sum(-1) / 60
    assert np.allclose(rest, 5 * (36 + 5 * (o["period"][:, None] - 5)), atol=1e-2)
    extra = o["sec"][:, :, N_SLOTS + 1]
    assert (extra[av[:, :, N_SLOTS + 1]] >= 0).all() and not extra[~av[:, :, N_SLOTS + 1]].any()
