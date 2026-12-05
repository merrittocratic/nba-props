"""Possession sequences: leak, padding mask, so far + rest = final, a player who never returns.

Hand-made small tables, no data files, except the last test: real 2024-25 games cut after
step k (skipped when data/tidy_long is absent)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")

from nbaprops import possseq as ps  # noqa: E402

PLAYERS = ["A", "B", "E", "C", "D", "F"]
HOME = {"A": True, "B": True, "E": True, "C": False, "D": False, "F": False}
ENDS = ["made_two", "miss_def_rebound", "turnover", "made_three", "free_throws"]


def players_table():
    return pd.DataFrame({"espn_player_id": PLAYERS, "home": [HOME[p] for p in PLAYERS]})


def stints_table():
    rows = [
        (0, 0.0, 100.0, ["A", "B"], ["C", "D"]),
        (1, 100.0, 200.0, ["A", "E"], ["C", "D"]),
        (2, 200.0, 300.0, ["B", "E"], ["C", "F"]),
        (3, 300.0, 400.0, ["B", "E"], ["D", "F"]),
    ]
    return pd.DataFrame(rows, columns=["stint", "start_seconds", "end_seconds", "home_players",
                                       "away_players"])  # fmt: skip


def poss_table(n=12):
    rows = []
    for i in range(n):
        rows.append(
            {"possession": i + 1, "period": 1, "start_seconds": 30.0 * i,
             "end_seconds": 30.0 * (i + 1), "offense_home": i % 2 == 0,
             "start_stint": min(int(30 * i // 100), 3), "ending": ENDS[i % 5]}
        )  # fmt: skip
    return pd.DataFrame(rows)


def events_table(n=12, flip=False):
    rows = []
    for i in range(n):
        gs = 30.0 * (i + 1) - 1.0
        shooter = ["A", "B", "E"][i % 3] if i % 2 == 0 else ["C", "D", "F"][i % 3]
        if flip:
            shooter = {"A": "E", "B": "A", "E": "B", "C": "F", "D": "C", "F": "D"}[shooter]
        side = HOME[shooter]
        rows.append((i + 1, shooter, side, "shot_attempt", 0, gs))
        if i % 5 != 1:
            rows.append((i + 1, shooter, side, "shot_make", 2 + (i % 2), gs))
        if i % 3 == 0:
            rows.append((i + 1, shooter, side, "ft_make", 1, gs))
        if i % 4 == 2:
            rows.append((i + 1, None, side, "dreb", 0, gs))
        if i % 2 == 1:
            rows.append((i + 1, shooter, side, "dreb", 0, gs + 0.5))
    return pd.DataFrame(rows, columns=["possession", "espn_player_id", "home", "kind", "points",
                                       "game_seconds"])  # fmt: skip


def build(poss=None, ev=None, st=None):
    return ps.build_game(
        poss_table() if poss is None else poss,
        events_table() if ev is None else ev,
        stints_table() if st is None else st,
        players_table(),
    )


def alter_after(res, k):
    """Everything after step k changed: possessions (some added, some removed), their endings,
    times, events and lineups of every stint that starts at or after t_k."""
    t_k = res["t"][k]
    poss = poss_table(10 + k % 3)  # a different length
    late = poss.possession > k + 1
    poss.loc[late, "ending"] = "turnover"
    poss.loc[late, "offense_home"] = ~poss.loc[late, "offense_home"]
    poss.loc[late, "end_seconds"] += 7.0
    poss.loc[late, "start_seconds"] += 3.0
    poss.loc[late, "start_stint"] = 3
    ev = events_table(10 + k % 3, flip=True)
    keep_early = events_table()
    keep_early = keep_early[keep_early.possession <= k + 1]
    ev = pd.concat([keep_early, ev[ev.possession > k + 1]], ignore_index=True)
    ev.loc[ev.possession > k + 1, "game_seconds"] += 7.0
    st = stints_table()
    straddle = (st.start_seconds < t_k) & (st.end_seconds >= t_k)
    later = st.start_seconds >= t_k
    st.loc[straddle, "end_seconds"] += 25.0
    st.loc[later, "start_seconds"] += 25.0
    st.loc[later, "end_seconds"] += 31.0
    st.loc[later, "home_players"] = pd.Series(
        [["A", "B"]] * int(later.sum()), index=st.index[later]
    )
    st.loc[later, "away_players"] = pd.Series(
        [["C", "F"]] * int(later.sum()), index=st.index[later]
    )
    return poss, ev, st


@pytest.mark.parametrize("k", [2, 5, 8])
def test_inputs_up_to_k_do_not_depend_on_later_possessions(k):
    base = build()
    poss, ev, st = alter_after(base, k)
    alt = build(poss, ev, st)
    assert np.array_equal(base["x"][: k + 1], alt["x"][: k + 1])  # bit-identical
    assert np.array_equal(base["so_far"][: k + 1], alt["so_far"][: k + 1])
    assert np.array_equal(base["t"][: k + 1], alt["t"][: k + 1])
    assert not np.array_equal(base["x"][k + 1 :, :, :], alt["x"][k + 1 : base["x"].shape[0], :, :])
    # the targets at step k DO see the later game
    assert not np.allclose(base["rest"][k], alt["rest"][k])


def test_so_far_plus_rest_is_final():
    res = build()
    total = res["so_far"] + res["rest"]
    final = np.broadcast_to(res["final"], total.shape)
    assert np.array_equal(total[:, :, 1:], final[:, :, 1:])  # counts: exact
    assert np.allclose(total[:, :, 0], final[:, :, 0], rtol=0, atol=1e-12)  # minutes: float sum
    # the stored inputs carry the same so-far counts
    for j, name in enumerate(["pts", "reb", "ast", "fg3m"], start=1):
        assert np.array_equal(res["x"][:, :, ps.COL[f"tot_{name}"]], res["so_far"][:, :, j])
    assert np.allclose(res["x"][:, :, ps.COL["floor_min"]], res["so_far"][:, :, 0])
    # the last step has used every event: nothing of the counts is left
    assert np.array_equal(res["rest"][-1, :, 1:], np.zeros((6, 4)))


def test_player_who_never_returns_has_no_rest_minutes():
    res = build()
    a = PLAYERS.index("A")  # on in stints 0 and 1 only, off the floor from t = 200
    t = res["t"]
    after = np.nonzero(t >= 200.0)[0]
    assert len(after) > 0
    assert np.all(res["rest"][after, a, 0] == 0.0)
    assert np.all(res["x"][after, a, ps.COL["on_floor_now"]] == 0.0)
    assert res["rest"][0, a, 0] == pytest.approx(200.0 / 60.0 - t[0] / 60.0)
    # his off-floor stretch grows from 200 s
    assert res["x"][after[-1], a, ps.COL["off_stretch_min"]] == pytest.approx(
        (t[after[-1]] - 200.0) / 60.0, abs=1e-4
    )


def test_event_in_a_later_possession_changes_only_later_steps():
    base = build()
    ev = events_table()
    ev = pd.concat([ev, pd.DataFrame([(9, "D", False, "shot_make", 3, 269.0)], columns=ev.columns)])
    alt = build(ev=ev)
    assert np.array_equal(base["x"][:8], alt["x"][:8])
    assert not np.array_equal(base["x"][8], alt["x"][8])


def test_checkpoint_rule():
    t = np.array([300.0, 700.0, 715.0, 720.0, 725.0, 1400.0])
    period = np.array([1, 1, 1, 1, 2, 2])
    ck = ps.checkpoint_steps(t, period)
    # 6 min = 360 s: step 0; 12 min = 720 s, period 1 only: step 3; 18 min: all <= 1080: step 4
    assert ck[0] == 0 and ck[1] == 3 and ck[2] == 4
    assert ck[3] == 5 and ck[-1] == 5  # 24 minutes and later read the last step


def test_collate_mask_true_exactly_on_real_steps():
    n = ps.N_IN
    lens = [3, 5, 2]
    xs = [np.ones((m, n), np.float16) * (i + 1) for i, m in enumerate(lens)]
    ys = [np.full((m, 5), i + 1.0, np.float32) for i, m in enumerate(lens)]
    out = ps.collate(xs, ys, np.zeros((3, len(ps.STATIC_COLUMNS))))
    assert out["x"].shape == (3, 5, n) and out["y"].shape == (3, 5, 5)
    expected = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=bool)
    assert np.array_equal(out["mask"], expected)
    assert np.array_equal(out["lengths"], lens)
    assert np.all(out["x"][~out["mask"]] == 0.0) and np.all(out["y"][~out["mask"]] == 0.0)
    assert np.all(out["x"][out["mask"]] != 0.0)


def test_padded_steps_do_not_change_the_loss():
    torch.manual_seed(0)
    lens = [3, 5, 2]
    ys = [np.random.default_rng(i).random((m, 5)).astype(np.float32) for i, m in enumerate(lens)]
    xs = [np.zeros((m, ps.N_IN), np.float16) for m in lens]
    out = ps.collate(xs, ys, np.zeros((3, 8)))
    y, mask = torch.tensor(out["y"]), torch.tensor(out["mask"])
    pred = torch.randn(3, 5, 5, 19, requires_grad=True)
    loss = ps.masked_pinball(pred, y, mask)
    # the same loss from each real step alone
    pieces = [pred[i, : lens[i]].unsqueeze(0) for i in range(3)]
    yp = [y[i, : lens[i]].unsqueeze(0) for i in range(3)]
    flat = torch.cat([p.reshape(-1, 5, 19) for p in pieces])
    yf = torch.cat([v.reshape(-1, 5) for v in yp])
    ref = ps.masked_pinball(flat, yf, torch.ones(len(flat), dtype=torch.bool))
    assert torch.allclose(loss, ref)
    # padded predictions (even NaN) and padded targets have no effect, values or gradients
    pred2 = pred.detach().clone()
    pred2[~mask] = float("nan")
    y2 = y.clone()
    y2[~mask] = 99.0
    pred2.requires_grad_(True)
    loss2 = ps.masked_pinball(pred2, y2, mask)
    assert torch.allclose(loss, loss2)
    loss.backward()
    loss2.backward()
    assert torch.all(pred.grad[~mask] == 0) and torch.all(pred2.grad[~mask] == 0)
    assert torch.allclose(pred.grad[mask], pred2.grad[mask])


# ---------------------------------------------------------------------------------------
# Clock steps: a step at a clock mark that holds the game as it stands at that clock

CLOCK = [1.75]  # 105 s: inside possession 4 (90 s to 120 s), stint 1 (100 s to 200 s)


def events_with_early_one():
    ev = events_table()
    early = pd.DataFrame([(4, "C", False, "shot_attempt", 0, 100.0),
                          (4, "C", False, "shot_make", 2, 100.0)], columns=ev.columns)  # fmt: skip
    return pd.concat([ev, early], ignore_index=True)


def test_clock_step_holds_the_game_at_the_clock_and_nothing_is_counted_twice():
    ev = events_with_early_one()
    plain = build(ev=ev)
    res = ps.build_game(poss_table(), ev, stints_table(), players_table(), CLOCK)
    k = int(res["clk"][0])
    assert k == 3 and res["is_clock"].sum() == 1 and res["x"].shape[0] == plain["x"].shape[0] + 1
    c = PLAYERS.index("C")
    col = ps.COL
    x = res["x"]
    assert res["t"][k] == 105.0 and x[k, c, col["t_min"]] == pytest.approx(1.75)
    assert x[k, c, col["is_clock"]] == 1.0 and x[k - 1, c, col["is_clock"]] == 0.0
    assert not x[k, :, col["end_made_two"] : col["end_made_two"] + len(ps.ENDINGS)].any()
    # the made shot at 100 s is in the clock step, the rest of possession 4 in its own step
    assert x[k, c, col["tot_pts"]] == plain["x"][2, c, col["tot_pts"]] + 2
    assert x[k, c, col["did_shot_make"]] == 1.0
    assert (
        x[k, c, col["did_shot_make"]] + x[k + 1, c, col["did_shot_make"]]
        == (plain["x"][3, c, col["did_shot_make"]])
    )
    assert x[k, c, col["length"]] == 15.0 and x[k + 1, c, col["length"]] == 15.0
    # the lineup at the clock: stint 1 has E on for B
    assert x[k, PLAYERS.index("E"), col["on_floor_now"]] == 1.0
    assert x[k, PLAYERS.index("B"), col["on_floor_now"]] == 0.0
    assert x[k, c, col["floor_min"]] == pytest.approx(105.0 / 60.0)
    # possession steps keep their running state; a clock step is no possession
    rest = [i for i in range(x.shape[0]) if i != k]
    for name in ["tot_pts", "tot_reb", "floor_min", "margin", "team_poss", "t_min"]:
        assert np.array_equal(x[rest][:, :, col[name]], plain["x"][:, :, col[name]]), name
    assert np.array_equal(res["final"], plain["final"])
    total = res["so_far"] + res["rest"]
    assert np.allclose(total, np.broadcast_to(res["final"], total.shape), atol=1e-12)


def test_clock_step_ignores_everything_after_the_clock():
    ev = events_with_early_one()
    base = ps.build_game(poss_table(), ev, stints_table(), players_table(), CLOCK)
    k = int(base["clk"][0])
    poss = poss_table(11)
    late = poss.possession >= 4  # the possession in progress at the clock, and all after it
    poss.loc[late, "ending"] = "turnover"
    poss.loc[late, "end_seconds"] += 9.0
    poss.loc[poss.possession > 4, "start_seconds"] += 9.0
    poss.loc[poss.possession > 4, "offense_home"] = ~poss.loc[poss.possession > 4, "offense_home"]
    ev2 = events_table(11, flip=True)
    keep = ev[(ev.possession < 4) | ((ev.possession == 4) & (ev.game_seconds <= 105.0))]
    ev2 = pd.concat([keep, ev2[ev2.possession >= 4].assign(game_seconds=lambda d: d.game_seconds
                                                           + 9.0)], ignore_index=True)  # fmt: skip
    st = stints_table()
    st.loc[st.start_seconds >= 105.0, ["start_seconds", "end_seconds"]] += 20.0
    st.loc[st.stint == 1, "end_seconds"] += 20.0
    alt = ps.build_game(poss, ev2, st, players_table(), CLOCK)
    assert int(alt["clk"][0]) == k
    assert np.array_equal(base["x"][: k + 1], alt["x"][: k + 1])  # bit-identical
    assert np.array_equal(base["so_far"][: k + 1], alt["so_far"][: k + 1])
    assert not np.array_equal(base["x"][k + 1], alt["x"][k + 1])


def test_clock_mark_at_a_period_end_takes_no_play_of_the_next_period():
    poss = poss_table(4)
    poss["start_seconds"] = [0.0, 400.0, 720.0, 730.0]
    poss["end_seconds"] = [400.0, 720.0, 730.0, 760.0]
    poss["period"] = [1, 1, 2, 2]
    poss["start_stint"] = 0
    ev = pd.DataFrame(
        [(2, "A", True, "shot_make", 2, 720.0), (3, "C", False, "foul_committed", 0, 720.0)],
        columns=["possession", "espn_player_id", "home", "kind", "points", "game_seconds"],
    )
    st = pd.DataFrame([(0, 0.0, 760.0, ["A", "B"], ["C", "D"])],
                      columns=["stint", "start_seconds", "end_seconds", "home_players",
                               "away_players"])  # fmt: skip
    res = ps.build_game(poss, ev, st, players_table(), [12])
    k = int(res["clk"][0])
    assert k == 2  # after the two possessions of period 1
    assert res["x"][k, PLAYERS.index("A"), ps.COL["tot_pts"]] == 2.0
    assert res["x"][k, PLAYERS.index("C"), ps.COL["tot_pf"]] == 0.0  # period 2, not yet
    assert res["x"][k, 0, ps.COL["length"]] == 0.0 and res["x"][k, 0, ps.COL["period"]] == 1.0


# ---------------------------------------------------------------------------------------
# The same leak test on real games (skipped when the data files are not on this machine)

TIDY = Path(__file__).resolve().parents[1] / "data" / "tidy_long"
REAL_FILES = ["possessions.parquet", "possession_events.parquet", "stints.parquet",
              "box_scores.parquet", "games.parquet", "walkforward_ahead.parquet"]  # fmt: skip
N_REAL_GAMES = 20
CUT_SHARES = [0.05, 0.25, 0.5, 0.75, 0.95]


def cut_stints_at(st: pd.DataFrame, t_k: float) -> pd.DataFrame:
    """The stints as they stand at t_k: nothing that starts later, and no end after t_k."""
    st = st[st.start_seconds <= t_k].copy()
    st["end_seconds"] = np.minimum(st.end_seconds, t_k)
    return st


def test_real_games_cut_after_step_k_give_the_same_inputs():
    if not all((TIDY / f).exists() for f in REAL_FILES):
        pytest.skip("data/tidy_long is not on this machine")
    d = ps.read_season(TIDY, 2025)
    ids = sorted(set(d["poss"].espn_game_id))
    pick = [ids[i] for i in np.linspace(0, len(ids) - 1, N_REAL_GAMES).astype(int)]
    n_checked = 0
    for g in pick:
        poss = d["poss"][d["poss"].espn_game_id == g].sort_values("possession")
        ev = d["ev"][d["ev"].espn_game_id == g]
        st = d["stints"][d["stints"].espn_game_id == g]
        players = d["box"][d["box"].espn_game_id == g][["espn_player_id", "home"]]
        full = ps.build_game(poss, ev, st, players)
        nos = poss.possession.to_numpy()
        assert np.all(np.diff(full["t"]) >= 0)  # step times never go back
        assert full["rest"].min() >= -1e-9  # nothing negative is left to come
        for share in CUT_SHARES:
            k = int(share * (len(nos) - 1))
            t_k = full["t"][k]
            cut = ps.build_game(
                poss[poss.possession <= nos[k]],
                ev[ev.possession <= nos[k]],
                cut_stints_at(st, t_k),
                players,
            )
            assert cut["x"].shape[0] == k + 1
            assert np.array_equal(full["x"][: k + 1], cut["x"]), (g, k)  # bit-identical
            assert np.array_equal(full["t"][: k + 1], cut["t"]), (g, k)
            assert np.array_equal(full["so_far"][: k + 1], cut["so_far"]), (g, k)
            # and the cut game has nothing left of the counts at its last step
            assert np.array_equal(cut["rest"][-1, :, 1:], np.zeros_like(cut["rest"][-1, :, 1:]))
            n_checked += 1
    assert n_checked == N_REAL_GAMES * len(CUT_SHARES)


def test_real_games_cut_at_a_clock_step_give_the_same_inputs():
    """With clock steps on: the game as it stands at a clock mark (possessions ended by then,
    the one in progress with its end and ending unknown, plays up to the clock, stints cut at
    the clock) gives the same inputs up to and including the clock step; and a cut after a
    possession step does too."""
    if not all((TIDY / f).exists() for f in REAL_FILES):
        pytest.skip("data/tidy_long is not on this machine")
    d = ps.read_season(TIDY, 2025)
    ids = sorted(set(d["poss"].espn_game_id))
    pick = [ids[i] for i in np.linspace(0, len(ids) - 1, N_REAL_GAMES).astype(int)]
    marks = ps.CLOCK_MINUTES
    n_clock, n_poss = 0, 0
    for g in pick:
        poss = d["poss"][d["poss"].espn_game_id == g].sort_values("possession")
        ev = d["ev"][d["ev"].espn_game_id == g]
        st = d["stints"][d["stints"].espn_game_id == g]
        players = d["box"][d["box"].espn_game_id == g][["espn_player_id", "home"]]
        full = ps.build_game(poss, ev, st, players, marks)
        nos = poss.possession.to_numpy()
        assert np.all(np.diff(full["t"]) >= 0) and full["rest"].min() >= -1e-9
        assert full["is_clock"].sum() == len(marks)
        per_of = dict(zip(poss.possession, poss.period, strict=True))
        step_poss = np.full(len(full["t"]), -1)
        step_poss[~full["is_clock"]] = nos
        for mi in [0, 3, 6, 9, 11, 13, 14]:  # minutes 3, 12, 21, 30, 36, 42, 45
            k, cut = int(full["clk"][mi]), marks[mi] * 60.0
            pmax = int(np.ceil(cut / 720.0))
            done = step_poss[:k][step_poss[:k] >= 0]
            last = done.max() if len(done) else -1
            later = poss[poss.possession > last]
            ev_later = ev[(ev.possession > last) & (ev.game_seconds <= cut)
                          & (ev.possession.map(per_of) <= pmax)]  # fmt: skip
            nxt = later.iloc[:1]
            going = nxt[(nxt.start_seconds < cut) & (nxt.period <= pmax)].copy()
            going["end_seconds"] = cut + 5.0  # not known yet
            going["ending"] = "turnover"  # not known yet
            assert set(ev_later.possession) <= set(going.possession), (g, marks[mi])
            cutg = ps.build_game(
                pd.concat([poss[poss.possession <= last], going]),
                pd.concat([ev[ev.possession <= last], ev_later]),
                cut_stints_at(st, cut),
                players,
                marks,
            )
            assert int(cutg["clk"][mi]) == k, (g, marks[mi])
            assert np.array_equal(full["x"][: k + 1], cutg["x"][: k + 1]), (g, marks[mi])
            assert np.array_equal(full["so_far"][: k + 1], cutg["so_far"][: k + 1]), (g, marks[mi])
            n_clock += 1
        for share in CUT_SHARES:
            i = int(share * (len(nos) - 1))
            k = int(np.nonzero(step_poss == nos[i])[0][0])
            cutg = ps.build_game(
                poss[poss.possession <= nos[i]],
                ev[ev.possession <= nos[i]],
                cut_stints_at(st, full["t"][k]),
                players,
                marks,
            )
            assert np.array_equal(full["x"][: k + 1], cutg["x"][: k + 1]), (g, k)
            assert np.array_equal(full["so_far"][: k + 1], cutg["so_far"][: k + 1]), (g, k)
            n_poss += 1
    assert n_clock == N_REAL_GAMES * 7 and n_poss == N_REAL_GAMES * len(CUT_SHARES)
