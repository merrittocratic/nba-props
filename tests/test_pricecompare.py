"""Price comparison: de-vig, main and modal lines, survival tables, the over rule with pushes,
shifts, blend, clustered errors and the season filter on read. Small synthetic data only."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group (scipy, via nbaprops)

from nbaprops import likelihoods as lk  # noqa: E402
from nbaprops import pricecompare as pc  # noqa: E402
from nbaprops import simulate as sim  # noqa: E402
from nbaprops.features import implied  # noqa: E402
from nbaprops.statmodel import STATS  # noqa: E402


def test_devig_even_prices_and_sums():
    io, iu = implied(pd.Series([-110.0, -150.0])), implied(pd.Series([-110.0, 120.0]))
    for f in (pc.devig_proportional, pc.devig_power):
        p = f(io, iu)
        assert p[0] == pytest.approx(0.5)
        assert 0.5 < p[1] < 1
    # power: io^k + iu^k = 1 exactly at the solution, and it shades the favourite less
    p_pow, p_prop = pc.devig_power(io, iu)[1], pc.devig_proportional(io, iu)[1]
    assert p_pow > p_prop
    k = np.log(p_pow) / np.log(io[1])
    assert io[1] ** k + iu[1] ** k == pytest.approx(1.0, abs=1e-9)


def test_main_line_nearest_even_and_modal_line():
    po = pd.DataFrame(
        {
            "book": ["a", "a", "a", "b", "c", "d"],
            "timing": "close",
            "espn_game_id": "g",
            "espn_player_id": "p",
            "market": "pts",
            "point": [19.5, 20.5, 21.5, 20.5, 21.5, 21.5],
            "fair": [0.60, 0.52, 0.45, 0.50, 0.48, 0.49],
            "fair_power": [0.6, 0.52, 0.45, 0.5, 0.48, 0.49],
            "vig": 0.05,
            "hours": 1.0,
            "snapshot_ts": pd.Timestamp("2025-01-01 23:00", tz="UTC"),
        }
    )
    main = pc.main_lines(po)
    assert main.set_index("book").point.to_dict() == {"a": 20.5, "b": 20.5, "c": 21.5, "d": 21.5}
    con = pc.consensus(main)
    # two books at 20.5, two at 21.5; median line 21.0 -> tie on distance -> lower line wins
    assert con[con.modal].point.tolist() == [20.5]
    assert con.set_index("point").n_books.to_dict() == {20.5: 2, 21.5: 2}
    assert con.set_index("point").fair[21.5] == pytest.approx(0.485)


def test_survival_equals_likelihoods_count():
    rng = np.random.default_rng(0)
    total = rng.integers(0, 12, size=(5, 300))
    s = pc.survival_from_totals(total, top=10)
    assert s.shape == (5, 12)
    assert np.allclose(s[:, 0], 1.0)
    for k in range(12):
        assert np.allclose(s[:, k], (total >= k).mean(axis=1))
    for line in (3.5, 7.5):
        got = pc.chance_from_survival(s, np.arange(5), np.full(5, line))
        assert np.allclose(got, lk.chance_from_draws(total, line, "over"))


def test_whole_line_is_over_given_no_push():
    total = np.array([[3, 4, 5, 5, 6, 7, 2, 5]])  # line 5: over 2, push 3, under 3
    s = pc.survival_from_totals(total, top=10)
    got = pc.chance_from_survival(s, np.array([0]), np.array([5.0]))
    assert got[0] == pytest.approx(2 / 5)
    half = pc.chance_from_survival(s, np.array([0]), np.array([4.5]))
    assert half[0] == pytest.approx(5 / 8)


def test_half_point_estimate_matches_statmodel_rule():
    total = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    s = pc.survival_from_totals(total, top=20)
    # cdf(4) = 0.5 exactly -> 4.5
    assert pc.half_point(s, np.array([0]))[0] == 4.5


def test_shift_recovers_a_moved_range():
    rng = np.random.default_rng(1)
    total = rng.poisson(20, size=(1, 20000))
    s = pc.survival_from_totals(total, top=60)
    idx, line = np.array([0]), np.array([20.5])
    # the book is our range moved up by 2 points: its chance at 20.5 is ours at 18.5
    p_book = pc.ours_at(s, idx, line - 2.0)
    t = pc.shift_to_match(s, idx, line, p_book)
    assert t[0] == pytest.approx(2.0, abs=1e-6)
    assert pc.ours_at(s, idx, line)[0] == pytest.approx(s[0, 21])


def test_noise_sigma_zero_when_book_already_worse_and_grows():
    rng = np.random.default_rng(2)
    n = 400
    total = rng.poisson(rng.uniform(5, 30, n)[:, None], size=(n, 400))
    s = pc.survival_from_totals(total, top=60)
    idx = np.arange(n)
    line = np.floor(np.median(total, axis=1)) + 0.5
    y = (rng.poisson(total.mean(axis=1)) > line).astype(float)
    p_book = pc.chance_from_survival(s, idx, line)
    t = pc.shift_to_match(s, idx, line, p_book)
    base = pc.noise_log_loss(s, idx, line, t, y, 0.0)
    assert base == pytest.approx(pc.log_loss(y, p_book), abs=1e-3)
    assert pc.equivalent_sigma(s, idx, line, t, y, base - 0.01) == 0.0
    sig = pc.equivalent_sigma(s, idx, line, t, y, base + 0.01)
    assert 0 < sig < pc.SIGMA_MAX
    assert pc.noise_log_loss(s, idx, line, t, y, sig) == pytest.approx(base + 0.01, abs=1e-4)


def test_blend_weight_recovered():
    rng = np.random.default_rng(3)
    n = 20000
    truth = rng.uniform(0.2, 0.8, n)
    y = (rng.uniform(size=n) < truth).astype(float)
    book = np.full(n, 0.5)
    w, _ = pc.fit_blend(y, truth, book)
    assert w >= 0.9
    w0, _ = pc.fit_blend(y, np.full(n, 0.5), truth)
    assert w0 <= 0.1
    assert pc.blend(np.array([0.7]), np.array([0.3]), 0.5)[0] == pytest.approx(0.5)


def test_clustered_se_and_scores():
    m, se = pc.clustered_mean_se(np.array([1.0, 1.0, -1.0, -1.0]), np.array(["a", "a", "b", "b"]))
    assert m == 0.0 and se == pytest.approx(np.sqrt(8) / 4)
    assert pc.log_loss([1, 0], [0.5, 0.5]) == pytest.approx(np.log(2))
    assert pc.brier([1, 0], [1.0, 0.0]) == 0.0
    assert np.isfinite(pc.log_loss([1], [0.0]))  # clipped


def test_bands_and_tiers():
    s = pd.Series(["pts", "pts", "fg3m", "pts+reb+ast"])
    line = pd.Series([9.5, 15.5, 0.5, 40.5])
    assert pc.band_of(s, line).tolist() == ["under 10", "15 to <20", "under 1", "35+"]
    assert list(pc.tier_of([3.0, 15.0, 27.9, 28.0])) == [
        "under 15",
        "15 to 28",
        "15 to 28",
        "28 and over",
    ]


def test_read_props_drops_later_seasons(tmp_path):
    ts = pd.to_datetime(
        ["2024-01-05 00:00", "2025-06-30 23:00", "2025-07-01 00:00", "2025-11-01 00:00"],
        utc=True,
    )
    n = len(ts)
    df = pd.DataFrame(
        {
            "source": pc.MAIN_SOURCE,
            "kind": "close",
            "snapshot_ts": ts - pd.Timedelta(hours=1),
            "commence_time": ts,
            "last_update": ts - pd.Timedelta(hours=1),
            "book": "fanduel",
            "market": "player_points",
            "point": 20.5,
            "over_price": -110.0,
            "under_price": -110.0,
            "espn_game_id": [str(i) for i in range(n)],
            "espn_player_id": "p",
            "player_key": "p",
            "player_status": "played",
            "actual": 22.0,
        }
    )
    for c in ("source", "kind", "book", "market", "player_status"):
        df[c] = df[c].astype("category")
    path = tmp_path / "po.parquet"
    df.to_parquet(path, index=False)
    got = pc.read_props(path)
    assert sorted(got.espn_game_id) == ["0", "1"]
    assert (got.commence_time < pc.END).all()
    assert got.market.tolist() == ["pts", "pts"] and set(got.timing) == {"close"}
    funnel: list = []
    late = got.assign(snapshot_ts=got.commence_time)  # a snapshot at tip is in-play
    assert len(pc.clean_props(late, pd.Series(dtype="datetime64[ns, UTC]"), funnel)) == 0


def test_survival_tables_repeat_and_match_likelihoods():
    rng = np.random.default_rng(4)
    n = 2000
    pm = rng.uniform(5, 34, n)
    d = pd.DataFrame({"fold": "walk", "season": 2023, "pred_minutes": pm})
    d["minutes"] = np.clip(np.rint(pm + rng.normal(0, 5, n)), 0, 48)
    for s, r in zip(STATS, [18, 8, 5, 2.5], strict=True):
        d[f"pred_rate36_{s}"] = r
        d[s] = rng.poisson(r * d.minutes / 36)
    params = sim.fit_params(d)
    held = d.head(25)
    rate = held[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    pmh = held.pred_minutes.to_numpy(float)
    a = pc.survival_tables(params, pmh, rate, 200, "B")
    b = pc.survival_tables(params, pmh, rate, 200, "B")
    for s in pc.SERIES:
        assert np.array_equal(a[s], b[s])
    ref = lk.chance_over(params, pmh, rate, "pts+reb", 24.5, n_draws=200, version="B")
    got = pc.chance_from_survival(a["pts+reb"], np.arange(25), np.full(25, 24.5))
    assert np.allclose(got, ref)


def _wf(rows):
    cols = ["espn_game_id", "espn_player_id", "team", "opponent", "tip_utc"]
    wf = pd.DataFrame(rows, columns=cols)
    wf["tip_utc"] = pd.to_datetime(wf.tip_utc, utc=True)
    return {"ahead": {"validation": (wf.iloc[:0], wf)}}


def test_prev_games_flags_team_and_opponent():
    # A played the night before (tip 01-01 00:00, over at 03:00); B last played 12-29; C 12-28.
    frames = _wf(
        [
            ("g0", "a1", "A", "X", "2025-01-01 00:00"),
            ("g0", "x1", "X", "A", "2025-01-01 00:00"),
            ("gb", "b1", "B", "X", "2024-12-29 00:00"),
            ("gc", "c1", "C", "X", "2024-12-28 00:00"),
            ("g1", "a1", "A", "B", "2025-01-02 00:00"),
            ("g1", "b1", "B", "A", "2025-01-02 00:00"),
            ("g2", "b1", "B", "C", "2025-01-04 00:00"),
            ("g2", "c1", "C", "B", "2025-01-04 00:00"),
        ]
    )
    snap = pd.to_datetime(
        ["2025-01-01 02:00", "2025-01-01 02:00", "2025-01-01 04:00", "2025-01-03 00:00"], utc=True
    )
    rows = pd.DataFrame(
        {
            "espn_game_id": ["g1", "g1", "g1", "g2"],
            "espn_player_id": ["a1", "b1", "b1", "c1"],
            "snapshot_ts": snap,
        }
    )
    got = pc.prev_games(rows, frames)
    # a1: his own team's game is still on at 02:00. b1: only the opponent's is.
    assert got.prev_game_open_team.tolist() == [True, False, False, False]
    assert got.prev_game_open_opp.tolist() == [False, True, False, False]
    assert got.prev_game_open.tolist() == [True, True, False, False]
    # g1: A played 24 hours before the tip. g2: both teams' previous games are 48+ hours back.
    assert got.both_rested.tolist() == [False, False, False, True]


def test_bet_returns_prices_and_push():
    bt = pd.DataFrame(
        {
            "actual": [25.0, 25.0, 20.0, 22.0],
            "point": [20.5, 20.5, 20.5, 22.0],
            "over_price": [-120.0, 150.0, -110.0, -110.0],
            "under_price": [100.0, -180.0, 130.0, -110.0],
        }
    )
    r_over, r_under = pc.bet_returns(bt)
    assert r_over == pytest.approx([100 / 120, 1.5, -1.0, 0.0])
    assert r_under == pytest.approx([-1.0, -1.0, 1.3, 0.0])
    # implied chances of the same prices: -120 -> 120/220, +150 -> 100/250
    assert implied(bt.over_price)[:2] == pytest.approx([120 / 220, 0.4])


def test_returns_table_both_folds_and_blind_baseline():
    n = 8
    rows = pd.DataFrame(
        {
            "fold": ["validation"] * 4 + ["dev"] * 4,
            "timing": "open",
            "espn_game_id": ["g1", "g1", "g2", "g2"] * 2,
            "game_date": ["2025-01-01"] * 4 + ["2024-01-01"] * 4,
            "market": "pts",
            "book": "fanduel",
            "hours": 20.0,
            "both_rested": True,
            "prev_game_open": False,
            "point": 20.5,
            "actual": [25.0, 18.0, 25.0, 18.0] * 2,
            "over_price": -110.0,
            "under_price": -110.0,
            "vig": 0.0476,
            "fair": 0.5,
            "ahead_B": [0.65, 0.35, 0.35, 0.52] * 2,  # over wins, under wins, under loses, no bet
            "tipoff_B": 0.5,
        }
    )
    assert len(rows) == n
    tab = pc.returns_table(rows)
    assert set(tab.fold) == {"validation", "dev"}
    r = tab[(tab.fold == "validation") & (tab.model == "ahead") & (tab.gap_at_least == 0.10)]
    r = r.iloc[0]
    win = 100 / 110
    assert r.bets == 3 and r.share_over_side == pytest.approx(1 / 3)
    assert r.mean_return == pytest.approx((win + win - 1) / 3)
    # blind: overs win 2 of 4, unders win 2 of 4 -> both (2 * win - 2) / 4
    assert r.same_sides_blind == pytest.approx((2 * win - 2) / 4)
    assert r.minus_same_sides_blind == pytest.approx(r.mean_return - r.same_sides_blind)
    assert np.isfinite(r.se) and np.isfinite(r.se_by_date)
    split = pc.returns_split_table(rows)
    side = split[(split.fold == "validation") & (split.dim == "side")].set_index("group")
    assert side.bets.to_dict() == {"over": 1, "under": 2}
    assert side.mean_return["under"] == pytest.approx((win - 1) / 2)


def test_void_table_counts_rows_without_a_played_game():
    ts = pd.Timestamp("2025-01-05 00:00", tz="UTC")
    po = pd.DataFrame(
        {
            "line_type": "main",
            "timing": "open",
            "book": ["a", "a", "b", "a", "a"],
            "espn_game_id": "g",
            "player_key": ["p", "p", "p", "q", "r"],
            "espn_player_id": ["1", "1", "1", "2", None],
            "market": "pts",
            "point": [20.5, 22.5, 20.5, 10.5, 8.5],
            "over_price": [-110.0, 150.0, -115.0, -110.0, -110.0],
            "under_price": [-110.0, -190.0, -105.0, -110.0, -110.0],
            "player_status": ["played", "played", "played", "dnp", "absent"],
            "commence_time": ts,
        }
    )
    tab = pc.void_table(po).set_index("player_status")
    # book a's 22.5 rung is not its main line; p has one player-game-market from two books
    assert tab.book_lines.to_dict() == {"absent": 1, "dnp": 1, "played": 2}
    assert tab.player_game_markets.to_dict() == {"absent": 1, "dnp": 1, "played": 1}
    assert tab.matched_share["absent"] == 0.0 and (tab.fold == "validation").all()
    assert tab.share_of_player_game_markets.sum() == pytest.approx(1.0)
