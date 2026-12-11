"""Off-market lines: gaps, the 3-book rule, both translations, the side rule, moves, the best
posted line, clustered errors and an exact repeat. Small synthetic data only."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group (scipy, via nbaprops)

from scipy import special  # noqa: E402

from nbaprops import offmarket as om  # noqa: E402
from nbaprops import pricecompare as pc  # noqa: E402


def _books(rows):
    """rows: (prop id, book, line, fair)."""
    df = pd.DataFrame(rows, columns=["pid", "book", "point", "fair"])
    return df.assign(
        timing="close",
        espn_game_id="g" + df.pid,
        espn_player_id="p",
        market="pts",
        fair_power=df.fair,
        vig=0.05,
        hours=1.0,
        snapshot_ts=pd.Timestamp("2025-01-01", tz="UTC"),
    ).drop(columns="pid")


def test_gap_classes():
    gaps = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -3.0])
    assert list(om.abs_class(gaps)) == ["0", "0.5", "0.5", "1.0", "1.0", "1.5+", "1.5+"]
    assert list(om.signed_class(gaps)) == ["0", "+0.5", "-0.5", "+1.0", "-1.0", "+1.5+", "-1.5+"]


def test_modal_gap_and_three_book_rule():
    books = _books(
        [
            ("a", "b1", 20.5, 0.50), ("a", "b2", 20.5, 0.52), ("a", "b3", 20.5, 0.48),
            ("a", "b4", 21.5, 0.47),
            ("b", "b1", 10.5, 0.50), ("b", "b2", 11.5, 0.45),
        ]
    )  # fmt: skip
    _, modal = om.modal_table(books)
    b = om.attach_gaps(books, modal)
    a = b[b.espn_game_id == "ga"].set_index("book")
    assert (a.modal_line == 20.5).all()
    assert a.loc["b4", "gap"] == 1.0 and a.loc["b1", "gap"] == 0.0
    assert a.con_raw.iloc[0] == pytest.approx(0.50)  # median at the modal line only
    assert a.n_total.iloc[0] == 4 and a.qualifies.all()
    assert a.loc["b4", "signed_class"] == "+1.0"
    two = b[b.espn_game_id == "gb"]
    assert not two.qualifies.any()  # two books: lost
    assert (two.modal_line == 10.5).all()  # tie in count: nearest the median line, then lower


def test_translate_empirical_and_slopes():
    p = np.array([0.5, 0.5, 0.4])
    out = om.translate_empirical(p, np.array([-0.2, -0.2, -0.2]), np.array([0.0, 1.0, -0.5]))
    assert out[0] == pytest.approx(0.5)
    assert special.logit(out[1]) == pytest.approx(-0.4)  # two half points up, lower chance
    assert special.logit(out[2]) - special.logit(0.4) == pytest.approx(0.2)
    rng = np.random.default_rng(42)
    h = rng.choice([-2.0, -1.0, 1.0, 2.0], size=200)
    df = pd.DataFrame({"market": "pts", "band": np.where(np.arange(200) < 190, "15 to <20",
                       "25+"), "h": h, "delta": -0.2 * h})  # fmt: skip
    df.loc[190:, "delta"] = -0.5 * df.loc[190:, "h"]
    sl = om.fit_slopes(df, "test")
    cell = sl.set_index("band")
    assert cell.loc["15 to <20", "slope_used"] == pytest.approx(-0.2)
    assert cell.loc["25+", "slope"] == pytest.approx(-0.5)
    assert cell.loc["25+", "slope_used"] == pytest.approx(cell.loc["all", "slope"])  # 10 < 50
    got = om.slope_lookup(sl, ["pts", "pts"], ["15 to <20", "not a band"])
    assert got[0] == pytest.approx(-0.2) and got[1] == pytest.approx(cell.loc["all", "slope"])


def test_translate_shape_reads_consensus_back():
    rng = np.random.default_rng(42)
    totals = rng.poisson([[18.0], [25.0], [7.0]], size=(3, 4000))
    surv = pc.survival_from_totals(totals, 100)
    idx = np.arange(3)
    modal = np.array([18.5, 24.5, 6.5])
    p_con = np.array([0.55, 0.45, 0.50])
    at_modal, t = om.translate_shape(surv, idx, modal, p_con, modal)
    np.testing.assert_allclose(at_modal, p_con, atol=1e-9)
    lower, _ = om.translate_shape(surv, idx, modal, p_con, modal - 1.0)
    higher, _ = om.translate_shape(surv, idx, modal, p_con, modal + 1.0)
    assert (lower > p_con).all() and (higher < p_con).all()
    # with no shift needed (p_con is our own chance at the modal line) t is about 0
    own = pc.ours_at(surv, idx, modal)
    _, t0 = om.translate_shape(surv, idx, modal, own, modal)
    np.testing.assert_allclose(t0, 0.0, atol=1e-6)


def test_side_rule():
    np.testing.assert_array_equal(om.side_rule([-1.0, 1.0, -2.0, 0.5]), [True, False, True, False])


def test_clustered_se_by_day():
    r = np.array([1.0, 1.0, -1.0, -1.0, 0.5, 0.5])
    day = np.array(["d1", "d1", "d2", "d2", "d3", "d3"])
    game = np.array(["g1", "g2", "g3", "g4", "g5", "g6"])
    c = om._ret_cells(r, np.ones(6, bool), day, game)
    m = r.mean()
    s = pd.Series(r - m).groupby(day).sum().to_numpy()
    assert c["mean_return"] == pytest.approx(m)
    assert c["se_by_day"] == pytest.approx(np.sqrt((s**2).sum()) / 6)
    assert c["se_by_day"] > c["se_by_game"]  # same-day results move together here


def test_move_category():
    gap1 = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 2.0, 1.0, 1.0])
    line1 = np.array([21.5, 21.5, 21.5, 21.5, 19.5, 22.5, 21.5, 21.5])
    modal1 = np.full(8, 20.5)
    line2 = np.array([20.5, 21.5, 22.5, 21.5, 20.5, 21.5, np.nan, 21.5])
    modal2 = np.array([20.5, 21.5, 22.5, 20.5, 20.5, 20.5, np.nan, 20.5])
    ok2 = np.array([True, True, True, True, True, True, False, False])
    present = ~np.isnan(line2)
    got = om.move_category(gap1, line1, modal1, line2, modal2, ok2, present)
    assert list(got) == [
        "closed: book moved to modal", "closed: consensus moved to book", "closed: both moved",
        "still off: same size", "closed: book moved to modal", "still off: narrower",
        "book has no line later", "under 3 books later",
    ]  # fmt: skip


def _q():
    rows = [  # book, line, over price, under price
        ("b1", 20.5, -110, -110), ("b2", 20.5, -105, -115), ("b3", 20.5, -115, -105),
        ("b4", 19.5, -130, 100), ("b5", 21.5, 105, -135),
    ]  # fmt: skip
    q = pd.DataFrame(rows, columns=["book", "point", "over_price", "under_price"])
    return q.assign(
        fold="validation", timing="open", espn_game_id="g", espn_player_id="p", market="pts",
        modal_line=20.5, gap=q.point - 20.5, actual=21.0, push=False, game_date="2025-01-01",
        ahead_B=[0.5, 0.5, 0.5, 0.58, 0.42], ours_modal=0.5, con_raw=0.5,
        con_shape=[0.5, 0.5, 0.5, 0.57, 0.43], con_emp=[0.5, 0.5, 0.5, 0.56, 0.44],
        fair=[0.5, 0.49, 0.51, 0.55, 0.46], vig=0.05,
    )  # fmt: skip


def test_best_lines():
    bl = om.best_lines(_q()).set_index("side")
    assert bl.loc["over", "best_line"] == 19.5 and bl.loc["over", "best_book"] == "b4"
    assert bl.loc["under", "best_line"] == 21.5 and bl.loc["under", "best_book"] == "b5"
    assert bl.loc["over", "line_gain"] == 1.0 and bl.loc["under", "line_gain"] == 1.0
    assert bl.loc["over", "ours_best"] == pytest.approx(0.58)
    assert bl.loc["under", "ours_best"] == pytest.approx(0.58)  # 1 - 0.42
    # modal line: best over price is b2's -105; actual 21 > 20.5 so the over won there
    assert bl.loc["over", "modal_prof_best"] == pytest.approx(100 / 105)
    assert bl.loc["over", "modal_ret_best"] == pytest.approx(100 / 105)
    assert bl.loc["under", "best_ret"] == pytest.approx(100 / 135)  # 21 < 21.5: under won


def test_exact_repeat():
    q = _q()
    a, b = om.best_lines(q), om.best_lines(q.copy())
    pd.testing.assert_frame_equal(a, b)
    off = q[q.gap != 0].assign(abs_class=om.abs_class(q.gap[q.gap != 0]))
    r1, r2 = om.returns_table(off), om.returns_table(off.copy())
    pd.testing.assert_frame_equal(r1, r2)
    cons = r1[(r1.rule == "consensus side") & (r1.dim == "all")].iloc[0]
    # consensus side: over at b4 (line below modal, won at -130), under at b5 (above, won)
    assert cons.mean_return == pytest.approx((100 / 130 + 100 / 135) / 2)
