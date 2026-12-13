"""nbaprops.injhist: parsing the NBA injury report tables, names, the time cut, the
after-2025-06-30 guard and the counted model's exact repeat. Base dependencies only, except
the tests that skip themselves without scikit-learn or pdfplumber."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nbaprops import injhist as ih

H = ih.HEADER


def test_rows_carry_block_values_down_and_across_pages():
    p1 = [
        H,
        ["12/22/2020", "07:00 (ET)", "GSW@BKN", "Brooklyn Nets", "Claxton, Nicolas", "Out",
         "Injury/Illness - Right Knee; Tendinopathy"],
        [None, None, None, "Golden State Warriors", "Green, Draymond", "Out", "Rest"],
        [None, None, None, None, "Smailagic, Alen", "Questionable", "G League - Two-Way"],
    ]  # fmt: skip
    p2 = [
        H,
        ["", "", "", "", "Wiseman, James", "Probable", "Injury/Illness - Left Wrist; Sprain"],
        [None, "10:00 (ET)", "LAC@LAL", "LA Clippers", "", "", "NOT YET SUBMITTED"],
    ]
    df, n = ih.rows_from_tables([p1, p2])
    assert n["rows"] == 5 and n["unparsed"] == 0 and n["bad status"] == 0
    assert list(df.team) == ["Brooklyn Nets", "Golden State Warriors", "Golden State Warriors",
                             "Golden State Warriors", "LA Clippers"]  # fmt: skip
    assert (df.game_date == "12/22/2020").all()
    assert df.matchup.iloc[3] == "GSW@BKN" and df.matchup.iloc[4] == "LAC@LAL"
    assert df.status.iloc[4] == "Not Yet Submitted" and df.player_name.iloc[4] == ""


def test_wrapped_reason_inside_a_cell_and_across_a_page_break():
    p1 = [
        H,
        ["12/22/2020", "07:00 (ET)", "WAS@PHI", "Washington Wizards", "Hachimura, Rui", "Out",
         "Injury/Illness - Bilateral Eye; Bi-lateral epidemic\nkeratoconjunctivitis"],
        [None, None, None, None, "Bryant, Thomas", "Out", "Injury/Illness - Left Knee; Torn"],
    ]  # fmt: skip
    p2 = [H, ["", "", "", "", "", "", "ACL"],
          [None, None, None, None, "Beal, Bradley", "Probable", "Rest"]]  # fmt: skip
    df, n = ih.rows_from_tables([p1, p2])
    assert df.reason.iloc[0].endswith("epidemic keratoconjunctivitis")
    assert df.reason.iloc[1] == "Injury/Illness - Left Knee; Torn ACL"
    assert n["continued (top of page)"] == 1 and n["rows"] == 3
    # a piece at the foot of a page belongs to the next page's first row
    q1 = [H, ["12/23/2020", "07:00 (ET)", "MIA@ORL", "Miami Heat", "Vincent, Gabe", "Out",
              "Rest"], [None, None, None, None, "", "", "Injury/Illness - Right"]]  # fmt: skip
    q2 = [H, ["", "", "", "", "Butler, Jimmy", "Out", "Ankle; Sprain"]]
    df, n = ih.rows_from_tables([q1, q2])
    assert df.reason.iloc[1] == "Injury/Illness - Right Ankle; Sprain"
    assert n["continued (foot of page)"] == 1
    # a stray piece in the middle of a page is counted, not glued on
    r1 = [H, ["12/23/2020", "07:00 (ET)", "MIA@ORL", "Miami Heat", "Vincent, Gabe", "Out",
              "Rest"], [None, None, None, None, "", "", "stray"],
          [None, None, None, None, "Herro, Tyler", "Out", "Rest"]]  # fmt: skip
    df, n = ih.rows_from_tables([r1])
    assert n["unparsed"] == 1 and list(df.reason) == ["Rest", "Rest"]


def test_report_time_and_stamps():
    ts = ih.report_time("Injury Report: 12/22/20 05:30 PM\nGame Date", pd.Timestamp(0))
    assert ts == pd.Timestamp("2020-12-22 17:30").tz_localize(ih.ET)
    fb = pd.Timestamp("2024-01-01 17:00").tz_localize(ih.ET)
    assert ih.report_time("no title", fb) == fb
    assert ih.stamp(date(2024, 12, 1), 17) == "2024-12-01_05PM"
    assert ih.stamp(date(2024, 12, 1), 11) == "2024-12-01_11AM"
    assert ih.stamp(date(2024, 12, 1), 12) == "2024-12-01_12PM"
    assert ih.parse_stamp("2024-12-01_05PM").hour == 17
    assert ih.parse_stamp("2025-12-01_05_15PM").minute == 15


def test_names():
    assert ih.report_key("Porter Jr., Kevin") == "kevinporter"
    assert ih.report_key("Ennis III, James") == "jamesennis"
    assert ih.report_key("Jokic\u0301, Nikola") == "nikolajokic"
    assert ih.report_key("Doncic\u030c, Luka") == "lukadoncic"
    assert ih.report_key("Gilgeous-Alexander, Shai") == "shaigilgeousalexander"
    assert ih.report_key("Warren, T.J.") == "tjwarren"
    assert ih.first_last("Nene") == "Nene"
    # the 2023-24 layout: no spaces, suffix glued to the family name
    assert ih.report_key("WilliamsJr.,Vince") == "vincewilliams"
    assert ih.report_key("BuieIII,Boo") == "boobuie"
    assert ih.report_key("JonesGarcia,David") == ih.name_key("David Jones Garcia")
    assert ih.report_key("Morii,Tom") == "tommorii"  # lower-case ending is not a suffix
    assert ih.last_name_key("MartinJr.,Kenyon") == "martin"
    assert ih.reason_category("G League - Two-Way") == "g league or two-way"
    assert ih.reason_category("Rest") == "rest"
    assert ih.reason_category("Injury/Illness - Left Knee; Sprain") == "injury or illness"
    assert ih.reason_category("League Suspension") == "suspension"
    assert ih.reason_category("Personal Reasons") == "personal"
    assert ih.reason_category("Not With Team") == "other"


def test_match_names_by_team_then_season_then_fuzzy():
    pool = pd.DataFrame({
        "season": [2025, 2025, 2025, 2024],
        "team": ["Miami Heat", "Miami Heat", "Boston Celtics", "Utah Jazz"],
        "key": ["jimmybutler", "tylerherro", "jaylenbrown", "laurimarkkanen"],
        "pid": ["1", "2", "3", "4"], "n": [10, 10, 10, 10]})  # fmt: skip
    pool = pd.concat(
        [
            pool,
            pd.DataFrame(
                {
                    "season": [2025],
                    "team": ["Miami Heat"],
                    "key": ["kjmartin"],
                    "pid": ["5"],
                    "n": [3],
                }
            ),
        ]
    )
    rep = pd.DataFrame({
        "season": [2025, 2025, 2025, 2025, 2025],
        "team": ["Miami Heat", "Miami Heat", "Miami Heat", "Miami Heat", "Miami Heat"],
        "player_name": ["Butler III, Jimmy", "Brown, Jaylen", "Markkanen, Lauri",
                        "Heroo, Tyler", "Nobody, Some"]})  # fmt: skip
    rep = pd.concat(
        [
            rep,
            pd.DataFrame(
                {"season": [2025], "team": ["Miami Heat"], "player_name": ["Martin Jr., Kenyon"]}
            ),
        ]
    )
    m = ih.match_names(rep, pool)
    assert list(m.pid[:4]) == ["1", "3", "4", "2"] and pd.isna(m.pid.iloc[4])
    assert m.pid.iloc[5] == "5"
    assert list(m.match_how) == ["team", "season", "any season", "fuzzy", "unmatched",
                                 "last name on team"]  # fmt: skip


def _index(times):
    ts = pd.DatetimeIndex([pd.Timestamp(t).tz_localize(ih.ET) for t in times])
    return pd.DataFrame({"stamp": [f"s{i}" for i in range(len(times))], "report_ts_et": ts,
                         "report_ts_utc": ts.tz_convert("UTC")})  # fmt: skip


def test_time_cut_never_uses_a_later_report():
    game = pd.Series(pd.to_datetime(["2024-12-02", "2024-12-02", "2024-12-03"]))
    cut = pd.Series([ih.lead_cut(d) for d in game])
    assert cut.iloc[0] == pd.Timestamp("2024-12-01 17:30").tz_localize(ih.ET)
    ix = _index(["2024-12-01 17:30", "2024-12-01 18:30", "2024-12-02 13:00",
                 "2024-12-02 17:31"])  # fmt: skip
    got = ih.choose_reports(ix, cut, same_day=game - pd.Timedelta(days=1))
    assert list(got) == ["s0", "s0", "s2"]  # 17:31 is after the cut, never chosen
    # only reports after the cut: nothing
    got = ih.choose_reports(_index(["2024-12-01 17:31", "2024-12-01 18:30"]), cut[:1])
    assert list(got) == [""]
    # same_day: a report from two days before is "no report that day"
    got = ih.choose_reports(_index(["2024-11-30 17:30"]), cut[:1],
                            same_day=game[:1] - pd.Timedelta(days=1))  # fmt: skip
    assert list(got) == [""]
    # the report times used are all at or before their cuts, in random draws
    rng = np.random.default_rng(42)
    times = pd.Timestamp("2024-11-01") + pd.to_timedelta(rng.integers(0, 40 * 24 * 60, 300),
                                                         unit="m")  # fmt: skip
    ix = _index(sorted(times))
    days = pd.Series(pd.to_datetime("2024-11-03") + pd.to_timedelta(np.arange(30), unit="D"))
    cuts = pd.Series([ih.lead_cut(d) for d in days])
    got = ih.choose_reports(ix, cuts)
    t = ix.set_index("stamp").report_ts_et
    for s, c in zip(got, cuts, strict=True):
        assert s == "" or t[s] <= c


def test_report_state():
    rep = pd.DataFrame({
        "report_stamp": ["a"] * 4,
        "game_date": pd.to_datetime(["2024-12-02"] * 4),
        "team": ["Miami Heat", "Miami Heat", "Utah Jazz", "Boston Celtics"],
        "pid": ["1", "2", None, "9"],
        "status": ["Out", "Questionable", "Not Yet Submitted", "Out"],
        "reason_cat": ["rest", "injury or illness", "", "injury or illness"]})  # fmt: skip
    rows = pd.DataFrame({
        "game_date": pd.to_datetime(["2024-12-02"] * 5 + ["2024-12-03"]),
        "team": ["Miami Heat", "Miami Heat", "Miami Heat", "Utah Jazz", "Miami Heat",
                 "Miami Heat"],
        "pid": ["1", "2", "3", "4", "9", "1"]})  # fmt: skip
    s = ih.report_state(rows, rep, np.array(["a", "a", "a", "a", "a", "a"]), "lead_")
    assert list(s.lead_state) == ["Out", "Questionable", "not listed", "not yet submitted",
                                  "not listed", "no report"]  # fmt: skip
    assert list(s.lead_reason[:2]) == ["rest", "injury or illness"]
    assert list(s.lead_other_team) == [False, False, False, False, True, False]
    s = ih.report_state(rows, rep, np.array([""] * 6), "lead_")
    assert (s.lead_state == "no report").all()


def test_listing_history():
    days = list(pd.to_datetime(["2024-12-01", "2024-12-02", "2024-12-04", "2024-12-05"]))
    listing = pd.DataFrame(
        {
            "day": pd.to_datetime(
                ["2024-12-01", "2024-12-02", "2024-12-04", "2024-12-05", "2024-12-04"]
            ),
            "pid": ["1", "1", "1", "1", "2"],
            "status": ["Out", "Out", "Out", "Available", "Questionable"],
        }
    )
    rows = pd.DataFrame({"game_date": pd.to_datetime(["2024-12-05", "2024-12-06",
                                                      "2024-12-05", "2024-12-05"]),
                         "pid": ["1", "1", "2", "3"]})  # fmt: skip
    h = ih.listing_history(rows, days, listing)
    assert list(h.days_listed) == [3, 0, 1, 0]  # the day with no report is skipped
    assert list(h.prev_status) == ["Out", "Out", "not listed", "not listed"]


def test_guard_after_2025_06_30():
    assert ih.guard("2025-06-30") == date(2025, 6, 30)
    with pytest.raises(ih.AfterTestCutoff):
        ih.guard("2025-07-01")
    with pytest.raises(ih.AfterTestCutoff):
        ih.plan(pd.DataFrame({"season": [2026], "day": [date(2025, 10, 22)]}))
    f = ih.Fetcher.__new__(ih.Fetcher)  # no directory, no request: the guard comes first
    f.requests = 0
    with pytest.raises(ih.AfterTestCutoff):
        f.fetch("2025-07-01_05PM")
    assert f.requests == 0
    with pytest.raises(ih.AfterTestCutoff):
        ih.guard_frame(pd.DataFrame({"d": pd.to_datetime(["2025-01-01", "2026-01-01"])}), "d")


def test_counted_model_repeats_exactly_and_shrinks():
    rng = np.random.default_rng(42)
    n = 5000
    state = rng.choice(np.array(ih.STATES, object), n)
    cur = rng.uniform(0, 1, n)
    y = rng.uniform(0, 1, n) < cur
    t1 = ih.counted_fit(state, cur, y)
    t2 = ih.counted_fit(state.copy(), cur.copy(), y.copy())
    pd.testing.assert_frame_equal(t1, t2)
    p1 = ih.counted_apply(t1, state, cur)
    p2 = ih.counted_apply(t2, state, cur)
    assert np.array_equal(p1, p2)
    row = t1.iloc[0]
    assert row.rate == pytest.approx((row.a + ih.PRIOR_CELL * row.mean_cur)
                                     / (row.n + ih.PRIOR_CELL))  # fmt: skip
    # an unseen cell keeps the counted chance
    p = ih.counted_apply(t1[t1.state != "Out"], np.array(["Out"]), np.array([0.37]))
    assert p[0] == pytest.approx(0.37)


def test_trees_repeat_exactly():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(42)
    n = 3000
    df = pd.DataFrame({c: rng.uniform(0, 1, n) for c in ih.HIST_NUM})
    df["last_box"] = rng.choice(["played", "dnp coach", "not in box"], n)
    df["lead_state"] = rng.choice(list(ih.STATES), n)
    df["lead_reason"] = rng.choice(list(ih.REASONS), n)
    df["prev_status"] = rng.choice(list(ih.PREV), n)
    df["days_listed"] = rng.integers(0, 5, n)
    df["lead_other_team"] = False
    df["lead_team_rows"] = True
    df["appeared"] = rng.uniform(0, 1, n) < df.cur
    a = ih.trees_fit_predict(df[:2000], df[2000:], "lead")
    b = ih.trees_fit_predict(df[:2000], df[2000:], "lead")
    assert np.array_equal(a, b)
    h = ih.trees_fit_predict(df[:2000], df[2000:], None)
    assert h.shape == (1000,)


def test_parse_a_real_report_if_present():
    pytest.importorskip("pdfplumber")
    f = Path("data/injury_reports_nba/Injury-Report_2020-12-22_05PM.pdf")
    if not f.exists():
        pytest.skip("raw reports are not in git")
    df, n = ih.parse_pdf(f)
    assert n["unparsed"] == 0 and n["bad status"] == 0 and n["pages"] == 3
    assert df.report_ts_et.iloc[0] == pd.Timestamp("2020-12-22 17:30").tz_localize(ih.ET)
    hach = df[df.player_name == "Hachimura, Rui"].iloc[0]
    assert hach.reason.endswith("keratoconjunctivitis") and hach.status == "Out"
    assert (df.status == "Not Yet Submitted").sum() == 7


def test_near_tip_report_is_per_game_and_30_minutes_before_its_tip():
    noon = pd.Timestamp("2024-12-25 12:00").tz_localize(ih.ET)
    assert ih.near_hours(2025, noon) == [11]  # the 11 AM stamp, printed 11:30
    seven = pd.Timestamp("2024-12-25 19:00").tz_localize(ih.ET)
    assert ih.near_hours(2025, seven)[0] == 18
    assert ih.near_hours(2021, seven) == [17, 13]  # 2020-21: 1, 5 and 8 PM stamps only
    assert ih.near_hours(2025, pd.Timestamp("2024-12-25 00:30").tz_localize(ih.ET)) == []
    days = pd.DataFrame({"season": [2025, 2025], "day": [date(2024, 12, 25)] * 2,
                         "tip_et": [noon, seven]})  # fmt: skip
    near = [c for k, _, c in ih.plan(days) if k == "near"]
    assert near[0][0] == "2024-12-25_11AM"
    assert all(not s.startswith("2024-12-25_05PM") for s in near[0])  # noon never reads 5 PM
    assert near[1][0] == "2024-12-25_06PM"
    # choosing: printed 11:30 is usable for a noon tip, 11:45 and 17:30 are not
    ix = _index(["2024-12-24 17:30", "2024-12-25 11:30", "2024-12-25 11:45",
                 "2024-12-25 17:30", "2024-12-25 18:30"])  # fmt: skip
    tips = pd.Series([noon, seven, noon + pd.Timedelta(minutes=10)])
    got = ih.choose_reports(ix, tips - ih.NEAR_GAP)
    assert list(got) == ["s1", "s4", "s1"]
    t = ix.set_index("stamp").report_ts_et
    for s, tip in zip(got, tips, strict=True):
        assert t[s] <= tip - pd.Timedelta(minutes=30)


def test_rows_from_words_layout_without_spaces():
    def w(x, top, text):
        return {"x0": x, "top": top, "text": text}

    head = [w(23, 100, "GameDate"), w(119, 100, "GameTime"), w(200, 100, "Matchup"),
            w(264, 100, "Team"), w(425, 100, "PlayerName"), w(585, 100, "CurrentStatus"),
            w(666, 100, "Reason")]  # fmt: skip
    page1 = head + [
        w(667, 121, "Injury/Illness-RightAchillesTendon;"),  # wrapped above the row
        w(24, 128, "12/01/2024"), w(120, 128, "03:30(ET)"), w(201, 128, "IND@MEM"),
        w(265, 128, "IndianaPacers"), w(426, 128, "Jackson,Isaiah"), w(586, 128, "Out"),
        w(667, 135, "Tear"),  # and below it
        w(426, 157, "Nesmith,Aaron"), w(586, 157, "Out"), w(667, 157, "Rest"),
        w(265, 180, "MemphisGrizzlies"), w(667, 180, "NOTYETSUBMITTED"),
        w(426, 202, "Edey,Zach"), w(586, 202, "Out"), w(667, 202, "Injury/Illness-Left"),
    ]  # fmt: skip
    page2 = [w(667, 60, "Ankle;Sprain"),  # the rest of Edey's reason, top of the next page
             w(426, 90, "Wells,Jaylen"), w(586, 90, "Probable"), w(667, 90, "Rest")]  # fmt: skip
    r1, head_pos = ih.rows_from_words(page1)
    r2, _ = ih.rows_from_words(page2, head_pos)  # later pages print no header
    df, n = ih.rows_from_tables([r1, r2])
    df = ih.tidy_report_rows(df)
    assert list(df.player_name) == ["Jackson,Isaiah", "Nesmith,Aaron", "", "Edey,Zach",
                                    "Wells,Jaylen"]  # fmt: skip
    assert df.reason.iloc[0] == "Injury/Illness-RightAchillesTendon; Tear"
    assert df.status.iloc[2] == "Not Yet Submitted" and df.team.iloc[2] == "Memphis Grizzlies"
    assert df.team.iloc[0] == "Indiana Pacers" and df.team.iloc[4] == "Memphis Grizzlies"
    assert df.reason.iloc[3] == "Injury/Illness-Left Ankle;Sprain"
    assert n["continued (top of page)"] == 1
    assert list(df.reason_cat[:2]) == ["injury or illness", "rest"]


def test_six_hour_plan_reads_the_latest_stamp_six_hours_before_tip():
    seven_thirty = pd.Timestamp("2024-12-25 19:30").tz_localize(ih.ET)
    assert ih.six_hours(seven_thirty) == [13, 12, 11]  # the 1 PM stamp, printed 1:30
    noon = pd.Timestamp("2024-12-25 12:00").tz_localize(ih.ET)
    assert ih.six_hours(noon) == [5, 4, 3]
    assert ih.six_hours(pd.Timestamp("2024-12-25 06:00").tz_localize(ih.ET)) == []
    days = pd.DataFrame({"season": [2025, 2025, 2024], "day": [date(2024, 12, 25)] * 2
                         + [date(2023, 12, 25)], "tip_et": [seven_thirty, seven_thirty,
                         pd.Timestamp("2023-12-25 19:30").tz_localize(ih.ET)]})  # fmt: skip
    jobs = ih.plan_six(days, 2025)
    assert jobs == [("six", date(2024, 12, 25),
                     ["2024-12-25_01PM", "2024-12-25_12PM", "2024-12-25_11AM"])]  # fmt: skip
    for _kind, day, cands in jobs:
        for s in cands:  # never a report printed inside 6 hours of the tip
            assert ih.parse_stamp(s) + ih.PRINT_LAG <= seven_thirty - ih.SIX_GAP
            assert ih.parse_stamp(s).date() == day


def test_eve_plan_asks_for_the_latest_stamp_of_the_day_before_once_per_day():
    tip = pd.Timestamp("2024-12-25 19:30").tz_localize(ih.ET)
    days = pd.DataFrame({"season": [2025, 2025, 2021], "day": [date(2024, 12, 25)] * 2
                         + [date(2020, 12, 25)], "tip_et": [tip, tip, tip]})  # fmt: skip
    jobs = ih.plan_eve(days, 2025)
    assert len(jobs) == 1 and jobs[0][1] == date(2024, 12, 24)
    assert jobs[0][2][0] == "2024-12-24_11PM" and jobs[0][2][-1] == "2024-12-24_06PM"
    for s in jobs[0][2]:  # printed on the day before, never on the game's day
        assert (ih.parse_stamp(s) + ih.PRINT_LAG).date() == date(2024, 12, 24)
    assert ih.plan_eve(days, 2021) == [("eve", date(2020, 12, 24), ["2020-12-24_08PM"])]
