"""nbaprops.sameday: report cuts, the out mapping, the stand-in starters, the morning line and
the guards, on small synthetic frames (no model is fitted)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from nbaprops import gamefeatures  # noqa: E402
from nbaprops import sameday as sd


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def reports() -> pd.DataFrame:
    """Reports about two games on 2025-03-09 (the day US clocks went forward) plus a report
    about the day before."""
    rows = []

    def add(stamp, ts, day, team, status, pid):
        rows.append((stamp, utc(ts), pd.Timestamp(day), team, status, pid))

    # printed 23:30 ET on Mar 8 (04:30 UTC Mar 9)
    add("A", "2025-03-09 04:30", "2025-03-09", "T1", "Out", "p1")
    add("A", "2025-03-09 04:30", "2025-03-09", "T1", "Doubtful", "p2")
    add("A", "2025-03-09 04:30", "2025-03-09", "T1", "Questionable", "p3")
    add("A", "2025-03-09 04:30", "2025-03-09", "T1", "Probable", "p4")
    add("A", "2025-03-09 04:30", "2025-03-09", "T1", "Available", "p5")
    add("A", "2025-03-09 04:30", "2025-03-09", "T2", NYS, None)
    add("A", "2025-03-09 04:30", "2025-03-09", "T1", "Out", None)  # unmatched player
    # printed 00:30 ET on Mar 9 (05:30 UTC): after the eve cut
    add("B", "2025-03-09 05:30", "2025-03-09", "T1", "Out", "p9")
    add("B", "2025-03-09 05:30", "2025-03-09", "T2", "Out", "q1")
    # printed 10:30 ET Mar 9 (14:30 UTC): T2 has submitted
    add("C", "2025-03-09 14:30", "2025-03-09", "T2", "Out", "q2")
    add("C", "2025-03-09 14:30", "2025-03-09", "T1", "Out", "p1")
    # about another day only
    add("D", "2025-03-08 20:30", "2025-03-08", "T1", "Out", "p7")
    return pd.DataFrame(
        rows, columns=["report_stamp", "report_ts_utc", "game_date", "team", "status", "pid"]
    )


NYS = sd.NYS


def team_games(tip="2025-03-09 23:00") -> pd.DataFrame:
    tgs = pd.DataFrame(
        {
            "espn_game_id": ["g1", "g1"],
            "team": ["T1", "T2"],
            "team_game_no": [5, 5],
            "game_day": pd.Timestamp("2025-03-09"),
            "tip_utc": utc(tip),
        }
    )
    return tgs


def with_cut(kind: str, tip="2025-03-09 23:00") -> pd.DataFrame:
    tgs = team_games(tip)
    tgs["cut_utc"] = sd.report_cut(kind, tgs.tip_utc, tgs.game_day)
    return tgs


def test_cuts_in_one_time_zone():
    tgs = team_games()
    eve = sd.report_cut("eve", tgs.tip_utc, tgs.game_day)
    # midnight ET on 2025-03-09 is 05:00 UTC (still standard time); the cut is one minute before
    assert (eve == utc("2025-03-09 04:59")).all()
    assert (sd.report_cut("six", tgs.tip_utc, tgs.game_day) == utc("2025-03-09 17:00")).all()
    assert (sd.report_cut("last", tgs.tip_utc, tgs.game_day) == utc("2025-03-09 22:30")).all()
    # a day after the clocks went forward the same rule moves an hour in UTC
    later = pd.Series(pd.Timestamp("2025-03-10")).rename("d")
    cut = sd.report_cut("eve", pd.Series([utc("2025-03-10 23:00")]), later)
    assert cut.iloc[0] == utc("2025-03-10 03:59")


def test_a_report_after_the_cut_is_never_chosen():
    rep = reports()
    for kind in sd.CUTS:
        tgs = with_cut(kind)
        chosen = sd.choose_reports(rep, tgs)
        assert (chosen.report_ts_utc <= chosen.cut_utc).all()
        assert (chosen.report_ts_utc < tgs.tip_utc.iloc[0]).all()
    eve = sd.choose_reports(rep, with_cut("eve")).set_index("team")
    assert (eve.report_stamp == "A").all()  # B (00:30 ET) is after 11:59 PM ET
    six = sd.choose_reports(rep, with_cut("six")).set_index("team")
    assert (six.report_stamp == "C").all()  # latest at or before 18:00 ET... of 17:00 UTC
    # a report about another day is not a report carrying this game
    assert "D" not in set(eve.report_stamp)
    # a cut before every report leaves the team-games with no report
    early = with_cut("eve", tip="2025-03-09 04:00")
    early["cut_utc"] = utc("2025-03-08 00:00")
    assert len(sd.choose_reports(rep, early)) == 0


def test_out_and_doubtful_are_out_and_nys_falls_back():
    rep = reports()
    tgs = with_cut("eve")
    chosen = sd.choose_reports(rep, tgs)
    outs, unmatched = sd.report_outs(rep, chosen)
    assert set(outs.espn_player_id) == {"p1", "p2"}  # Questionable, Probable, Available play
    assert unmatched >= 1  # the Out row with no player id is counted, not used
    fb = sd.fallback_games(tgs, chosen)
    assert list(fb.team) == ["T2"]  # not yet submitted at the cut
    chosen6 = sd.choose_reports(rep, with_cut("six"))
    assert list(sd.fallback_games(with_cut("six"), chosen6).team) == []  # T2 has submitted
    # a team-game with no report at all falls back
    none = tgs.assign(cut_utc=utc("2025-03-08 00:00"))
    assert len(sd.fallback_games(none, sd.choose_reports(rep, none))) == 2


def test_fallback_uses_the_previous_box_score_only():
    rows = pd.DataFrame(
        {
            "espn_game_id": "g1",
            "team": "T2",
            "team_game_no": 5,
            "espn_player_id": ["pa", "pb", "pc"],
        }
    )
    dressed = pd.DataFrame({"team": "T2", "team_game_no": [4, 4], "espn_player_id": ["pa", "pc"]})
    outs = pd.DataFrame(columns=["espn_game_id", "team", "espn_player_id"])
    fb = pd.DataFrame({"espn_game_id": ["g1"], "team": ["T2"]})
    got = sd.standin_out(rows, outs, fb, dressed)
    assert list(got) == [False, True, False]  # pb was not on the previous box score
    # tonight's box score (team_game_no 5) and later games change nothing
    poisoned = pd.concat(
        [
            dressed,
            pd.DataFrame({"team": "T2", "team_game_no": [5, 6], "espn_player_id": ["pb", "pb"]}),
        ]
    )
    assert list(sd.standin_out(rows, outs, fb, poisoned)) == list(got)
    # a team with a usable report: only the listed players are out
    listed = pd.DataFrame({"espn_game_id": ["g1"], "team": ["T2"], "espn_player_id": ["pc"]})
    no_fb = fb.iloc[0:0]
    assert list(sd.standin_out(rows, listed, no_fb, dressed)) == [False, False, True]


def stand_in_frames():
    """Team T, games 1 to 4; game 4 is 'tonight'. Players a..g."""
    rows = []
    for game, starters, bench in [
        (1, "abcde", "fg"),
        (2, "abcdf", "eg"),
        (3, "abcdf", "e"),
        (4, "abceg", "df"),  # tonight: real flags, never read by the stand-in
    ]:
        for pid in starters + bench:
            rows.append(("T", game, f"g{game}", pid, pid in starters))
    p = pd.DataFrame(rows, columns=["team", "team_game_no", "espn_game_id", "espn_player_id",
                                    "starter"])  # fmt: skip
    return p.sort_values(["espn_player_id", "team_game_no"]).reset_index(drop=True)


def test_previous_started_never_reads_tonights_flag():
    p = stand_in_frames()
    base = sd.previous_started(p)
    flipped = p.assign(starter=np.where(p.team_game_no == 4, ~p.starter, p.starter))
    again = sd.previous_started(flipped)
    tonight = (p.team_game_no == 4).to_numpy()
    assert (base[tonight] == again[tonight]).all()
    got = dict(zip(p.loc[tonight, "espn_player_id"], base[tonight], strict=True))
    assert got == {"a": 1, "b": 1, "c": 1, "e": 0, "g": 0, "d": 1, "f": 1}


def test_standin_five_and_the_comparison():
    p = stand_in_frames()
    tgs = pd.DataFrame({"espn_game_id": ["g4"], "team": ["T"], "team_game_no": [4]})
    nobody = lambda rows: np.zeros(len(rows), dtype=bool)  # noqa: E731
    five = sd.standin_five(p, tgs, nobody, 5)
    assert five.five_standin.iloc[0] == "a b c d f"  # g3's real five
    # tonight's real flags (game 4) change nothing
    poisoned = p.assign(starter=np.where(p.team_game_no == 4, ~p.starter, p.starter))
    assert sd.standin_five(poisoned, tgs, nobody, 5).five_standin.iloc[0] == "a b c d f"
    # a stand-in out removes him
    out_c = lambda rows: (rows.espn_player_id == "c").to_numpy()  # noqa: E731
    assert sd.standin_five(p, tgs, out_c, 5).five_standin.iloc[0] == "a b d f"
    last = sd.last_five(
        pd.DataFrame({"espn_game_id": ["g3", "g4"], "team": ["T", "T"]}), sd.five_strings(p)
    )
    assert last.last_five.iloc[1] == "a b c d f"
    same = sd.same_as_last(pd.Series(["a b c d f", "a b d f"]), pd.Series(["a b c d f"] * 2))
    assert list(same) == [1.0, 0.0]
    assert np.isnan(sd.same_as_last(pd.Series(["x"]), pd.Series([np.nan]))[0])


def test_same_as_last_agrees_with_the_library_on_real_starters():
    p = stand_in_frames()
    p["opponent"] = "U"
    p["espn_game_id"] = p.espn_game_id.astype(str)
    tg = pd.DataFrame({"espn_game_id": [f"g{i}" for i in range(1, 5)], "team": "T"})
    out = gamefeatures.Out()
    gamefeatures.lineup_features(p, tg, out)
    theirs = out.items["team_five_same_as_last"][0]
    last = sd.last_five(tg, sd.five_strings(p))
    five = sd.five_strings(p).rename(columns={"five": "five_standin"})
    m = tg.merge(five, on=["espn_game_id", "team"]).merge(last, on=["espn_game_id", "team"])
    mine = sd.same_as_last(m.five_standin, m.last_five)
    rows = p[["espn_game_id", "team"]].merge(
        m[["espn_game_id", "team"]].assign(same=mine), on=["espn_game_id", "team"], how="left"
    )
    np.testing.assert_array_equal(rows.same.to_numpy(), theirs)


def lines_frame() -> pd.DataFrame:
    def row(kind, ts, game, book_spread, total):
        return (kind, utc(ts), game, book_spread, total)

    rows = [
        # game g1 tips 2025-01-10 00:00 UTC = 7 PM ET on Jan 9
        row("morning", "2025-01-09 15:55", "g1", -3.0, 220.0),
        row("morning", "2025-01-09 15:55", "g1", -4.0, 222.0),
        row("morning", "2025-01-09 15:55", "g1", -5.0, 221.0),
        row("morning", "2025-01-08 15:55", "g1", -9.0, 230.0),  # another day: never used
        row("morning", "2025-01-10 15:55", "g1", -1.0, 200.0),  # after tip
        row("close", "2025-01-09 23:55", "g1", -6.0, 225.0),
        # game g2 tips 2025-01-09 17:00 UTC = noon ET: the 10:55 AM ET line is after 11:00 UTC
        row("morning", "2025-01-09 15:55", "g2", -2.0, 210.0),
    ]
    return pd.DataFrame(
        rows, columns=["kind", "snapshot_ts", "espn_game_id", "home_spread", "total"]
    )


def test_morning_line_is_the_game_day_snapshot_at_or_before_the_cut():
    games = pd.DataFrame(
        {
            "espn_game_id": ["g1", "g2"],
            "tip_utc": [utc("2025-01-10 00:00"), utc("2025-01-09 17:00")],
        }
    )
    lines = lines_frame()
    eve = sd.market_table(games, lines, "morning", "eve").set_index("espn_game_id")
    assert eve.loc["g1", "home_spread"] == -4.0 and eve.loc["g1", "total"] == 221.0
    assert eve.loc["g2", "total"] == 210.0  # before tip, on the game's day
    six = sd.market_table(games, lines, "morning", "six").set_index("espn_game_id")
    assert "g2" not in six.index  # tip - 6 hours is 11:00 UTC, before the 15:55 snapshot
    assert six.loc["g1", "total"] == 221.0
    close = sd.market_table(games, lines, "close").set_index("espn_game_id")
    assert close.loc["g1", "total"] == 225.0  # wide's rule: the latest snapshot before tip


def test_nomarket_leaves_the_six_columns_blank():
    p = pd.DataFrame({"espn_game_id": ["g1", "g1"], "home": [True, False]})
    blank = sd.market_columns(p, None, [100.0, 100.0])
    assert set(blank) == set(sd.MARKET_COLUMNS)
    assert all(np.isnan(v).all() for v in blank.values())
    table = pd.DataFrame({"espn_game_id": ["g1"], "home_spread": [-4.0], "total": [220.0]})
    cols = sd.market_columns(p, table, [100.0, 100.0])
    assert list(cols["team_spread"]) == [-4.0, 4.0]
    assert list(cols["team_implied"]) == [112.0, 108.0]
    assert list(cols["abs_spread"]) == [4.0, 4.0]
    assert list(cols["implied_vs_avg"]) == [12.0, 8.0]


def test_variant_names_and_the_late_group_list():
    names = sd.all_variants()
    assert len(sd.report_variants()) == 12 and len(set(names)) == len(names)
    spec = sd.parse_variant("six_nomarket_truestart")
    assert (spec.cut, spec.market, spec.truestart) == ("six", "nomarket", True)
    assert sd.parse_variant("true").kind == "base" and sd.parse_variant("ahead").kind == "yardstick"
    with pytest.raises(ValueError):
        sd.parse_variant("noon_morning")
    # the morning line is later than the evening report: the label must say so
    assert "later than the report" in sd.label_of(sd.parse_variant("eve_morning"))
    assert "later than the report" not in sd.label_of(sd.parse_variant("six_morning"))
    assert "no game market" in sd.label_of(sd.parse_variant("eve_nomarket"))
    assert "upper bound" in sd.label_of(sd.parse_variant("last_morning_truestart"))
    assert "near tip" in sd.label_of(sd.parse_variant("last_nomarket"))
    d = pd.DataFrame(
        {
            "name": ["a", "b", "c", "d"],
            "group": ["form", "availability", "teammates out", "game market"],
        }
    )
    assert sd.late_names(d) == ["b", "c", "d"]


def test_test_seasons_are_refused():
    ok = pd.DataFrame({"season": [2025], "tip_utc": [utc("2025-04-13 20:00")]})
    sd.assert_no_test_rows(ok, "ok")
    with pytest.raises(ValueError):
        sd.assert_no_test_rows(ok.assign(season=2026), "bad season")
    with pytest.raises(ValueError):
        sd.assert_no_test_rows(ok.assign(tip_utc=utc("2025-10-22 23:00")), "bad date")
