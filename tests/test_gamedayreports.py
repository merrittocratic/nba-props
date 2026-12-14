"""nbaprops.gamedayreports: file names, the plan on a toy schedule, the guards, resumability and
latest_report. No network: the fetch is replaced. Base dependencies only (pdfplumber is not
needed: the parse is replaced where a report is read)."""

from datetime import date

import pandas as pd
import pytest

from nbaprops import gamedayreports as gr
from nbaprops import injhist as ih

TODAY = date(2026, 12, 14)


def toy_days():
    et = lambda s: pd.Timestamp(s).tz_localize(ih.ET)  # noqa: E731
    rows = [(2027, date(2026, 12, 1), et("2026-12-01 19:30")),
            (2027, date(2026, 12, 1), et("2026-12-01 22:00")),
            (2027, date(2026, 12, 2), et("2026-12-02 12:00")),
            (2026, date(2026, 1, 20), et("2026-01-20 19:00")),
            (2026, date(2025, 12, 18), et("2025-12-18 12:00"))]  # fmt: skip
    return pd.DataFrame(rows, columns=["season", "day", "tip_et"])


def test_quarter_names_round_trip_and_styles():
    ts = pd.Timestamp("2026-12-13 17:30").tz_localize(ih.ET)
    s = gr.stamp_quarter(ts)
    assert s == "2026-12-13_05_30PM" and gr.stamp_style(s) == "quarter"
    assert ih.parse_stamp(s) == ts
    assert (
        gr.stamp_quarter(pd.Timestamp("2026-12-14 00:00").tz_localize(ih.ET))
        == "2026-12-14_12_00AM"
    )
    assert gr.stamp_style("2025-12-01_05PM") == "hourly"
    assert gr.styles_for(date(2025, 12, 1)) == ("hourly",)
    assert gr.styles_for(date(2026, 1, 20)) == ("quarter",)
    assert gr.styles_for(date(2025, 12, 28)) == ("quarter", "hourly")


def test_plan_counts_and_candidates_on_a_toy_schedule():
    slots = gr.plan_all(toy_days(), today=TODAY)
    by = pd.DataFrame(slots).groupby(["season", "kind"]).size().to_dict()
    # 2027: two game days -> lead and eve for Nov 30 and Dec 1; near and six per distinct tip
    assert by[(2027, "lead")] == 2 and by[(2027, "eve")] == 2
    assert by[(2027, "near")] == 3 and by[(2027, "six")] == 3
    first = next(s for s in slots if s["kind"] == "lead" and s["day"] == date(2026, 11, 30))
    assert first["cands"][0] == "2026-11-30_05_30PM" and "2026-11-30_05_00PM" in first["cands"]
    six = next(s for s in slots if s["kind"] == "six" and s["day"] == date(2026, 12, 1))
    assert six["cands"][0] == "2026-12-01_01_30PM"  # 7:30 PM tip: printed by 1:30 PM
    eve = next(s for s in slots if s["kind"] == "eve" and s["day"] == date(2026, 11, 30))
    assert eve["cands"][0] == "2026-11-30_11_45PM"
    # a day before the switch has the hourly names only; in the gap both
    old = next(s for s in slots if s["kind"] == "lead" and s["day"] == date(2025, 12, 17))
    assert old["cands"][0] == "2025-12-17_05PM" and all(
        gr.stamp_style(c) == "hourly" for c in old["cands"]
    )
    eve = next(s for s in slots if s["kind"] == "eve" and s["day"] == date(2025, 12, 17))
    assert eve["season"] == 2026 and eve["cands"][0] == "2025-12-17_11PM"


def test_plan_gap_days_try_both_names():
    d = pd.DataFrame(
        [(2026, date(2025, 12, 30), pd.Timestamp("2025-12-30 19:00").tz_localize(ih.ET))],
        columns=["season", "day", "tip_et"],
    )
    slots = gr.plan_all(d, today=TODAY)
    lead = next(s for s in slots if s["kind"] == "lead")
    assert {gr.stamp_style(c) for c in lead["cands"]} == {"quarter", "hourly"}


def test_a_tip_too_early_has_no_six_hour_slot_and_days_after_today_are_dropped():
    d = pd.DataFrame(
        [(2027, date(2026, 12, 1), pd.Timestamp("2026-12-01 04:00").tz_localize(ih.ET))],
        columns=["season", "day", "tip_et"],
    )
    assert not [s for s in gr.plan_all(d, today=TODAY) if s["kind"] == "six"]
    with pytest.raises(gr.NotAllowed):
        gr.plan_all(d.assign(day=date(2026, 12, 15)), today=TODAY)


def test_guards():
    with pytest.raises(gr.NotAllowed):
        gr.guard_season(2025)
    assert gr.guard_season(2027) == 2027
    with pytest.raises(gr.NotAllowed):
        gr.guard_day(date(2026, 12, 15), TODAY)
    with pytest.raises(gr.NotAllowed):
        gr.guard_day(date(2025, 6, 30), TODAY)
    assert gr.guard_day(date(2025, 7, 1), TODAY) == date(2025, 7, 1)
    gr.guard_url(
        "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-13_05_30PM.pdf"
    )
    for bad in ("https://example.com/referee/injury/Injury-Report_2026-12-13_05PM.pdf",
                "http://ak-static.cms.nba.com/referee/injury/Injury-Report_x.pdf",
                "https://ak-static.cms.nba.com.evil.com/referee/injury/Injury-Report_x.pdf",
                "https://ak-static.cms.nba.com/other/file.pdf"):  # fmt: skip
        with pytest.raises(gr.NotAllowed):
            gr.guard_url(bad)


class FakeFetcher(gr.GamedayFetcher):
    """Answers from a set of stamps that 'exist'; counts requests; no sleeping."""

    exists: set = set()
    log: list = []

    def _get(self, url, method="GET"):
        gr.guard_url(url)
        self.requests += 1
        FakeFetcher.log.append(url)
        s = url.split("Injury-Report_")[1].removesuffix(".pdf")
        return (200, b"%PDF-1.4 x") if s in FakeFetcher.exists else (403, b"")


def test_fetcher_refuses_other_seasons_days_and_hosts(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)
    f = FakeFetcher(tmp_path / "x")
    with pytest.raises(gr.NotAllowed):
        f.fetch("2025-04-01_05PM")  # season 2025
    with pytest.raises(gr.NotAllowed):
        f.fetch("2026-12-15_05_00PM")  # after today
    assert f.requests == 0
    with pytest.raises(gr.NotAllowed):
        f._get("https://example.com/referee/injury/Injury-Report_2026-12-13_05_30PM.pdf")


def test_pull_is_resumable_and_remembers_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)
    monkeypatch.setattr(ih, "PAUSE", 0.0)
    FakeFetcher.exists, FakeFetcher.log = {"2026-12-01_05_00PM"}, []
    d = tmp_path / "new"
    f = FakeFetcher(d / "last", [d / "six"])
    assert f.fetch("2026-12-01_05_30PM") == "missing"
    assert f.fetch("2026-12-01_05_15PM") == "missing"
    assert f.fetch("2026-12-01_05_00PM") == "got"
    n = len(FakeFetcher.log)
    # a second run (new object) asks for nothing it already knows
    g = FakeFetcher(d / "last", [d / "six"])
    assert [
        g.fetch(s) for s in ("2026-12-01_05_30PM", "2026-12-01_05_15PM", "2026-12-01_05_00PM")
    ] == ["missing", "missing", "have"]
    assert len(FakeFetcher.log) == n
    # a file in another new folder counts as already fetched
    (d / "six").mkdir(parents=True)
    (d / "six" / "Injury-Report_2026-12-01_09_00AM.pdf").write_bytes(b"%PDF")
    assert g.fetch("2026-12-01_09_00AM") == "have"


def test_live_does_not_remember_a_missing_stamp(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)
    monkeypatch.setattr(ih, "PAUSE", 0.0)
    FakeFetcher.exists, FakeFetcher.log = set(), []
    f = FakeFetcher(tmp_path / "live", persist_missing=False)
    assert f.fetch("2026-12-14_07_45AM") == "missing"
    assert not (tmp_path / "live" / "index.csv").exists() or "07_45AM" not in (
        tmp_path / "live" / "index.csv").read_text()  # fmt: skip
    FakeFetcher.exists = {"2026-12-14_07_45AM"}
    f2 = FakeFetcher(tmp_path / "live", persist_missing=False)
    assert f2.fetch("2026-12-14_07_45AM") == "got"


def test_live_candidates_and_latest_report_pick_the_latest_existing_stamp(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)
    monkeypatch.setattr(ih, "PAUSE", 0.0)
    now = pd.Timestamp("2026-12-14 07:47").tz_localize(ih.ET)
    c = gr.live_candidates(now)
    assert c[0] == "2026-12-14_07_45AM" and c[1] == "2026-12-14_07_30AM" and len(c) == gr.LIVE_TRIES
    mid = gr.live_candidates(pd.Timestamp("2026-12-14 00:10").tz_localize(ih.ET), 3)
    assert mid == ["2026-12-14_12_00AM", "2026-12-13_11_45PM", "2026-12-13_11_30PM"]
    FakeFetcher.exists, FakeFetcher.log = {"2026-12-14_07_30AM", "2026-12-14_07_00AM"}, []
    fake = pd.DataFrame(
        {
            "team": ["A"],
            "status": ["Out"],
            "report_ts_et": [pd.Timestamp("2026-12-14 07:30").tz_localize(ih.ET)],
        }
    )
    monkeypatch.setattr(ih, "parse_pdf", lambda p, check=True: (fake, {}))
    monkeypatch.setattr(ih, "tidy_report_rows", lambda d: d)
    f = FakeFetcher(tmp_path / "data" / "injury_reports_nba_new" / "live", persist_missing=False)
    df, s = gr.latest_report(now, tmp_path / "data", fetcher=f)
    assert s == "2026-12-14_07_30AM" and len(df) == 1
    assert len(FakeFetcher.log) == 2  # 07_45 missing, 07_30 got
    df2, s2 = gr.latest_report(now, tmp_path / "data", fetcher=f)  # on disk now: no request
    assert s2 == "2026-12-14_07_30AM" and len(FakeFetcher.log) == 3  # only 07_45 asked again


def test_dry_run_counts(tmp_path):
    slots = gr.plan_all(toy_days(), today=TODAY)
    t = gr.dry_run(slots, tmp_path)
    assert t.slots.sum() == len(slots) and (t["on disk"] == 0).all()
    assert (t["requests, worst case"] >= t["requests, all first tries hit"]).all()
    assert not (tmp_path / "injury_reports_nba_new").exists()  # no folder made, no request


def test_check_counts_files_missing_and_untried(tmp_path):
    tidy = tmp_path / "tidy"
    tidy.mkdir()
    days = toy_days()
    g = pd.DataFrame({"tip_utc": days.tip_et.dt.tz_convert("UTC"), "season": days.season,
                      "season_type": 2})  # fmt: skip
    g.to_parquet(tidy / "games.parquet")
    data = tmp_path / "data"
    last = data / "injury_reports_nba_new" / "last"
    last.mkdir(parents=True)
    (last / "Injury-Report_2026-11-30_05_30PM.pdf").write_bytes(b"%PDF")
    slots = gr.plan_all(gr.schedule(tidy, TODAY), today=TODAY)
    lead = next(
        s
        for s in slots
        if s["kind"] == "lead" and s["day"] == date(2026, 12, 1) - pd.Timedelta(days=1)
    )
    assert gr.slot_state(lead, data) == ("have", "2026-11-30_05_30PM")
    pd.DataFrame({"stamp": lead["cands"], "status": "403", "bytes": "0", "fetched_utc": ""}).to_csv(
        last / "index.csv", index=False
    )
    other = next(s for s in slots if s["kind"] == "lead" and s["day"] == date(2026, 12, 1))
    pd.DataFrame(
        {"stamp": other["cands"], "status": "403", "bytes": "0", "fetched_utc": ""}
    ).to_csv(last / "index2.csv", index=False)
    assert gr.slot_state(other, data)[0] == "todo"
    out = gr.check(tidy, data, tmp_path / "noview", TODAY)
    row = out[(out.season == 2027) & (out.kind == "lead")].iloc[0]
    assert row.slots == 2 and row["files on disk"] == 1 and row["not yet tried"] == 1
    assert row["slots with no report"] == 0 and row["parse errors"] == "view not built"


def test_name_pool_before_leaves_out_later_games(tmp_path):
    """The live forecast saves a pool cut at its as-of day: a box score row of a game on or after
    that day (here a player's first game for a team) must not reach it."""
    games = pd.DataFrame(
        {
            "espn_game_id": ["1", "2"],
            "season": [2027, 2027],
            "tip_utc": pd.to_datetime(["2026-12-02 00:30", "2026-12-04 00:30"], utc=True),
        }
    )
    box = pd.DataFrame(
        {
            "espn_game_id": ["1", "2", "2"],
            "espn_player_id": ["10", "10", "11"],
            "player_name": ["Al Old", "Al Old", "Ben New"],
            "team": ["Team A", "Team A", "Team A"],
        }
    )
    games.to_parquet(tmp_path / "games.parquet")
    box.to_parquet(tmp_path / "box_scores.parquet")
    whole = gr.name_pool_all(tmp_path)
    assert set(whole.pid) == {"10", "11"} and whole.set_index("pid").n["10"] == 2
    cut = gr.name_pool_all(tmp_path, pd.Timestamp("2026-12-03 05:00", tz="UTC"))
    assert set(cut.pid) == {"10"} and cut.n.tolist() == [1]
