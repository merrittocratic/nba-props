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


# --------------------------------------------------------------------------- nightly refresh


def toy_tidy(tmp_path, days=None):
    tidy = tmp_path / "tidy"
    tidy.mkdir(exist_ok=True)
    days = toy_days() if days is None else days
    pd.DataFrame({"tip_utc": days.tip_et.dt.tz_convert("UTC"), "season": days.season,
                  "season_type": 2}).to_parquet(tidy / "games.parquet")  # fmt: skip
    return tidy


def test_a_slot_is_not_asked_for_before_its_report_can_exist(tmp_path, monkeypatch):
    """The 05:00 job plans today's slots too. Asking for them would record a 403 for a report
    not printed yet, and a recorded 403 is never asked again."""
    monkeypatch.setattr(gr, "today_et", lambda: date(2026, 12, 2))
    monkeypatch.setattr(ih, "PAUSE", 0.0)
    monkeypatch.setattr(gr, "GamedayFetcher", FakeFetcher)
    days = toy_days()
    tidy = toy_tidy(tmp_path, days[days.season == 2027])
    data = tmp_path / "data"
    slots = gr.plan_all(gr.schedule(tidy, date(2026, 12, 2)), today=date(2026, 12, 2))
    now = pd.Timestamp("2026-12-02 05:00").tz_localize(ih.ET)
    waiting = [s for s in slots if s not in gr.due(slots, now)]
    # Dec 2 has a noon tip: its near (11:30 AM) and six (6:00 AM) slots are still ahead at 5 AM
    assert {(s["kind"], s["day"]) for s in waiting} == {("near", date(2026, 12, 2)),
                                                        ("six", date(2026, 12, 2))}  # fmt: skip
    half = pd.Timestamp("2026-12-02 06:20").tz_localize(ih.ET)  # 20 minutes after the six cut
    assert len(gr.due(slots, half)) == len(slots) - 2
    FakeFetcher.exists = {c for s in slots for c in s["cands"][:1]}
    FakeFetcher.log = []
    out = gr.pull(tidy, data, today=date(2026, 12, 2), now=now, quiet=True)
    assert out["slots not due yet"] == 2 and out["got"] == len(slots) - 2
    asked = {u.split("Injury-Report_")[1].removesuffix(".pdf") for u in FakeFetcher.log}
    assert not asked & {c for s in waiting for c in s["cands"]}
    # later the same day the two slots are due and nothing else is asked for again
    FakeFetcher.log = []
    later = pd.Timestamp("2026-12-02 13:00").tz_localize(ih.ET)
    out = gr.pull(tidy, data, today=date(2026, 12, 2), now=later, quiet=True)
    assert out["got"] == 2 and out["have"] == len(slots) - 2 and len(FakeFetcher.log) == 2


def fake_parse(calls):
    def one(path):
        s = gr.stamp_of(gr.Path(path))
        calls.append(s)
        ts = ih.parse_stamp(s)
        df = pd.DataFrame({"report_stamp": [s, s], "report_ts_et": [ts, ts],
                           "game_date": ["12/01/2026"] * 2, "game_time": ["07:30 (ET)"] * 2,
                           "team": ["Boston Celtics"] * 2, "player_name": ["A, B", "C, D"],
                           "status": ["Out", "Questionable"],
                           "reason": ["Injury/Illness - Knee", "Rest"]})  # fmt: skip
        return df, {"rows": 2, "layout": "table", "stamp": s, "pages": 1,
                    "title time": ts.isoformat()}  # fmt: skip

    return one


def test_parse_only_new_reads_new_files_only_and_equals_a_full_parse(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(gr, "_parse_one", fake_parse(calls))
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)
    src = tmp_path / "pdfs"
    src.mkdir()
    for s in ("2026-12-01_05_30PM", "2026-12-01_11_45PM"):
        (src / f"Injury-Report_{s}.pdf").write_bytes(b"%PDF")
    inc, full = tmp_path / "inc", tmp_path / "full"
    assert gr.parse(inc, [src], workers=1, only_new=True)["files read this run"] == 2
    # two more files, one of them sorting between the stored ones
    for s in ("2026-12-01_09_00AM", "2026-12-02_06_00AM"):
        (src / f"Injury-Report_{s}.pdf").write_bytes(b"%PDF")
    calls.clear()
    out = gr.parse(inc, [src], workers=1, only_new=True)
    assert sorted(calls) == ["2026-12-01_09_00AM", "2026-12-02_06_00AM"]
    assert out["files read this run"] == 2 and out["rows"] == 8
    gr.parse(full, [src], workers=1)
    for f in ("injhist_reports.parquet", "injhist_report_index.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(inc / f), pd.read_parquet(full / f))
    assert (inc / "injhist_parse_notes.csv").read_text() == (
        full / "injhist_parse_notes.csv").read_text()  # fmt: skip
    # nothing new: nothing read, no file rewritten, no temporary file left
    calls.clear()
    before = (inc / "injhist_reports.parquet").stat().st_mtime_ns
    assert gr.parse(inc, [src], workers=1, only_new=True)["files read this run"] == 0
    assert not calls and (inc / "injhist_reports.parquet").stat().st_mtime_ns == before
    assert not list(inc.glob("*.tmp"))


def test_a_file_that_failed_to_parse_is_read_again(tmp_path, monkeypatch):
    calls: list = []
    good = fake_parse(calls)
    state = {"fail": True}

    def one(path):
        s = gr.stamp_of(gr.Path(path))
        if state["fail"] and s == "2026-12-01_11_45PM":
            calls.append(s)
            return None, {"stamp": s, "error": "boom"}
        return good(path)

    monkeypatch.setattr(gr, "_parse_one", one)
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)
    src = tmp_path / "pdfs"
    src.mkdir()
    for s in ("2026-12-01_05_30PM", "2026-12-01_11_45PM"):
        (src / f"Injury-Report_{s}.pdf").write_bytes(b"%PDF")
    view = tmp_path / "view"
    out = gr.parse(view, [src], workers=1, only_new=True)
    assert out["files read this run with an error"] == 1 and out["rows"] == 2
    state["fail"] = False
    calls.clear()
    out = gr.parse(view, [src], workers=1, only_new=True)
    assert calls == ["2026-12-01_11_45PM"] and out["rows"] == 4 and out["files with an error"] == 0
    assert len(pd.read_parquet(view / "injhist_report_index.parquet")) == 2


def test_a_broken_link_in_the_raw_view_is_made_again(tmp_path):
    src, view = tmp_path / "pdfs", tmp_path / "view"
    src.mkdir()
    (src / "Injury-Report_2026-12-01_05_30PM.pdf").write_bytes(b"%PDF")
    (view / "raw_view").mkdir(parents=True)
    link = view / "raw_view" / "Injury-Report_2026-12-01_05_30PM.pdf"
    link.symlink_to(tmp_path / "another_machine" / "gone.pdf")
    assert gr.build_raw_view(view, [src]) == 1 and link.read_bytes() == b"%PDF"
    assert gr.build_raw_view(view, [src]) == 0


def test_refresh_still_parses_and_matches_when_the_pull_stops(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(gr, "_parse_one", fake_parse(calls))
    monkeypatch.setattr(gr, "today_et", lambda: TODAY)

    def stopped(*a, **k):
        raise RuntimeError("429 Too Many Requests: stopping")

    matched = []
    rates = pd.DataFrame({"season": [2027], "rows matched": [0.98]})
    monkeypatch.setattr(gr, "pull", stopped)
    monkeypatch.setattr(
        gr, "match", lambda t, v, quiet=False: matched.append(v) or {"rates": rates}
    )
    src = tmp_path / "pdfs"
    src.mkdir()
    (src / "Injury-Report_2026-12-01_05_30PM.pdf").write_bytes(b"%PDF")
    view = tmp_path / "view"
    r = gr.refresh(tmp_path, tmp_path, view, workers=1, sources=[src])
    assert not r["ok"] and "pull stopped" in r["problems"][0]
    assert (
        r["parse"]["files read this run"] == 1 and matched == [view] and r["match"] == {2027: 0.98}
    )
    assert r["newest report in the view"].startswith("2026-12-01 17:30")
    # a clean second night with nothing new: ok, nothing parsed, the match still runs
    monkeypatch.setattr(gr, "pull", lambda *a, **k: {"got": 0, "requests this run": 0})
    r = gr.refresh(tmp_path, tmp_path, view, workers=1, sources=[src])
    assert r["ok"] and r["parse"]["files read this run"] == 0 and len(matched) == 2
