"""nbaprops.gamedaylive: the cut rule, the leak protection (box rows of games on or after the as-of
day, reports after `now`), the no-rewrite rule, games with no report, and the output schema, on the
small synthetic league of gameday_fixtures (no real data, no fit)."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

import gameday_fixtures as gf  # noqa: E402

from nbaprops import gameday as gd  # noqa: E402
from nbaprops import gamedaylive as gl  # noqa: E402
from nbaprops import upcoming  # noqa: E402

ABSENT = {(0, 70): [1], (1, 75): [4], (2, 80): [0, 2]}
DAY = 75  # the scheduled day of the tests (season 2024 of the fixture, Eastern date = UTC date)
AS_OF = gf.tip_of(DAY).tz_convert("America/New_York").date()
TIP = gf.tip_of(DAY)
UTC = "UTC"


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


# ---------------------------------------------------------------------------------- the cut rule

GAME_DAY = AS_OF
EVE_REPORT = ts(f"{AS_OF - pd.Timedelta(days=1)} 22:00").tz_convert("America/New_York")
MIDNIGHT = gl.day_start_utc(AS_OF)  # 00:00 Eastern of the game's day


def test_cut_rule_by_the_report_and_the_clock():
    tip = TIP
    report_eve = MIDNIGHT - pd.Timedelta(hours=2)
    report_morning = MIDNIGHT + pd.Timedelta(hours=10)
    now_early = tip - pd.Timedelta(hours=8)
    assert gl.pick_cut(report_eve, tip, GAME_DAY, now_early) == "eve"
    assert gl.pick_cut(report_morning, tip, GAME_DAY, now_early) == "six"
    # the report's own hour does not matter once it is printed on the game's date
    assert gl.pick_cut(report_morning, tip, GAME_DAY, tip - pd.Timedelta(minutes=61)) == "six"
    # 60 minutes or less before tip: the last fit
    assert gl.pick_cut(report_morning, tip, GAME_DAY, tip - pd.Timedelta(minutes=60)) == "last"
    assert gl.pick_cut(report_morning, tip, GAME_DAY, tip - pd.Timedelta(minutes=1)) == "last"
    # one second over 60 minutes is still six
    assert gl.pick_cut(report_morning, tip, GAME_DAY, tip - pd.Timedelta(seconds=3601)) == "six"
    # at tip and after: no new forecast
    assert gl.pick_cut(report_morning, tip, GAME_DAY, tip) is None
    assert gl.pick_cut(report_morning, tip, GAME_DAY, tip + pd.Timedelta(hours=1)) is None
    # no report that carries the date
    assert gl.pick_cut(None, tip, GAME_DAY, now_early) is None
    assert gl.pick_cut(pd.NaT, tip, GAME_DAY, now_early) is None


def test_eve_boundary_is_one_minute_before_midnight_eastern():
    now = TIP - pd.Timedelta(hours=7)
    at_2359 = MIDNIGHT - pd.Timedelta(minutes=1)
    assert gl.pick_cut(at_2359, TIP, GAME_DAY, now) == "eve"
    assert gl.pick_cut(MIDNIGHT, TIP, GAME_DAY, now) == "six"
    # printed before the date is the rule, to the second
    assert gl.pick_cut(MIDNIGHT - pd.Timedelta(seconds=30), TIP, GAME_DAY, now) == "eve"
    # an eve report still serves the eve fit inside the last hour (it was printed before the date)
    assert gl.pick_cut(at_2359, TIP, GAME_DAY, TIP - pd.Timedelta(minutes=30)) == "eve"


def test_a_report_after_now_is_refused():
    with pytest.raises(AssertionError):
        gl.pick_cut(TIP - pd.Timedelta(hours=1), TIP, GAME_DAY, TIP - pd.Timedelta(hours=2))


def meta_of(*specs):
    """report meta rows (stamp, utc time, Eastern game date)."""
    return pd.DataFrame(
        [{"report_stamp": s, "report_ts_utc": t, "game_date": pd.Timestamp(d)} for s, t, d in specs]
    )


def test_plan_takes_the_latest_report_at_or_before_now_and_skips_games_without_one():
    other_tip = TIP + pd.Timedelta(days=1)
    games = pd.DataFrame({"espn_game_id": ["a", "b"], "tip_utc": [TIP, other_tip]})
    day = AS_OF
    meta = meta_of(
        ("eve", MIDNIGHT - pd.Timedelta(hours=2), day),
        ("am", MIDNIGHT + pd.Timedelta(hours=10), day),
        ("late", MIDNIGHT + pd.Timedelta(hours=17, minutes=30), day),
    )
    now = MIDNIGHT + pd.Timedelta(hours=16)
    plan = gl.plan_games(games, meta, now).set_index("espn_game_id")
    assert plan.loc["a", "report_stamp"] == "am" and plan.loc["a", "cut"] == "six"
    assert plan.loc["b", "report_stamp"] == "" and pd.isna(plan.loc["b", "cut"])  # no report
    assert gl.signature(plan.reset_index()) == {"a": ["am", "six"]}
    later = gl.plan_games(games, meta, MIDNIGHT + pd.Timedelta(hours=17, minutes=45))
    assert later.set_index("espn_game_id").loc["a", "cut"] == "last"
    assert later.set_index("espn_game_id").loc["a", "report_stamp"] == "late"
    # a report printed after now is not looked at
    early = gl.plan_games(games, meta, MIDNIGHT - pd.Timedelta(hours=3))
    assert early.set_index("espn_game_id").loc["a", "report_stamp"] == ""


def test_changed_rule():
    assert not gl.changed({"a": ["s1", "six"]}, {"a": ["s1", "six"]})
    assert gl.changed({"a": ["s1", "six"]}, {"a": ["s2", "six"]})  # a newer stamp
    assert gl.changed({"a": ["s1", "six"]}, {"a": ["s1", "last"]})  # the clock moved the cut
    assert gl.changed({"a": ["s1", "six"]}, {"a": ["s1", "six"], "b": ["s1", "six"]})
    assert gl.changed(None, {"a": ["s1", "six"]})
    # a game that tipped drops out; nothing new to forecast
    assert not gl.changed({"a": ["s1", "six"], "b": ["s1", "last"]}, {"a": ["s1", "six"]})
    assert not gl.changed({"a": ["s1", "six"]}, {})


# ---------------------------------------------------------------------------------- the builder


@pytest.fixture(scope="module")
def league():
    return gf.make_league(ABSENT)


def view_of(tmp_path, games, box):
    index, matched = gf.reports()
    tidy, view = gf.write_tidy(tmp_path, games, box, index, matched)
    return tidy, view


def schedule_and_places(games, box):
    today = games[games.tip_utc == TIP]
    sched = today[upcoming.SCHEDULE_COLUMNS].reset_index(drop=True)
    rows = []
    for g in today.itertuples():
        for team in (g.home_team, g.away_team):
            sub = box[(box.espn_game_id == g.espn_game_id) & (box.team == team)]
            rows.append(sub[["espn_game_id", "team", "espn_player_id", "player_name"]])
    return sched, pd.concat(rows, ignore_index=True)


def live_builder(tmp_path, games, box, now, rep=None, keep_late=False):
    tidy, view = view_of(tmp_path, games, box)
    rep = gl.load_view_reports(view, first_season=2024) if rep is None else rep
    if not keep_late:  # what reports_for does before a builder sees the reports
        rep = rep[rep.report_ts_utc <= now].reset_index(drop=True)
    sched, place = schedule_and_places(games, box)
    stored = box[["espn_game_id", "espn_player_id"]].assign(
        assisted_share_10=0.3, assisted_share_20=0.3
    )
    b = gl.LiveBuilder(
        tidy, games, box, None, None, rep, AS_OF, [2024], sched, place, now, stored, (2024,)
    )
    return b, sched


def scramble(box, games):
    """Every number, starter flag and did-not-play flag of games on or after the as-of day moved."""
    out = box.copy()
    ids = set(games[games.tip_utc >= gl.day_start_utc(AS_OF)].espn_game_id)
    sel = out.espn_game_id.isin(ids)
    for c in ("minutes", "pts", "reb", "ast", "fga", "fgm"):
        out.loc[sel, c] = out.loc[sel, c] + 13
    out.loc[sel, "starter"] = ~out.loc[sel, "starter"]
    out.loc[sel, "did_not_play"] = ~out.loc[sel, "did_not_play"]
    return out


def late_frame(b, cut):
    p_s, _ = b.season_rows(2024)
    frame = b.late(2024, cut)
    frame.index = pd.MultiIndex.from_frame(p_s[["espn_game_id", "espn_player_id"]])
    return frame.sort_index()


def test_scrambling_the_box_rows_of_scheduled_games_moves_no_feature(tmp_path, league):
    games, box = league
    now = MIDNIGHT + pd.Timedelta(hours=15, minutes=30)
    base, sched = live_builder(tmp_path / "a", games, box, now)
    other, _ = live_builder(tmp_path / "b", games, scramble(box, games), now)
    ids = set(sched.espn_game_id)
    for b in (base, other):
        b.focus = set(ids)
    for cut in ("eve", "six", "last"):
        a = late_frame(base, cut).loc[sorted(ids)]
        c = late_frame(other, cut).loc[sorted(ids)]
        pd.testing.assert_frame_equal(a, c)
        pd.testing.assert_frame_equal(
            base.new_features(2024, cut, None, None), other.new_features(2024, cut, None, None)
        )
        sa = base.candidates(cut, 2024).drop(columns=["target"]).reset_index(drop=True)
        sb = other.candidates(cut, 2024).drop(columns=["target"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(sa, sb)
        for b in (base, other):
            b._info.pop((cut, 2024), None)
            b._parts = {}


def test_playmaker_features_of_a_scheduled_game_are_built(tmp_path, league):
    """The four playmaker features were blank for every scheduled row (the season's minutes pivot
    dropped the game: placeholder rows have no minutes). With the training clock (now None) the
    scheduled rows must carry what the ordinary Builder gives the same game once it is played."""
    games, box = league
    tidy, view = view_of(tmp_path / "l", games, box)
    rep_all = gl.load_view_reports(view, first_season=2024)
    sched, place = schedule_and_places(games, box)
    stored = box[["espn_game_id", "espn_player_id"]].assign(
        assisted_share_10=0.3, assisted_share_20=0.3
    )
    live = gl.LiveBuilder(
        tidy, games, box, None, None, rep_all, AS_OF, [2024], sched, place, None, stored, (2024,)
    )
    old = gd.Builder(tidy, view, seasons=[2024], stored=stored, floor=False)
    ids = sorted(sched.espn_game_id)
    names = ["team_playmaker_out", "team_playmaker_out_ast", "playmaker_out_x_assisted_share_10",
             "playmaker_out_x_assisted_share_20"]  # fmt: skip
    for cut in ("eve", "six", "last"):
        a = late_frame(live, cut).loc[ids]
        c = late_frame(old, cut).loc[ids]
        both = a.index.intersection(c.index)
        assert len(both) > 10
        assert a.loc[both, names].notna().all().all()  # built, not blank
        # every late feature, not only these four
        pd.testing.assert_frame_equal(a.loc[both], c.loc[both])
    assert late_frame(old, "six").loc[ids, "team_playmaker_out"].nunique() > 1  # not a constant


def test_no_outcome_of_a_scheduled_game_is_read(tmp_path, league):
    games, box = league
    now = MIDNIGHT + pd.Timedelta(hours=15, minutes=30)
    b, sched = live_builder(tmp_path, games, box, now)
    b.focus = set(sched.espn_game_id)
    live = b.p[b.p.tip_utc >= b.live_from]
    assert len(live) and live.minutes.isna().all()  # placeholders only
    cand = b.candidates("six", 2024)
    assert cand.target.isna().all() and len(cand)
    rows = b.appear_rows(2024, "six")
    assert rows.target_playing.isna().all() and len(rows)
    # history games of the same season still carry their targets
    b.focus = None
    b._info = {}
    hist = b.candidates("six", 2024)
    old = hist[hist.tip_utc < b.live_from]
    assert old.target.notna().all() and old.target.sum() > 0
    gl.assert_before(old, AS_OF, "history")
    with pytest.raises(AssertionError):
        gl.assert_before(hist, AS_OF, "mixed")
    with pytest.raises(AssertionError):
        gl.assert_no_targets(pd.DataFrame({"minutes": [1.0]}), "upcoming")


def test_history_rows_equal_the_ordinary_builder(tmp_path, league):
    games, box = league
    now = MIDNIGHT + pd.Timedelta(hours=15, minutes=30)
    live, _ = live_builder(tmp_path / "l", games, box, now)
    index, matched = gf.reports()
    tidy, view = gf.write_tidy(tmp_path / "o", games, box, index, matched)
    stored = box[["espn_game_id", "espn_player_id"]].assign(
        assisted_share_10=0.3, assisted_share_20=0.3
    )
    old = gd.Builder(tidy, view, seasons=[2024], stored=stored, floor=False)
    before = set(games[games.tip_utc < gl.day_start_utc(AS_OF)].espn_game_id)
    for cut in ("eve", "six", "last"):
        a = late_frame(live, cut)
        c = late_frame(old, cut)
        keep = [i for i in a.index if i[0] in before]
        pd.testing.assert_frame_equal(a.loc[keep], c.loc[keep])


def test_a_scheduled_game_is_cut_at_now_and_a_later_report_moves_nothing(tmp_path, league):
    games, box = league
    index, matched = gf.reports()
    tidy, view = gf.write_tidy(tmp_path, games, box, index, matched)
    full = gl.load_view_reports(view, first_season=2024)
    now = MIDNIGHT + pd.Timedelta(hours=16)  # after the 10:00 ET report, before the 17:30 one
    assert (full.report_ts_utc > now).any()
    with pytest.raises(AssertionError):  # a builder refuses a report after now
        live_builder(tmp_path / "x", games, box, now, rep=full, keep_late=True)
    # reports_for drops them, so features equal those of a view that never had them
    cut_rep = full[full.report_ts_utc <= now]
    base, sched = live_builder(tmp_path / "a", games, box, now, rep=cut_rep)
    base.focus = set(sched.espn_game_id)
    more = pd.concat([full, full[full.report_ts_utc > now].assign(status="Out")])
    other, _ = live_builder(tmp_path / "b", games, box, now, rep=more)  # filtered inside the helper
    other.focus = set(sched.espn_game_id)
    pd.testing.assert_frame_equal(late_frame(base, "six"), late_frame(other, "six"))
    # a report printed before `now` (the 17:30 ET one) does move the doubtful team C player at 22:40
    later = MIDNIGHT + pd.Timedelta(hours=22, minutes=40)
    at_last, _ = live_builder(tmp_path / "c", games, box, later, rep=full)
    at_last.focus = set(sched.espn_game_id)
    ids = sorted(sched.espn_game_id)
    a, c = late_frame(base, "six").loc[ids], late_frame(at_last, "last").loc[ids]
    assert (c.team_out_n >= a.team_out_n).all() and (c.team_out_n > a.team_out_n).any()


def test_reports_for_filters_by_now(tmp_path, league):
    games, box = league
    index, matched = gf.reports()
    _, view = gf.write_tidy(tmp_path, games, box, index, matched)
    now = MIDNIGHT + pd.Timedelta(hours=16)
    first = gl.load_view_reports
    try:
        gl.load_view_reports = lambda v, first_season=2024: first(v, 2024)
        rep = gl.reports_for(view, now)
    finally:
        gl.load_view_reports = first
    assert len(rep) and rep.report_ts_utc.max() <= now
    live = rep.iloc[:2].assign(report_stamp="live", report_ts_utc=now + pd.Timedelta(minutes=5))
    with pytest.raises(AssertionError):
        gl.assert_reports_before(live, now)


# ---------------------------------------------------------------------------------- appearance


def synthetic_appear(seasons=(2021, 2022, 2023, 2024)):
    rng = np.random.default_rng(3)
    parts = []
    for s in seasons:
        n = 400
        d = pd.DataFrame({"season": [s] * n})
        d["state_code"] = rng.integers(0, 6, n).astype(float)
        for c in gd.APPEAR_FEATURES:
            if c not in d:
                d[c] = rng.normal(size=n)
        d["team_submitted"] = 1.0
        d["out_by_rule"] = (d.state_code >= 4).astype(float)
        d["target_playing"] = (d.state_code < 4).astype(float)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_saved_appearance_model_gives_the_walk_forward_chance_of_its_season():
    rows = synthetic_appear()
    held, rep_seasons = (2023, 2024), (2021, 2022, 2023, 2024)
    chance, source = gd.appear_chance(rows, held=held, report_seasons=rep_seasons)
    model, cols = gl.fit_appear(rows, 2024, rep_seasons)
    sel = (rows.season == 2024).to_numpy()
    got, how = gl.appear_apply(rows[sel], model, cols)
    assert set(how) == {"model"} and np.allclose(got, chance[sel])
    # the held season never trains its own model
    other = rows.copy()
    other.loc[sel, "target_playing"] = 1.0 - other.loc[sel, "target_playing"]
    model2, cols2 = gl.fit_appear(other, 2024, rep_seasons)
    got2, _ = gl.appear_apply(other[sel], model2, cols2)
    assert np.allclose(got2, got)


def test_default_arguments_of_appear_chance_are_unchanged():
    rows = synthetic_appear((2021, 2022, 2023, 2024, 2025))
    c1, s1 = gd.appear_chance(rows)
    c2, s2 = gd.appear_chance(rows, held=gd.APPEAR_HELD, report_seasons=gd.REPORT_SEASONS)
    assert np.allclose(c1, c2) and (s1 == s2).all()


# ---------------------------------------------------------------------------------- the files


def make_args(tmp_path, as_of=AS_OF, now=None, **kw):
    argv = ["forecast", "--as-of", str(as_of), "--out-dir", str(tmp_path / "out"),
            "--reports-dir", str(tmp_path / "view"), "--tidy-dir", str(tmp_path / "tidy"),
            "--now", str(MIDNIGHT + pd.Timedelta(hours=16) if now is None else now)]  # fmt: skip
    args = gl.parse_args(argv)
    args.report_from = "view"
    for k, v in kw.items():
        setattr(args, k, v)
    return args


def test_forecast_without_prepare_writes_nothing(tmp_path, capsys):
    args = make_args(tmp_path)
    assert gl.forecast(args) == 0
    assert "prepare has not run" in capsys.readouterr().out
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())
    args.command = "watch"
    args.report_from = "view"
    assert gl.watch(args) == 0
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def prepared_dir(tmp_path, league, last_signature=None):
    games, box = league
    index, matched = gf.reports()
    gf.write_tidy(tmp_path, games, box, index, matched)
    out = tmp_path / "out"
    out.mkdir()
    sched, _ = schedule_and_places(games, box)
    sched.to_parquet(out / "schedule.parquet")
    cuts = {c: {"rows": 1} for c in gl.CUTS}
    (out / gl.PREPARED).write_text(json.dumps({"as_of": str(AS_OF), "games": 2, "cuts": cuts}))
    for c in gl.CUTS:  # never loaded by these tests: nothing changed, or no report
        (out / f"fit_{c}.joblib").write_bytes(b"")
    if last_signature is not None:
        (out / gl.LAST_RUN).write_text(
            json.dumps({"as_of": str(AS_OF), "signature": last_signature, "status": "OK"})
        )
    return out, sched


def test_an_unchanged_report_gives_no_rewrite(tmp_path, league, capsys, monkeypatch):
    out, sched = prepared_dir(tmp_path, league)
    monkeypatch.setattr(gl, "load_view_reports", lambda v, first_season=2024: _first(v))
    now = MIDNIGHT + pd.Timedelta(hours=16)
    # what the plan says now: both games on the "am" report, six fit
    stamp = f"{AS_OF}_am"
    sig = {str(g): [stamp, "six"] for g in sched.espn_game_id}
    (out / gl.LAST_RUN).write_text(
        json.dumps({"as_of": str(AS_OF), "signature": sig, "status": "OK"})
    )
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    args = make_args(tmp_path, now=now)
    assert gl.forecast(args) == 0
    assert "nothing changed" in capsys.readouterr().out
    after = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    assert before == after  # no file written or touched
    # a quiet watch tick says nothing and writes nothing either
    args.command = "watch"
    args.now = str(now)
    assert gl.watch(args) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {k: v[1] for k, v in before.items()}


def _first(view):
    from nbaprops.gamedaylive import REPORT_COLS

    index = pd.read_parquet(view / "injhist_report_index.parquet")
    rep = pd.read_parquet(view / "injhist_matched.parquet")
    rep["report_ts_utc"] = rep.report_stamp.map(index.set_index("stamp").report_ts_utc)
    return rep[REPORT_COLS]


def test_games_without_a_report_get_no_row(tmp_path, league, capsys, monkeypatch):
    out, sched = prepared_dir(tmp_path, league)
    monkeypatch.setattr(gl, "load_view_reports", lambda v, first_season=2024: _first(v))
    # now is before every report of the day: nothing to forecast, nothing written
    args = make_args(tmp_path, now=MIDNIGHT - pd.Timedelta(hours=10))
    before = sorted(p.name for p in out.iterdir())
    assert gl.forecast(args) == 0
    assert sorted(p.name for p in out.iterdir()) == before
    assert not (out / gl.FORECAST).exists()
    # the plan itself has no cut for them
    rep = _first(tmp_path / "view")
    meta = rep[["report_stamp", "report_ts_utc", "game_date"]].drop_duplicates()
    plan = gl.plan_games(
        sched[["espn_game_id", "tip_utc"]], meta, MIDNIGHT - pd.Timedelta(hours=10)
    )
    assert plan.cut.isna().all() and gl.signature(plan) == {}


def test_a_fit_prepare_did_not_make_today_is_not_used(tmp_path, league, capsys, monkeypatch):
    """prepare --cuts six on a day leaves fit_eve.joblib and fit_last.joblib of an earlier day on
    disk: they must not serve today's games."""
    out, sched = prepared_dir(tmp_path, league)
    monkeypatch.setattr(gl, "load_view_reports", lambda v, first_season=2024: _first(v))
    prepared = {"as_of": str(AS_OF), "games": 2, "cuts": {"eve": {"rows": 1}}}
    (out / gl.PREPARED).write_text(json.dumps(prepared))
    assert gl.fit_ready(out, prepared, "eve")
    assert not gl.fit_ready(out, prepared, "six")  # the file exists, today's prepare did not fit it
    (out / "fit_eve.joblib").unlink()
    assert not gl.fit_ready(out, prepared, "eve")
    before = sorted(q.name for q in out.iterdir())
    args = make_args(tmp_path, now=MIDNIGHT + pd.Timedelta(hours=16))  # the six fit's moment
    assert gl.forecast(args) == 0
    text = capsys.readouterr().out
    assert "no fit of" in text and "['six']" in text
    assert sorted(q.name for q in out.iterdir()) == before and not (out / gl.FORECAST).exists()


def test_a_saved_fit_of_another_day_is_refused(tmp_path):
    import joblib

    joblib.dump({"as_of": "2000-01-01"}, tmp_path / "fit_six.joblib")
    with pytest.raises(AssertionError):
        gl.load_fit(tmp_path, "six", AS_OF)
    joblib.dump({"as_of": str(AS_OF)}, tmp_path / "fit_six.joblib")
    assert gl.load_fit(tmp_path, "six", AS_OF)["as_of"] == str(AS_OF)


def test_watch_makes_no_request_once_every_game_has_tipped(tmp_path, league, monkeypatch):
    out, sched = prepared_dir(tmp_path, league)

    def no_request(args, now):
        raise RuntimeError("the watch asked for a report after the last tip")

    monkeypatch.setattr(gl, "live_report", no_request)
    args = make_args(tmp_path, now=sched.tip_utc.max() + pd.Timedelta(minutes=1))
    args.command, args.report_from = "watch", "latest"
    before = {q.name: q.read_bytes() for q in out.iterdir()}
    assert gl.watch(args) == 0
    assert {q.name: q.read_bytes() for q in out.iterdir()} == before


def test_guard_out_refuses_the_frozen_folders():
    for bad in ("data/tidy_long/x", "data/sameday/y", "data/gameday/z"):
        with pytest.raises(ValueError):
            gl.guard_out(bad)
    assert gl.guard_out("data/gameday_live/smoke")


# ---------------------------------------------------------------------------------- the schema

TABLE_COLUMNS = [
    "as_of", "season", "espn_game_id", "espn_player_id", "player_name", "team", "opponent",
    "venue", "game_date", "tip_utc", "tip_et", "days_ahead", "forecast_kind", "cut",
    "report_stamp", "report_utc", "team_submitted", "report_state", "listed_out",
    "starters_chance", "appear_chance", "made_utc",
]  # fmt: skip


def synthetic_table():
    n = 3
    frame = pd.DataFrame(
        {
            "espn_game_id": ["g1"] * n,
            "espn_player_id": ["p1", "p2", "p3"],
            "player_name": ["A", "B", "C"],
            "team": ["Team A"] * n,
            "opponent": ["Team B"] * n,
            "tip_utc": [TIP] * n,
            "season": [2024] * n,
            "season_type": [2] * n,
            "home": [1.0] * n,
            "team_submitted": [1.0, 1.0, 0.0],
            "own_state": [0.0, 5.0, np.nan],
            "starters_chance": [0.9, 0.1, np.nan],
            "own_appear_chance": [0.99, 0.0, np.nan],
        }
    )
    preds = frame[["espn_game_id", "espn_player_id"]].copy()
    preds["pred_minutes"] = [30.0, 5.0, 12.0]
    for s in ("pts", "reb", "ast", "fg3m"):
        preds[f"pred_{s}"] = [10.0, 1.0, 4.0]
    q = {s: np.tile(np.array([1, 2, 3, 4, 5]), (n, 1)) for s in gl.SERIES}
    names = ["pts_20plus", "pts_30plus", "reb_10plus", "ast_10plus", "fg3m_3plus"]
    chances = pd.DataFrame({f"chance_{c}": [0.5] * n for c in names})
    chances["chance_double_double"] = 0.1
    chances["chance_triple_double"] = 0.01
    plan = pd.DataFrame(
        {"espn_game_id": ["g1"], "tip_utc": [TIP], "game_date": [AS_OF],
         "report_stamp": ["s1"], "report_utc": [MIDNIGHT + pd.Timedelta(hours=10)],
         "cut": ["six"]}
    )  # fmt: skip
    return gl.make_table(frame, preds, q, chances, plan, AS_OF, "2026-12-03 17:00 UTC")


def test_output_schema():
    t = synthetic_table()
    assert list(t.columns[: len(TABLE_COLUMNS) - 1]) == TABLE_COLUMNS[:-1]
    assert t.columns[-1] == "made_utc"
    for s in ("minutes", "pts", "reb", "ast", "fg3m", "ptsreb", "ptsrebast"):
        assert f"{s}_mean" in t
        for lv in ("q10", "q25", "q50", "q75", "q90"):
            assert f"{s}_{lv}" in t and t[f"{s}_{lv}"].dtype.kind == "i"  # whole numbers
    assert sum(c.startswith("chance_") for c in t) == 7
    assert t.made_utc.iloc[0] == "2026-12-03 17:00 UTC"
    assert t.forecast_kind.eq("gameday").all() and t.cut.eq("six").all()
    assert t.venue.eq("home").all() and t.tip_et.iloc[0] == "18:30"
    assert list(t.report_state) == ["", "Out", ""]
    assert list(t.listed_out) == [False, True, False]
    assert list(t.team_submitted) == [True, True, False]
    assert not t.duplicated(["espn_game_id", "espn_player_id"]).any()
    assert t.columns[-2] == "returning" and not t.returning.any()
    assert all(str(c).isascii() for c in t.columns)
    gl.check_table(t, pd.DataFrame({"espn_game_id": ["g1"], "cut": ["six"]}))
    info = {"as_of": str(AS_OF), "built_utc": "x"}
    body = json.loads(gl.to_json(t, info))
    assert body["as_of"] == str(AS_OF) and len(body["rows"]) == 3
    assert gl.to_json(t, info).isascii()
    assert "assert_no_targets" and not any(c in t for c in ("pts", "minutes", "reb"))  # no outcome


def test_dates_are_plain(league):
    assert isinstance(AS_OF, date)
    assert gl.new_seasons(date(2026, 12, 3)) == [2026, 2027]
    assert gl.new_seasons(date(2026, 7, 1)) == [2026]


def test_prepare_refreshes_the_reports_first_and_still_fits_when_that_fails(
    tmp_path, monkeypatch, capsys
):
    """prepare --refresh-reports: the reports refresh runs before the fit and under the lock; a
    refresh problem is recorded, the fit still runs, and the exit code is 4."""
    from nbaprops import gamedayreports as gr

    order = []
    result = {"ok": True, "problems": [], "pull": {"got": 3, "requests this run": 4},
              "parse": {"files read this run": 3}, "seconds": 1.0}  # fmt: skip
    monkeypatch.setattr(gr, "refresh", lambda *a, **k: order.append("refresh") or dict(result))
    monkeypatch.setattr(gl, "prepare", lambda args: order.append("fit") or 0)
    tidy, out = tmp_path / "tidy", tmp_path / "gameday_live"
    tidy.mkdir()
    argv = ["prepare", "--as-of", "2026-12-03", "--tidy-dir", str(tidy), "--out-dir", str(out),
            "--reports-dir", str(tmp_path / "view"), "--data-dir", str(tmp_path)]  # fmt: skip
    assert gl.main(argv) == 0 and order == ["fit"]  # without the option nothing is refreshed
    order.clear()
    assert gl.main([*argv, "--refresh-reports"]) == 0 and order == ["refresh", "fit"]
    saved = json.loads((out / gl.REPORTS_REFRESH).read_text())
    assert saved["ok"] and saved["as_of"] == "2026-12-03"
    result.update(ok=False, problems=["pull stopped: 429"])
    order.clear()
    assert gl.main([*argv, "--refresh-reports"]) == 4 and order == ["refresh", "fit"]
    assert "WARN: reports refresh: pull stopped: 429" in capsys.readouterr().out

    def broken(*a, **k):
        raise ModuleNotFoundError("No module named 'pdfplumber'")

    monkeypatch.setattr(gr, "refresh", broken)
    order.clear()
    assert gl.main([*argv, "--refresh-reports"]) == 4 and order == ["fit"]
    assert "pdfplumber" in json.loads((out / gl.REPORTS_REFRESH).read_text())["problems"][0]
    # a failed fit keeps its own exit code
    monkeypatch.setattr(gl, "prepare", lambda args: 1)
    assert gl.main([*argv, "--refresh-reports"]) == 1


def test_a_live_report_joins_the_view_with_one_id_type(tmp_path, monkeypatch):
    """A freshly matched live report carries ids as Python objects (None for a name with no
    player) and the view carries strings. Left mixed, the join to the box scores' string ids
    stopped the first live forecast on the Mini (2026-12-14)."""
    ts = pd.Timestamp("2026-12-03 19:30", tz="UTC")
    view = pd.DataFrame(
        {
            "report_stamp": ["2026-12-02_11_45PM"],
            "report_ts_utc": [ts - pd.Timedelta(hours=15)],
            "game_date": [pd.Timestamp("2026-12-03")],
            "team": ["Team A"],
            "status": ["Out"],
            "pid": ["10"],
            "reason_cat": ["injury or illness"],
        }
    ).astype({c: "str" for c in gl.REPORT_TEXT})
    live = pd.DataFrame(
        {
            "report_stamp": ["2026-12-03_02_30PM"] * 2,
            "report_ts_utc": [ts, ts],
            "game_date": [pd.Timestamp("2026-12-03")] * 2,
            "team": ["Team A", "Team A"],
            "status": ["Questionable", "Out"],
            "pid": pd.Series(["11", None], dtype=object),
            "reason_cat": ["rest", "injury or illness"],
        }
    )
    (tmp_path / "injhist_matched.parquet").write_bytes(b"")
    monkeypatch.setattr(gl, "load_view_reports", lambda d: view)
    rep = gl.reports_for(tmp_path, ts, live)
    assert len(rep) == 3 and rep.pid.dtype == view.pid.dtype
    assert rep.pid.isna().tolist() == [False, False, True]
    ids = pd.DataFrame({"pid": pd.Series(["10", "11"], dtype="str"), "x": [1, 2]})
    assert rep.merge(ids, on="pid").x.tolist() == [1, 2]
    only_live = gl.reports_for(None, ts, live)
    assert only_live.pid.dtype == view.pid.dtype and len(only_live) == 2


def _report(rows):
    cols = ["report_stamp", "report_ts_utc", "game_date", "team", "status", "pid", "reason_cat"]
    day = pd.Timestamp(AS_OF)
    out = pd.DataFrame(
        [(stamp, MIDNIGHT + pd.Timedelta(hours=h), day, team, status, pid, "injury or illness")
         for stamp, h, team, status, pid in rows], columns=cols)  # fmt: skip
    return out


def test_a_returning_regular_gets_a_row_only_when_the_report_clears_him():
    back = pd.DataFrame(
        {
            "espn_game_id": ["g1"] * 4 + ["g2"],
            "team": ["A", "A", "A", "B", "C"],
            "espn_player_id": ["out", "quest", "unlisted", "late", "nogame"],
            "tip_utc": [TIP] * 4 + [TIP + pd.Timedelta(days=1)],  # g2 is tomorrow
        }
    )
    rep = _report(
        [
            ("s1", 10, "A", "Out", "out"),
            ("s1", 10, "A", "Questionable", "quest"),
            ("s1", 10, "B", "Not Yet Submitted", "None"),
            # a later report: B has submitted and lists nobody of ours; A's man is upgraded
            ("s2", 15, "A", "Probable", "out"),
            ("s2", 15, "A", "Questionable", "quest"),
            ("s2", 15, "B", "Out", "someone else"),
        ]
    )
    early = MIDNIGHT + pd.Timedelta(hours=11)
    seen = rep[rep.report_ts_utc <= early]
    # listed Out: no; Questionable: yes; not listed on a submitted report: yes; team not yet
    # submitted: no; a game whose day no report carries yet: no
    assert gl.cleared_returning(back, seen, early).tolist() == [False, True, True, False, False]
    late = MIDNIGHT + pd.Timedelta(hours=16)
    assert gl.cleared_returning(back, rep, late).tolist() == [True, True, True, True, False]
    assert gl.cleared_returning(back.iloc[:0], rep, late).tolist() == []


def test_a_report_after_now_never_clears_a_returning_regular():
    back = pd.DataFrame(
        {"espn_game_id": ["g1"], "team": ["A"], "espn_player_id": ["x"], "tip_utc": [TIP]}
    )
    rep = _report([("s2", 15, "A", "Available", "x")])
    early = MIDNIGHT + pd.Timedelta(hours=11)
    assert gl.cleared_returning(back, rep, early).tolist() == [False]
