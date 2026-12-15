"""Daily forecast: stale-data refusal and --allow-stale, the archive, atomic writes, the injury
list's freshness label and shift, the columns the module docstring promises, and a small run
end to end with the heavy week-ahead fits replaced by stand-ins (no network, no model fit)."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import absent, daily, refresh, weeksheet  # noqa: E402

AS_OF = date(2026, 12, 11)
NOW = "2026-12-11 09:30"  # 04:30 Eastern
D1, D2 = date(2026, 12, 9), date(2026, 12, 10)
SERIES_KEYS = [weeksheet.skey(s) for s in daily.SERIES]


def tip(day: date, hour: int = 0) -> pd.Timestamp:
    """7 pm Eastern on `day` plus `hour`, in UTC."""
    return pd.Timestamp(day.isoformat(), tz="UTC") + pd.Timedelta(hours=24 + hour)


def make_tidy(tmp_path: Path, through: date = D2) -> Path:
    """A tidy dir whose games and features end on `through`, with the files run() checks."""
    tidy = tmp_path / "tidy"
    tidy.mkdir()
    days = [through - timedelta(days=k) for k in range(3)]
    games = pd.DataFrame(
        {
            "espn_game_id": [f"g{d:%m%d}" for d in days],
            "tip_utc": [tip(d) for d in days],
            "season_type": 2,
            "home_team": "Philadelphia 76ers",
            "away_team": "New York Knicks",
        }
    )
    games.to_parquet(tidy / "games.parquet", index=False)
    games[["tip_utc"]].to_parquet(tidy / "features_wide.parquet", index=False)
    pd.DataFrame({"name": ["f"], "group": ["form"]}).to_parquet(
        tidy / "features_wide_dictionary.parquet", index=False
    )
    (tidy / "kept_features_ahead_minutes.txt").write_text("f\n")
    (tidy / "tuned_settings_ahead.json").write_text("{}")
    return tidy


def boards(tmp_path: Path, spec: dict) -> refresh.Stored:
    """Stored scoreboards: {day: [(id, status), ...]} written as ESPN-like JSON files."""
    stored = refresh.Stored()
    for day, events in spec.items():
        path = tmp_path / f"board_{day:%Y%m%d}.json"
        body = {"events": [{"id": g, "status": {"type": {"name": s}}} for g, s in events]}
        path.write_text(json.dumps(body))
        stored.boards[day] = ("2026-12-11T08:00:00+00:00", str(path))
    return stored


@pytest.fixture(autouse=True)
def small_league(monkeypatch):
    # three games of two clubs, not the 100 a real club needs (as in test_refresh)
    monkeypatch.setattr(daily.refresh.wide, "REAL_TEAM_GAMES", 1)


@pytest.fixture
def fresh_boards(tmp_path, monkeypatch):
    stored = boards(tmp_path, {D1: [("g1209", "STATUS_FINAL")], D2: [("g1210", "STATUS_FINAL")]})
    monkeypatch.setattr(daily.refresh, "read_stored", lambda dirs: stored)
    return stored


# --------------------------------------------------------------------------- freshness


def test_fresh_when_the_tables_hold_the_last_finished_day(tmp_path):
    tidy = make_tidy(tmp_path)
    stored = boards(tmp_path, {D2: [("g1210", "STATUS_FINAL")]})
    f = daily.freshness(tidy, [], AS_OF, stored)
    assert not f["stale"] and f["data_through"] == "2026-12-10"
    assert f["last_finished_day_seen"] == "2026-12-10"


def test_stale_when_a_later_day_has_finished_games(tmp_path):
    tidy = make_tidy(tmp_path, through=D1)
    stored = boards(tmp_path, {D2: [("g1210", "STATUS_FINAL")]})
    f = daily.freshness(tidy, [], AS_OF, stored)
    assert f["stale"] and "2026-12-10 had 1 finished games" in f["reasons"][0]


def test_stale_when_a_finished_game_is_missing_from_the_games(tmp_path):
    tidy = make_tidy(tmp_path)
    stored = boards(tmp_path, {D2: [("g1210", "STATUS_FINAL"), ("other", "STATUS_FINAL")]})
    f = daily.freshness(tidy, [], AS_OF, stored)
    assert f["stale"] and "not in games.parquet" in f["reasons"][0]


def test_unknown_day_is_stale_unless_refresh_info_covers_it(tmp_path):
    tidy = make_tidy(tmp_path, through=D1)
    f = daily.freshness(tidy, [], AS_OF, refresh.Stored())  # D2: no board, no refresh_info
    assert f["stale"] and f["unknown_days"] == ["2026-12-10"]
    info = {"window": ["2026-12-03", "2026-12-10"], "newest_finished_day": "2026-12-09"}
    (tidy / refresh.INFO_NAME).write_text(json.dumps(info))
    assert not daily.freshness(tidy, [], AS_OF, refresh.Stored())["stale"]  # an off day
    info["days_without_scoreboard"] = ["2026-12-10"]
    (tidy / refresh.INFO_NAME).write_text(json.dumps(info))
    assert daily.freshness(tidy, [], AS_OF, refresh.Stored())["stale"]


def test_a_day_with_games_not_over_is_unknown(tmp_path):
    tidy = make_tidy(tmp_path, through=D1)
    stored = boards(tmp_path, {D2: [("g1210", "STATUS_IN_PROGRESS")]})
    assert daily.freshness(tidy, [], AS_OF, stored)["unknown_days"] == ["2026-12-10"]
    stored = boards(tmp_path, {D2: [("g1210", "STATUS_POSTPONED")]})
    assert not daily.freshness(tidy, [], AS_OF, stored)["stale"]


def test_features_behind_the_games_are_stale(tmp_path):
    tidy = make_tidy(tmp_path)
    pd.DataFrame({"tip_utc": [tip(D1)]}).to_parquet(tidy / "features_wide.parquet", index=False)
    f = daily.freshness(tidy, [], AS_OF, boards(tmp_path, {D2: [("g1210", "STATUS_FINAL")]}))
    assert f["stale"] and "features_wide ends on 2026-12-09" in f["reasons"][0]


# --------------------------------------------------------------------------- injury list


def injury_table(last_seen: str) -> pd.DataFrame:
    ts = pd.Timestamp(last_seen, tz="UTC")
    return pd.DataFrame(
        {
            "snapshot_ts": ts - pd.Timedelta(hours=1),
            "last_seen_ts": ts,
            "team": "Philadelphia 76ers",
            "espn_player_id": ["p1", "p2"],
            "player_name": ["Out Guy", "Day Guy"],
            "player_key": ["out guy", "day guy"],
            "status": ["Out", "Day-To-Day"],
            "status_abbr": ["O", "DD"],
            "fantasy_status": ["OUT", "GTD"],
            "injury_type": ["Knee", "Ankle"],
            "location": "",
            "side": "",
            "detail": "",
            "return_date": [pd.Timestamp("2026-12-20", tz="UTC"), pd.NaT],
            "updated_at": ts - pd.Timedelta(hours=2),
            "short_comment": ["out a while", "questionable"],
            "injury_id": ["i1", "i2"],
        }
    )


def test_injury_list_freshness_is_labelled():
    now = pd.Timestamp(NOW, tz="UTC").to_pydatetime()
    _, state = daily.list_state(injury_table("2026-12-11 08:00"), now)
    assert state["used"] and not state["stale"] and state["age_hours"] == 1.5
    _, state = daily.list_state(injury_table("2026-12-05 12:28"), now)
    assert state["used"] and state["stale"] and state["age_hours"] > 24 * 5
    _, state = daily.list_state(None, now)
    assert state == {"used": False}


# --------------------------------------------------------------------------- a small run


def fake_built(as_of: date = AS_OF) -> weeksheet.Built:
    """Two games, three players each; ranges carry the player's number so a mix-up shows."""
    recs = []
    for g, day in (("n1", as_of), ("n2", as_of + timedelta(days=1))):
        for i, (pid, team, opp, venue) in enumerate(
            [("p1", "Philadelphia 76ers", "New York Knicks", "home"),
             ("p3", "Philadelphia 76ers", "New York Knicks", "home"),
             ("p4", "New York Knicks", "Philadelphia 76ers", "away")]
        ):  # fmt: skip
            recs.append({"espn_game_id": g, "espn_player_id": pid, "player_name": f"Name {pid}",
                         "team": team, "opponent": opp, "venue": venue, "game_date": str(day),
                         "tip_et": f"Fri {day} 19:00", "days_ahead": (day - as_of).days,
                         "n": 10 + i})  # fmt: skip
    sheet = pd.DataFrame(recs)
    for k in SERIES_KEYS:
        for j, lv in enumerate(daily.LEVELS):
            sheet[f"{k}_cur_{lv}"] = sheet.n + 2 * j
            sheet[f"{k}_simB_{lv}"] = sheet.n + 2 * j
        sheet[f"{k}_mean"] = sheet.n + 4.0
    for stat, k in weeksheet.CHANCES:
        sheet[f"chance_{stat}_{k}plus"] = 0.1
    sheet["chance_double_double"] = sheet["chance_triple_double"] = 0.01
    for flag in ("starter_out", "own_out", "role_change", "rest_disadvantage", "role_in_question"):
        sheet[flag] = False
    sheet = sheet.drop(columns="n")
    rows = sheet[["espn_game_id", "espn_player_id"]].assign(
        tip_utc=[tip(date.fromisoformat(d)) for d in sheet.game_date], season=2027
    )
    finfo = {"train_rows": 100, "oos_rows": 50, "oos_seasons": [2021, 2025],
             "calibration_season": 2025, "range_shapes": {}}  # fmt: skip
    span = {"first_game_day": "2018-10-16", "last_game_day": "2026-12-10", "seasons": [2019, 2027]}
    return weeksheet.Built(
        sheet, {}, rows, pd.DataFrame({"espn_game_id": ["n1", "n2"]}), None, None, None,
        finfo, True, "walkforward_ahead_tuned.parquet", span,
    )  # fmt: skip


@pytest.fixture
def stubs(monkeypatch):
    """The heavy parts replaced: build_sheet returns fake_built, run_scenarios names p1 out and
    shifts p3 (his teammate) by a known effect. Records the arguments build_sheet got."""
    calls = {}

    def build(tidy, as_of, days, draws, jobs, tuned, allow, with_reasons, lap=None, curves=False):
        calls["build"] = {"allow_after_2025": allow, "with_reasons": with_reasons, "as_of": as_of,
                          "curves": curves}  # fmt: skip
        return fake_built(as_of)

    def scen(tidy, as_of, rows, schedule, listed, draws, last_season, tuned, walk, lap=print,
             preds=None):  # fmt: skip
        calls["scen"] = {"listed": sorted(listed.espn_player_id), "last_season": last_season}
        names = ["minutes", "pts", "reb", "ast", "fg3m"]
        t = pd.DataFrame({"espn_game_id": ["n1"], "espn_player_id": ["p3"],
                          "out_names": ["Out Guy"]})  # fmt: skip
        for s in names:
            t[f"{s}_base_mean"], t[f"{s}_out_mean"] = 10.0, 12.0  # effect +2 on each
        return t, [{"espn_game_id": "n1", "team": "Philadelphia 76ers", "counted": ["Out Guy"],
                    "not_in_rotation": []}], 2  # fmt: skip

    monkeypatch.setattr(daily.weeksheet, "build_sheet", build)
    monkeypatch.setattr(daily.absent, "run_scenarios", scen)
    return calls


def run_daily(tidy, out, *extra, now=NOW, as_of=AS_OF):
    argv = ["--tidy-dir", str(tidy), "--out-dir", str(out), "--as-of", str(as_of),
            "--now", now, *extra]  # fmt: skip
    return daily.main(argv)


def test_stale_tables_refuse_and_allow_stale_runs_labelled(tmp_path, monkeypatch, stubs, capsys):
    tidy, out = make_tidy(tmp_path, through=D1), tmp_path / "site"
    stored = boards(tmp_path, {D2: [("g1210", "STATUS_FINAL")]})
    monkeypatch.setattr(daily.refresh, "read_stored", lambda dirs: stored)
    assert run_daily(tidy, out) == 1
    text = capsys.readouterr().out
    assert "FAIL: STALE tables" in text and "build" not in stubs
    assert sorted(p.name for p in out.iterdir()) == [daily.LAST_RUN]
    assert json.loads((out / daily.LAST_RUN).read_text())["status"] == "FAIL"
    assert run_daily(tidy, out, "--allow-stale") == 0
    info = json.loads((out / daily.INFO_NAME).read_text())
    assert info["stale"] and info["freshness"]["reasons"]
    assert any(w.startswith("STALE") for w in info["warnings"])


def test_small_run_end_to_end(tmp_path, fresh_boards, stubs, capsys):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"
    injury_table("2026-12-11 08:00").to_parquet(tidy / "injuries.parquet", index=False)
    assert run_daily(tidy, out) == 0, capsys.readouterr().out
    # the test-season guard is passed on purpose; reasons only on request
    assert stubs["build"]["allow_after_2025"] is True and stubs["build"]["with_reasons"] is False
    assert stubs["scen"] == {"listed": ["p1", "p2"], "last_season": 10**4}
    t = pd.read_parquet(out / daily.OUT_NAME)
    assert len(t) == 6 and not t.duplicated(["espn_game_id", "espn_player_id"]).any()
    by = t.set_index(["espn_game_id", "espn_player_id"])
    # p1 is listed Out (return after both games): marked out, range still there, shifted
    assert by.loc[("n1", "p1"), "injury_out"] and by.loc[("n1", "p1"), "injury_status"] == "Out"
    assert not by.loc[("n1", "p1"), "injury_list_stale"]
    # p3, teammate of p1 in n1: effect +2 on each stat, shift = full + share x 2
    want = absent.adjust_shift("pts", {"pts": 2.0})
    assert by.loc[("n1", "p3"), "pts_shift"] == pytest.approx(want)
    assert by.loc[("n1", "p3"), "teammates_out"] == "Out Guy"
    assert by.loc[("n1", "p3"), "absence_effect_pts"] == 2.0
    usual = [int(by.loc[("n1", "p3"), f"pts_cur_{lv}"]) for lv in daily.LEVELS]
    got = [int(by.loc[("n1", "p3"), f"pts_{lv}"]) for lv in daily.LEVELS]
    assert got == absent.moved(usual, [want] * 5)
    # everyone else: the full amount only
    assert by.loc[("n1", "p4"), "pts_shift"] == pytest.approx(absent.adjust_shift("pts"))
    assert by.loc[("n1", "p4"), "teammates_out"] == ""
    # json mirrors the parquet; info says what was fitted and how fresh the list is
    body = json.loads((out / daily.JSON_NAME).read_text())
    assert body["as_of"] == "2026-12-11" and len(body["rows"]) == 6
    assert body["columns"] == list(t.columns)
    info = json.loads((out / daily.INFO_NAME).read_text())
    assert info["data_through"] == "2026-12-10" and not info["stale"]
    assert info["model"]["train_span"]["seasons"] == [2019, 2027]
    assert info["by_game_day"] == {"2026-12-11": {"games": 1, "rows": 3},
                                   "2026-12-12": {"games": 1, "rows": 3}}  # fmt: skip
    assert info["injury_list"]["used"] and not info["injury_list"]["stale"]
    assert info["injury_rows"]["teammates_shifted"] == 1
    (out / daily.JSON_NAME).read_text().encode("ascii")


def test_documented_columns_are_present(tmp_path, fresh_boards, stubs):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"
    injury_table("2026-12-11 08:00").to_parquet(tidy / "injuries.parquet", index=False)
    assert run_daily(tidy, out) == 0
    cols = set(pd.read_parquet(out / daily.OUT_NAME).columns)
    fixed = ["as_of", "season", "espn_game_id", "espn_player_id", "player_name", "team",
             "opponent", "venue", "game_date", "tip_utc", "tip_et", "days_ahead",
             "injury_listed", "injury_status", "injury_type", "injury_return", "injury_comment",
             "injury_season_out", "injury_out", "teammates_out", "injury_list_utc",
             "injury_list_stale", "chance_pts_20plus", "chance_double_double"]  # fmt: skip
    assert set(fixed) <= cols
    for k in SERIES_KEYS:
        assert f"{k}_shift" in cols and f"{k}_mean" in cols
        for lv in daily.LEVELS:
            assert {f"{k}_{lv}", f"{k}_cur_{lv}", f"{k}_simB_{lv}"} <= cols
    for s in ("minutes", "pts", "reb", "ast", "fg3m"):
        assert f"absence_effect_{s}" in cols
    for c in fixed:
        assert c in daily.__doc__  # documented in the module docstring
    for pattern in (
        "<series>_<level>",
        "<series>_shift",
        "<series>_cur_<level>",
        "<series>_simB_<level>",
        "<series>_mean",
        "absence_effect_<stat>",
    ):
        assert pattern in daily.__doc__


def test_stale_injury_list_is_applied_and_labelled(tmp_path, fresh_boards, stubs):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"
    injury_table("2026-12-05 12:28").to_parquet(tidy / "injuries.parquet", index=False)
    assert run_daily(tidy, out) == 0
    t = pd.read_parquet(out / daily.OUT_NAME)
    assert t.injury_list_stale.all() and t.injury_out.any()
    info = json.loads((out / daily.INFO_NAME).read_text())
    assert info["injury_list"]["stale"]
    assert any("injury list STALE" in w for w in info["warnings"])


def test_no_injury_list_means_no_shift(tmp_path, fresh_boards, stubs):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"
    assert run_daily(tidy, out) == 0
    t = pd.read_parquet(out / daily.OUT_NAME)
    assert (t[[f"{k}_shift" for k in SERIES_KEYS]].to_numpy() == 0).all()
    assert (t.pts_q50 == t.pts_cur_q50).all() and not t.injury_listed.any()
    assert "scen" not in stubs


def test_archive_keeps_each_days_first_run_and_never_deletes(
    tmp_path, fresh_boards, stubs, monkeypatch
):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"
    assert run_daily(tidy, out) == 0
    arch = out / daily.ARCHIVE
    first = (arch / "forecast_2026-12-11.parquet").read_bytes()
    assert run_daily(tidy, out, now="2026-12-11 21:30") == 0  # second run, same as-of day
    assert (arch / "forecast_2026-12-11.parquet").read_bytes() == first
    # next day: tables through the 11th, so the boards must show it
    stored = boards(tmp_path, {date(2026, 12, 11): [("g1211", "STATUS_FINAL")]})
    monkeypatch.setattr(daily.refresh, "read_stored", lambda dirs: stored)
    g = pd.read_parquet(tidy / "games.parquet")
    new = g.iloc[[0]].assign(espn_game_id="g1211", tip_utc=tip(date(2026, 12, 11)))
    pd.concat([g, new]).to_parquet(tidy / "games.parquet", index=False)
    pd.concat([g, new])[["tip_utc"]].to_parquet(tidy / "features_wide.parquet", index=False)
    assert run_daily(tidy, out, now="2026-12-12 09:30", as_of=date(2026, 12, 12)) == 0
    names = sorted(p.name for p in arch.iterdir())
    assert names == ["forecast_2026-12-11.parquet", "forecast_2026-12-12.parquet",
                     "forecast_info_2026-12-11.json", "forecast_info_2026-12-12.json"]  # fmt: skip
    assert (arch / "forecast_2026-12-11.parquet").read_bytes() == first
    assert json.loads((out / daily.INFO_NAME).read_text())["as_of"] == "2026-12-12"


def test_archive_previous_copies_a_day_the_archive_lacks(tmp_path):
    out = tmp_path / "site"
    out.mkdir()
    pd.DataFrame({"a": [1]}).to_parquet(out / daily.OUT_NAME)
    (out / daily.INFO_NAME).write_text(json.dumps({"as_of": "2026-12-01"}))
    assert daily.archive_previous(out) == "2026-12-01"
    assert daily.archive_previous(out) is None  # already there: not replaced
    assert (out / daily.ARCHIVE / "forecast_2026-12-01.parquet").exists()


def test_a_crash_while_writing_keeps_the_old_files(tmp_path, fresh_boards, stubs, monkeypatch):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"
    assert run_daily(tidy, out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}

    def boom(table, info):
        raise OSError("disk full")

    monkeypatch.setattr(daily, "to_json", boom)
    assert run_daily(tidy, out, now="2026-12-11 21:30") == 1
    after = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert after[daily.JSON_NAME] == before[daily.JSON_NAME]
    assert after[daily.INFO_NAME] == before[daily.INFO_NAME]
    assert not [p for p in out.rglob(f"{refresh.TMP_PREFIX}*")]  # no temp file left
    assert json.loads(after[daily.LAST_RUN])["status"] == "FAIL"


def test_write_atomic_uses_a_temp_file_then_rename(tmp_path, monkeypatch):
    seen = []
    real = daily.refresh.commit

    def spy(pending):
        for tmp, path in pending:
            seen.append((tmp.name, tmp.exists(), path.exists()))
        real(pending)

    monkeypatch.setattr(daily.refresh, "commit", spy)
    path = tmp_path / "x.json"
    daily.write_atomic("{}", path)
    assert seen == [(f"{refresh.TMP_PREFIX}x.json", True, False)] and path.read_text() == "{}"


def test_lock_held_by_a_refresh_exits_3(tmp_path, stubs):
    tidy = make_tidy(tmp_path)
    with refresh.locked(tidy) as ok:
        assert ok
        assert run_daily(tidy, tmp_path / "site") == 3


def test_scheduled_game_without_rows_fails(tmp_path, fresh_boards, stubs, monkeypatch, capsys):
    tidy, out = make_tidy(tmp_path), tmp_path / "site"

    def build(*a, **k):
        b = fake_built()
        b.schedule = pd.DataFrame({"espn_game_id": ["n1", "n2", "n3"]})
        return b

    monkeypatch.setattr(daily.weeksheet, "build_sheet", build)
    assert run_daily(tidy, out) == 1
    assert "1 scheduled games have no player row" in capsys.readouterr().out
    assert not (out / daily.OUT_NAME).exists()


def test_now_default_is_eastern_today():
    args = daily.parse_args([])
    assert args.as_of is None and args.days == 7 and args.out_dir == Path("data/site_build")
    now = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)  # 22:00 Eastern on the 11th
    assert now.astimezone(daily.ET).date() == date(2026, 12, 11)
    assert np.isclose(daily.INJURY_FRESH_HOURS, 6.0)
