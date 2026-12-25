"""Health check: made-up status files in tmp_path; base dependencies only."""

from __future__ import annotations

import json
import os
import plistlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nbaprops import health

ROOT = Path(__file__).resolve().parents[1]
# Wednesday 2026-12-23 12:35 UTC = 07:35 ET
NOW = datetime(2026, 12, 23, 12, 35, tzinfo=UTC)
MONDAY = datetime(2026, 12, 21, 12, 35, tzinfo=UTC)


def iso(t: datetime) -> str:
    return t.isoformat()


def set_mtime(path: Path, t: datetime) -> None:
    os.utime(path, (t.timestamp(), t.timestamp()))


def manifest_line(source, t, request="GET x", status="200"):
    return f"{source},{iso(t)},{status},1,0,{request},data/raw/{source}/x.json\n"


def build(root: Path, now: datetime = NOW) -> Path:
    """A healthy data folder as of `now` (a quiet morning, no game in progress)."""
    d = root
    for sub in ("tidy_long", "site_build", "gameday_live", "ingame_shadow", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    today = str(now.astimezone(health.ET).date())
    (d / "tidy_long" / "refresh_info.json").write_text(
        json.dumps(
            {
                "run_at_utc": iso(now - timedelta(hours=4)),
                "status": "OK",
                "fail_reasons": [],
                "newest_finished_day": "2026-12-22",
            }
        )
    )
    (d / "site_build" / "forecast_info.json").write_text(
        json.dumps({"as_of": today, "stale": False, "warnings": [], "freshness": {"reasons": []}})
    )
    (d / "site_build" / "site_info.json").write_text(
        json.dumps(
            {
                "built_utc": (now - timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M UTC"),
                "warnings": [],
            }
        )
    )
    (d / "gameday_live" / "prepared.json").write_text(json.dumps({"as_of": today}))
    (d / "gameday_live" / "reports_refresh.json").write_text(
        json.dumps({"ok": True, "problems": []})
    )
    (d / "gameday_live" / "gameday_last_run.json").write_text(
        json.dumps({"status": "OK", "run_at_utc": iso(now - timedelta(minutes=3))})
    )
    rows = "source,fetched_at,status,row_count,request_cost,request,path\n"
    rows += manifest_line("odds_api", now - timedelta(days=1))
    rows += manifest_line("odds_api", now - timedelta(minutes=5))
    rows += manifest_line("espn_injuries", now - timedelta(minutes=12), status="200 unchanged")
    rows += manifest_line(
        "espn_live", now - timedelta(hours=8), "GET summary event=1 (A @ B) [final]"
    )
    (d / "manifest.csv").write_text(rows)
    for name in health.LOG_LIMITS:
        p = d / "logs" / f"{name}.log"
        p.write_text(
            "stuff\nodds_api: spent today 10/810, remaining on plan 8000 (floor 2000)\n"
            "failures: 0\n"
        )
        set_mtime(p, now - timedelta(minutes=2))
    return d


def run(d: Path, now: datetime = NOW, **kw):
    checks = health.run_checks(d, now, use_launchctl=False, **kw)
    return {c.name: c for c in checks}, health.summarize(checks, now)


def test_healthy_folder_is_quiet(tmp_path):
    d = build(tmp_path)
    by, status = run(d)
    assert {c.name for c in by.values() if c.level != health.OK} == set(), by
    assert status["status"] == "OK" and status["relay"] is False
    assert status["text"].startswith("OK 2026-12-23 07:35 ET")
    assert len(by) == len(health.CHECKS)  # the table lists every check
    assert set(by) == {name for name, *_ in health.CHECKS}


def test_monday_morning_relays_one_line(tmp_path):
    d = build(tmp_path, MONDAY)
    _, status = run(d, MONDAY)
    assert status["relay"] is True and status["status"] == "OK"
    assert status["text"].count("\n") == 0 and "all 15 checks passed" in status["text"]
    # Monday evening is quiet again
    evening = MONDAY.replace(hour=1) + timedelta(days=1)  # Monday 20:00 ET is Tuesday 01:00 UTC
    d2 = build(tmp_path / "e", evening)
    _, s2 = run(d2, evening)
    assert s2["relay"] is False


def test_refresh_failures(tmp_path):
    d = build(tmp_path)
    p = d / "tidy_long" / "refresh_info.json"
    info = json.loads(p.read_text())
    info["run_at_utc"] = iso(NOW - timedelta(hours=30))
    p.write_text(json.dumps(info))
    assert run(d)[0]["refresh"].level == health.FAIL
    info["run_at_utc"] = iso(NOW - timedelta(hours=4))
    info["status"] = "FAIL"
    info["fail_reasons"] = ["rows dropped"]
    p.write_text(json.dumps(info))
    c = run(d)[0]["refresh"]
    assert c.level == health.FAIL and "rows dropped" in c.message


def test_missing_files_are_fails_with_a_reason(tmp_path):
    d = build(tmp_path)
    (d / "tidy_long" / "refresh_info.json").unlink()
    (d / "manifest.csv").unlink()
    by, status = run(d)
    assert by["refresh"].level == health.FAIL and "file missing" in by["refresh"].message
    assert by["capture_row"].level == health.FAIL
    assert status["status"] == "FAIL" and status["relay"] is True


def test_forecast_not_today_and_warnings(tmp_path):
    d = build(tmp_path)
    p = d / "site_build" / "forecast_info.json"
    p.write_text(json.dumps({"as_of": "2026-12-22", "stale": False, "warnings": []}))
    assert run(d)[0]["daily_forecast"].level == health.FAIL
    p.write_text(
        json.dumps({"as_of": "2026-12-23", "stale": False, "warnings": ["two games unmatched"]})
    )
    c = run(d)[0]["daily_forecast"]
    assert c.level == health.WARN and "two games unmatched" in c.message
    p.write_text(json.dumps({"as_of": "2026-12-23", "stale": True, "warnings": []}))
    assert run(d)[0]["daily_forecast"].level == health.FAIL


def test_site_window_and_morning_rule(tmp_path):
    # 18:00 ET = 23:00 UTC, inside the window: built 4 hours ago fails
    now = datetime(2026, 12, 23, 23, 0, tzinfo=UTC)
    d = build(tmp_path, now)
    p = d / "site_build" / "site_info.json"
    p.write_text(
        json.dumps(
            {"built_utc": (now - timedelta(hours=4)).strftime("%Y-%m-%d %H:%M UTC"), "warnings": []}
        )
    )
    assert run(d, now)[0]["site_build"].level == health.FAIL
    # 20:30 ET is inside the window too: a build from 07:07 ET is stale
    evening = datetime(2026, 12, 24, 1, 30, tzinfo=UTC)
    p.write_text(json.dumps({"built_utc": "2026-12-23 12:07 UTC", "warnings": []}))
    assert run(d, evening)[0]["site_build"].level == health.FAIL
    # 06:30 ET, the morning run: last night's 22:25 build is not enough, today's 06:00 one is
    morning = datetime(2026, 12, 24, 11, 30, tzinfo=UTC)
    p.write_text(json.dumps({"built_utc": "2026-12-24 03:25 UTC", "warnings": []}))
    assert run(d, morning)[0]["site_build"].level == health.FAIL
    p.write_text(json.dumps({"built_utc": "2026-12-24 11:00 UTC", "warnings": []}))
    assert run(d, morning)[0]["site_build"].level == health.OK
    # 06:05 ET, before the grace ends: yesterday's builds still count
    p.write_text(json.dumps({"built_utc": "2026-12-24 03:25 UTC", "warnings": []}))
    assert run(d, datetime(2026, 12, 24, 11, 5, tzinfo=UTC))[0]["site_build"].level == health.OK
    # 23:30 ET is outside it: built since 06:00 today is enough
    late = datetime(2026, 12, 24, 4, 30, tzinfo=UTC)
    p.write_text(json.dumps({"built_utc": "2026-12-23 12:07 UTC", "warnings": ["w"]}))
    c = run(d, late)[0]["site_build"]
    assert c.level == health.WARN
    p.write_text(
        json.dumps({"built_utc": "2026-12-23 09:00 UTC", "warnings": []})
    )  # 04:00 ET, before 06:00
    assert run(d, late)[0]["site_build"].level == health.FAIL


def test_site_warning_about_the_gameday_forecast_is_expected_on_a_day_with_no_game(tmp_path):
    d = build(tmp_path)
    today = str(NOW.astimezone(health.ET).date())
    unused = "game-day forecast not used: it was not made today (Eastern)"

    def site(warnings):
        (d / "site_build" / "site_info.json").write_text(
            json.dumps(
                {
                    "built_utc": (NOW - timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M UTC"),
                    "warnings": warnings,
                }
            )
        )

    site([unused])
    assert run(d)[0]["site_build"].level == health.WARN  # a game day: still a warning
    (d / "gameday_live" / "prepared.json").write_text(json.dumps({"as_of": today, "games": 0}))
    assert run(d)[0]["site_build"].level == health.OK
    site([unused, "something else"])  # any other warning still shows
    c = run(d)[0]["site_build"]
    assert c.level == health.WARN and "something else" in c.message and "not used" not in c.message
    # prepared for another day says nothing about today
    (d / "gameday_live" / "prepared.json").write_text(
        json.dumps({"as_of": "2026-12-01", "games": 0})
    )
    site([unused])
    assert run(d)[0]["site_build"].level == health.WARN


def test_gameday_checks(tmp_path):
    d = build(tmp_path)
    (d / "gameday_live" / "prepared.json").write_text(json.dumps({"as_of": "2026-12-22"}))
    assert run(d)[0]["gameday_prepare"].level == health.FAIL
    (d / "gameday_live" / "prepared.json").write_text(json.dumps({"as_of": "2026-12-23"}))
    (d / "gameday_live" / "reports_refresh.json").write_text(
        json.dumps({"ok": False, "problems": ["parse"]})
    )
    assert run(d)[0]["gameday_prepare"].level == health.FAIL
    # watch: old run and old log
    (d / "gameday_live" / "gameday_last_run.json").write_text(
        json.dumps({"status": "OK", "run_at_utc": iso(NOW - timedelta(minutes=45))})
    )
    set_mtime(d / "logs" / "gamedaywatch.log", NOW - timedelta(minutes=45))
    assert run(d)[0]["gameday_watch"].level == health.FAIL
    # a fresh log alone keeps it alive (watch rewrites its files only on a change)
    set_mtime(d / "logs" / "gamedaywatch.log", NOW - timedelta(minutes=2))
    assert run(d)[0]["gameday_watch"].level == health.OK
    (d / "gameday_live" / "gameday_last_run.json").write_text(
        json.dumps({"status": "ERROR", "run_at_utc": iso(NOW)})
    )
    assert run(d)[0]["gameday_watch"].level == health.FAIL


def test_watch_is_quiet_after_the_last_tip(tmp_path):
    import pandas as pd

    # 20:30 ET; the last game tipped at 20:00 ET and watch last wrote at 19:48 ET
    now = datetime(2026, 12, 19, 1, 30, tzinfo=UTC)
    d = build(tmp_path, now)
    wrote = now - timedelta(minutes=42)
    (d / "gameday_live" / "gameday_last_run.json").write_text(
        json.dumps({"status": "OK", "run_at_utc": str(wrote)})
    )
    set_mtime(d / "logs" / "gamedaywatch.log", wrote)
    sched = d / "gameday_live" / "schedule.parquet"

    def tips(*ts):
        pd.DataFrame(
            {"espn_game_id": [str(i) for i in range(len(ts))], "tip_utc": list(ts)}
        ).to_parquet(sched)

    # no schedule to read: silence is a fault
    by, _ = run(d, now)
    assert by["gameday_watch"].level == health.FAIL
    assert "gamedaywatch.log written" in by["logs_recent"].message
    # every game has tipped and watch wrote up to the last tip: quiet, not a fault
    tips(pd.Timestamp(now - timedelta(minutes=90)), pd.Timestamp(now - timedelta(minutes=30)))
    by, _ = run(d, now)
    assert by["gameday_watch"].level == health.OK and "tipped" in by["gameday_watch"].message
    assert by["logs_recent"].level == health.OK
    # a game still to tip: watch should be writing
    tips(pd.Timestamp(now - timedelta(minutes=30)), pd.Timestamp(now + timedelta(minutes=60)))
    by, _ = run(d, now)
    assert by["gameday_watch"].level == health.FAIL and by["logs_recent"].level == health.WARN
    # all tipped, but watch stopped writing two hours before the last tip
    tips(pd.Timestamp(now - timedelta(minutes=30)))
    set_mtime(d / "logs" / "gamedaywatch.log", now - timedelta(minutes=150))
    (d / "gameday_live" / "gameday_last_run.json").write_text(
        json.dumps({"status": "OK", "run_at_utc": str(now - timedelta(minutes=150))})
    )
    assert run(d, now)[0]["gameday_watch"].level == health.FAIL
    # the schedule is yesterday's (prepare has not run today): no excuse
    set_mtime(d / "logs" / "gamedaywatch.log", wrote)
    (d / "gameday_live" / "prepared.json").write_text(json.dumps({"as_of": "2026-12-17"}))
    assert run(d, now)[0]["gameday_watch"].level == health.FAIL


def test_a_check_that_breaks_is_a_fail_under_its_table_name(tmp_path, monkeypatch):
    d = build(tmp_path)

    def boom(path):
        raise RuntimeError("no disk")

    monkeypatch.setattr(health, "tail_text", lambda *a, **k: boom(a))
    by, status = run(d)
    assert set(by) == {name for name, *_ in health.CHECKS}
    c = by["odds_credits"]
    assert c.level == health.FAIL and "RuntimeError" in c.message and c.rule
    assert status["status"] == "FAIL"


def test_capture_and_source_rows(tmp_path):
    d = build(tmp_path)
    (d / "manifest.csv").write_text(
        "source,fetched_at,status,row_count,request_cost,request,path\n"
        + manifest_line("odds_api", NOW - timedelta(minutes=40))
        + manifest_line("espn_injuries", NOW - timedelta(minutes=50), status="200 unchanged")
    )
    by, _ = run(d)
    assert by["capture_row"].level == health.FAIL
    assert by["source_espn_injuries"].level == health.FAIL


def test_odds_live_only_asked_during_a_game(tmp_path):
    d = build(tmp_path)
    live = manifest_line(
        "espn_live", NOW - timedelta(minutes=3), "GET summary event=1 (A @ B) [live]"
    )
    with open(d / "manifest.csv", "a") as fh:
        fh.write(live)
    assert run(d)[0]["source_odds_api_live"].level == health.FAIL
    with open(d / "manifest.csv", "a") as fh:
        fh.write(manifest_line("odds_api_live", NOW - timedelta(minutes=4)))
    assert run(d)[0]["source_odds_api_live"].level == health.OK


def test_shadow_run(tmp_path):
    d = build(tmp_path)
    t0 = NOW - timedelta(hours=10)
    lives = "".join(
        manifest_line("espn_live", t0 + timedelta(minutes=i), "GET summary event=1 (A @ B) [live]")
        for i in range(10)
    )
    with open(d / "manifest.csv", "a") as fh:
        fh.write(lives)
    # snapshots and no passes file: FAIL
    assert run(d)[0]["ingame_shadow"].level == health.FAIL
    # one pass of ten snapshots: WARN
    pass_rec = {"at": iso(t0 + timedelta(minutes=1)), "source": "live", "tag": "", "reads": 1}
    (d / "ingame_shadow" / "passes.jsonl").write_text(json.dumps(pass_rec) + "\n")
    assert run(d)[0]["ingame_shadow"].level == health.WARN
    # six passes: OK
    (d / "ingame_shadow" / "passes.jsonl").write_text(
        "".join(
            json.dumps({**pass_rec, "at": iso(t0 + timedelta(minutes=i))}) + "\n" for i in range(6)
        )
    )
    assert run(d)[0]["ingame_shadow"].level == health.OK
    # a busy night: one pass handles a snapshot for each game in progress, so two passes that
    # dealt with ten snapshots (forecast, too early, game over) cover all ten
    busy = [
        {**pass_rec, "reads": 3, "early": 1, "ended": 1},
        {**pass_rec, "at": iso(t0 + timedelta(minutes=2)), "reads": 5},
    ]
    (d / "ingame_shadow" / "passes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in busy))
    c = run(d)[0]["ingame_shadow"]
    assert c.level == health.OK and "2 passes handling 10" in c.value
    # replay passes (tagged) do not count
    (d / "ingame_shadow" / "passes.jsonl").write_text(json.dumps({**pass_rec, "tag": "x"}) + "\n")
    assert run(d)[0]["ingame_shadow"].level == health.FAIL


def test_credits_and_disk(tmp_path, monkeypatch):
    d = build(tmp_path)
    log = d / "logs" / "capture.log"
    log.write_text(
        "odds_api: spent today 5/810, remaining on plan 2500 (floor 2000)\nfailures: 0\n"
    )
    set_mtime(log, NOW)
    assert run(d)[0]["odds_credits"].level == health.WARN
    log.write_text(
        "odds_api: spent today 5/810, remaining on plan 1900 (floor 2000)\nfailures: 0\n"
    )
    assert run(d)[0]["odds_credits"].level == health.FAIL
    log.write_text("nothing here\n")
    assert run(d)[0]["odds_credits"].level == health.WARN
    Usage = type("U", (), {"free": 10e9})
    monkeypatch.setattr(health.shutil, "disk_usage", lambda p: Usage)
    assert run(d)[0]["disk_free"].level == health.FAIL


def test_logs_stale_and_failures(tmp_path):
    d = build(tmp_path)
    set_mtime(d / "logs" / "injuries.log", NOW - timedelta(hours=3))
    (d / "logs" / "daily.log").write_text("x\nfailures: 2\n")
    set_mtime(d / "logs" / "daily.log", NOW)
    (d / "logs" / "startfive.log").unlink()
    c = run(d)[0]["logs_recent"]
    assert c.level == health.WARN
    assert "injuries.log written" in c.message and "daily.log: failures: 2" in c.message
    assert "startfive.log missing" in c.message


def test_launchctl_skipped_and_read(tmp_path):
    d = build(tmp_path)
    assert run(d)[0]["launchd"].message.startswith("skipped: --no-launchctl")

    def state(label, uid):
        lab = label.removeprefix(health.PREFIX)
        if lab == "weeksheet":
            return False, None, "not loaded"
        return True, 0, ""

    now = NOW
    c = health.check_launchd(d, now, state_fn=state)
    assert c.level == health.OK
    bad = {"site": (False, None, "not loaded"), "daily": (True, 1, ""), "health": (True, 1, "")}

    def state2(label, uid):
        return bad.get(label.removeprefix(health.PREFIX), (True, 0, ""))

    c = health.check_launchd(d, now, state_fn=state2)
    assert (
        c.level == health.FAIL
        and "site not loaded" in c.message
        and "daily last exit code 1" in c.message
    )
    assert "health last exit code" not in c.message  # the checker's own code is not read
    # a frequent job that exits 1 on one failed request is a WARN, not a FAIL
    c = health.check_launchd(
        d, now, state_fn=lambda label, uid: (True, int(label.endswith(".capture")), "")
    )
    assert c.level == health.WARN and c.message == "capture last exit code 1"
    # nothing loaded: not the Mini, skipped
    c = health.check_launchd(d, now, state_fn=lambda label, uid: (False, None, "not loaded"))
    assert c.level == health.OK and "not the Mini" in c.message


def test_main_writes_atomically_and_exit_codes(tmp_path):
    d = build(tmp_path / "data")
    args = ["--data-dir", str(d), "--no-launchctl", "--now", "2026-12-23T12:35:00Z"]
    assert health.main(args) == 0
    s = json.loads((d / "health" / "status.json").read_text())
    assert s["status"] == "OK" and s["relay"] is False
    assert (d / "health" / "status.txt").read_text().startswith("OK ")
    assert not list((d / "health").glob("*.tmp"))
    (d / "tidy_long" / "refresh_info.json").unlink()
    assert health.main(args + ["--json"]) == 1
    s = json.loads((d / "health" / "status.json").read_text())
    assert s["status"] == "FAIL" and "FAIL refresh" in s["text"]


def test_no_write_leaves_nothing(tmp_path):
    d = build(tmp_path / "data")
    assert health.main(["--data-dir", str(d), "--no-launchctl", "--no-write"]) in (0, 1)
    assert not (d / "health").exists()


def test_every_check_has_a_table_row_and_the_plist_follows_the_pattern():
    names = [n for n, *_ in health.CHECKS]
    assert len(names) == len(set(names))
    text = (ROOT / "deploy" / "launchd" / "com.merritt.nba-props.health.plist").read_text()
    assert "~" not in text and "$HOME" not in text
    d = plistlib.loads(text.encode())
    assert d["Label"] == "com.merritt.nba-props.health"
    assert d["ProgramArguments"][0] == "__REPO__/scripts/with-secrets.sh"
    assert "nbaprops.health" in d["ProgramArguments"]
    assert d["WorkingDirectory"] == "__REPO__"
    assert "__HOME__/.local/bin" in d["EnvironmentVariables"]["PATH"]
    assert d["StandardOutPath"] == "__REPO__/data/logs/health.log" == d["StandardErrorPath"]
    times = [(x["Hour"], x["Minute"]) for x in d["StartCalendarInterval"]]
    assert times == [(6, 30), (20, 30)]
    assert "health" in health.EXPECTED_LOADED
    assert "weeksheet" not in health.EXPECTED_LOADED and "pull" not in health.EXPECTED_LOADED
