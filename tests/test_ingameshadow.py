"""nbaprops.ingameshadow: the shadow job's own logic (planning, state, parts, --check, replay) with
a fake runtime, so no model files, scikit-learn or torch are needed; no request of any kind."""

import json
import plistlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nbaprops import ingameforecast as fc
from nbaprops import ingameshadow as sh
from nbaprops.ingamelive import LiveRead

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 12, 6, 0, 45, 3, tzinfo=UTC)
PLAYERS = ["p1", "p2", "p3"]


class Fake:
    """Stands in for ingameshadow.Runtime: reads a tiny json body, forecasts every model."""

    names = ["trees", "trees_refit"]
    dropped: dict = {}
    models_version = "mv0123456789"
    code_version = "cv0123456789"
    model_dir = Path("nowhere")
    load_seconds = 0.0

    def __init__(self):
        self.loaded = 0
        self.bodies: list[dict] = []

    def load(self):
        self.loaded += 1

    def read(self, body, pregame):
        self.bodies.append(body)
        pre = pregame(body["game"], body["tip"], PLAYERS)
        pre = pre.set_index("espn_player_id").reindex(PLAYERS).reset_index()
        has = ~pre[sh.Pregame.COLS].isna().any(axis=1).to_numpy()
        rows = pd.DataFrame({
            "espn_player_id": PLAYERS, "player_name": ["A", "B", "C"], "team": "T",
            "home": [True, True, False], "kind": np.where(has, "appeared", "no_pregame"),
            "on_floor": True, "on_floor_feed": True, "started": [True, False, False],
            "min": 3.0, "pts": 2.0, "reb": 1.0, "ast": 0.0, "fg3m": 0.0,
            "pred_minutes": pre.pred_minutes, "pred_pts": pre.pred_pts,
            "pred_reb": pre.pred_reb, "pred_ast": pre.pred_ast, "pred_fg3m": pre.pred_fg3m,
            "pre_source": pre.pre_source.fillna("none"),
            "pre_as_of": pre.pre_as_of.fillna(""), "pre_run_at": pre.pre_run_at.fillna(""),
        })  # fmt: skip
        clock = float(body["clock"])
        r = LiveRead(body["game"], int(body["period"]), clock * 60, clock, 40, rows,
                     np.zeros((3, 8), "float32"), [clock], None, None)  # fmt: skip
        return r, "2026-12-06T00:50:00+00:00"

    def forecast(self, reads):
        out = []
        for r in reads:
            ok = r.rows[r.rows.kind != "no_pregame"]
            for m in self.names:
                for t in fc.TARGETS:
                    f = pd.DataFrame({"espn_game_id": r.game_id,
                                      "espn_player_id": ok.espn_player_id.to_numpy()})  # fmt: skip
                    f["team"], f["home"], f["kind"] = "T", True, ok.kind.to_numpy()
                    f["period"], f["clock"] = r.period, r.clock
                    f["past_42"], f["overtime"] = r.clock > 42, r.period > 4
                    f["on_floor"], f["on_floor_feed"] = True, True
                    f["model"], f["range_table"], f["target"] = m, 6, t
                    f["so_far"] = 1.0
                    for i, c in enumerate(fc.REST):
                        f[c] = float(i)
                    for i, c in enumerate(fc.FINAL):
                        f[c] = 1.0 + i
                    out.append(f)
        return pd.concat(out, ignore_index=True)


def write_snap(data_dir: Path, gid: str, when: datetime, clock: float, tag="live", body=None):
    day = when.strftime("%Y-%m-%d")
    p = data_dir / "raw" / "espn_live" / day / f"{when.strftime('%Y%m%dT%H%M%S.%fZ')}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if body is None:
        body = {"game": gid, "clock": clock, "period": 1, "tip": "2026-12-06T00:00:00+00:00"}
    p.write_text(body if isinstance(body, str) else json.dumps(body))
    m = data_dir / "manifest.csv"
    new = not m.exists()
    with open(m, "a") as f:
        if new:
            f.write("source,fetched_at,status,row_count,request_cost,request,path\n")
        f.write(
            f"espn_live,{when.isoformat()},200,9,0,GET summary event={gid} (A @ B) [{tag}],{p}\n"
        )
    return p


def args_for(data_dir: Path, out: Path, **kw):
    base = {"data_dir": str(data_dir), "out_dir": str(out), "model_dir": "m", "tidy_dir": None,
            "seconds": 0.0, "every": 1.0, "active_minutes": 45.0, "models": None,
            "no_gru": False, "device": "cpu", "dry_run": False, "check": False,
            "replay": False, "night": None, "tag": "", "step": 60.0, "standin": False}  # fmt: skip
    base.update(kw)
    return SimpleNamespace(**base)


def run_live(data_dir, out, now, rt, **kw):
    clock = [now]

    def sleep(s):
        clock[0] += timedelta(seconds=s)

    return sh.live(args_for(data_dir, out, **kw), now_fn=lambda: clock[0], sleep=sleep, runtime=rt)


def parts(out: Path, prefix="live_"):
    return sorted(p for p in out.glob("*/*.parquet") if p.name.startswith(prefix))


def daily_forecast(data_dir: Path, as_of: str, run_at: str, pts: float):
    d = data_dir / "site_build" / "archive"
    d.mkdir(parents=True, exist_ok=True)
    f = pd.DataFrame({"espn_game_id": "900", "espn_player_id": PLAYERS})
    for s in ("minutes", "pts", "reb", "ast", "fg3m"):
        f[f"{s}_mean"] = pts if s == "pts" else 5.0
    f.to_parquet(d / f"forecast_{as_of}.parquet")
    (d / f"forecast_info_{as_of}.json").write_text(
        json.dumps({"as_of": as_of, "run_at_utc": run_at})
    )


def test_no_game_in_progress_exits_zero_without_loading_anything(tmp_path):
    rt = Fake()
    assert run_live(tmp_path / "data", tmp_path / "out", T0, rt) == 0  # no manifest at all
    assert rt.loaded == 0 and not parts(tmp_path / "out")
    old = tmp_path / "data2"  # a night from two days ago: nothing is in progress
    write_snap(old, "900", T0, 6.0)
    assert run_live(old, tmp_path / "out2", T0 + timedelta(days=2), rt) == 0
    assert rt.loaded == 0 and not parts(tmp_path / "out2")


def test_a_snapshot_is_forecast_once(tmp_path):
    data, out, rt = tmp_path / "data", tmp_path / "out", Fake()
    write_snap(data, "900", T0, 6.0)
    write_snap(data, "900", T0 + timedelta(minutes=1), 7.0)
    now = T0 + timedelta(minutes=2)
    run_live(data, out, now, rt)
    assert len(parts(out)) == 1  # only the newest of the two is read
    assert parts(out)[0].name.startswith("live_20261206T004603")
    run_live(data, out, now, rt)  # a second look: nothing new
    run_live(data, out, now + timedelta(minutes=1), rt)
    assert len(parts(out)) == 1 and len(rt.bodies) == 1
    write_snap(data, "900", T0 + timedelta(minutes=3), 8.0)
    run_live(data, out, T0 + timedelta(minutes=4), rt)
    assert len(parts(out)) == 2 and len(rt.bodies) == 2
    state = json.loads((out / sh.STATE_NAME).read_text())
    assert state["games"]["900"]["reads"] == 2 and state["offset"] > 0
    lines = [json.loads(x) for x in (out / sh.READS_NAME).read_text().splitlines()]
    assert [x["status"] for x in lines] == ["ok", "ok"]
    # a restart that loses the state file still does not write a part twice
    (out / sh.STATE_NAME).unlink()
    run_live(data, out, T0 + timedelta(minutes=4), Fake())
    assert len(parts(out)) == 2


def test_a_start_between_two_snapshots_still_sees_the_game_in_progress(tmp_path):
    data, out, rt = tmp_path / "data", tmp_path / "out", Fake()
    write_snap(data, "900", T0, 6.0)
    run_live(data, out, T0 + timedelta(seconds=20), rt)  # the first start: one read
    clock, wrote = [T0 + timedelta(seconds=40)], []  # the next start: nothing new stored yet

    def sleep(s):
        clock[0] += timedelta(seconds=s)
        if not wrote:  # the capture stores the next snapshot while this start waits
            wrote.append(write_snap(data, "900", clock[0], 7.0))

    a = args_for(data, out, seconds=120.0, every=30.0)
    assert sh.live(a, now_fn=lambda: clock[0], sleep=sleep, runtime=rt) == 0
    assert wrote and len(parts(out)) == 2
    # once a final snapshot is stored the game is over: the next start exits without waiting
    write_snap(data, "900", clock[0], 48.0, tag="final", body={"FINAL_BOX": 1})
    slept = []
    assert sh.live(a, now_fn=lambda: clock[0], sleep=slept.append, runtime=rt) == 0
    assert not slept and len(parts(out)) == 2
    assert json.loads((out / sh.STATE_NAME).read_text())["games"]["900"]["final"] is True
    # and a game whose capture just stopped is dropped after --active-minutes
    write_snap(data, "901", clock[0], 6.0)
    run_live(data, out, clock[0] + timedelta(seconds=5), rt)
    slept = []
    late = clock[0] + timedelta(minutes=46)
    assert sh.live(a, now_fn=lambda: late, sleep=slept.append, runtime=rt) == 0 and not slept


def test_a_finished_game_under_a_live_tag_is_not_read(tmp_path):
    data, out, rt = tmp_path / "data", tmp_path / "out", Fake()
    write_snap(data, "900", T0, 6.0)
    run_live(data, out, T0 + timedelta(seconds=20), rt)
    over = {"game": "900", "clock": 48.0, "period": 4, "tip": "2026-12-06T00:00:00+00:00",
            "header": {"competitions": [{"status": {"type": {"state": "post"}}}]}}  # fmt: skip
    write_snap(data, "900", T0 + timedelta(minutes=1), 48.0, body=over)
    log_end = [{"type": {"text": "End Period"}}, {"type": {"text": "End Game"}}]
    ended = {"game": "900", "clock": 48.0, "period": 4, "tip": "2026-12-06T00:00:00+00:00",
             "plays": log_end}  # fmt: skip
    run_live(data, out, T0 + timedelta(minutes=1, seconds=20), rt)
    write_snap(data, "900", T0 + timedelta(minutes=2), 48.0, body=ended)
    run_live(data, out, T0 + timedelta(minutes=2, seconds=20), rt)
    assert len(parts(out)) == 1 and len(rt.bodies) == 1  # neither was read or stored
    lines = [json.loads(x) for x in (out / sh.READS_NAME).read_text().splitlines()]
    assert [x["status"] for x in lines] == ["ok", "ended", "ended"]
    assert not sh.game_over({"plays": [{"type": {"text": "End Period"}}]})
    assert not sh.game_over({})


def test_a_bad_snapshot_is_skipped_and_the_other_game_goes_on(tmp_path):
    data, out, rt = tmp_path / "data", tmp_path / "out", Fake()
    write_snap(
        data, "901", T0 + timedelta(seconds=1), 6.0, body='{"game": "901", "clock": 6.0, "per'
    )  # truncated
    write_snap(data, "900", T0, 6.0)
    now = T0 + timedelta(minutes=1)
    run_live(data, out, now, rt, seconds=10.0, every=1.0)  # several passes in the window
    got = {p.parent.name for p in parts(out)}
    assert got == {"900"}
    state = json.loads((out / sh.STATE_NAME).read_text())
    bad = state["games"]["901"]
    assert list(bad["bad"].values()) == [sh.MAX_ATTEMPTS] and bad["last"]
    lines = [json.loads(x) for x in (out / sh.READS_NAME).read_text().splitlines()]
    assert [x["status"] for x in lines].count("bad") == 1
    again = len(parts(out))
    run_live(data, out, now, rt, seconds=10.0)  # given up on: not tried again
    assert len(parts(out)) == again
    assert [json.loads(x)["status"] for x in (out / sh.READS_NAME).read_text().splitlines()
            ].count("bad") == 1  # fmt: skip


def test_the_final_summary_is_never_opened(tmp_path):
    data, out, rt = tmp_path / "data", tmp_path / "out", Fake()
    write_snap(data, "900", T0, 6.0)
    final_body = {"game": "900", "clock": 48.0, "period": 4, "tip": "x", "FINAL_BOX": 1}
    write_snap(data, "900", T0 + timedelta(minutes=1), 48.0, tag="final", body=final_body)
    run_live(data, out, T0 + timedelta(minutes=2), rt)
    assert all("FINAL_BOX" not in b for b in rt.bodies) and len(rt.bodies) == 1


def test_stored_columns_hold_no_outcome(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    daily_forecast(data, "2026-12-05", "2026-12-05T09:30:00+00:00", 8.0)
    write_snap(data, "900", T0, 6.0)
    run_live(data, out, T0 + timedelta(minutes=1), Fake())
    df = pd.read_parquet(parts(out)[0])
    qcols = [f"final_{t}_{q}" for t in fc.TARGETS for q in fc.Q_NAMES]
    assert list(df.columns) == [*sh.INFO_COLUMNS, *qcols]
    assert not [c for c in df.columns if any(w in c for w in ("outcome", "actual", "result"))]
    # "final_<target>_q<nn>" is a forecast quantile of the final total; nothing else is "final"
    assert all(c.startswith("final_") and "_q" in c for c in df.columns if "final" in c)
    assert set(df.model) == {"trees", "trees_refit"} and df.source.eq("live").all()
    assert df[qcols].dtypes.eq("float32").all()


def test_missing_daily_forecast_makes_rows_no_pregame_and_logs(tmp_path, caplog):
    data, out = tmp_path / "data", tmp_path / "out"
    write_snap(data, "900", T0, 6.0)
    with caplog.at_level("WARNING"):
        run_live(data, out, T0 + timedelta(minutes=1), Fake())
    df = pd.read_parquet(parts(out)[0])
    assert set(df.kind) == {"no_pregame"} and set(df.model) == {"none"}
    assert df.filter(like="final_").isna().all().all() and df.so_far_pts.eq(2.0).all()
    assert any("no daily forecast" in r.message for r in caplog.records)


def test_pregame_comes_from_the_latest_forecast_run_before_tip(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    daily_forecast(data, "2026-12-04", "2026-12-04T09:30:00+00:00", 7.0)
    daily_forecast(data, "2026-12-05", "2026-12-05T09:30:00+00:00", 8.0)
    daily_forecast(data, "2026-12-06", "2026-12-06T09:30:00+00:00", 9.0)  # after the 00:00 tip
    write_snap(data, "900", T0, 6.0)
    run_live(data, out, T0 + timedelta(minutes=1), Fake())
    df = pd.read_parquet(parts(out)[0])
    assert set(df.kind) == {"appeared"} and set(df.pre_source) == {"daily_forecast"}
    assert set(df.pre_as_of) == {"2026-12-05"} and df.pre_pts.eq(8.0).all()
    assert set(df.pre_run_at) == {"2026-12-05T09:30:00+00:00"}
    assert set(df.models_version) == {Fake.models_version}


def test_tail_manifest_leaves_a_half_written_row_for_next_time(tmp_path):
    data = tmp_path / "data"
    write_snap(data, "900", T0, 6.0)
    m = data / "manifest.csv"
    size = m.stat().st_size
    with open(m, "a") as f:
        f.write("espn_live,2026-12-06T00:46:03+00:00,200,9,0,GET summary event=900 (A @ B) [li")
    idx = sh.Index()
    off = sh.tail_manifest(data, 0, idx, T0 - timedelta(days=1))
    assert off == size and len(idx.by_game["900"]) == 1
    with open(m, "a") as f:
        f.write("ve],x/raw/espn_live/2026-12-06/a.json\n")
    off2 = sh.tail_manifest(data, off, idx, T0 - timedelta(days=1))
    assert off2 == m.stat().st_size and len(idx.by_game["900"]) == 2


def test_dry_run_writes_nothing(tmp_path, capsys):
    data, out, rt = tmp_path / "data", tmp_path / "out", Fake()
    write_snap(data, "900", T0, 6.0)
    run_live(data, out, T0 + timedelta(minutes=1), rt, dry_run=True)
    assert "would forecast" in capsys.readouterr().out
    assert rt.loaded == 0 and not parts(out) and not (out / sh.STATE_NAME).exists()


def test_models_without_torch_are_the_tree_models(tmp_path):
    m = tmp_path / "models"
    for n in ("trees", "steptrees", "trees_refit"):
        (m / f"{n}.pkl").parent.mkdir(parents=True, exist_ok=True)
        (m / f"{n}.pkl").write_bytes(b"x")
    for s in sh.GRU_NAMES[:3]:
        (m / "possnet" / s).mkdir(parents=True)
        (m / "possnet" / s / "model.pt").write_bytes(b"x")
    names, dropped = sh.choose_models(None, torch_ok=False, no_gru=False, model_dir=m)
    assert names == ["trees", "trees_refit"]
    assert set(dropped) == {"steptrees", *sh.GRU_NAMES}
    names, dropped = sh.choose_models(None, torch_ok=True, no_gru=False, model_dir=m)
    assert names == sh.ALL_NAMES and not dropped
    names, dropped = sh.choose_models(None, torch_ok=True, no_gru=True, model_dir=m)
    assert names == ["trees", "trees_refit", "steptrees"] and set(dropped) == set(sh.GRU_NAMES)
    (m / "trees_refit.pkl").unlink()
    names, dropped = sh.choose_models(["trees", "trees_refit"], True, False, m)
    assert names == ["trees"] and "trees_refit" in dropped
    with pytest.raises(ValueError):
        sh.choose_models(["nope"], True, False, m)


def test_runtime_without_torch_builds_no_steps(tmp_path, monkeypatch):
    m = tmp_path / "models"
    m.mkdir()
    for n in ("trees", "steptrees", "trees_refit"):
        (m / f"{n}.pkl").write_bytes(b"x")
    monkeypatch.setattr(sh, "torch_available", lambda: False)
    rt = sh.Runtime(m, None, False, "cpu")
    assert rt.names == ["trees", "trees_refit"] and rt.with_steps is False
    monkeypatch.setattr(sh, "torch_available", lambda: True)
    assert sh.Runtime(m, None, False, "cpu").with_steps is True


def test_check_on_a_tiny_store(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    daily_forecast(data, "2026-12-05", "2026-12-05T09:30:00+00:00", 8.0)
    for i in range(3):
        write_snap(data, "900", T0 + timedelta(minutes=i), 6.0 + i)
        run_live(data, out, T0 + timedelta(minutes=i, seconds=30), Fake())
    write_snap(data, "900", T0 + timedelta(minutes=3), 50.0)  # stored, not yet forecast
    sh.check(args_for(data, out, check=True))
    text = capsys.readouterr().out
    assert "3 part files" in text and "games with reads: 1" in text
    assert "900:    3 reads, gap median   60.0 s" in text
    assert "trees        appeared" in text and "trees_refit" in text
    assert "past 42" in text and "daily_forecast" in text
    assert "not forecast: 1" in text
    sh.check(args_for(tmp_path / "x", tmp_path / "empty", check=True))  # no store: no error


def test_replay_writes_marked_parts_beside_live_ones_and_never_over_them(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    write_snap(data, "900", T0, 6.0)
    write_snap(data, "900", T0 + timedelta(minutes=2), 8.0)
    write_snap(data, "900", T0 + timedelta(minutes=3), 9.0, tag="final")
    run_live(data, out, T0 + timedelta(minutes=3), Fake())
    live_before = {p.name: p.read_bytes() for p in parts(out)}
    state_before = (out / sh.STATE_NAME).read_text()
    monkeypatch.setattr(sh, "Runtime", lambda *a, **k: Fake())
    assert sh.replay(args_for(data, out, replay=True, tag="t1", night=["2026-12-05"])) == 0
    assert sh.replay(args_for(data, out, replay=True, tag="t1", night=["2026-12-05"])) == 0
    mine = parts(out, "replay-t1_")
    assert len(mine) == 2  # both live snapshots, once each, a rerun replaces its own parts
    assert {p.name: p.read_bytes() for p in parts(out)} == live_before
    assert (out / sh.STATE_NAME).read_text() == state_before
    assert set(pd.read_parquet(mine[0]).source) == {"replay"}
    assert set(pd.read_parquet(mine[0]).replay_tag) == {"t1"}
    with pytest.raises(SystemExit):
        sh.replay(args_for(data, out, replay=True, tag=""))


def test_the_plist_parses_and_follows_the_repo_pattern():
    p = ROOT / "deploy" / "launchd" / "com.merritt.nba-props.ingameshadow.plist"
    text = p.read_text()
    assert "~" not in text and "$HOME" not in text
    d = plistlib.loads(text.encode())
    assert d["Label"] == "com.merritt.nba-props.ingameshadow"
    args = d["ProgramArguments"]
    assert args[0] == "__REPO__/scripts/with-secrets.sh" and "nbaprops.ingameshadow" in args
    assert d["WorkingDirectory"] == "__REPO__"
    assert "/opt/homebrew/bin" in d["EnvironmentVariables"]["PATH"]
    assert "__HOME__/.local/bin" in d["EnvironmentVariables"]["PATH"]
    assert d["StandardOutPath"].startswith("__REPO__/data/logs/")
    assert d["StandardErrorPath"] == d["StandardOutPath"]
    assert len(d["StartCalendarInterval"]) == 12
    assert "RunAtLoad" not in d and "KeepAlive" not in d
