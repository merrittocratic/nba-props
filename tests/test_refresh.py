"""Nightly refresh: missing days, unfinished games, idempotence, atomic writes, the check block
and the Eastern day boundary. A fake ESPN and a fake feature builder; no network."""

import json
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest
from conftest import Clock, fixture_json

from nbaprops import refresh, wide
from nbaprops.http import Response
from nbaprops.storage import Manifest

FINAL, LIVE, POSTPONED = "STATUS_FINAL", "STATUS_IN_PROGRESS", "STATUS_POSTPONED"
D1, D2 = date(2026, 12, 9), date(2026, 12, 10)
NOW = datetime(2026, 12, 11, 8, 15, tzinfo=UTC)  # 03:15 Eastern on 2026-12-11


@pytest.fixture(autouse=True)
def small_league(monkeypatch):
    # the fixture's two clubs play a handful of games, not the 100 wide wants of a real club
    monkeypatch.setattr(wide, "REAL_TEAM_GAMES", 1)


def tip(day: date, hour: int = 0) -> str:
    """A tip-off on an Eastern day: 7 pm ET plus `hour`, written in UTC like ESPN."""
    t = datetime(day.year, day.month, day.day, 0, tzinfo=UTC) + timedelta(days=1, hours=hour)
    return t.strftime("%Y-%m-%dT%H:%MZ")


def play(seq, pid, clock):
    return {
        "id": f"p{seq}",
        "sequenceNumber": str(seq),
        "type": {"text": "Jump Shot"},
        "text": "makes two point shot",
        "homeScore": 2 * seq,
        "awayScore": 0,
        "period": {"number": 1},
        "clock": {"displayValue": clock},
        "scoringPlay": True,
        "scoreValue": 2,
        "team": {"id": "home"},
        "participants": [{"athlete": {"id": pid}}],
        "wallclock": "2026-12-10T00:10:00Z",
        "shootingPlay": True,
        "coordinate": {"x": 20, "y": 5},
        "pointsAttempted": 2,
    }


def summary(gid: str, when: str, status: str = FINAL, with_plays: bool = True) -> dict:
    s = fixture_json("espn_summary.json")
    s["header"]["id"] = gid
    comp = s["header"]["competitions"][0]
    comp["date"] = when
    comp["status"]["type"]["name"] = status
    for side in comp["competitors"]:
        side["team"]["id"] = side["homeAway"]
    home = next(t for t in s["boxscore"]["players"] if t["team"]["displayName"].startswith("Phil"))
    pid = home["statistics"][0]["athletes"][0]["athlete"]["id"]
    s["plays"] = [play(1, pid, "11:00"), play(2, pid, "10:00")] if with_plays else []
    return s


class FakeEspn:
    """Scoreboards by YYYYMMDD and summaries by id; every request is recorded."""

    def __init__(self):
        self.boards: dict[str, list[tuple[str, str, str]]] = {}  # day -> (id, tip, status)
        self.summaries: dict[str, dict] = {}
        self.calls: list[tuple[str, list]] = []
        self.fail_summaries = False

    def game(self, gid: str, day: date, status: str = FINAL, hour: int = 0, with_plays=True):
        when = tip(day, hour)
        self.boards.setdefault(day.strftime("%Y%m%d"), [])
        board = [g for g in self.boards[day.strftime("%Y%m%d")] if g[0] != gid]
        self.boards[day.strftime("%Y%m%d")] = [*board, (gid, when, status)]
        self.summaries[gid] = summary(gid, when, status, with_plays)

    def get(self, url, params=None):
        self.calls.append((url, params))
        p = dict(params or [])
        if url.endswith("/scoreboard"):
            events = [
                {"id": g, "date": t, "shortName": "NY @ PHI", "status": {"type": {"name": s}}}
                for g, t, s in self.boards.get(p["dates"], [])
            ]
            return Response(200, json.dumps({"events": events}).encode())
        if self.fail_summaries:
            return Response(500, b"down")
        return Response(200, json.dumps(self.summaries[p["event"]]).encode())

    def post_json(self, url, payload):  # pragma: no cover - not used
        raise AssertionError


def fake_features(tidy, inputs):
    """922 features from earlier games only: the player's earlier points, averaged."""
    games, box, _, _, _ = inputs
    p = box[~box.did_not_play & box.minutes.notna()].merge(
        games[["espn_game_id", "tip_utc", "season", "season_type"]], on="espn_game_id"
    )
    p = p.sort_values(["espn_player_id", "tip_utc"], kind="stable").reset_index(drop=True)
    prior = p.groupby("espn_player_id").pts.transform(lambda s: s.shift().expanding().mean())
    names = [f"f{i}" for i in range(refresh.EXPECTED_FEATURES)]
    feats = pd.DataFrame({n: prior.astype("float32") for n in names})
    keys = ["espn_game_id", "espn_player_id", "player_name", "team", "tip_utc", "season"]
    table = pd.concat([p[[*keys, *wide.TARGETS]], feats], axis=1)
    return table, pd.DataFrame({"name": names, "group": "form", "meaning": "earlier points"})


@pytest.fixture
def dirs(tmp_path):
    return tmp_path / "data", tmp_path / "tidy"


def run(dirs, espn, clock, *extra, features=fake_features):
    data, tidy = dirs
    argv = ["--data-dir", str(data), "--tidy-dir", str(tidy), *extra]
    return refresh.run(argv, http=espn, clock=clock, build_features=features, sleep=lambda s: 0)


def table(dirs, name):
    return pd.read_parquet(dirs[1] / f"{name}.parquet")


def snapshot(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def requested(espn, kind):
    return [dict(p) for u, p in espn.calls if u.endswith(kind)]


# --------------------------------------------------------------------------- tests


def test_eastern_day_boundary():
    # game days are Eastern: 04:59 UTC on 12-12 is still 23:59 on 12-11 in New York
    assert refresh.eastern_yesterday(datetime(2026, 12, 12, 4, 59, tzinfo=UTC)) == D2
    assert refresh.eastern_yesterday(datetime(2026, 12, 12, 5, 0, tzinfo=UTC)) == date(2026, 12, 11)
    # summer time: the boundary is 04:00 UTC
    assert refresh.eastern_yesterday(datetime(2026, 7, 1, 3, 59, tzinfo=UTC)) == date(2026, 6, 29)
    assert refresh.eastern_yesterday(datetime(2026, 7, 1, 4, 0, tzinfo=UTC)) == date(2026, 6, 30)
    # a late West Coast game (10:30 pm ET tip = 03:30 UTC next day) belongs to its Eastern day
    assert refresh.day_of(pd.Series([pd.Timestamp("2026-12-11T03:30Z")]))[0] == D2


def test_default_through_is_yesterday_eastern(dirs):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.game("2", D2)
    # 23:59 Eastern on 12-10: yesterday is 12-09, so 12-10 is not looked at yet
    late = Clock(datetime(2026, 12, 11, 4, 59, tzinfo=UTC))
    assert run(dirs, espn, late, "--since", str(D1)) == 0
    assert [p["dates"] for p in requested(espn, "/scoreboard")] == ["20261209"]
    assert set(table(dirs, "games").espn_game_id) == {"1"}


def test_missing_days_only_are_fetched(dirs):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.game("2", D1, hour=3)
    assert run(dirs, espn, Clock(NOW), "--since", str(D1), "--through", str(D1)) == 0
    assert len(espn.calls) == 3  # one scoreboard, two summaries
    espn.calls.clear()
    espn.game("3", D2)
    assert run(dirs, espn, Clock(NOW + timedelta(hours=2)), "--since", str(D1)) == 0
    # D1's stored scoreboard is final throughout: only D2 is fetched
    assert [p["dates"] for p in requested(espn, "/scoreboard")] == ["20261210"]
    assert [p["event"] for p in requested(espn, "/summary")] == ["3"]
    assert set(table(dirs, "games").espn_game_id) == {"1", "2", "3"}
    info = json.loads((dirs[1] / "refresh_info.json").read_text())
    assert info["games_added"] == 1 and info["newest_finished_day"] == str(D2)
    assert info["tables"]["games"]["latest_day"] == str(D2)
    assert info["tables"]["features_wide"]["rows_before"] < info["tables"]["features_wide"]["rows"]


def test_unfinished_and_postponed_games_are_not_recorded(dirs):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.game("2", D1, status=LIVE, hour=3)
    espn.game("3", D1, status=POSTPONED, hour=1)
    clock = Clock(NOW)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    assert [p["event"] for p in requested(espn, "/summary")] == ["1"]
    assert set(table(dirs, "games").espn_game_id) == {"1"}
    assert set(table(dirs, "games").status) == {FINAL}

    # straight after: the stored scoreboard is under an hour old, so nothing is asked again
    espn.calls.clear()
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    assert espn.calls == []

    # two hours later game 2 is over: the day's scoreboard is read again and game 2 comes in;
    # the postponed game never does
    espn.calls.clear()
    espn.game("2", D1, status=FINAL, hour=3)
    clock.t += timedelta(hours=2)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    assert [p["dates"] for p in requested(espn, "/scoreboard")] == ["20261209"]
    assert [p["event"] for p in requested(espn, "/summary")] == ["2"]
    assert set(table(dirs, "games").espn_game_id) == {"1", "2"}


def test_summary_not_final_is_not_recorded(dirs):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.summaries["1"] = summary("1", tip(D1), status=LIVE)  # ESPN's summary lags its board
    assert run(dirs, espn, Clock(NOW), "--since", str(D1), "--through", str(D1)) == 1
    assert not (dirs[1] / "games.parquet").exists()


def test_second_run_makes_no_request_and_changes_no_file(dirs):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.game("2", D2)
    clock = Clock(NOW)
    assert run(dirs, espn, clock, "--since", str(D1)) == 0
    before = snapshot(dirs[0].parent)
    espn.calls.clear()
    clock.t += timedelta(minutes=5)
    assert run(dirs, espn, clock, "--since", str(D1)) == 0
    assert espn.calls == []
    assert snapshot(dirs[0].parent) == before  # tables, refresh_info.json and the manifest


def test_incremental_equals_full_rebuild(dirs, tmp_path):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.game("2", D1, hour=3)
    espn.game("3", D2)
    clock = Clock(NOW)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D2)) == 0
    full = (dirs[0], tmp_path / "tidy_full")
    assert run(full, espn, clock, "--full", "--since", str(D1)) == 0
    for name in ("games", "box_scores", "plays", "stints", "features_wide"):
        a, b = table(dirs, name), table(full, name)
        if name in ("games", "box_scores"):
            a, b = (t.sort_values(refresh.KEYS[name]).reset_index(drop=True) for t in (a, b))
        pd.testing.assert_frame_equal(a, b, check_like=False)


def test_game_without_plays_is_kept_then_completed(dirs):
    espn = FakeEspn()
    espn.game("1", D1, with_plays=False)
    clock = Clock(NOW)
    # the box score is written, but the newest day has no plays: the run fails loudly
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 1
    assert set(table(dirs, "games").espn_game_id) == {"1"}
    assert len(table(dirs, "plays")) == 0
    espn.calls.clear()
    espn.game("1", D1)  # ESPN fills in the play-by-play later
    clock.t += timedelta(hours=2)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    assert [p["event"] for p in requested(espn, "/summary")] == ["1"]
    assert set(table(dirs, "plays").espn_game_id) == {"1"}
    assert set(table(dirs, "stints").espn_game_id) == {"1"}
    assert len(table(dirs, "games")) == 1


def test_failed_write_leaves_the_old_files(dirs, monkeypatch):
    espn = FakeEspn()
    espn.game("1", D1)
    clock = Clock(NOW)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    before = snapshot(dirs[1])
    espn.game("2", D2)
    real = pd.DataFrame.to_parquet

    def half_then_crash(self, path, *a, **k):
        if "features_wide." in str(path):
            with open(path, "wb") as f:
                f.write(b"PAR1 half a file")
            raise OSError("disk full")
        return real(self, path, *a, **k)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", half_then_crash)
    assert run(dirs, espn, clock, "--since", str(D1)) == 1
    assert snapshot(dirs[1]) == before  # old tables intact, no temp file left behind
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real)
    espn.calls.clear()
    assert (
        run(dirs, espn, clock, "--since", str(D1)) == 0
    )  # the next run picks the game up from the stored file
    assert espn.calls == []
    assert set(table(dirs, "games").espn_game_id) == {"1", "2"}


def test_atomic_write_never_replaces_a_link(tmp_path):
    real = tmp_path / "real.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(real)
    link = tmp_path / "link.parquet"
    link.symlink_to(real)
    with pytest.raises(refresh.RefreshError):
        refresh.atomic_write(pd.DataFrame({"a": [2]}), link)
    assert pd.read_parquet(real).a.tolist() == [1]


def test_check_fails_when_the_newest_day_is_missing(dirs, capsys):
    espn = FakeEspn()
    espn.game("1", D1)
    clock = Clock(NOW)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    # a scoreboard for D2 is stored (say by nbaprops.outcomes) but the tables were not rebuilt
    espn.game("2", D2)
    path = dirs[0] / "board.json"
    path.write_text(json.dumps({"events": [{"id": "2", "status": {"type": {"name": FINAL}}}]}))
    Manifest(dirs[0]).append(
        {"source": "espn", "fetched_at": NOW.isoformat(), "status": "200",
         "request": "GET scoreboard dates=20261210", "path": str(path)}
    )  # fmt: skip
    espn.calls.clear()
    capsys.readouterr()
    assert run(dirs, espn, clock, "--check", "--since", str(D1)) == 1
    out = capsys.readouterr().out
    assert "FAIL: finished game 2 on 2026-12-10 has no box score" in out
    assert f"FAIL: newest finished day {D2} is not in games" in out
    assert espn.calls == []


def test_failed_requests_fail_the_run(dirs, capsys):
    espn = FakeEspn()
    espn.game("1", D1)
    espn.fail_summaries = True
    assert run(dirs, espn, Clock(NOW), "--since", str(D1), "--through", str(D1)) == 1
    out = capsys.readouterr().out
    assert "ESPN requests failed" in out and "has no box score" in out
    assert not (dirs[1] / "games.parquet").exists()


def test_dry_run_makes_no_request_and_writes_nothing(dirs, capsys):
    espn = FakeEspn()
    espn.game("1", D1)
    run(dirs, espn, Clock(NOW), "--since", str(D1), "--through", str(D1), "--dry-run")
    assert espn.calls == []
    assert not dirs[0].exists() and not dirs[1].exists()
    assert "would fetch scoreboards for 1 days: 2026-12-09" in capsys.readouterr().out


def test_changed_dictionary_stops_the_write(dirs, capsys):
    espn = FakeEspn()
    espn.game("1", D1)
    clock = Clock(NOW)
    assert run(dirs, espn, clock, "--since", str(D1), "--through", str(D1)) == 0
    before = snapshot(dirs[1])
    espn.game("2", D2)

    def renamed(tidy, inputs):
        t, d = fake_features(tidy, inputs)
        return t.rename(columns={"f0": "g0"}), d.assign(name=["g0", *d.name[1:]])

    assert run(dirs, espn, clock, "--since", str(D1), features=renamed) == 1
    assert "dictionary differs" in capsys.readouterr().out
    assert snapshot(dirs[1]) == before
