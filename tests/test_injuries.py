"""ESPN injury report capture: stores a list only when it changed, logs every check, and the
tidy table gives the list as it stood at a moment."""

import csv
import json
from datetime import UTC, datetime, timedelta

from conftest import FakeHttp, fixture_bytes, fixture_json

from nbaprops import injuries
from nbaprops.http import Response


def manifest_rows(tmp_path):
    with open(tmp_path / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def stored(tmp_path):
    return sorted((tmp_path / "raw" / injuries.SOURCE).glob("*/*.json"))


def changed_body() -> bytes:
    body = fixture_json("espn_injuries.json")
    brown = body["injuries"][1]["injuries"][1]
    assert brown["athlete"]["displayName"] == "Jaylen Brown"
    brown["status"] = "Day-To-Day"
    brown["details"]["fantasyStatus"] = {"description": "GTD", "abbreviation": "GTD"}
    return json.dumps(body).encode()


def test_entries_read_player_status_and_id():
    rows = injuries.entries(fixture_json("espn_injuries.json"))
    assert len(rows) == 7
    brown = next(r for r in rows if r["player_name"] == "Jaylen Brown")
    assert brown["espn_player_id"] == "3917376" and brown["team"] == "Philadelphia 76ers"
    assert brown["status"] == "Out" and brown["status_abbr"] == "O"
    assert brown["fantasy_status"] == "OUT" and brown["injury_type"] == "Hamstring"
    assert brown["return_date"] == "2026-12-08"
    assert set(rows[0]) == set(injuries.COLUMNS)


def test_first_fetch_stores_the_body_and_a_manifest_row(tmp_path, make_recorder):
    http = FakeHttp([("/injuries", Response(200, fixture_bytes("espn_injuries.json")))])
    rec = make_recorder(http)
    plan = injuries.run(rec, tmp_path)
    files = stored(tmp_path)
    assert len(files) == 1 and files[0].read_bytes() == fixture_bytes("espn_injuries.json")
    rows = manifest_rows(tmp_path)
    assert [r["status"] for r in rows] == ["200"] and rows[0]["row_count"] == "7"
    assert rows[0]["request_cost"] == "0" and rows[0]["source"] == "espn_injuries"
    assert "stored" in plan[0] and rec.failures == 0
    assert len(http.calls) == 1 and http.calls[0][1] == injuries.URL


def test_unchanged_list_is_logged_but_not_stored_again(tmp_path, make_recorder):
    body = fixture_json("espn_injuries.json")
    again = dict(body, timestamp="2026-12-05T13:00:00Z")  # only the page's own clock moved
    http = FakeHttp([("/injuries", [Response(200, json.dumps(body).encode()),
                                    Response(200, json.dumps(again).encode())])])  # fmt: skip
    rec = make_recorder(http)
    injuries.run(rec, tmp_path)
    plan = injuries.run(rec, tmp_path)
    assert len(stored(tmp_path)) == 1
    rows = manifest_rows(tmp_path)
    assert [r["status"] for r in rows] == ["200", injuries.UNCHANGED]
    assert rows[1]["path"] == rows[0]["path"] and rows[1]["row_count"] == "7"
    assert "same list" in plan[0] and rec.failures == 0


def test_changed_list_is_stored_as_a_new_file(tmp_path, make_recorder):
    http = FakeHttp([("/injuries", [Response(200, fixture_bytes("espn_injuries.json")),
                                    Response(200, changed_body())])])  # fmt: skip
    rec = make_recorder(http)
    injuries.run(rec, tmp_path)
    injuries.run(rec, tmp_path)
    assert len(stored(tmp_path)) == 2
    rows = manifest_rows(tmp_path)
    assert [r["status"] for r in rows] == ["200", "200"] and rows[0]["path"] != rows[1]["path"]


def test_dry_run_writes_nothing(tmp_path, make_recorder):
    http = FakeHttp([("/injuries", Response(200, fixture_bytes("espn_injuries.json")))])
    plan = injuries.run(make_recorder(http, dry_run=True), tmp_path)
    assert not (tmp_path / "manifest.csv").exists() and not (tmp_path / "raw").exists()
    assert "7 players listed" in plan[0]


def test_server_error_counts_as_a_failure_and_keeps_the_last_list(tmp_path, make_recorder):
    http = FakeHttp([("/injuries", [Response(200, fixture_bytes("espn_injuries.json")),
                                    Response(500, b"oops"), Response(500, b"oops")])])  # fmt: skip
    rec = make_recorder(http)
    injuries.run(rec, tmp_path)
    plan = injuries.run(rec, tmp_path)
    assert rec.failures == 1 and "failed" in plan[0] and len(stored(tmp_path)) == 1
    assert injuries.read_state(tmp_path)["path"].endswith(stored(tmp_path)[0].name)


def test_main_exit_codes(tmp_path, clock):
    ok = FakeHttp([("/injuries", Response(200, fixture_bytes("espn_injuries.json")))])
    assert injuries.main(["--data-dir", str(tmp_path)], http=ok, clock=clock) == 0
    assert len(stored(tmp_path)) == 1


def test_table_gives_the_list_as_it_stood(tmp_path, make_recorder, clock):
    http = FakeHttp([("/injuries", [Response(200, fixture_bytes("espn_injuries.json")),
                                    Response(200, fixture_bytes("espn_injuries.json")),
                                    Response(200, changed_body())])])  # fmt: skip
    rec = make_recorder(http)
    t0 = clock.t
    for _ in range(3):
        clock.t += timedelta(minutes=30)
        injuries.run(rec, tmp_path)
    table = injuries.build_table(tmp_path)
    assert len(table) == 14 and table.snapshot_ts.nunique() == 2
    first = table[table.snapshot_ts == table.snapshot_ts.min()]
    # the first list was still the list at the second check, half an hour later
    assert (first.last_seen_ts - first.snapshot_ts).min() >= timedelta(minutes=29)
    assert table.player_key.tolist().count("jaylen brown") == 2
    early = injuries.status_asof(table, t0 + timedelta(minutes=45))
    late = injuries.status_asof(table, t0 + timedelta(minutes=120))
    assert early[early.player_name == "Jaylen Brown"].status.item() == "Out"
    assert late[late.player_name == "Jaylen Brown"].status.item() == "Day-To-Day"
    assert injuries.status_asof(table, datetime(2020, 1, 1, tzinfo=UTC)).empty
    assert str(table.return_date.dtype).startswith("datetime64")
