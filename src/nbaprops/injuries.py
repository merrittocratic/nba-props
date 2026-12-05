"""Entry point: python -m nbaprops.injuries [--dry-run] [--data-dir data] [--tidy DIR]

ESPN's NBA injury report: who is out or day-to-day, with what, and when he is expected back.
One free request to ESPN's public site API (no key, no Odds API credits), meant to run every
30 minutes on the Mac Mini (deploy/launchd/com.merritt.nba-props.injuries.plist). It is its own
job: nbaprops.capture and nbaprops.live are not touched and do not call it.

    uv run python -m nbaprops.injuries                  # one fetch
    uv run python -m nbaprops.injuries --dry-run        # fetch, print, write nothing
    uv run python -m nbaprops.injuries --data-dir data/mini --tidy data/tidy_long
        # no fetch: build <DIR>/injuries.parquet from the raw files

Why (2026-12-05): the week-ahead page showed a full forecast for a player who had missed four
games with a hamstring injury. The model reads box scores, which say a player did not play
but not that he will not. This report says it before the game.

Storage. The response is about 1.1 MB, nearly all of it links and logos, and most fetches find
nothing new. So a body is written to <data-dir>/raw/espn_injuries/<date>/<UTC timestamp>.json
(as every other source) only when the list itself changed since the last stored one: the
entries are reduced to the columns of the tidy table and hashed; the hash and path of the last
stored file sit in <data-dir>/raw/espn_injuries/last.json. A fetch that finds the same list
writes no file and logs a manifest row with status "200 unchanged" and the path of the stored
file it matched, so the manifest still says when the list was last checked. Expected: 48
fetches a day, 5 to 20 of them stored (5 to 25 MB a day); none of it costs credits.

Tidy table (--tidy): one row per stored snapshot and listed player. Columns: snapshot_ts (when
that list was first seen), last_seen_ts (the last fetch that still found it), team,
espn_player_id (from the player's ESPN link, the id the box scores use), player_name,
player_key (nbaprops.tidy.normalize_name), status ("Out", "Day-To-Day", "Suspension"),
status_abbr, fantasy_status ("OUT", "GTD" = game-time decision, "OFS" = out for the season),
injury_type, location, side, detail, return_date (ESPN's estimate, a day), updated_at (when
ESPN last edited the entry), short_comment, injury_id. A player not in a snapshot was not
listed then. status_asof gives the list as it stood at a moment and reads nothing later, which
is what a forecast made at that moment may use.

Limits: the history starts when this job starts (ESPN serves only the current list); ESPN's
list is edited by hand and can lag the official NBA report; "Day-To-Day" covers everything
from probable to doubtful.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

from nbaprops.http import Http, UrllibHttp
from nbaprops.recorder import Recorder, utcnow
from nbaprops.storage import Manifest, RawStore

log = logging.getLogger("nbaprops")

SOURCE = "espn_injuries"
URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
REQUEST = "GET /injuries"
UNCHANGED = "200 unchanged"
STATE_FILE = "last.json"
COLUMNS = ["team", "espn_player_id", "player_name", "status", "status_abbr", "fantasy_status",
           "injury_type", "location", "side", "detail", "return_date", "updated_at",
           "short_comment", "injury_id"]  # fmt: skip
PLAYER_ID = re.compile(r"/id/(\d+)")


def player_id(athlete: dict) -> str:
    """ESPN's player id, read from the first of his links that carries one ("" if none)."""
    for link in athlete.get("links") or []:
        m = PLAYER_ID.search(link.get("href") or "")
        if m:
            return m.group(1)
    return ""


def entries(body: dict) -> list[dict]:
    """The report as flat rows (COLUMNS), one per listed player, in a stable order."""
    rows = []
    for team in body["injuries"]:
        for e in team.get("injuries") or []:
            athlete = e.get("athlete") or {}
            d = e.get("details") or {}
            rows.append(
                {
                    "team": team.get("displayName", ""),
                    "espn_player_id": player_id(athlete),
                    "player_name": athlete.get("displayName", ""),
                    "status": e.get("status", ""),
                    "status_abbr": (e.get("type") or {}).get("abbreviation", ""),
                    "fantasy_status": (d.get("fantasyStatus") or {}).get("abbreviation", ""),
                    "injury_type": d.get("type", ""),
                    "location": d.get("location", ""),
                    "side": d.get("side", ""),
                    "detail": d.get("detail", ""),
                    "return_date": d.get("returnDate", ""),
                    "updated_at": e.get("date", ""),
                    "short_comment": e.get("shortComment", ""),
                    "injury_id": str(e.get("id", "")),
                }
            )
    return sorted(rows, key=lambda r: (r["team"], r["player_name"], r["injury_id"]))


def content_hash(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def source_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "raw" / SOURCE


def read_state(data_dir: Path) -> dict:
    path = source_dir(data_dir) / STATE_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def newest_file(data_dir: Path) -> str:
    """The stored snapshot written last (names sort by time), as the manifest writes paths."""
    files = sorted(p for p in source_dir(data_dir).glob("*/*.json"))
    return str(files[-1]) if files else ""


def run(rec: Recorder, data_dir: Path) -> list[str]:
    """One fetch. Stores the body when the list changed; otherwise logs it as unchanged."""
    last = read_state(data_dir)
    seen: dict = {}

    def changed(resp) -> bool:
        if not resp.ok:
            return True  # let the recorder log the failure
        try:
            rows = entries(resp.json())
        except (ValueError, KeyError, TypeError, AttributeError):
            return True  # not the shape we know: keep it, the recorder marks it unparsed
        seen["hash"], seen["n"] = content_hash(rows), len(rows)
        return seen["hash"] != last.get("hash") or not last.get("path")

    fetched_at = rec.clock()
    resp = rec.fetch(
        SOURCE,
        REQUEST,
        lambda: rec.http.get(URL),
        count_rows=lambda j: len(entries(j)),
        keep=changed,
    )
    if resp is None or not resp.ok:
        return ["espn_injuries: request failed"]
    if "hash" not in seen:
        return ["espn_injuries: response not understood, body kept as it came"]
    if seen["hash"] == last.get("hash") and last.get("path"):
        if not rec.dry_run:
            rec.manifest.append(
                {"source": SOURCE, "fetched_at": fetched_at.isoformat(), "status": UNCHANGED,
                 "row_count": seen["n"], "request_cost": 0, "request": REQUEST,
                 "path": last["path"]}
            )  # fmt: skip
        return [f"espn_injuries: {seen['n']} players listed, same list as {last['path']}"]
    if rec.dry_run:
        return [f"espn_injuries: {seen['n']} players listed, a new list (dry run, not stored)"]
    path = newest_file(data_dir)
    state = source_dir(data_dir) / STATE_FILE
    state.write_text(json.dumps({"hash": seen["hash"], "path": path}))
    return [f"espn_injuries: {seen['n']} players listed, stored {path}"]


# ---------------------------------------------------------------------------------------
# Tidy table


def local_path(data_dir: Path, manifest_path: str) -> Path:
    """A manifest path under this data dir: the manifest holds the path as written on the
    machine that fetched (data/raw/...), the laptop's copy sits under another root."""
    tail = manifest_path.split("raw/", 1)[-1]
    return Path(data_dir) / "raw" / tail


def build_table(data_dir: Path):
    """The tidy table from the stored snapshots and the manifest (see the module docstring)."""
    import pandas as pd

    from nbaprops.tidy import normalize_name

    first: dict[str, str] = {}
    last: dict[str, str] = {}
    for row in Manifest(data_dir).rows():
        if row["source"] != SOURCE or row["status"] not in ("200", UNCHANGED) or not row["path"]:
            continue
        key = row["path"].split("raw/", 1)[-1]
        first[key] = min(first.get(key, row["fetched_at"]), row["fetched_at"])
        last[key] = max(last.get(key, row["fetched_at"]), row["fetched_at"])
    frames = []
    for key in sorted(first):
        path = local_path(data_dir, key)
        if not path.exists():
            log.warning("[%s] stored file missing: %s", SOURCE, path)
            continue
        rows = entries(json.loads(path.read_bytes()))
        f = pd.DataFrame(rows, columns=COLUMNS)
        f.insert(0, "snapshot_ts", pd.Timestamp(first[key]))
        f.insert(1, "last_seen_ts", pd.Timestamp(last[key]))
        frames.append(f)
    cols = ["snapshot_ts", "last_seen_ts", *COLUMNS]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    out.insert(5, "player_key", [normalize_name(n) for n in out.player_name])
    for c in ("return_date", "updated_at"):
        out[c] = pd.to_datetime(out[c], utc=True, errors="coerce")
    return out


def status_asof(table, when: datetime):
    """The list as it stood at `when`: the rows of the latest snapshot first seen at or before
    it. Empty if there is none. Reads nothing fetched later."""
    import pandas as pd

    when = pd.Timestamp(when)
    when = when.tz_localize("UTC") if when.tzinfo is None else when
    seen = table[table.snapshot_ts <= when]
    if seen.empty:
        return seen
    return seen[seen.snapshot_ts == seen.snapshot_ts.max()].reset_index(drop=True)


# ---------------------------------------------------------------------------------------
# Entry point


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.injuries", description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="fetch and print; write nothing")
    p.add_argument("--data-dir", default="data", type=Path)
    p.add_argument(
        "--tidy",
        type=Path,
        default=None,
        metavar="DIR",
        help="no fetch: write DIR/injuries.parquet from the stored snapshots",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None, http: Http | None = None, clock=utcnow) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.tidy is not None:
        table = build_table(args.data_dir)
        args.tidy.mkdir(parents=True, exist_ok=True)
        table.to_parquet(args.tidy / "injuries.parquet", index=False)
        print(f"wrote {args.tidy / 'injuries.parquet'}: {len(table):,} rows, "
              f"{table.snapshot_ts.nunique()} snapshots")  # fmt: skip
        return 0
    rec = Recorder(http or UrllibHttp(), RawStore(args.data_dir), Manifest(args.data_dir),
                   dry_run=args.dry_run, clock=clock)  # fmt: skip
    try:
        plan = run(rec, args.data_dir)
    except Exception as e:  # a crash must leave a line in the log and a non-zero exit
        rec.failures += 1
        log.exception("[%s] crashed: %s", SOURCE, e)
        plan = []
    for line in plan:
        print(line)
    print(f"failures: {rec.failures}")
    return 1 if rec.failures else 0


if __name__ == "__main__":
    sys.exit(main())
