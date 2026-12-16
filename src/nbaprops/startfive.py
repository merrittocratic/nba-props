"""Entry point: python -m nbaprops.startfive [--dry-run] [--for SECONDS] [--every SECONDS]
        python -m nbaprops.startfive --check [--data-dir data]

When does ESPN show a game's starting five before tip, and is it right? A measurement, not a
forecast input yet. Free (no key, no Odds API credits). Its own job and its own manifest
source (espn_startfive): capture, live, livegame and injuries are not touched.

Why (2026-12-16). The game-day forecast has a fit for the confirmed five (catalog Part R, the
`conf` cut) and no live source for it. A one-night probe on 2026-12-15 (two games, from the
laptop) found the five in ESPN's per-team game roster 24 and 27 minutes before the scheduled
tip, right for all four teams, with one team's five changed 14 minutes before tip. ESPN's game
summary had no player list before tip, and the NBA's own live files refuse automated requests
(HTTP 403; not worked around). This module repeats that probe every night so the spread of
posting times and the share of late changes can be read from more than two games.

Capture. One pass: the scoreboard of the current US day (and the day before until 6 am
Eastern), then for each game not yet started whose scheduled tip is at most LEAD_MINUTES away,
one roster request per team:
  <core>/events/<game>/competitions/<game>/competitors/<team>/roster
A roster is stored (whole, as every other source) only when its list of players or its
starters changed since the last one stored for that team and game; each change also adds one
line to <data-dir>/raw/espn_startfive/log.jsonl (kind "roster": when, game, scheduled tip,
team, the players listed, the starters, whether the list is the game-night list). When a
followed game has started, its summary is read once for the box score's starters (kind
"truth") and the game is done. The summary is not stored. State is in state.json beside the
log. --for N keeps making passes for N seconds, --every S apart (default 120); with no game
to follow the run ends after the one scoreboard request. The plist
(deploy/launchd/com.merritt.nba-props.startfive.plist) starts it every 5 minutes with
--for 285, so a followed game is read about every 2 minutes.
Expected load: 288 scoreboard requests a day; per game about 50 passes of 2 roster requests
(100 minutes at 2 minutes), so about 100 requests a game and 1,500 on a 15-game night, a
second apart. Stored: 3 to 5 small roster files per team per game.

--check, no fetch: for every team-game in the log, minutes before the scheduled tip at which
the game-night list and the five first appeared, how many times the five changed afterwards,
when it last changed, and whether the last five seen before tip equals the box score's.
Times are against the scheduled tip (the real tip is usually several minutes later) and are
late by up to the polling gap.

Expected before more nights are read (written 2026-12-16): the five first appears 20 to 35
minutes before the scheduled tip for most teams, a few later than 15; the last five seen is
the box score's for 97% or more of teams; the five changes after it first appears for about
one team in ten.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from nbaprops.http import Http, UrllibHttp
from nbaprops.livegame import board_days, game_state
from nbaprops.outcomes import BASE
from nbaprops.recorder import Recorder, utcnow
from nbaprops.storage import Manifest, RawStore

log = logging.getLogger("nbaprops")

SOURCE = "espn_startfive"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
STATE_FILE = "state.json"
LOG_FILE = "log.jsonl"
LEAD_MINUTES = 100  # follow a game from this long before its scheduled tip
LATE_MINUTES = 180  # a game still "pre" this long after its scheduled tip is not followed
EVERY_DEFAULT = 120
TRUTH_TRIES = 30  # looks at a started game's box score before giving up on its starters
PAUSE = 1.0


# ---------------------------------------------------------------------------------------
# Capture


def source_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "raw" / SOURCE


def read_state(data_dir: Path) -> dict:
    try:
        return json.loads((source_dir(data_dir) / STATE_FILE).read_text())
    except (OSError, ValueError):
        return {}


def write_state(data_dir: Path, state: dict) -> None:
    path = source_dir(data_dir) / STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state))


def add_line(data_dir: Path, line: dict) -> None:
    path = source_dir(data_dir) / LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(line) + "\n")


def tip_time(event: dict) -> datetime | None:
    try:
        return datetime.fromisoformat(str(event["date"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None


def event_teams(event: dict) -> dict[str, str]:
    """Team abbreviation -> ESPN team id, for the two sides of a scoreboard event."""
    comp = (event.get("competitions") or [{}])[0]
    out = {}
    for c in comp.get("competitors") or []:
        team = c.get("team") or {}
        if team.get("id"):
            out[str(team.get("abbreviation") or team["id"])] = str(team["id"])
    return out


def roster_view(body: dict) -> dict:
    """What a roster body says: the players listed, the starters, and whether it is the
    game-night list (its entries carry a starter field; the earlier full roster does not)."""
    entries = body.get("entries") or []
    listed = sorted(str(e.get("playerId")) for e in entries)
    starters = sorted(str(e.get("playerId")) for e in entries if e.get("starter"))
    names = {str(e.get("playerId")): e.get("displayName") for e in entries if e.get("displayName")}
    return {
        "listed": listed,
        "starters": starters,
        "game_list": any("starter" in e for e in entries),
        "names": {p: names[p] for p in starters if p in names},
    }


def summary_starters(summary: dict) -> dict[str, list[str]]:
    """Team abbreviation -> the box score's starters (ESPN athlete ids), from a game summary."""
    out = {}
    for t in (summary.get("boxscore") or {}).get("players") or []:
        team = t.get("team") or {}
        ath = [a for s in t.get("statistics") or [] for a in s.get("athletes") or []]
        five = sorted(str(a["athlete"]["id"]) for a in ath if a.get("starter"))
        out[str(team.get("abbreviation") or team.get("id"))] = five
    return out


def one_pass(rec: Recorder, data_dir: Path, state: dict) -> tuple[int, int]:
    """One look at the scoreboard, at the rosters of each game close to its tip, and at the
    box score of each followed game that has started. Returns (games still being followed,
    rosters stored). `state` is updated in place and written when something changed."""
    following = stored = 0
    changed = False
    for day in board_days(rec.clock()):
        resp = rec.fetch(
            SOURCE,
            f"GET scoreboard dates={day}",
            lambda day=day: rec.http.get(f"{BASE}/scoreboard", [("dates", day), ("limit", "50")]),
            count_rows=lambda body: len(body.get("events", [])),
            keep=lambda r: not r.ok,
        )
        if resp is None or not resp.ok:
            continue
        for ev in resp.json().get("events", []):
            gid, phase, tip = str(ev["id"]), game_state(ev), tip_time(ev)
            seen = state.get(gid)
            if phase == "pre":
                if tip is None:
                    continue
                mins = (tip - rec.clock()).total_seconds() / 60
                if mins > LEAD_MINUTES or mins < -LATE_MINUTES:
                    continue
                following += 1
                if rec.dry_run:
                    continue
                seen = state.setdefault(gid, {"teams": {}, "truth": False})
                for team, tid in event_teams(ev).items():
                    got: dict = {}

                    def newer(r, seen=seen, team=team, got=got) -> bool:
                        if not r.ok:
                            return True  # let the recorder log the failure
                        try:
                            got["view"] = roster_view(r.json())
                        except (ValueError, AttributeError, TypeError):
                            return True
                        sig = [got["view"]["listed"], got["view"]["starters"]]
                        return sig != seen["teams"].get(team)

                    rec.sleep(PAUSE)
                    url = f"{CORE}/events/{gid}/competitions/{gid}/competitors/{tid}/roster"
                    at = rec.clock()
                    resp2 = rec.fetch(
                        SOURCE,
                        f"GET roster event={gid} team={team} ({ev.get('shortName', '')})",
                        lambda url=url: rec.http.get(url),
                        count_rows=lambda body: len(body.get("entries") or []),
                        keep=newer,
                    )
                    if resp2 is None or not resp2.ok or "view" not in got:
                        continue
                    view = got["view"]
                    sig = [view["listed"], view["starters"]]
                    if sig == seen["teams"].get(team):
                        continue
                    seen["teams"][team] = sig
                    stored += 1
                    changed = True
                    add_line(
                        data_dir,
                        {"kind": "roster", "at": at.isoformat(), "game": gid,
                         "name": ev.get("shortName", ""), "tip": tip.isoformat(), "team": team,
                         **view},
                    )  # fmt: skip
            elif seen and not seen.get("truth") and not rec.dry_run:
                following += 1
                rec.sleep(PAUSE)
                at = rec.clock()
                resp2 = rec.fetch(
                    SOURCE,
                    f"GET summary event={gid} ({ev.get('shortName', '')}) [starters]",
                    lambda gid=gid: rec.http.get(f"{BASE}/summary", [("event", gid)]),
                    count_rows=lambda body: len(summary_starters(body)),
                    keep=lambda r: not r.ok,
                )
                if resp2 is None or not resp2.ok:
                    continue
                try:
                    five = summary_starters(resp2.json())
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                if len(five) < 2 or any(len(v) != 5 for v in five.values()):
                    # The box score is not filled in yet: look again next pass, but not for
                    # ever (a postponed game never gets one).
                    seen["tries"] = seen.get("tries", 0) + 1
                    seen["truth"] = seen["tries"] >= TRUTH_TRIES
                    changed = True
                    continue
                seen["truth"] = True
                following -= 1
                changed = True
                add_line(
                    data_dir,
                    {"kind": "truth", "at": at.isoformat(), "game": gid,
                     "name": ev.get("shortName", ""),
                     "tip": tip.isoformat() if tip else None, "starters": five},
                )  # fmt: skip
    if changed:
        write_state(data_dir, state)
    return following, stored


def run(rec: Recorder, data_dir: Path, seconds: float, every: float) -> list[str]:
    """Passes until `seconds` have gone by (one pass if 0), or no game is being followed."""
    state = read_state(data_dir)
    start = rec.clock()
    passes = total = 0
    while True:
        began = rec.clock()
        following, stored = one_pass(rec, data_dir, state)
        passes += 1
        total += stored
        elapsed = (rec.clock() - start).total_seconds()
        if not following or elapsed + every > seconds:
            break
        rec.sleep(max(0.0, every - (rec.clock() - began).total_seconds()))
    return [f"{SOURCE}: {passes} passes, {following} games followed, {total} rosters stored"]


# ---------------------------------------------------------------------------------------
# The check


def read_log(data_dir: Path) -> list[dict]:
    try:
        text = (source_dir(data_dir) / LOG_FILE).read_text()
    except OSError:
        return []
    out = []
    for raw in text.splitlines():
        try:
            out.append(json.loads(raw))
        except ValueError:
            continue
    return out


def minutes_before(tip: str, at: str) -> float:
    return (datetime.fromisoformat(tip) - datetime.fromisoformat(at)).total_seconds() / 60


def team_rows(lines: list[dict]) -> list[dict]:
    """One row per team-game: when the game-night list and the five first appeared (minutes
    before the scheduled tip), changes of the five after that, and the comparison with the
    box score (None when the box score's starters were never read)."""
    truth = {x["game"]: x["starters"] for x in lines if x.get("kind") == "truth"}
    groups: dict[tuple, list[dict]] = {}
    for x in lines:
        if x.get("kind") == "roster":
            groups.setdefault((x["game"], x["team"]), []).append(x)
    rows = []
    for (gid, team), looks in sorted(groups.items()):
        looks.sort(key=lambda x: x["at"])
        tip = looks[0]["tip"]
        lists = [x for x in looks if x.get("game_list")]
        fives = [x for x in looks if len(x.get("starters") or []) == 5]
        seq = []
        for x in fives:
            if not seq or x["starters"] != seq[-1]["starters"]:
                seq.append(x)
        real = (truth.get(gid) or {}).get(team)
        rows.append(
            {"game": gid, "name": looks[0].get("name", ""), "team": team, "tip": tip,
             "list_min": round(minutes_before(tip, lists[0]["at"]), 1) if lists else None,
             "five_min": round(minutes_before(tip, seq[0]["at"]), 1) if seq else None,
             "changes": max(0, len(seq) - 1),
             "last_change_min": round(minutes_before(tip, seq[-1]["at"]), 1) if seq else None,
             "right": None if real is None or not seq else seq[-1]["starters"] == real,
             "first_right": None if real is None or not seq else seq[0]["starters"] == real}
        )  # fmt: skip
    return rows


def spread(values: list[float]) -> str:
    if not values:
        return "none"
    v = sorted(values)
    return f"earliest {v[-1]:.0f}, median {statistics.median(v):.0f}, latest {v[0]:.0f}"


def check(data_dir: Path) -> int:
    rows = team_rows(read_log(data_dir))
    if not rows:
        print(f"no roster lines in {source_dir(data_dir) / LOG_FILE}")
        return 0
    print("Minutes are before the scheduled tip; a negative number is after it.")
    print(f"{'tip (UTC)':<17}{'game':<12}{'team':<6}{'list':>7}{'five':>7}{'changes':>9}"
          f"{'last change':>13}  last five right")  # fmt: skip
    for r in rows:
        right = {None: "not read", True: "yes", False: "NO"}[r["right"]]

        def cell(v):
            return "-" if v is None else f"{v:.0f}"

        last = cell(r["last_change_min"])
        print(f"{r['tip'][:16]:<17}{r['name']:<12}{r['team']:<6}{cell(r['list_min']):>7}"
              f"{cell(r['five_min']):>7}{r['changes']:>9}{last:>13}  {right}")  # fmt: skip
    with_five = [r for r in rows if r["five_min"] is not None]
    judged = [r for r in with_five if r["right"] is not None]
    print()
    print(f"team-games: {len(rows)} in {len({r['game'] for r in rows})} games; "
          f"a five seen before the game started: {len(with_five)}")  # fmt: skip
    print(f"five first seen, minutes before tip: {spread([r['five_min'] for r in with_five])}")
    print("game-night list first seen: "
          + spread([r["list_min"] for r in rows if r["list_min"] is not None]))  # fmt: skip
    print(f"five changed after it first appeared: {sum(r['changes'] > 0 for r in with_five)} "
          f"of {len(with_five)}")  # fmt: skip
    if judged:
        print(f"last five seen equals the box score: {sum(r['right'] for r in judged)} of "
              f"{len(judged)}; first five seen: {sum(r['first_right'] for r in judged)} of "
              f"{len(judged)}")  # fmt: skip
    for cut in (30, 20, 15, 10):
        n = sum(r["five_min"] >= cut for r in with_five)
        print(f"  five up at least {cut} minutes before tip: {n} of {len(rows)}")
    return 0


# ---------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.startfive", description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="scoreboard only; write nothing")
    p.add_argument("--data-dir", default="data", type=Path)
    p.add_argument("--for", dest="seconds", type=float, default=0.0,
                   help="keep making passes for this many seconds (default: one pass)")  # fmt: skip
    p.add_argument("--every", type=float, default=EVERY_DEFAULT, help="seconds between passes")
    p.add_argument("--check", action="store_true", help="no fetch: read the log")
    return p.parse_args(argv)


def main(
    argv: list[str] | None = None, http: Http | None = None, clock=utcnow, sleep=time.sleep
) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.check:
        return check(args.data_dir)
    rec = Recorder(http or UrllibHttp(), RawStore(args.data_dir), Manifest(args.data_dir),
                   dry_run=args.dry_run, clock=clock, sleep=sleep)  # fmt: skip
    try:
        plan = run(rec, args.data_dir, args.seconds, args.every)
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
