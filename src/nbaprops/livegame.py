"""Entry point: python -m nbaprops.livegame [--dry-run] [--for SECONDS] [--every SECONDS]
        python -m nbaprops.livegame --check [--data-dir data]
        python -m nbaprops.livegame --replay [--tidy-dir data/tidy_long] [--games 300]

Who is on the floor right now, from ESPN's public game summary while the game is being
played. Free (no key, no Odds API credits). Its own job and its own manifest source
(espn_live): nbaprops.capture, live and outcomes are not touched, and nbaprops.plays and
nbaprops.tidy never read these partial summaries (they read source "espn" only).

Why (2026-12-05). The in-game and possession models need the ten players on the floor. Until
now the lineups were rebuilt after the game (nbaprops.lineups on the final play-by-play), so
neither model can be run live. This is the test of the free route: the same rebuild on the
plays ESPN has published so far. Two things decide whether it works, and only game nights can
answer the first:

  1. How late and how complete the live feed is: how many seconds after a substitution
     happens does it appear, and do plays arrive in order and stay as first published?
     (--check, on captured games.)
  2. How good the rebuild is with only the plays so far. ESPN does not log the changes made
     between periods, so the five who start a period are inferred from who does something
     in it; early in a period that is not known yet. (--replay, on past games, no fetch.)

Capture. One pass: the scoreboard of the current US day (and the day before until 6 am
Eastern, for late games), then one summary per game in progress. A summary is stored (whole,
as every other source) only when it has more plays than the last one stored for that game;
otherwise nothing is written. A game that was followed and is now final gets one last fetch,
labelled [final], so the check has the finished log from the same source. State (plays stored
per game, finals done) is in <data-dir>/raw/espn_live/state.json. --for N keeps making
passes for N seconds, --every S apart (default 60); with no game in progress the run ends
after the one scoreboard request. The plist (deploy/launchd/com.merritt.nba-props.livegame
.plist) starts it every 5 minutes with --for 285, so games are read about once a minute.
Expected load: 288 scoreboard requests a day; on a game night about 150 summaries a game,
each 0.2 to 0.45 MB, so 30 to 50 MB a game and 200 to 500 MB a night. That is a lot to keep
for a season: this is meant to run for a few nights, then be judged (--check) and either
thinned to plays only or stopped.

floor_now(plays, box) is the piece a live model would call: the ten on the floor after the
last play published, the period and game clock of that play, and whether the period's
starting five were partly guessed.

--check, for every captured game with a [final] snapshot: (a) feed lag, the fetch time minus
ESPN's wall-clock stamp of the newest play in each snapshot (an upper bound: it includes up
to --every seconds of our own polling and any dead-ball time); (b) substitution lag, for each
substitution of the final log, the first snapshot that had it, minus its wall-clock stamp;
(c) plays of the final log that never appeared live, and live plays missing from or changed
in the final log; (d) the live rebuild against the after-the-game rebuild at the same game
clock: share of snapshots with all ten right, players right of ten, by minutes into the
period.

--replay, no fetch: for a sample of past games (2024-25 by default) the plays are cut at
every game minute and the rebuild from the cut is compared with the full-game rebuild. The
box score's starters are used (known at tip-off); its minutes are blanked (not known live).
One optimism remains: the roster is the list of players who played in the game.

Expected (written 2026-12-05 before the first replay). Within a period the rebuild from plays
so far equals the full-game rebuild; the misses are at the start of periods 2, 3 and 4. All
ten right in 85% to 92% of minute marks over a game; 99%+ through the first period; 40% to
60% one minute into a later period, 90% by four minutes in and 97%+ from six minutes in.
Players right of ten: about 9.7 on average, rarely under 8. Expected for --check (no live
game has been captured yet): substitutions appear 20 to 60 seconds after their stamp plus
our polling gap; a few plays per game are corrected after first publication.

Observed, --replay (2026-12-05, 300 regular-season games of 2024-25, 14,500 minute marks):
all ten right at 99.95% of marks; 9 right at 0.04%; never fewer. No drop at the start of
periods 2 to 4 (100.0% one, two and three minutes in). Against expectation: I expected only
40% to 60% right a minute into a later period. In these seasons ESPN does log the changes
made between periods, as substitutions stamped at the period's first second, so the rebuild
has them at once; the "guessed" flag is still set for 99% of marks a minute into a period
(fewer than five players have done anything yet) but the fill from the previous lineup plus
those substitutions is right. Two limits on this number: the yardstick is the same rebuild on
the whole log, so an error both share does not show (nbaprops.lineups.check compares that
rebuild with box-score minutes); and it assumes every play is in the feed the moment it
happens, which is the part only --check on live games can measure.
Observed, capture: a dry run on 2026-12-05 reached the scoreboard (no game in progress).
Observed, --check (2026-12-11, 28 captured games; headline figures as recorded in
docs/handover_site.md, the full tables were not kept): all ten right in 80.9% of snapshots,
9.64 of ten on average, substitutions seen a median 82 seconds late. Against expectation: I
expected 20 to 60 seconds. The rebuild is right when the plays are there (the replay above);
the live feed is late. The plist was unloaded on the Mini on 2026-12-13; what follows is in
docs/plan_ingame_live.md.
Observed, --check again (2026-12-16, all 37 captured games, 3,761 snapshots; full tables in
docs/eda_catalog.md, Part T): all ten right in 81.3% of snapshots, 9.65 of ten on average; feed
lag a median 48 seconds, substitutions a median 79 seconds (90th percentile 202). The wrong
lineups are short: the median run is one snapshot.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from nbaprops.http import Http, UrllibHttp
from nbaprops.outcomes import BASE, PAUSE
from nbaprops.recorder import Recorder, utcnow
from nbaprops.snapshots import ET
from nbaprops.storage import Manifest, RawStore

log = logging.getLogger("nbaprops")

SOURCE = "espn_live"
STATE_FILE = "state.json"
LATE_HOUR = 6  # before 6 am Eastern, yesterday's scoreboard can still hold a live game
EVERY_DEFAULT = 60
MARK = "timeout"  # category and type of the marker row floor_now adds


# ---------------------------------------------------------------------------------------
# Capture


def state_path(data_dir: Path) -> Path:
    return Path(data_dir) / "raw" / SOURCE / STATE_FILE


def read_state(data_dir: Path) -> dict:
    try:
        return json.loads(state_path(data_dir).read_text())
    except (OSError, ValueError):
        return {}


def write_state(data_dir: Path, state: dict) -> None:
    path = state_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state))


def board_days(now: datetime) -> list[str]:
    """Scoreboard days (YYYYMMDD, US Eastern) that can hold a game being played at `now`."""
    local = now.astimezone(ET)
    days = [local.date()]
    if local.hour < LATE_HOUR:
        days.append(local.date() - timedelta(days=1))
    return [d.strftime("%Y%m%d") for d in days]


def game_state(event: dict) -> str:
    """ESPN's state of a scoreboard event: "pre", "in" or "post"."""
    return ((event.get("status") or {}).get("type") or {}).get("state", "")


def n_plays(summary: dict) -> int:
    return len(summary.get("plays") or [])


def one_pass(rec: Recorder, data_dir: Path, state: dict) -> tuple[int, int]:
    """One look at the scoreboard and at each game in progress. Returns (games in progress,
    summaries stored). `state` is updated in place and written when something was stored."""
    live = stored = 0
    for day in board_days(rec.clock()):
        # The scoreboard is not stored: it only says which games to read.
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
            gid, phase = str(ev["id"]), game_state(ev)
            seen = state.get(gid, {})
            closing = phase == "post" and seen and not seen.get("final")
            if phase != "in" and not closing:
                continue
            live += phase == "in"
            if rec.dry_run:
                continue
            tag = "final" if closing else "live"
            got: dict = {}

            def newer(r, seen=seen, closing=closing, got=got) -> bool:
                if not r.ok:
                    return True  # let the recorder log the failure
                try:
                    got["n"] = n_plays(r.json())
                except (ValueError, AttributeError):
                    return True
                return closing or got["n"] > seen.get("plays", -1)

            rec.sleep(PAUSE)
            resp2 = rec.fetch(
                SOURCE,
                f"GET summary event={gid} ({ev.get('shortName', '')}) [{tag}]",
                lambda gid=gid: rec.http.get(f"{BASE}/summary", [("event", gid)]),
                count_rows=n_plays,
                keep=newer,
            )
            if resp2 is None or not resp2.ok or "n" not in got:
                continue
            if closing or got["n"] > seen.get("plays", -1):
                state[gid] = {"plays": got["n"], "final": bool(closing)}
                stored += 1
    if stored:
        write_state(data_dir, state)
    return live, stored


def run(rec: Recorder, data_dir: Path, seconds: float, every: float) -> list[str]:
    """Passes until `seconds` have gone by (one pass if 0), or no game is in progress."""
    state = read_state(data_dir)
    start = rec.clock()
    passes = total = 0
    while True:
        began = rec.clock()
        live, stored = one_pass(rec, data_dir, state)
        passes += 1
        total += stored
        elapsed = (rec.clock() - start).total_seconds()
        if not live or elapsed + every > seconds:
            break
        rec.sleep(max(0.0, every - (rec.clock() - began).total_seconds()))
    return [f"espn_live: {passes} passes, {live} games in progress, {total} summaries stored"]


# ---------------------------------------------------------------------------------------
# The rebuild on plays so far


def plays_frame(summary: dict):
    """One summary's plays as nbaprops.plays orders and types them."""
    import pandas as pd

    from nbaprops import plays as pl

    f = pd.DataFrame(pl.parse_plays(summary), columns=pl.COLUMNS)
    f["wallclock"] = pd.to_datetime(f.wallclock, utc=True)
    f["_down"] = -f.clock_seconds
    f = f.sort_values(["period", "_down", "sequence"], kind="stable").drop(columns="_down")
    f["home"] = f["home"].astype("boolean")
    return f.reset_index(drop=True)


def box_frame(summary: dict):
    import pandas as pd

    from nbaprops.tidy import parse_summary

    return pd.DataFrame(parse_summary(summary)[1])


def floor_now(plays, box) -> dict | None:
    """The ten on the floor after the last play in `plays` (one game, in order).

    Returns {"home": [...], "away": [...], "period", "game_seconds", "guessed"}; guessed says
    the current period's starting five were partly filled in. None if there are no plays.
    The rebuild is nbaprops.lineups.game_stints; a marker row is added so substitutions at
    the very end of the log are applied."""
    import pandas as pd

    from nbaprops import lineups

    if len(plays) == 0 or len(box) == 0:
        return None
    last = plays.iloc[[-1]].copy()
    for c in ("player_id", "assist_id", "block_id", "steal_id", "sub_out_id"):
        last[c] = None
    last["category"], last["type"], last["score_value"] = MARK, MARK, 0
    last["home"] = pd.array([pd.NA], dtype="boolean")
    both = pd.concat([plays.astype({"category": object, "type": object}), last])
    both = both.reset_index(drop=True)
    _, stints = lineups.game_stints(str(plays.espn_game_id.iloc[0]), both, box)
    if not stints:
        return None
    s = stints[-1]
    period = int(both.period.iloc[-1])
    guessed = any(row[10] for row in stints if row[2] == period)
    seconds = float(both.game_seconds.iloc[-1])
    return {"home": s[6], "away": s[7], "period": period, "game_seconds": seconds,
            "guessed": bool(guessed)}  # fmt: skip


def truth_at(stints, period: int, seconds: float) -> tuple[list, list] | None:
    """The after-the-game lineups at a game clock: the last stint of that period (or an
    earlier one) that had started by then."""
    ok = stints[(stints.period <= period) & (stints.start_seconds <= seconds)]
    if ok.empty:
        return None
    row = ok.iloc[-1]
    return list(row.home_players), list(row.away_players)


def right_of_ten(now: dict, truth: tuple[list, list]) -> int:
    return len(set(now["home"]) & set(truth[0])) + len(set(now["away"]) & set(truth[1]))


def period_of(seconds: float) -> int:
    """The period a game second belongs to when it is a cut (a period's last second is its
    own: 720 is the end of the first, not the start of the second)."""
    import math

    if seconds <= 2880:
        return max(1, math.ceil(seconds / 720))
    return 4 + math.ceil((seconds - 2880) / 300)


def period_start(period: int) -> float:
    return (period - 1) * 720.0 if period <= 4 else 2880.0 + (period - 5) * 300.0


# ---------------------------------------------------------------------------------------
# Replay on past games (no fetch)


def replay(tidy: Path, season: int, n_games: int, seed: int = 42):
    """Cut past games at every game minute; compare the rebuild from the cut with the
    full-game rebuild. Returns one row per (game, minute mark)."""
    import numpy as np
    import pandas as pd

    games = pd.read_parquet(tidy / "games.parquet")
    ids = games[(games.season == season) & (games.season_type == 2)].espn_game_id.astype(str)
    pick = ids.sample(min(n_games, len(ids)), random_state=seed).tolist()
    plays = pd.read_parquet(tidy / "plays.parquet", filters=[("espn_game_id", "in", pick)])
    box = pd.read_parquet(tidy / "box_scores.parquet", filters=[("espn_game_id", "in", pick)])
    stints = pd.read_parquet(tidy / "stints.parquet", filters=[("espn_game_id", "in", pick)])
    box = box.assign(minutes=0)  # minutes are not known while the game is on
    rows = []
    for gid, g in plays.groupby("espn_game_id", observed=True, sort=False):
        b, st = box[box.espn_game_id == gid], stints[stints.espn_game_id == gid]
        g = g.reset_index(drop=True)
        secs, per = g.game_seconds.to_numpy(), g.period.to_numpy()
        for cut in np.arange(60.0, float(secs.max()) + 1, 60.0):
            p = period_of(cut)
            part = g[(per < p) | ((per == p) & (secs <= cut))]
            now = floor_now(part, b)
            truth = truth_at(st, p, cut)
            if now is None or truth is None:
                continue
            rows.append(
                {"espn_game_id": gid, "cut": cut, "period": p,
                 "into_period": (cut - period_start(p)) / 60, "guessed": now["guessed"],
                 "right": right_of_ten(now, truth)}
            )  # fmt: skip
    return pd.DataFrame(rows)


def print_replay(t) -> None:
    import pandas as pd

    t = t.assign(all_ten=t.right == 10)
    print(f"replay: {t.espn_game_id.nunique()} games, {len(t):,} minute marks")
    print(f"all ten right: {t.all_ten.mean():.1%}; players right of ten: {t.right.mean():.2f};"
          f" 8 or fewer right: {(t.right <= 8).mean():.1%}")  # fmt: skip
    print("\nby period (share with all ten right, mean right of ten, marks):")
    by = t.groupby("period").agg(all_ten=("all_ten", "mean"), right=("right", "mean"),
                                 marks=("right", "size"))  # fmt: skip
    print(by.round(3).to_string())
    later = t[t.period.between(2, 4)]
    print("\nperiods 2 to 4, by minutes into the period:")
    by = later.groupby("into_period").agg(all_ten=("all_ten", "mean"), right=("right", "mean"),
                                          guessed=("guessed", "mean"))  # fmt: skip
    print(by.round(3).to_string())
    print("\nright of ten, share of marks:")
    print(t.right.value_counts(normalize=True).sort_index(ascending=False).round(4).to_string())
    pd.options.display.width = 200


# ---------------------------------------------------------------------------------------
# Check on captured games


def captured(data_dir: Path) -> dict[str, list[tuple]]:
    """event id -> [(fetched_at, tag, path)] of stored summaries, oldest first."""
    import re

    from nbaprops.tidy import local_path

    label = re.compile(r"GET summary event=(\d+) .*\[(live|final)\]")
    out: dict[str, list[tuple]] = {}
    for row in Manifest(data_dir).rows():
        if row["source"] != SOURCE or row["status"] != "200" or not row.get("path"):
            continue
        m = label.match(row["request"])
        if m:
            path = local_path(data_dir, row["path"])
            out.setdefault(m.group(1), []).append((row["fetched_at"], m.group(2), path))
    return {k: sorted(v) for k, v in out.items()}


def check(data_dir: Path) -> int:
    import pandas as pd

    from nbaprops import lineups

    games = {g: v for g, v in captured(data_dir).items() if any(t == "final" for _, t, _ in v)}
    if not games:
        print("no captured game has a [final] snapshot yet; run the capture through a game")
        return 0
    lag, sub_lag, marks, notes = [], [], [], []
    for gid, shots in games.items():
        final = json.loads(Path([p for _, t, p in shots if t == "final"][-1]).read_bytes())
        fp, fb = plays_frame(final), box_frame(final)
        _, rows = lineups.game_stints(gid, fp, fb)
        stints = pd.DataFrame(rows, columns=lineups.STINT_COLUMNS)
        final_text = dict(zip(fp.play_id, fp.text, strict=True))
        subs = fp[fp.category == "substitution"].set_index("play_id").wallclock
        first_seen: dict[str, pd.Timestamp] = {}
        ever: set[str] = set()
        changed = 0
        for fetched_at, tag, path in shots:
            if tag != "live":
                continue
            when = pd.Timestamp(fetched_at)
            body = json.loads(Path(path).read_bytes())
            lp = plays_frame(body)
            if lp.empty:
                continue
            for pid, text in zip(lp.play_id, lp.text, strict=True):
                if pid not in ever:
                    ever.add(pid)
                    first_seen[pid] = when
                    changed += pid in final_text and final_text[pid] != text
            newest = lp.wallclock.max()
            if pd.notna(newest):
                lag.append((when - newest).total_seconds())
            now = floor_now(lp, box_frame(body))
            truth = None if now is None else truth_at(stints, now["period"], now["game_seconds"])
            if truth is not None:
                into = (now["game_seconds"] - period_start(now["period"])) / 60
                right = right_of_ten(now, truth)
                marks.append({"espn_game_id": gid, "period": now["period"], "into_period": into,
                              "guessed": now["guessed"], "right": right})  # fmt: skip
        for pid, stamp in subs.items():
            if pid in first_seen and pd.notna(stamp):
                sub_lag.append((first_seen[pid] - stamp).total_seconds())
        never = len(set(fp.play_id) - ever)
        gone = len(ever - set(fp.play_id))
        notes.append(f"game {gid}: {len(shots) - 1} live snapshots, {len(fp)} final plays,"
                     f" {never} never seen live, {gone} live plays not in the final log,"
                     f" {changed} with changed text")  # fmt: skip
    print("\n".join(notes))
    for name, values in [("feed lag (fetch minus newest play's stamp)", lag),
                         ("substitution lag (first seen minus its stamp)", sub_lag)]:  # fmt: skip
        s = pd.Series(values, dtype=float)
        if len(s):
            q = s.quantile([0.1, 0.5, 0.9]).round(0).tolist()
            print(f"{name}, seconds: 10th {q[0]:.0f}, median {q[1]:.0f}, 90th {q[2]:.0f}"
                  f" ({len(s):,} values)")  # fmt: skip
    m = pd.DataFrame(marks)
    if len(m):
        m["all_ten"] = m.right == 10
        print(f"\nlive rebuild against the after-the-game rebuild, {len(m):,} snapshots:")
        print(f"all ten right {m.all_ten.mean():.1%}, players right of ten {m.right.mean():.2f}")
        bands = ["0-1", "1-2", "2-4", "4-6", "6-12"]
        m["band"] = pd.cut(m.into_period, [-0.01, 1, 2, 4, 6, 12], labels=bands)
        by = m.groupby(["period", "band"], observed=True).agg(
            all_ten=("all_ten", "mean"), right=("right", "mean"), snapshots=("right", "size")
        )
        print("by period and minutes into it:")
        print(by.round(3).to_string())
    return 0


# ---------------------------------------------------------------------------------------
# Entry point


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.livegame", description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="scoreboard only; write nothing")
    p.add_argument("--data-dir", default="data", type=Path)
    p.add_argument("--for", dest="seconds", type=float, default=0.0,
                   help="keep making passes for this many seconds (default: one pass)")  # fmt: skip
    p.add_argument("--every", type=float, default=EVERY_DEFAULT, help="seconds between passes")
    p.add_argument("--check", action="store_true", help="no fetch: judge the captured games")
    p.add_argument("--replay", action="store_true", help="no fetch: replay past games")
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--season", type=int, default=2025, help="replay season (2025 = 2024-25)")
    p.add_argument("--games", type=int, default=300, help="replay sample size")
    return p.parse_args(argv)


def main(
    argv: list[str] | None = None, http: Http | None = None, clock=utcnow, sleep=time.sleep
) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.replay:
        print_replay(replay(args.tidy_dir, args.season, args.games))
        return 0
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
