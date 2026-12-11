"""The Odds API: NBA player props per event, one snapshot kind at a time (see snapshots.py).

Costs (v4 docs): GET /events is free; GET /events/{id}/odds costs
[unique markets returned] x [regions], so at most len(MARKETS) x len(REGIONS).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from nbaprops import snapshots
from nbaprops.budget import CreditBudget, header_int
from nbaprops.recorder import Recorder

log = logging.getLogger("nbaprops")

SOURCE = "odds_api"
BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"
MARKETS = (
    "player_points",
    "player_rebounds",
    "player_assists",
    "player_threes",
    "player_points_rebounds_assists",
    "player_points_rebounds",
)
# us_dfs carries Underdog, PrizePicks, Pick6 and Dabble lines (prices are indicative only)
REGIONS = ("us", "us_dfs")
# Intraday snapshots (snapshots.intraday_kind): points at US sportsbooks only, 1 credit.
INTRADAY_MARKETS = ("player_points",)
INTRADAY_REGIONS = ("us",)


def worst_case_cost() -> int:
    return len(MARKETS) * len(REGIONS)


def intraday_cost() -> int:
    return len(INTRADAY_MARKETS) * len(INTRADAY_REGIONS)


def iso_z(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def count_outcomes(event: dict) -> int:
    return sum(
        len(m.get("outcomes", []))
        for b in event.get("bookmakers", [])
        for m in b.get("markets", [])
    )


def run(
    rec: Recorder, api_key: str, budget: CreditBudget, now: datetime, hours_ahead: int
) -> tuple[list[str], set[str]]:
    """Take the snapshot due now, if any, for each event tipping off within hours_ahead.

    Returns plan lines and the snapshot kinds captured (or, in a dry run, due).
    An open check that finds no lines posted yet costs nothing and is not saved.
    """
    # The early points trial (snapshots.early_kind) needs the events out to EARLY_LOOKBACK;
    # listing events is free, and nothing else here acts on a game further out than its window.
    ahead = timedelta(hours=hours_ahead)
    if now < snapshots.EARLY_UNTIL:
        ahead = max(ahead, snapshots.EARLY_LOOKBACK)
    window = (iso_z(now), iso_z(now + ahead))

    def on_response(resp):
        budget.record(resp)

    events_resp = rec.fetch(
        SOURCE,
        f"GET /events commenceTimeFrom={window[0]} commenceTimeTo={window[1]}",
        lambda: rec.http.get(
            f"{BASE}/events",
            [
                ("apiKey", api_key),
                ("dateFormat", "iso"),
                ("commenceTimeFrom", window[0]),
                ("commenceTimeTo", window[1]),
            ],
        ),
        count_rows=len,
        cost=lambda r: header_int(r, "x-requests-last") or 0,
        precheck=lambda: budget.check(0),
        on_response=on_response,
    )
    if events_resp is None or not events_resp.ok:
        return [f"odds_api: could not list events (spent today {budget.spent_today})"], set()
    events = events_resp.json()
    taken = snapshots.done(rec.manifest, SOURCE)
    due = []
    for ev in events:
        kind = snapshots.due_kind(snapshots.parse_tip(ev["commence_time"]), now)
        if kind and (ev["id"], kind) not in taken:
            due.append((ev, kind))
    # Intraday points-only snapshots, once the game's props are up (open taken).
    # Queued after the full snapshots so the daily cap can never starve a close.
    intraday = []
    for ev in events:
        kind = snapshots.intraday_kind(snapshots.parse_tip(ev["commence_time"]), now)
        if kind and (ev["id"], "open") in taken and (ev["id"], kind) not in taken:
            intraday.append((ev, kind))
    # Early trial: the same points-only check 30 to 48 hours out, before any open exists.
    # Queued last. An empty answer costs nothing and is saved, so the slot is not asked twice.
    for ev in events:
        kind = snapshots.early_kind(snapshots.parse_tip(ev["commence_time"]), now)
        if kind and (ev["id"], kind) not in taken:
            intraday.append((ev, kind))
    worst, worst_intra = worst_case_cost(), intraday_cost()
    run_worst = worst * len(due) + worst_intra * len(intraday)
    plan = [
        f"odds_api: {len(events)} events tipping off {window[0]} .. {window[1]}, "
        f"{len(due)} with a snapshot due, {len(intraday)} with an intraday snapshot due",
        f"odds_api: markets={','.join(MARKETS)} regions={','.join(REGIONS)}; "
        f"intraday markets={','.join(INTRADAY_MARKETS)} regions={','.join(INTRADAY_REGIONS)}",
        f"odds_api: up to {worst} credits per snapshot, {worst_intra} per intraday, "
        f"up to {run_worst} for this run",
        f"odds_api: spent today {budget.spent_today}/{budget.daily_cap}, "
        f"remaining on plan {budget.remaining} (floor {budget.monthly_floor})",
    ]
    captured = set()
    jobs = [(ev, kind, MARKETS, REGIONS) for ev, kind in due]
    jobs += [(ev, kind, INTRADAY_MARKETS, INTRADAY_REGIONS) for ev, kind in intraday]
    for ev, kind, markets, regions in jobs:
        cost_max = len(markets) * len(regions)
        label = f"{ev['away_team']} @ {ev['home_team']} {ev['commence_time']}"
        if rec.dry_run:
            plan.append(f"  would fetch [{kind}] {label} (up to {cost_max} credits)")
            captured.add(kind)
            continue
        resp = rec.fetch(
            SOURCE,
            f"GET {snapshots.label(ev['id'], kind)} ({label})",
            lambda ev=ev, markets=markets, regions=regions: rec.http.get(
                f"{BASE}/events/{ev['id']}/odds",
                [
                    ("apiKey", api_key),
                    ("regions", ",".join(regions)),
                    ("markets", ",".join(markets)),
                    ("oddsFormat", "american"),
                    ("dateFormat", "iso"),
                ],
            ),
            count_rows=count_outcomes,
            cost=lambda r: header_int(r, "x-requests-last") or 0,
            precheck=lambda cost_max=cost_max: budget.check(cost_max),
            on_response=on_response,
            keep=(lambda r: not r.ok or count_outcomes(r.json()) > 0) if kind == "open" else None,
        )
        if resp is not None and resp.ok and (kind != "open" or count_outcomes(resp.json())):
            captured.add(kind)
    if rec.dry_run:
        blocked = budget.check(run_worst)
        plan.append(f"odds_api: budget check for full run: {blocked or 'ok'}")
    return plan, captured
