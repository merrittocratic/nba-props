"""Entry point: python -m nbaprops.sitelines [--data-dir data] [--out-dir data/site_build]
    [--forecast PATH] [--now ISO] [--lookback-days 3]

The sportsbooks' prop lines for games not yet played, for the public page: per game, player and
stat the average line, the count of sportsbooks, and the friendliest posted line and price for
the over and for the under. Step 2 work (it only reads lines; the model never sees them).

No request is made to any service. It reads the raw snapshots the capture job already stored
(source odds_api under <data-dir>/raw, found through <data-dir>/manifest.csv) and parses only
the files fetched in the last --lookback-days days, so it is light enough to run every hour
(the full nbaprops.tidy rebuild is not). On the Mini --data-dir is data; on the laptop the
pulled copy is data/mini.

    uv run python -m nbaprops.sitelines --data-dir data --out-dir data/site_build

Rules.
- Games: events whose tip-off is after the run (--now, default the clock).
- Which snapshot: for each game and market, the latest snapshot that asked for that market
  (open, morning and close ask for all six; the points-only checks pts_tHH ask for points).
  Only that snapshot's rows are used for the current line, so a line a book has taken down is
  not carried forward. Points are therefore usually fresher than the other stats; every row
  carries its snapshot time.
- Books: fantasy apps (FANTASY_APPS) are left out: their prices are placeholders. A book-row
  needs a line and both prices.
- A book's line: when a book lists several lines for a player (alternates), its main line is the
  most evenly priced one (ties: the first listed).
- Per game, player and stat: line_mean (the average of the books' main lines), line_mode (the
  most common one; ties go to the lower), line_low, line_high, books.
- Friendliest for the over: the lowest main line among the books, and among the books at that
  line the best over price. Friendliest for the under: the highest main line, and the best
  under price there. Prices are American odds. This is a price-shopping aid, not a model result
  (catalog Part P: an off-market line is not an edge by itself). The book's name is kept in
  lines.parquet for Steve's own use and is NOT written to lines.json, which a page may publish.
- The books' chance: fair_over is the chance of the over at line_mode with the margin taken
  out (each book's two prices as chances, scaled to add to 1; the average of the books whose
  main line is line_mode), fair_books the count of those books. The page sets our model's
  chance of the same event beside it (nbaprops.sitepage), with a fixed note.
- Players: with --forecast (default <out-dir>/forecast.parquet when it exists) each game is
  matched to the forecast's ESPN game (home and away team, tip-off within tidy.MATCH_WINDOW)
  and each name to that game's forecast rows (tidy.match_name), giving espn_game_id and
  espn_player_id. Unmatched rows are kept with blank ids and counted in lines_info.json.

Files, each written to a temp file and renamed: lines.parquet (one row per game, player and
stat), lines.json ({"built_utc", "now_utc", "games", "rows"}; no book names) and
lines_info.json (counts, the match report, the files read, seconds). No game with a line is not
a failure: the files are written with no rows. Exit 1 only when the manifest is missing.

Columns of lines.parquet: event_id, espn_game_id, commence_utc, game_date (Eastern day),
home_team, away_team (the odds feed's names), stat (pts, reb, ast, fg3m, ptsrebast, ptsreb),
player_name, player_key, espn_player_id, books, line_mean, line_mode, line_low, line_high,
over_line, over_price, over_books (books at that line), over_book, under_line, under_price,
under_books, under_book, fair_over, fair_books, snapshot_utc, snapshot_kind, open_line,
open_books, open_utc.

The opening line. open_line is the average of the books' main lines in the EARLIEST snapshot
inside the lookback that has a line for that player and stat, open_books the count of books in
it and open_utc its time. It is the first line our capture saw (the open snapshot or an earlier
points check), not each book's own first price; with the default lookback of three days every
snapshot of a game not yet played is inside it.

Expectation (written 2026-12-11 before the first run, on the pull of that evening): 5 to 9
games with a line, 6 to 8 sportsbooks a game, 15 to 25 players a game with a points line and
fewer for the other stats; the friendliest over line below the most common line for 16% to 23%
of props with three or more books (the 2024-25 share in catalog Part P).

Observed (2026-12-11, laptop, data/mini as pulled at 22:23 UTC, --now 2026-12-11T22:30Z, with
the forecast of as-of 2026-12-11): 1 game with a line, not 5 to 9. That day had one game (San
Antonio at Boston) and none of the next day's eight games had an open snapshot with lines yet,
so books post later than the expectation assumed: at that hour only the same day's games carry
lines. 9 sportsbooks, 14 players with a points line (10 to 13 for the other stats), 71 rows;
points from the pts_t02 check of 21:23 UTC, the other stats from the morning snapshot of 16:07.
The friendliest over line is below the most common line in 13 of 70 rows with three or more
books (19%), the under above it in 14. All 14 players matched the forecast by exact name. The
opening lines are from 19:19 UTC the day before (about 30 hours before tip, 7 or 8 books) for
ten players and later for four. 227 snapshot files read (every one in the lookback that had a
line), 0.4 s. Run at the real clock (01:47 UTC, after that tip): no rows.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nbaprops import odds_api, snapshots, tidy
from nbaprops.storage import Manifest

STATS = {
    "player_points": "pts",
    "player_rebounds": "reb",
    "player_assists": "ast",
    "player_threes": "fg3m",
    "player_points_rebounds_assists": "ptsrebast",
    "player_points_rebounds": "ptsreb",
}
FANTASY_APPS = frozenset(
    {"prizepicks", "underdog", "pick6", "betr_us_dfs", "dabble_us_dfs", "parlayplay"}
)
ROW_COLUMNS = [
    "event_id",
    "espn_game_id",
    "commence_utc",
    "game_date",
    "home_team",
    "away_team",
    "stat",
    "player_name",
    "player_key",
    "espn_player_id",
    "books",
    "line_mean",
    "line_mode",
    "line_low",
    "line_high",
    "over_line",
    "over_price",
    "over_books",
    "over_book",
    "under_line",
    "under_price",
    "under_books",
    "under_book",
    "fair_over",
    "fair_books",
    "snapshot_utc",
    "snapshot_kind",
    "open_line",
    "open_books",
    "open_utc",
]
PRIVATE_COLUMNS = ("over_book", "under_book")  # never written to lines.json


def markets_asked(kind: str) -> tuple[str, ...]:
    """The markets a snapshot of this kind requested."""
    if kind in snapshots.KINDS:
        return odds_api.MARKETS
    if kind.startswith("pts_t"):
        return odds_api.INTRADAY_MARKETS
    return ()


def implied(price: pd.Series) -> pd.Series:
    """American odds to the chance they imply (the book's margin still in)."""
    return (-price / (-price + 100)).where(price < 0, 100 / (price + 100))


def payout(price: pd.Series) -> pd.Series:
    """American odds to the profit on a stake of 1: higher is friendlier."""
    return (100 / -price).where(price < 0, price / 100)


def recent_snapshots(data_dir: Path, now: datetime, lookback_days: float) -> list[dict]:
    """Manifest rows of stored event snapshots fetched in the lookback, oldest first, each with
    event_id, kind and the local path."""
    since = (now - timedelta(days=lookback_days)).isoformat()
    out = []
    for row in Manifest(data_dir).rows():
        if row["source"] != odds_api.SOURCE or row["status"] != "200" or not row.get("path"):
            continue
        if not since <= row["fetched_at"] <= now.isoformat():
            continue
        if not (pair := snapshots.parse_label(row["request"])):
            continue
        path = Path(tidy.local_path(data_dir, row["path"]))
        out.append(row | {"event_id": pair[0], "kind": pair[1], "local": path})
    return sorted(out, key=lambda r: r["fetched_at"])


def load_book_rows(snaps: list[dict], now: datetime) -> tuple[pd.DataFrame, dict]:
    """One row per snapshot, game, market, book, player and line for games not yet tipped off,
    from every snapshot in the lookback; `latest` marks the rows of the latest snapshot that
    asked for each game's market. Also counts for the info file."""
    latest: dict[tuple[str, str], str] = {}  # (event_id, market) -> fetched_at
    for s in snaps:
        for market in markets_asked(s["kind"]):
            latest[(s["event_id"], market)] = s["fetched_at"]
    rows, read, missing = [], 0, 0
    at = tidy.LINE_COLUMNS.index("market")
    for s in snaps:
        if s.get("row_count") in ("0", 0):
            continue  # a check that found no line
        if not s["local"].exists():
            missing += 1
            continue
        read += 1
        body = json.loads(s["local"].read_bytes())
        asked = markets_asked(s["kind"])
        parsed = tidy.parse_odds_snapshot(body, s["source"], s["kind"], s["fetched_at"])
        rows += [
            (*r, latest[(s["event_id"], r[at])] == s["fetched_at"])
            for r in parsed
            if r[at] in asked
        ]
    lines = pd.DataFrame(rows, columns=[*tidy.LINE_COLUMNS, "latest"])
    for col in ("snapshot_ts", "commence_time"):
        lines[col] = pd.to_datetime(lines[col], utc=True, format="ISO8601")
    counts = {"snapshots_in_lookback": len(snaps), "files_read": read, "files_missing": missing,
              "book_rows_read": len(lines)}  # fmt: skip
    lines = lines[lines.commence_time > pd.Timestamp(now)]
    counts["fantasy_app_rows_dropped"] = int(lines.book.isin(FANTASY_APPS).sum())
    lines = lines[~lines.book.isin(FANTASY_APPS)]
    lines = lines.dropna(subset=["player_name", "point", "over_price", "under_price"])
    counts["book_rows_kept"] = len(lines)
    counts["book_rows_latest"] = int(lines.latest.sum())
    return lines.reset_index(drop=True), counts


def player_key(name: str) -> str:
    """One key for a player across the books' spellings: tidy's normalised name, with
    "Last, First" turned round and the known aliases applied."""
    if "," in name:
        last, first = name.split(",", 1)
        name = f"{first} {last}"
    key = tidy.normalize_name(name)
    return tidy.PLAYER_ALIASES.get(key, key)


def main_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """Each book's main line per game, market and player: the most evenly priced one."""
    if lines.empty:
        return lines.assign(player_key=pd.Series(dtype=object))
    p = lines.copy()
    p["player_key"] = p.player_name.map(player_key)
    over, under = implied(p.over_price), implied(p.under_price)
    p["uneven"] = (over / (over + under) - 0.5).abs()
    p = p.sort_values("uneven", kind="stable")
    keys = ["snapshot_ts", "event_id", "market", "book", "player_key"]
    return p.drop_duplicates(keys).sort_index()


def opening(main: pd.DataFrame) -> pd.DataFrame:
    """The books' first line per game, market and player inside the lookback: the average of
    the main lines in the earliest snapshot that has one, the count of books and its time."""
    cols = ["event_id", "market", "player_key", "open_line", "open_books", "open_utc"]
    if main.empty:
        return pd.DataFrame(columns=cols)
    keys = ["event_id", "market", "player_key"]
    first = main[main.snapshot_ts == main.groupby(keys).snapshot_ts.transform("min")]
    out = first.groupby(keys, as_index=False).agg(
        open_line=("point", "mean"), open_books=("book", "nunique"), open_utc=("snapshot_ts", "min")
    )
    out["open_line"] = out.open_line.round(2)
    out["open_utc"] = out.open_utc.map(lambda t: t.isoformat())
    return out[cols]


def _friendliest(g: pd.DataFrame, side: str) -> tuple[float, int, int, str]:
    """(line, price, books at that line, book) for "over" (lowest line) or "under" (highest)."""
    line = g.point.min() if side == "over" else g.point.max()
    at = g[g.point == line]
    best = at.loc[payout(at[f"{side}_price"]).idxmax()]
    return float(line), int(best[f"{side}_price"]), len(at), str(best.book)


def fair_over(g: pd.DataFrame) -> tuple[float, int]:
    """(the books' chance of the over at the most common line, books at that line). Each book's
    two prices are turned into chances and scaled to add to 1, which takes its margin out
    (the proportional method, as nbaprops.pricecompare); the books at that line are averaged."""
    at = g[g.point == g.point.mode().min()]
    over, under = implied(at.over_price), implied(at.under_price)
    return round(float((over / (over + under)).mean()), 4), len(at)


def summarise(main: pd.DataFrame) -> pd.DataFrame:
    """One row per game, player and stat (ROW_COLUMNS, ids still blank)."""
    rows = []
    now = main[main.latest]
    for (event_id, market, key), g in now.groupby(["event_id", "market", "player_key"], sort=True):
        g = g.sort_values("book")  # a fixed order, so ties repeat from run to run
        over, under = _friendliest(g, "over"), _friendliest(g, "under")
        fair = fair_over(g)
        first = g.iloc[0]
        rows.append(
            {
                "event_id": event_id,
                "espn_game_id": None,
                "commence_utc": first.commence_time.isoformat(),
                "game_date": first.commence_time.tz_convert(snapshots.ET).strftime("%Y-%m-%d"),
                "home_team": first.home_team,
                "away_team": first.away_team,
                "stat": STATS[market],
                "player_name": g.player_name.mode().iloc[0],
                "player_key": key,
                "espn_player_id": None,
                "books": int(g.book.nunique()),
                "line_mean": round(float(g.point.mean()), 2),
                "line_mode": float(g.point.mode().min()),
                "line_low": float(g.point.min()),
                "line_high": float(g.point.max()),
                "over_line": over[0],
                "over_price": over[1],
                "over_books": over[2],
                "over_book": over[3],
                "under_line": under[0],
                "under_price": under[1],
                "under_books": under[2],
                "under_book": under[3],
                "fair_over": fair[0],
                "fair_books": fair[1],
                "snapshot_utc": first.snapshot_ts.isoformat(),
                "snapshot_kind": first.kind,
                "market": market,
            }
        )
    out = pd.DataFrame(rows, columns=[*ROW_COLUMNS[:-3], "market"])
    out = out.merge(opening(main), on=["event_id", "market", "player_key"], how="left")
    out = out.drop(columns="market")[ROW_COLUMNS]
    order = {s: i for i, s in enumerate(STATS.values())}
    out["_o"] = out.stat.map(order)
    out = out.sort_values(["commence_utc", "event_id", "player_key", "_o"], kind="stable")
    return out.drop(columns="_o").reset_index(drop=True)


def attach_ids(table: pd.DataFrame, forecast: pd.DataFrame) -> dict:
    """Fill espn_game_id and espn_player_id in place from the forecast's rows; returns the
    match report."""
    report = {"games": 0, "games_matched": 0, "players": 0, "players_matched": 0,
              "unmatched_games": [], "unmatched_players": [], "match_rules": {}}  # fmt: skip
    if table.empty:
        return report
    home = forecast[forecast.venue == "home"].drop_duplicates("espn_game_id")
    sched = pd.DataFrame(
        {
            "espn_game_id": home.espn_game_id.astype(str),
            "home_team": home.team.map(tidy.team_name),
            "away_team": home.opponent.map(tidy.team_name),
            "tip": pd.to_datetime(home.tip_utc, utc=True),
        }
    )
    rosters = {
        str(gid): {
            tidy.normalize_name(n): str(i)
            for n, i in zip(g.player_name, g.espn_player_id, strict=True)
        }
        for gid, g in forecast.groupby("espn_game_id")
    }
    events = table.drop_duplicates("event_id")
    game_of = {}
    for ev in events.itertuples():
        cand = sched[(sched.home_team == ev.home_team) & (sched.away_team == ev.away_team)]
        gap = (cand.tip - pd.Timestamp(ev.commence_utc)).abs()
        cand = cand[gap <= tidy.MATCH_WINDOW]
        report["games"] += 1
        if len(cand):
            game_of[ev.event_id] = cand.loc[gap[cand.index].idxmin(), "espn_game_id"]
            report["games_matched"] += 1
        else:
            report["unmatched_games"].append(f"{ev.away_team} at {ev.home_team} {ev.game_date}")
    table["espn_game_id"] = table.event_id.map(game_of).astype(object)
    matched = table[table.espn_game_id.notna()]
    player_of = {}
    for (event_id, key), g in matched.groupby(["event_id", "player_key"]):
        gid = game_of[event_id]
        pid, rule = tidy.match_name(g.player_name.iloc[0], rosters.get(gid, {}))
        report["players"] += 1
        if pid:
            player_of[(event_id, key)] = pid
            report["players_matched"] += 1
            report["match_rules"][rule] = report["match_rules"].get(rule, 0) + 1
        else:
            report["unmatched_players"].append(f"{g.player_name.iloc[0]} ({g.home_team.iloc[0]})")
    keys = list(zip(table.event_id, table.player_key, strict=True))
    table["espn_player_id"] = pd.Series([player_of.get(k) for k in keys], dtype=object)
    return report


def games_summary(table: pd.DataFrame, main: pd.DataFrame) -> list[dict]:
    """One entry per game with a line: teams, tip, sportsbooks, newest and oldest snapshot."""
    out = []
    for event_id, g in table.groupby("event_id", sort=False):
        first = g.iloc[0]
        gid = first.espn_game_id
        out.append(
            {
                "event_id": event_id,
                "espn_game_id": gid if isinstance(gid, str) else None,
                "commence_utc": first.commence_utc,
                "game_date": first.game_date,
                "home_team": first.home_team,
                "away_team": first.away_team,
                "books": int(main[main.event_id == event_id].book.nunique()),
                "players": int(g.player_key.nunique()),
                "stats": {s: int((g.stat == s).sum()) for s in STATS.values()},
                "snapshot_newest_utc": g.snapshot_utc.max(),
                "snapshot_oldest_utc": g.snapshot_utc.min(),
            }
        )
    return out


def _write(path: Path, text: str | None = None, frame: pd.DataFrame | None = None) -> None:
    """Temp file next to `path`, then rename: a reader never sees a half-written file."""
    tmp = path.parent / f".tmp_{path.name}"
    if frame is not None:
        frame.to_parquet(tmp, index=False)
    else:
        tmp.write_text(text)
    os.replace(tmp, path)


def build(
    data_dir: Path, now: datetime, lookback_days: float, forecast: pd.DataFrame | None
) -> tuple[pd.DataFrame, list[dict], dict]:
    """(table, games, info) without writing anything."""
    snaps = recent_snapshots(data_dir, now, lookback_days)
    lines, info = load_book_rows(snaps, now)
    main = main_lines(lines)
    table = summarise(main)
    info["match"] = attach_ids(table, forecast) if forecast is not None else None
    games = games_summary(table, main[main.latest])
    three = table[table.books >= 3]
    info |= {
        "games_with_a_line": len(games),
        "rows": len(table),
        "rows_by_stat": {s: int((table.stat == s).sum()) for s in STATS.values()},
        "sportsbooks": sorted(main[main.latest].book.unique()) if len(main) else [],
        "rows_with_3_books": len(three),
        "over_line_below_mode_3_books": int((three.over_line < three.line_mode).sum()),
        "under_line_above_mode_3_books": int((three.under_line > three.line_mode).sum()),
    }
    return table, games, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/site_build"))
    ap.add_argument("--forecast", type=Path, help="forecast.parquet (default: in --out-dir)")
    ap.add_argument("--now", help="run as if at this UTC time (ISO 8601)")
    ap.add_argument("--lookback-days", type=float, default=3.0)
    args = ap.parse_args(argv)
    started = time.time()
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    if not (args.data_dir / "manifest.csv").exists():
        print(f"FAIL: no manifest at {args.data_dir / 'manifest.csv'}", file=sys.stderr)
        return 1
    fpath = args.forecast or args.out_dir / "forecast.parquet"
    forecast = None
    if fpath.exists():
        cols = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "venue",
                "tip_utc"]  # fmt: skip
        forecast = pd.read_parquet(fpath, columns=cols)
    elif args.forecast:
        print(f"FAIL: no forecast at {fpath}", file=sys.stderr)
        return 1
    table, games, info = build(args.data_dir, now, args.lookback_days, forecast)
    built = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    info = {"built_utc": built, "now_utc": now.isoformat(), "data_dir": str(args.data_dir),
            "forecast": str(fpath) if forecast is not None else None,
            "lookback_days": args.lookback_days} | info  # fmt: skip
    info["seconds"] = round(time.time() - started, 1)
    public = table.drop(columns=list(PRIVATE_COLUMNS))
    rows = json.loads(public.to_json(orient="records"))
    payload = {"built_utc": built, "now_utc": now.isoformat(), "games": games, "rows": rows}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write(args.out_dir / "lines.parquet", frame=table)
    _write(args.out_dir / "lines.json", json.dumps(payload, ensure_ascii=True))
    _write(args.out_dir / "lines_info.json", json.dumps(info, ensure_ascii=True, indent=1))
    print(f"{info['games_with_a_line']} games with a line, {len(table)} rows, "
          f"{len(info['sportsbooks'])} sportsbooks, {info['files_read']} files read, "
          f"{info['seconds']} s")  # fmt: skip
    if m := info["match"]:
        print(f"matched to the forecast: {m['games_matched']} of {m['games']} games, "
              f"{m['players_matched']} of {m['players']} players")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
