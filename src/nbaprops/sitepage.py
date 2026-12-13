"""Entry point: python -m nbaprops.sitepage [--build-dir data/site_build] [--templates site]
    [--out-dir data/site_build/public] [--data-dir DIR] [--now ISO] [--per-team 10]
    [--publish-repo DIR]

With --publish-repo the built pages are then copied into that clone of the site repo, committed
and pushed (nbaprops.sitepublish); without it nothing leaves the machine.

The public pages, built from files other steps already wrote. It fits nothing and calls no
service: it reads <build-dir>/forecast.parquet and forecast_info.json (nbaprops.daily),
<build-dir>/lines.json when it exists (nbaprops.sitelines, run just before this) and the earlier
days' forecasts under <build-dir>/archive, fills the two templates in --templates and writes

    <out-dir>/index.html        the brand landing page (site/index.template.html)
    <out-dir>/nba/index.html    the NBA ranges page (site/nba.template.html)

each to a temp file, then renamed. A later publish step copies <out-dir> into the site repo
(merrittocratic/merrittocratic.github.io; its CNAME file is not written here and must be kept).
Also <build-dir>/site_info.json (counts, sizes, warnings). Needs pandas only.

    uv run python -m nbaprops.sitepage --build-dir data/site_build --data-dir data

With --data-dir the lines are read first (nbaprops.sitelines on that capture directory, written
to --build-dir, same --now), so the scheduled job is one command
(deploy/launchd/com.merritt.nba-props.site.plist, twelve times a day). Without it the lines.json
already in --build-dir is used as it is.

What the NBA page shows (Steve's review of the mockup, 2026-12-11): one game at a time, picked
from a row of that day's games (not every game open at once); one stat at a time; per player
the published range (forecast.parquet's <series>_<level>, the injury list already applied by
nbaprops.daily), the chances, the notes, and where books have posted, the sportsbooks' average
line, the friendliest posted number on each side (a shopping aid: catalog Part P; no sportsbook
is named and lines.json carries no book name) and, when an archived forecast from an earlier
day has the game, our early number beside the books' opening line. No picks and no
betting-advice wording; the model never sees a line. The mockup's "Game day" and "In game"
tabs held made-up numbers and are left off the public page.

Rules.
- Games: those in the forecast whose scheduled tip is after the run (--now, default the clock),
  so a page built in the evening drops the games already under way.
- Players: per team and game the --per-team highest by the middle estimate of minutes before
  the shift (minutes_cur_q50), which keeps a listed-out regular on the page with his note.
- Early number: the points middle estimate (pts_q50) from the EARLIEST archived forecast of an
  as-of day before this one that has the player and game, with the days from that as-of day to
  the game day; shown only when the lines have an opening points line for him.
- A forecast marked stale, an as-of day that is not today (Eastern) and an injury list marked
  stale are warnings in site_info.json and on stdout; the page states the as-of day and the
  injury list's time itself. Exit 1 only when the forecast or a template is missing.

Expectation (written 2026-12-11 before the first build, for the forecast of as-of 2026-12-11
and the lines read as of 22:30 UTC that day): 44 games on 7 days, 20 player rows a game (880),
an NBA page of 400 to 700 KB, one game with lines (14 players with a points line), no early
number yet (the archive has no earlier day).

Observed (2026-12-11, laptop, scratch copy, --now 2026-12-11T22:30Z): 44 games on 7 days, 880
player rows, one game with lines (14 player rows with a line), no early number, 83 rows with an
injury entry; the NBA page is 345 KB, under the expected 400 to 700. The page's script was run
outside a browser in a small DOM stand-in (no browser was connected): every day, game and stat
gave exactly one game card (308) and all 6,160 player details opened without an error. It has
NOT been looked at in a real browser yet.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nbaprops import sitelines, sitepublish

ET = ZoneInfo("America/New_York")
PAGE_STATS = {"pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "fg3m", "pr": "ptsreb",
              "pra": "ptsrebast", "min": "minutes"}  # fmt: skip
LINE_STATS = {"pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "fg3m", "ptsreb": "pr",
              "ptsrebast": "pra"}  # fmt: skip
LEVELS = ["q10", "q25", "q50", "q75", "q90"]
CHANCES = {
    "c20": "chance_pts_20plus",
    "c30": "chance_pts_30plus",
    "r10": "chance_reb_10plus",
    "a10": "chance_ast_10plus",
    "t3": "chance_fg3m_3plus",
    "dd": "chance_double_double",
    "td": "chance_triple_double",
}
WHY = ["minutes", "pts", "reb", "ast", "fg3m"]
DATA_MARK, NOTE_MARK = "/*DATA*/null", "/*NBA_NOTE*/"


def line_maps(lines: dict | None) -> tuple[dict, dict]:
    """({(espn_game_id, espn_player_id): {"m", "b", "open"}}, {espn_game_id: {"n", "ts"}})."""
    per_player: dict = {}
    per_game: dict = {}
    if not lines:
        return per_player, per_game
    for r in lines["rows"]:
        stat = LINE_STATS.get(r["stat"])
        if not stat or not r.get("espn_game_id") or not r.get("espn_player_id"):
            continue
        p = per_player.setdefault((r["espn_game_id"], r["espn_player_id"]), {"m": {}, "b": {}})
        p["m"][stat] = [round(r["line_mean"], 1), r["books"], r["line_low"], r["line_high"]]
        p["b"][stat] = [r["over_line"], r["over_price"], r["under_line"], r["under_price"]]
        if stat == "pts" and r.get("open_line") is not None:
            p["open"] = [round(r["open_line"], 1), int(r["open_books"]), r["open_utc"]]
        g = per_game.setdefault(r["espn_game_id"], {"n": 0, "ts": {}})
        g["ts"][stat] = max(g["ts"].get(stat, ""), r["snapshot_utc"])
    for g in lines["games"]:
        if g.get("espn_game_id") in per_game:
            per_game[g["espn_game_id"]]["n"] = g["books"]
    return per_player, per_game


def early_numbers(archive: Path, as_of: str) -> dict:
    """{(espn_game_id, espn_player_id): (points middle estimate, days before the game)} from the
    earliest archived forecast of an as-of day before `as_of` that has the row."""
    out: dict = {}
    for path in sorted(archive.glob("forecast_????-??-??.parquet"), reverse=True):
        day = path.stem.removeprefix("forecast_")
        if day >= as_of:
            continue
        cols = ["espn_game_id", "espn_player_id", "pts_q50", "game_date"]
        t = pd.read_parquet(path, columns=cols)
        for gid, pid, v, game_date in t.itertuples(index=False):
            days = (pd.Timestamp(game_date) - pd.Timestamp(day)).days
            out[(str(gid), str(pid))] = (int(v), days)  # earlier files overwrite later ones
    return out


def player_row(r, lines: dict, early: dict, has_why: bool) -> dict:
    key = (str(r.espn_game_id), str(r.espn_player_id))
    out = {
        "n": r.player_name,
        "t": r.team,
        "g": key[0],
        "s": {k: [int(getattr(r, f"{c}_{q}")) for q in LEVELS] for k, c in PAGE_STATS.items()},
        "c": {k: round(float(getattr(r, c)), 3) for k, c in CHANCES.items()},
    }
    if has_why:
        why = {g: getattr(r, f"groups_{g}") for g in WHY}
        out["w"] = {g: v for g, v in why.items() if isinstance(v, str) and v}
    if r.teammates_out:
        out["u"] = {
            k: [int(getattr(r, f"{c}_cur_{q}")) for q in LEVELS] for k, c in PAGE_STATS.items()
        }
        names = r.teammates_out.split("; ")
        out["wo"] = [n.split()[-1] if len(n.split()) > 1 else n for n in names]
    if r.injury_listed:
        out["inj"] = {"st": r.injury_status, "what": r.injury_type, "back": r.injury_return,
                      "note": r.injury_comment, "season": bool(r.injury_season_out),
                      "out": bool(r.injury_out)}  # fmt: skip
    if pd.notna(r.missed_last) and r.missed_last > 0:
        out["miss"] = int(r.missed_last)
    if r.role_change and r.role_change_text:
        out["rc"] = r.role_change_text
    if r.role_in_question and pd.notna(r.if_starts_pts_q50):
        out["ifs"] = {
            side: [int(getattr(r, f"if_{side}_pts_{q}")) for q in ("q10", "q50", "q90")]
            for side in ("starts", "sits")
        }
    mine = lines.get(key)
    if mine:
        out["m"], out["b"] = mine["m"], mine["b"]
        if "open" in mine and key in early and early[key][1] >= 1:
            o = mine["open"]
            out["e"] = {"v": early[key][0], "d": early[key][1], "o": o[0], "n": o[1], "t": o[2]}
    return out


def build(build_dir: Path, now: datetime, per_team: int) -> tuple[dict, list[str]]:
    """(the page's data, warnings)."""
    f = pd.read_parquet(build_dir / "forecast.parquet")
    info = json.loads((build_dir / "forecast_info.json").read_text())
    lines_path = build_dir / "lines.json"
    lines = json.loads(lines_path.read_text()) if lines_path.exists() else None
    warnings = []
    as_of = info["as_of"]
    if as_of != now.astimezone(ET).strftime("%Y-%m-%d"):
        warnings.append(f"the forecast's as-of day {as_of} is not today (Eastern)")
    if info.get("stale"):
        warnings.append("the forecast was made on stale data (forecast_info.json)")
    inj = info.get("injury_list") or {}
    if inj.get("stale"):
        warnings.append(f"injury list stale: last confirmed {inj.get('last_confirmed_utc')}")
    if lines is None:
        warnings.append("no lines.json: the page is built without sportsbook lines")
    per_player, per_game = line_maps(lines)
    early = early_numbers(build_dir / "archive", as_of)
    f = f[pd.to_datetime(f.tip_utc, utc=True) > pd.Timestamp(now)]
    has_why = all(f"groups_{g}" in f.columns for g in WHY)
    games, players = [], []
    for gid, g in f.groupby("espn_game_id", sort=False):
        home, away = g[g.venue == "home"], g[g.venue == "away"]
        if home.empty or away.empty:
            warnings.append(f"game {gid} has rows for one team only; left off the page")
            continue
        for side in (away, home):
            top = side.sort_values("minutes_cur_q50", ascending=False, kind="stable")
            players += [
                player_row(r, per_player, early, has_why) for r in top.head(per_team).itertuples()
            ]
        first = g.iloc[0]
        games.append({"id": str(gid), "date": first.game_date, "tip": first.tip_et,
                      "home": home.team.iloc[0], "away": away.team.iloc[0],
                      "lines": per_game.get(str(gid))})  # fmt: skip
    games.sort(key=lambda x: (x["date"], x["tip"], x["id"]))
    data = {
        "as_of": as_of,
        "built": info.get("built_utc", ""),
        "data_through": info.get("data_through", as_of),
        "inj_asof": inj.get("last_confirmed_utc", "") if inj.get("used") else "",
        "inj_stale": bool(inj.get("stale")),
        "lines_asof": lines["now_utc"] if lines else "",
        "games": games,
        "players": players,
    }
    return data, warnings


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}"
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--build-dir", type=Path, default=Path("data/site_build"))
    ap.add_argument("--templates", type=Path, default=Path("site"))
    ap.add_argument("--out-dir", type=Path, help="default: <build-dir>/public")
    ap.add_argument("--data-dir", type=Path, help="capture directory: read the lines first")
    ap.add_argument("--now", help="build as if at this UTC time (ISO 8601)")
    ap.add_argument("--per-team", type=int, default=10)
    ap.add_argument("--publish-repo", type=Path, help="clone of the site repo: publish after")
    args = ap.parse_args(argv)
    out_dir = args.out_dir or args.build_dir / "public"
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    needed = [
        args.build_dir / "forecast.parquet",
        args.build_dir / "forecast_info.json",
        args.templates / "nba.template.html",
        args.templates / "index.template.html",
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        print("FAIL: missing " + ", ".join(missing), file=sys.stderr)
        return 1
    if args.data_dir:
        code = sitelines.main(
            [
                "--data-dir",
                str(args.data_dir),
                "--out-dir",
                str(args.build_dir),
                "--now",
                now.isoformat(),
            ]  # fmt: skip
        )
        if code:
            return code
    data, warnings = build(args.build_dir, now, args.per_team)
    nba = (args.templates / "nba.template.html").read_text()
    home = (args.templates / "index.template.html").read_text()
    if DATA_MARK not in nba or NOTE_MARK not in home:
        print("FAIL: a template has lost its marker", file=sys.stderr)
        return 1
    # "</" must not appear inside the script block (a name cannot hold it, but be safe)
    blob = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")
    nba = nba.replace(DATA_MARK, blob)
    days = sorted({g["date"] for g in data["games"]})
    note = f"{len(data['games'])} games through {days[-1]}." if days else "No games scheduled."
    home = home.replace(NOTE_MARK, f"Ranges made {data['as_of']}. {note}")
    for page in (nba, home):
        page.encode("ascii")  # the repo is ASCII only; fail loudly if a name is not
    _write(out_dir / "nba" / "index.html", nba)
    _write(out_dir / "index.html", home)
    with_line = sum(1 for p in data["players"] if "m" in p)
    site_info = {
        "built_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "now_utc": now.isoformat(),
        "as_of": data["as_of"],
        "games": len(data["games"]),
        "game_days": len(days),
        "player_rows": len(data["players"]),
        "games_with_lines": sum(1 for g in data["games"] if g["lines"]),
        "player_rows_with_a_line": with_line,
        "player_rows_with_an_early_number": sum(1 for p in data["players"] if "e" in p),
        "player_rows_listed": sum(1 for p in data["players"] if "inj" in p),
        "nba_page_kb": round(len(nba) / 1024),
        "out_dir": str(out_dir),
        "warnings": warnings,
    }
    _write(args.build_dir / "site_info.json", json.dumps(site_info, indent=1))
    print(f"{site_info['games']} games on {len(days)} days, {len(data['players'])} player rows, "
          f"{site_info['games_with_lines']} games with lines ({with_line} player rows), "
          f"nba page {site_info['nba_page_kb']} KB -> {out_dir}")  # fmt: skip
    for w in warnings:
        print(f"WARNING: {w}")
    if args.publish_repo:
        return sitepublish.main(["--public", str(out_dir), "--site-repo", str(args.publish_repo)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
