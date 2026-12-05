"""Mockup of the public reader page: python eda/reader_page_mockup.py

A design mockup, not the product. It reads the saved weekly sheet
(data/tidy_long/weeksheet.parquet, written by nbaprops.weeksheet from the ahead model)
and writes one self-contained HTML page, eda/figures/reader_page_mockup.html.

What the page is for: a reader sees, for each game in the coming week, the range our model
gives each player (the 8-in-10 range, the middle half and the middle estimate) and the chance
of a few round marks (20 or 30 points, a double-double, a triple-double). It shows no
betting lines, no model-against-line gaps and no picks, and it carries the toy-model wording.

Kept far simpler than the weekly sheet (Steve's working view): one stat at a time, the top
players by expected minutes, detail only when a player is opened. The "Game day" and
"In game" tabs are sketches with made-up numbers and say so on the page.

Lines (added 2026-12-05 at Steve's request). Where the laptop's copy of the captured prop lines
(data/tidy_mini/prop_lines.parquet, the regular odds_api snapshots) has a game, each player
row also carries the sportsbooks' average line for points, rebounds, assists, threes and the
combined total: per book the latest snapshot's line (the most even-priced one if a book lists
several), then the mean, the count and the lowest and highest across sportsbooks. Fantasy
apps (PrizePicks, Underdog and the like) are left out of the average: their prices are
placeholders. No call is made to any odds service here; games with no captured line say so
on the page. The page shows the line beside the range and no model-against-line gap. Expected
before adding: lines for one game of the 26 (Philadelphia at Atlanta, captured 2026-12-03),
6 sportsbooks, 15 to 25 players with a points line and fewer for the other stats.

Missed games (added 2026-12-05). The weekly sheet's own flag stopped at 3 missed team games
(lifted to 20 on 2026-12-05; this was written before)
(weeksheet.MAX_ABSENCE), so a player out for 4 or more showed no note at all (Jaylen Brown,
out since 2026-11-25). Here every player row gets his run of missed team games counted from
the box scores before the as-of day (no row, did not play, or 0 minutes, while his latest
game is for this team), with no upper limit, and the day he last played. The page names them
at the top of each team and dims a player who has missed 2 or more in a row. This is still
history only: it is not an injury report. Expected: Jaylen Brown 4, LeBron James 1, and 20
to 40 of the 416 rows with a run of 1 or more.

Injury report (added 2026-12-05). If data/tidy_long/injuries.parquet exists (nbaprops.injuries
--tidy), the latest list in it is joined by ESPN player id. An entry counts for a game only
if ESPN last edited it before that game's tip (so news from a game is not laid over that same
game). A player listed Out or Suspension whose expected return is after the game day gets no
range on the page, only the injury and the return day; one listed Day-To-Day keeps his range
with a tag. If data/tidy_long/injury_scenarios.parquet exists (nbaprops.absent, same as-of
day), every range gets the two-part correction of nbaprops.absent.adjust_shift (catalog F8):
a small fixed amount off every player (the plain forecast runs high for a team with nobody
out), plus a share of the scenario's effect (its mean with the listed players out minus its
mean with nobody out) for the teammates of a listed-out player, whose rows name who was
counted out. The amount is added to all five published numbers, which are then rounded. A
first version (same day) used one multiplier of 0.6 on the effect and lowered nobody; see
eda/absence_share.py for why that was half the job. The chances of round marks are not redone.
Expected with the list of 2026-12-05: 100 players listed
league-wide, 30 to 50 of the 416 rows marked, Jaylen Brown and Dean Wade out for Philadelphia.

Expected before building: about 26 games over 5 game days, 10 players shown per game by
default (16 available), so the busiest day (Sunday, 7 games) lists about 70 rows.

    uv run --group model python eda/reader_page_mockup.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nbaprops import absent
from nbaprops.tidy import normalize_name, team_name

TIDY = Path("data/tidy_long")
OUT = Path("eda/figures/reader_page_mockup.html")
TEMPLATE = Path(__file__).with_name("reader_page_mockup.template.html")
PER_TEAM = 8  # players kept per team per game, by middle estimate of minutes
STATS = {"min": "minutes", "pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "fg3m"}
STATS["pra"] = "ptsrebast"
QUANTILES = ["q10", "q25", "q50", "q75", "q90"]
CHANCES = {
    "c20": "chance_pts_20plus",
    "c30": "chance_pts_30plus",
    "r10": "chance_reb_10plus",
    "a10": "chance_ast_10plus",
    "t3": "chance_fg3m_3plus",
    "dd": "chance_double_double",
    "td": "chance_triple_double",
}
GROUPS = ["minutes", "pts", "reb", "ast", "fg3m"]
LINES = Path("data/tidy_mini/prop_lines.parquet")
LINE_MARKETS = {"pts": "player_points", "reb": "player_rebounds", "ast": "player_assists",
                "fg3m": "player_threes", "pra": "player_points_rebounds_assists"}  # fmt: skip
FANTASY_APPS = {"prizepicks", "underdog", "pick6", "betr_us_dfs", "dabble_us_dfs", "parlayplay"}


def implied(price: pd.Series) -> pd.Series:
    """American odds to the chance they imply (with the book's margin still in)."""
    return (-price / (-price + 100)).where(price < 0, 100 / (price + 100))


def book_lines(as_of: str) -> pd.DataFrame:
    """One row per game, player, stat and sportsbook: that book's line in its latest snapshot.
    Empty when the laptop has no captured lines for games from the as-of day on."""
    cols = ["game_date", "home_team", "player", "stat", "book", "point", "snapshot_ts"]
    if not LINES.exists():
        return pd.DataFrame(columns=cols)
    p = pd.read_parquet(
        LINES,
        columns=["source", "snapshot_ts", "commence_time", "home_team", "book", "market",
                 "player_name", "point", "over_price", "under_price"],
        filters=[("commence_time", ">=", pd.Timestamp(as_of, tz="UTC"))],
    )  # fmt: skip
    p = p[(p.source == "odds_api") & p.market.isin(LINE_MARKETS.values())]
    p = p[~p.book.isin(FANTASY_APPS)].dropna(subset=["point", "over_price", "under_price"])
    if p.empty:
        return pd.DataFrame(columns=cols)
    p["game_date"] = p.commence_time.dt.tz_convert("US/Eastern").dt.strftime("%Y-%m-%d")
    p = p[p.game_date >= as_of]
    key = ["game_date", "home_team", "book", "market", "player_name"]
    p = p[p.snapshot_ts == p.groupby(key).snapshot_ts.transform("max")].copy()
    over, under = implied(p.over_price), implied(p.under_price)
    p["uneven"] = (over / (over + under) - 0.5).abs()
    p = p.sort_values("uneven").drop_duplicates(key)
    p["stat"] = p.market.map({v: k for k, v in LINE_MARKETS.items()})
    p["player"] = p.player_name.map(normalize_name)
    return p[cols]


def market_summary(lines: pd.DataFrame) -> tuple[dict, dict]:
    """({(date, home, player, stat): [mean line, books, lowest, highest]},
    {(date, home): {"ts": latest snapshot (ISO, UTC), "n": sportsbooks}})."""
    per_player, per_game = {}, {}
    for k, g in lines.groupby(["game_date", "home_team", "player", "stat"]):
        per_player[k] = [round(float(g.point.mean()), 1), int(g.book.nunique()),
                         float(g.point.min()), float(g.point.max())]  # fmt: skip
    for k, g in lines.groupby(["game_date", "home_team"]):
        per_game[k] = {"ts": g.snapshot_ts.max().isoformat(), "n": int(g.book.nunique())}
    return per_player, per_game


def missed_runs(as_of: str) -> dict:
    """{(team, espn_player_id): (team games missed in a row up to the as-of day, day last
    played)} for players whose latest game played is for that team. No upper limit."""
    games = pd.read_parquet(TIDY / "games.parquet", columns=["espn_game_id", "game_date_et"])
    games["day"] = games.game_date_et.astype(str).str[:10]
    games = games[(games.day < as_of) & (games.day >= str(int(as_of[:4]) - 1) + as_of[4:])]
    box = pd.read_parquet(
        TIDY / "box_scores.parquet",
        columns=["espn_game_id", "espn_player_id", "team", "did_not_play", "minutes"],
        filters=[("espn_game_id", "in", list(games.espn_game_id))],
    ).merge(games[["espn_game_id", "day"]], on="espn_game_id")
    team_days = {t: sorted(set(g.day)) for t, g in box.groupby("team")}
    played = box[(~box.did_not_play) & (box.minutes > 0)].sort_values("day")
    last = played.drop_duplicates("espn_player_id", keep="last")
    out = {}
    for pid, team, day in zip(last.espn_player_id.astype(str), last.team, last.day, strict=True):
        out[(team, pid)] = (sum(1 for d in team_days[team] if d > day), day)
    return out


def injury_list() -> tuple[dict, str]:
    """({espn_player_id: latest entry}, when that list was last checked) or ({}, "")."""
    path = TIDY / "injuries.parquet"
    if not path.exists():
        return {}, ""
    t = pd.read_parquet(path)
    t = t[t.snapshot_ts == t.snapshot_ts.max()]
    if t.empty:
        return {}, ""
    return {r.espn_player_id: r for r in t.itertuples()}, t.last_seen_ts.max().isoformat()


def injury_note(e, game_date: str, tip_utc: pd.Timestamp) -> dict | None:
    """What the page says about one listed player for one game, or None if the entry was
    edited after that game's tip."""
    if pd.notna(e.updated_at) and e.updated_at >= tip_utc:
        return None
    back = e.return_date.strftime("%Y-%m-%d") if pd.notna(e.return_date) else ""
    hard = e.status in ("Out", "Suspension")
    out = {
        "st": e.status,
        "what": (e.injury_type or "").lower(),
        "back": back,
        "note": e.short_comment,
        "season": e.fantasy_status == "OFS",
        "out": bool(hard and (not back or back > game_date)),
    }
    return out


SCENARIO_SERIES = {"min": "minutes", "pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "fg3m",
                   "pra": "pts+reb+ast"}  # fmt: skip


def scenario_shifts(as_of: str) -> dict:
    """{(espn_game_id, espn_player_id): (names counted out, {stat: five shifts})} from
    nbaprops.absent's table, if it was made for this as-of day."""
    path, info = TIDY / "injury_scenarios.parquet", TIDY / "injury_scenarios_info.json"
    if not path.exists() or json.loads(info.read_text()).get("as_of") != as_of:
        return {}
    t = pd.read_parquet(path)
    out = {}
    for d in t.to_dict("records"):
        shifts = {
            part: d[f"{part}_out_mean"] - d[f"{part}_base_mean"]
            for part in ("minutes", "pts", "reb", "ast", "fg3m")
        }
        out[(str(d["espn_game_id"]), str(d["espn_player_id"]))] = (d["out_names"], shifts)
    return out


def moved(usual: list[int], shift: list[float]) -> list[int]:
    """The published five numbers moved by the scenario's change, kept in order and >= 0."""
    new = [max(0, round(u + s)) for u, s in zip(usual, shift, strict=True)]
    for i in range(1, len(new)):
        new[i] = max(new[i], new[i - 1])
    return new


def player_row(
    r: pd.Series, market: dict, home: str, missed: dict, hurt: dict, shifts: dict
) -> dict:
    name = normalize_name(r.player_name)
    lines = {k: market[(r.game_date, home, name, k)] for k in LINE_MARKETS
             if (r.game_date, home, name, k) in market}  # fmt: skip
    out = {
        "n": r.player_name,
        "t": r.team,
        "g": r.espn_game_id,
        "s": {k: [int(r[f"{col}_cur_{q}"]) for q in QUANTILES] for k, col in STATS.items()},
        "c": {k: round(float(r[col]), 3) for k, col in CHANCES.items()},
        "w": {g: r[f"groups_{g}"] for g in GROUPS if isinstance(r[f"groups_{g}"], str)},
    }
    if lines:
        out["m"] = lines
    redo = shifts.get((str(r.espn_game_id), str(r.espn_player_id)))
    effect = redo[1] if redo else None
    plain = out["s"]
    # every range gets the two-part correction (absent.adjust_shift): a small amount off
    # everyone, plus a share of the absence effect for teammates of a listed-out player
    out["s"] = {
        k: moved(v, [absent.adjust_shift(SCENARIO_SERIES[k], effect)] * len(v))
        for k, v in plain.items()
    }
    if redo:
        out["u"] = plain  # the forecast before the correction, kept for the detail
        out["wo"] = [n.split()[-1] if len(n.split()) > 1 else n for n in redo[0].split("; ")]
    e = hurt.get(str(r.espn_player_id))
    if e is not None:
        tip = pd.Timestamp(r.tip_et.split(" ", 1)[1], tz="US/Eastern").tz_convert("UTC")
        note = injury_note(e, r.game_date, tip)
        if note:
            out["inj"] = note
    run = missed.get((r.team, str(r.espn_player_id)))
    if run and run[0] > 0:
        out["miss"] = [run[0], run[1]]
    if r.own_out and r.missed_last_text:
        out["out"] = r.missed_last_text.split(";")[0]
    if r.role_change and r.role_change_text:
        out["rc"] = r.role_change_text
    if r.role_in_question:
        out["ifs"] = {
            "starts": [int(r[f"if_starts_pts_{q}"]) for q in ("q10", "q50", "q90")],
            "sits": [int(r[f"if_sits_pts_{q}"]) for q in ("q10", "q50", "q90")],
        }
    return out


def build() -> dict:
    w = pd.read_parquet(TIDY / "weeksheet.parquet")
    info = json.loads((TIDY / "weeksheet_info.json").read_text())
    market, posted = market_summary(book_lines(info["as_of"]))
    missed = missed_runs(info["as_of"])
    hurt, hurt_asof = injury_list()
    shifts = scenario_shifts(info["as_of"])
    games, players = [], []
    for gid, g in w.groupby("espn_game_id", sort=False):
        home = g[g.venue == "home"]
        away = g[g.venue == "away"]
        notes = {}
        home_key = team_name(home.team.iloc[0])  # the odds feed's name for the home team
        for side in (home, away):
            texts = sorted({t for t in side.starter_out_text if t})
            rest = sorted({t for t in side.rest_text if t})
            notes[side.team.iloc[0]] = {"missing": texts, "rest": rest[0] if rest else ""}
            top = side.sort_values("minutes_cur_q50", ascending=False).head(PER_TEAM)
            players += [
                player_row(r, market, home_key, missed, hurt, shifts) for _, r in top.iterrows()
            ]
        games.append(
            {
                "lines": posted.get((g.game_date.iloc[0], home_key)),
                "id": gid,
                "date": g.game_date.iloc[0],
                "tip": g.tip_et.iloc[0],
                "home": home.team.iloc[0],
                "away": away.team.iloc[0],
                "notes": notes,
            }
        )
    games.sort(key=lambda x: (x["date"], x["tip"]))
    return {"as_of": info["as_of"], "built": info["built_utc"], "inj_asof": hurt_asof,
            "games": games, "players": players}  # fmt: skip


def main() -> int:
    data = build()
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=True))
    html.encode("ascii")  # the repo is ASCII only; fail loudly if a name is not
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    days = sorted({g["date"] for g in data["games"]})
    print(f"{len(data['games'])} games on {len(days)} days, {len(data['players'])} player rows")
    with_line = sum(1 for p in data["players"] if "m" in p)
    n_games = sum(1 for g in data["games"] if g["lines"])
    print(f"sportsbook lines: {n_games} games, {with_line} player rows with at least one line")
    inj = [p["inj"] for p in data["players"] if "inj" in p]
    print(f"injury report: {len(inj)} player rows listed, {sum(1 for i in inj if i['out'])} out")
    redone = [p for p in data["players"] if "wo" in p]
    up = sum(1 for p in redone if p["s"]["pts"][2] != p["u"]["pts"][2])
    print(f"redone for listed teammates out: {len(redone)} rows, {up} with a new points middle")
    runs = [p["miss"][0] for p in data["players"] if "miss" in p]
    print(f"missed-game runs: {len(runs)} player rows, {sum(1 for n in runs if n >= 2)} of 2+")
    print(f"wrote {OUT} ({len(html) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
