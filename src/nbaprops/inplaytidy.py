"""Entry point: python -m nbaprops.inplaytidy --inplay-dir data/inplay --tidy-dir data/tidy_long
--out-dir data/inplay_tidy

A tidy table from the paid in-play snapshots (nbaprops.inplay: player_points lines from US
books, a snapshot every 5 minutes from the scheduled tip). No fit, no model, no new request.

Writes to --out-dir (new files only; nothing in --tidy-dir or --inplay-dir is touched):
- inplay_lines.parquet: one row per game, snapshot, book, player and points line, with over and
  under price, the vig-removed (proportional) over chance, the player matched to ESPN ids the way
  nbaprops.tidy matches every other line table, and the game clock of the snapshot.
- inplay_consensus.parquet: one row per game, snapshot and player: the modal line among the
  books, how many books post it, and the vig-removed over chance at that line.
- inplay_coverage.csv (by season), inplay_oddities.txt (what looked wrong).

Game clock: stored plays carry a wall-clock stamp; a snapshot is placed at the game_seconds of
the last play stamped at or before the snapshot time. Snapshots before the first play or after
the last are flagged. The clock is as stale as the feed's stamps; `secs_since_play` says how
stale for each snapshot.

Not every quote is a live line for the whole game (catalog T5, Review): one book keeps a number
near its pre-game line on show all game in 2024-25, some books leave the pre-game line up through
the first quarter, and `last_update` is the book's stamp for the whole market, not for one player.
The table keeps every quote as it was saved; `modal_line` in the consensus file is over all of
them. A reader that wants the live line must filter (eda/ingame_vs_inplay.py: `live_quotes`).

The table is market data for every season held, with a season column. It is not a score:
`final_pts` and `appeared` are outcomes, for the step that scores, and must never be read for
season 2026 or later (2025-26 and after) into a score of a model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import tidy

LABEL = re.compile(r"/events/([0-9a-f]+)/odds \[inplay_(\d+)\] date=(\S+)")
CHECKPOINTS = (6, 12, 18, 24, 30, 36, 42)
NEAR_MINUTES = 3.0
MARKET = "player_points"
LINE_COLS = [
    "season",
    "espn_game_id",
    "event_id",
    "inplay_minute",
    "requested_ts",
    "snapshot_ts",
    "book",
    "player_name",
    "player_key",
    "espn_player_id",
    "match_method",
    "point",
    "over_price",
    "under_price",
    "fair_over",
    "last_update",
    "game_seconds",
    "period",
    "secs_since_play",
    "before_first_play",
    "after_last_play",
    "appeared",
    "final_pts",
]
CONSENSUS_COLS = [
    "season",
    "espn_game_id",
    "event_id",
    "espn_player_id",
    "player_key",
    "inplay_minute",
    "snapshot_ts",
    "game_seconds",
    "before_first_play",
    "after_last_play",
    "n_books",
    "modal_line",
    "n_books_modal",
    "fair_over_modal",
    "min_line",
    "max_line",
    "appeared",
    "final_pts",
]


# --------------------------------------------------------------------------- reading


def implied(american: pd.Series) -> pd.Series:
    """American odds -> the chance they imply, the margin still in."""
    a = american.astype(float)
    return (-a / (-a + 100)).where(a < 0, 100 / (a + 100))


def fair_over(over: pd.Series, under: pd.Series) -> pd.Series:
    """Proportional vig removal: io / (io + iu); missing when either side is missing."""
    io, iu = implied(over), implied(under)
    return io / (io + iu)


def local_path(inplay_dir: Path, path: str) -> Path:
    """Manifest paths are relative to the repo; keep the part from raw/ on."""
    p = path.replace("\\", "/")
    return inplay_dir / (p[p.index("raw/") :] if "raw/" in p else p)


def read_snapshots(inplay_dir: Path, limit: int | None = None) -> tuple[pd.DataFrame, dict]:
    """All saved in-play snapshots as player-line rows, and a few counts of what was skipped."""
    man = pd.read_csv(inplay_dir / "manifest.csv", dtype=str)
    notes = {"manifest_rows": len(man), "not_200": int((man["status"] != "200").sum())}
    man = man[man["status"] == "200"]
    chunks, rows, n_files, missing, bad = [], [], 0, 0, 0
    for req, path in zip(man["request"], man["path"], strict=True):
        m = LABEL.search(req)
        if not m or not isinstance(path, str):
            continue
        fp = local_path(inplay_dir, path)
        if not fp.exists():
            missing += 1
            continue
        try:
            body = json.loads(fp.read_bytes())
        except ValueError:
            bad += 1
            continue
        n_files += 1
        for r in tidy.parse_odds_snapshot(body, "odds_api_inplay", f"inplay_{m.group(2)}", ""):
            if r[8] == MARKET:
                # intern the repeated strings: millions of rows would each hold their own copy
                r = tuple(sys.intern(x) if isinstance(x, str) else x for x in r)
                rows.append((*r[1:], int(m.group(2)), sys.intern(m.group(3))))
        if len(rows) > 400_000:
            chunks.append(_frame(rows))
            rows = []
        if limit and n_files >= limit:
            break
    chunks.append(_frame(rows))
    notes.update(files_read=n_files, files_missing=missing, files_unreadable=bad)
    return pd.concat(chunks, ignore_index=True), notes


def _frame(rows: list) -> pd.DataFrame:
    cols = [
        "event_id",
        "kind",
        "snapshot_ts",
        "commence_time",
        "home_team",
        "away_team",
        "book",
        "market",
        "player_name",
        "point",
        "over_price",
        "under_price",
        "last_update",
        "inplay_minute",
        "requested_ts",
    ]
    df = pd.DataFrame(rows, columns=cols)
    for c in ("snapshot_ts", "commence_time", "last_update", "requested_ts"):
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    for c in ("kind", "market", "home_team", "away_team", "book"):
        df[c] = df[c].astype("category")
    return df


# --------------------------------------------------------------------------- matching


def attach_games(lines: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """espn_game_id by teams and tip (tidy.map_events), espn_player_id by name (tidy.match_*),
    season, and the player's outcome."""
    lines = lines.astype({"home_team": str, "away_team": str})
    emap = tidy.map_events(lines, games[["espn_game_id", "tip_utc", "home_team", "away_team"]])
    df = lines.merge(emap, on="event_id", how="left")
    df["player_key"] = df["player_name"].map(
        lambda n: (
            tidy.PLAYER_ALIASES.get(tidy.normalize_name(n), tidy.normalize_name(n)) if n else None
        )
    )
    pm = tidy.match_players(df, box)
    df = df.merge(pm, on=["espn_game_id", "player_name"], how="left")
    df = df.merge(games[["espn_game_id", "season"]], on="espn_game_id", how="left")
    st = box[["espn_game_id", "espn_player_id", "did_not_play", "minutes", "pts"]]
    df = df.merge(st, on=["espn_game_id", "espn_player_id"], how="left")
    played = df["espn_player_id"].notna() & ~df["did_not_play"].fillna(True).astype(bool)
    df["appeared"] = played & (df["minutes"].fillna(0) > 0)
    df["final_pts"] = df["pts"].where(df["appeared"])
    return df.drop(columns=["did_not_play", "minutes", "pts", "kind", "market", "commence_time"])


# --------------------------------------------------------------------------- game clock


def place_clock(snaps: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """For unique (espn_game_id, snapshot_ts) rows: game_seconds, period and the age of the last
    play stamped at or before the snapshot; flags before the first and after the last play."""
    pl = plays.dropna(subset=["wallclock"]).sort_values(["wallclock", "sequence"], kind="stable")
    pl = pl[["espn_game_id", "wallclock", "game_seconds", "period"]].rename(
        columns={"game_seconds": "game_seconds", "wallclock": "play_wallclock"}
    )
    sn = snaps.sort_values("snapshot_ts", kind="stable")
    out = pd.merge_asof(
        sn,
        pl,
        left_on="snapshot_ts",
        right_on="play_wallclock",
        by="espn_game_id",
        direction="backward",
    )
    out["secs_since_play"] = (out["snapshot_ts"] - out["play_wallclock"]).dt.total_seconds()
    span = pl.groupby("espn_game_id")["play_wallclock"].agg(first="min", last="max")
    out = out.merge(span, left_on="espn_game_id", right_index=True, how="left")
    out["before_first_play"] = out["snapshot_ts"] < out["first"]
    out["after_last_play"] = out["snapshot_ts"] > out["last"]
    return out.drop(columns=["play_wallclock", "first", "last"])


# --------------------------------------------------------------------------- consensus


def consensus(lines: pd.DataFrame) -> pd.DataFrame:
    """Per game, snapshot and player: the modal line among books (ties: the line whose mean fair
    over chance is nearest 50%, then the lower line), the books on it and their mean vig-removed
    over chance. Books are one row each per line (the table is deduplicated)."""
    keys = ["event_id", "snapshot_ts", "player_key"]
    g = lines.groupby([*keys, "point"], observed=True, sort=False).agg(
        n=("book", "size"), fair=("fair_over", "mean")
    )
    g = g.reset_index()
    g["dist"] = (g["fair"] - 0.5).abs().fillna(1.0)
    g = g.sort_values(
        [*keys, "n", "dist", "point"], ascending=[True, True, True, False, True, True]
    )
    modal = g.drop_duplicates(keys).rename(
        columns={"point": "modal_line", "n": "n_books_modal", "fair": "fair_over_modal"}
    )
    tot = lines.groupby(keys, observed=True, sort=False).agg(
        n_books=("book", "nunique"), min_line=("point", "min"), max_line=("point", "max")
    )
    first = lines.drop_duplicates(keys)[
        [
            *keys,
            "season",
            "espn_game_id",
            "espn_player_id",
            "inplay_minute",
            "game_seconds",
            "before_first_play",
            "after_last_play",
            "appeared",
            "final_pts",
        ]
    ]
    out = first.merge(modal.drop(columns="dist"), on=keys).merge(tot.reset_index(), on=keys)
    return out[CONSENSUS_COLS].reset_index(drop=True)


# --------------------------------------------------------------------------- coverage


def near_checkpoint(cons: pd.DataFrame) -> pd.DataFrame:
    """One row per (player-game, checkpoint) that has a snapshot placed at most NEAR_MINUTES game
    minutes before the checkpoint (never after): the one closest to it. Columns: pg, checkpoint,
    clock_minutes, before (game minutes before the checkpoint)."""
    ok = cons[
        cons["game_seconds"].notna() & ~cons["before_first_play"] & ~cons["after_last_play"]
    ].copy()
    ok["pg"] = ok["espn_game_id"].astype(str) + "|" + ok["player_key"].astype(str)
    ok["m"] = ok["game_seconds"] / 60.0
    parts = []
    for c in CHECKPOINTS:
        s = ok[(ok["m"] <= c) & (ok["m"] >= c - NEAR_MINUTES)]
        best = s.groupby("pg")["m"].max().rename("clock_minutes").reset_index()
        best["checkpoint"] = c
        best["before"] = c - best["clock_minutes"]
        parts.append(best)
    return pd.concat(parts, ignore_index=True)


def coverage(
    lines: pd.DataFrame,
    cons: pd.DataFrame,
    events: pd.DataFrame,
    box: pd.DataFrame,
    games: pd.DataFrame,
) -> pd.DataFrame:
    """Coverage by season. `events` has one row per Odds API event with its espn_game_id and
    season (null when unmatched)."""
    near = near_checkpoint(cons)
    near["espn_game_id"] = near["pg"].str.split("|").str[0]
    cons = cons.assign(pg=cons["espn_game_id"].astype(str) + "|" + cons["player_key"].astype(str))
    pg_season = cons.drop_duplicates("pg")[["pg", "season", "espn_game_id", "appeared"]]
    # all players who appeared in a game that has any in-play line (a wider denominator)
    gs = games.set_index("espn_game_id")["season"]
    played = box[~box["did_not_play"].astype(bool) & (box["minutes"].fillna(0) > 0)]
    played = played[played["espn_game_id"].isin(pg_season["espn_game_id"].unique())]
    played_n = played.assign(season=played["espn_game_id"].map(gs)).groupby("season").size()
    # of those, with a matched in-play line (by id) near each checkpoint
    near_id = cons.drop_duplicates("pg")[["pg", "espn_player_id"]]
    near = near.merge(near_id, on="pg", how="left").merge(
        pg_season[["pg", "season", "appeared"]], on="pg", how="left"
    )
    rows = []
    for season, ev in events.groupby("season", dropna=False):
        cs = cons[cons["season"] == season]
        ls = lines[lines["season"] == season]
        pgs = pg_season[pg_season["season"] == season]
        row = {
            "season": season,
            "games_in_snapshots": ev["event_id"].nunique(),
            "games_matched": int(ev["espn_game_id"].notna().sum()),
            "snapshots": int(cs.drop_duplicates(["event_id", "snapshot_ts"]).shape[0]),
            "player_lines": len(ls),
            "player_games_with_a_line": len(pgs),
            "player_games_appeared": int(pgs["appeared"].sum()),
            "players_who_played_in_those_games": int(played_n.get(season, 0)),
            "books_per_row_mean": round(float(cs["n_books"].mean()), 2) if len(cs) else np.nan,
        }
        for c in CHECKPOINTS:
            nr = near[(near["season"] == season) & (near["checkpoint"] == c)]
            row[f"share_c{c}"] = round(len(nr) / max(len(pgs), 1), 3)
            row[f"share_played_c{c}"] = round(len(nr) / max(int(played_n.get(season, 0)), 1), 3)
            row[f"before_c{c}"] = round(float(nr["before"].mean()), 2) if len(nr) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- oddities


def oddities(
    lines: pd.DataFrame, snaps: pd.DataFrame, events: pd.DataFrame, cons: pd.DataFrame, notes: dict
) -> list[str]:
    out = []
    add = out.append
    add(f"files: {notes}")
    add(f"events with no ESPN game: {int(events['espn_game_id'].isna().sum())} of {len(events)}")
    m = lines[lines["espn_game_id"].notna()]
    add(
        f"player names not matched to a player in a matched game: "
        f"{int(m['espn_player_id'].isna().sum())} of {len(m)} rows "
        f"({m['espn_player_id'].isna().mean():.3%}); distinct names "
        f"{m.loc[m['espn_player_id'].isna(), 'player_name'].nunique()}"
    )
    add(f"match methods: {m['match_method'].value_counts(dropna=False).to_dict()}")
    one = lines["over_price"].isna() | lines["under_price"].isna()
    add(f"one-sided rows (over or under price missing): {int(one.sum())} ({one.mean():.3%})")
    odd = (lines["over_price"].abs() < 100) | (lines["under_price"].abs() < 100)
    add(f"rows with a price inside (-100, 100) (not an American price): {int(odd.sum())}")
    add(f"point is a whole number (not x.5): {(lines['point'] % 1 == 0).mean():.3%}")
    lag = (lines["snapshot_ts"] - lines["requested_ts"]).dt.total_seconds() / 60
    add(f"snapshot_ts minus requested time, minutes: {lag.describe().round(2).to_dict()}")
    age = (lines["snapshot_ts"] - lines["last_update"]).dt.total_seconds() / 60
    add(
        "snapshot_ts minus the book's last_update, minutes: "
        f"{age.quantile([0.5, 0.9, 0.99]).to_dict()}"
    )
    add(
        "snapshot_ts and last_update are UTC with a Z in the files; any timezone problem would "
        "show as a first play far from the tip (next lines)."
    )
    s = snaps.drop_duplicates(["event_id", "snapshot_ts"])
    mt = s[s["espn_game_id"].notna()]
    add(
        f"snapshots {len(s)}; matched to a game {len(mt)}; no game clock (before first play or "
        f"game without plays) {int(mt['game_seconds'].isna().sum())}; "
        f"flagged before first play {int(mt['before_first_play'].sum())}; "
        f"after last play {int(mt['after_last_play'].sum())}"
    )
    ss = mt["secs_since_play"].dropna()
    add(
        f"seconds since the last play stamped before the snapshot: "
        f"{ss.quantile([0.5, 0.9, 0.99, 0.999]).round(0).to_dict()}; "
        f"over 600 s: {int((ss > 600).sum())}"
    )
    # lines that vanish late
    g = cons[cons["game_seconds"].notna() & ~cons["after_last_play"]]
    last = g.groupby("espn_game_id")["game_seconds"].max() / 60
    add(
        f"last game minute with any line, per game: "
        f"{last.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(1).to_dict()}; "
        "games whose lines end before "
        f"minute 42: {(last < 42).mean():.1%}, before 36: {(last < 36).mean():.1%}"
    )
    pgl = g.assign(pg=g["espn_game_id"].astype(str) + "|" + g["player_key"].astype(str))
    plast = pgl.groupby("pg")["game_seconds"].max() / 60
    pg_game = pgl.drop_duplicates("pg").set_index("pg")["espn_game_id"]
    gl = pg_game.map(last)
    gap = gl - plast
    add(
        f"player-games whose line ends 5 or more game minutes before the game's last line: "
        f"{(gap >= 5).mean():.1%} of {len(gap)}"
    )
    # gaps in the 5-minute series (a market that is not saved is an empty snapshot: suspended,
    # or no book posting)
    mins = (
        s.groupby("event_id")["inplay_minute"]
        .agg(lo="min", hi="max", n="nunique")
        .assign(span=lambda d: (d["hi"] - d["lo"]) // 5 + 1)
    )
    add(
        f"games with a hole in their 5-minute series (minute steps missing between first and "
        f"last saved): {(mins['n'] < mins['span']).mean():.1%} of {len(mins)}; saved share of "
        f"steps between first and last: {mins['n'].sum() / mins['span'].sum():.1%}"
    )
    st = cons.assign(pg=cons["espn_game_id"].astype(str) + "|" + cons["player_key"].astype(str))
    st = st.drop_duplicates("pg")
    add(
        f"player-games with a line who did not appear (void, dnp or not matched): "
        f"{(~st['appeared']).mean():.2%} of {len(st)}"
    )
    first = cons[cons["game_seconds"].notna()].groupby("espn_game_id")["game_seconds"].min() / 60
    add(
        "game minute of the first snapshot with a clock, per game: "
        f"{first.quantile([0.5, 0.95]).to_dict()}"
    )
    return out


# --------------------------------------------------------------------------- main


def build(inplay_dir: Path, tidy_dir: Path, limit: int | None = None):
    games = pd.read_parquet(tidy_dir / "games.parquet")
    games["espn_game_id"] = games["espn_game_id"].astype(str)
    box = pd.read_parquet(
        tidy_dir / "box_scores.parquet",
        columns=["espn_game_id", "espn_player_id", "player_key", "did_not_play", "minutes", "pts"],
    )
    box["espn_game_id"] = box["espn_game_id"].astype(str)
    raw, notes = read_snapshots(inplay_dir, limit)
    df = attach_games(raw, games, box)
    del raw
    events = (
        df.drop_duplicates("event_id")[["event_id", "espn_game_id", "season"]]
        .reset_index(drop=True)
        .assign(
            n_snapshots=lambda e: e["event_id"].map(df.groupby("event_id")["snapshot_ts"].nunique())
        )
    )
    plays = pd.read_parquet(
        tidy_dir / "plays.parquet",
        columns=["espn_game_id", "sequence", "period", "game_seconds", "wallclock"],
    )
    plays = plays[plays["espn_game_id"].astype(str).isin(set(df["espn_game_id"].dropna()))]
    plays["espn_game_id"] = plays["espn_game_id"].astype(str)
    snaps = df.dropna(subset=["espn_game_id"]).drop_duplicates(["event_id", "snapshot_ts"])[
        ["event_id", "espn_game_id", "snapshot_ts"]
    ]
    clock = place_clock(snaps, plays)
    df = df.merge(clock, on=["event_id", "espn_game_id", "snapshot_ts"], how="left")
    df["fair_over"] = fair_over(df["over_price"], df["under_price"])
    # repeated strings as categories: the table has millions of rows
    for c in ("event_id", "espn_game_id", "player_name", "player_key", "espn_player_id"):
        df[c] = df[c].astype("category")
    key = ["event_id", "snapshot_ts", "book", "player_key", "point"]
    notes["duplicate_rows_dropped"] = int(df.duplicated(key).sum())
    df = df.drop_duplicates(key, keep="last")
    for c in ("before_first_play", "after_last_play"):
        df[c] = df[c].fillna(False).astype(bool)
    return df, clock, events, notes, box, games


def finish(df, events, box, games, notes, clock):
    lines = df[df["espn_game_id"].notna()].copy()
    lines = lines.astype({"book": str, "season": int})
    lines = lines.sort_values(["espn_game_id", "snapshot_ts", "player_key", "book", "point"])
    lines = lines[LINE_COLS].reset_index(drop=True)
    cons = consensus(lines)
    cov = coverage(lines, cons, events, box, games)
    odd = oddities(df, df, events, cons, notes)
    return lines, cons, cov, odd


def parse_args(argv):
    p = argparse.ArgumentParser(prog="python -m nbaprops.inplaytidy", description=__doc__)
    p.add_argument("--inplay-dir", default="data/inplay", type=Path)
    p.add_argument("--tidy-dir", default="data/tidy_long", type=Path)
    p.add_argument("--out-dir", default="data/inplay_tidy", type=Path)
    p.add_argument("--limit-files", type=int, default=None, help="read only the first N files")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df, clock, events, notes, box, games = build(args.inplay_dir, args.tidy_dir, args.limit_files)
    lines, cons, cov, odd = finish(df, events, box, games, notes, clock)
    lines.to_parquet(args.out_dir / "inplay_lines.parquet", index=False)
    cons.to_parquet(args.out_dir / "inplay_consensus.parquet", index=False)
    cov.to_csv(args.out_dir / "inplay_coverage.csv", index=False)
    (args.out_dir / "inplay_oddities.txt").write_text("\n".join(odd) + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(cov.T.to_string())
    print("\n".join(odd))
    print(f"rows {len(lines)}, consensus rows {len(cons)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
