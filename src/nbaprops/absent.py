"""Entry point: python -m nbaprops.absent --tidy-dir data/tidy_long --as-of DATE [--days 7]
        [--injuries PATH] [--at TIME] [--draws 2000] [--allow-after-2025]

The injury list joined to the "a named teammate is out" scenario of nbaprops.scenarios: for
every team in the week-ahead forecast that has a player listed out, the ranges of his
teammates are redone with him (and every other listed teammate) out.

    uv run --group model python -m nbaprops.absent --tidy-dir data/tidy_long \
        --as-of 2025-01-06
    (an as-of day after 2025-06-30 stops unless --allow-after-2025 is passed, as everywhere)

Who counts as out for a game. The list is nbaprops.injuries' table (--injuries, default
<tidy-dir>/injuries.parquet) as it stood at --at (default: its latest snapshot;
injuries.status_asof, which reads nothing fetched later). A listed player is out for a game
when his status is Out or Suspension, ESPN's expected return day is missing or after the
game's Eastern day, and ESPN last edited the entry before that game's tip (news from a game
is not laid over that same game). Day-To-Day players are treated as playing.

What is redone. Exactly scenarios' teammate scenario, for several players at once: the
scenario model (the ahead model's lists plus the teammates-out features on each model's
tip-off kept list, fitted once on every player-game before the as-of day, same settings as
the forecast) predicts minutes and the four per-36 rates for the team's rows twice, with the
group's features as they are with nobody out ("base") and with the listed players marked not
playing in the expected rotation ("out"); both go through the simulation (version B) on the
same random numbers as the plain forecast. A listed player who is not in the team's expected
rotation (wide.expected_rotation: played in one of the team's last 5 games and averages 10+
minutes) changes nothing, because the plain forecast's history already holds his absence; the
output says so. The listed players' own rows are left out.

Output: <out-dir>/injury_scenarios.parquet, one row per affected upcoming row: ids, game_date,
team, out_names (the listed players counted), and per series (minutes, pts, reb, ast, fg3m,
pts+reb, pts+reb+ast) plain_<q>, base_<q>, out_<q> for q10 q25 q50 q75 q90 and plain_mean,
base_mean, out_mean. And injury_scenarios_info.json (as-of, the list's time, who was counted
per team-game, who was listed but changed nothing). How to quote it (scenarios' own finding):
beside the published forecast use the change against plain (out minus plain); out minus base
is the average effect of the absence and overstates the move against the forecast, because
the base sits below plain.

How to put it on a forecast (2026-12-05, catalog F8): adjust_shift. The plain forecast
averages over nights with and without absences, so it runs high for a team with nobody out
and low for the teammates of an absent player. The correction lowers everyone by a small
fixed amount and adds back a share of the scenario's effect where a listed player is out.

What the check in scenarios says about this (2024-25, 15,812 teammate player-games with a
regular starter out): the predicted change in points averages 0.9 (1.4 when the team's top
scorer is out, 1.6 for the three most-moved teammates), the realised net gap was 1.2, the
row-level correlation of predicted and realised change is 0.11, and the scenario does not
predict those rows better than the plain forecast. So this is an honest small shift in the
right direction, not a statement of who gets the missing shots.

Expected (written 2026-12-05, before the first run, as-of 2026-12-04 with the list fetched
2026-12-05): 100 players listed league-wide, 77 of them out; about 20 to 30 team-games of the
52 in the week with at least one listed player who counts, 150 to 300 teammate rows redone.
Change against plain in the points middle: 0 to +1 for most rows, +1 to +3 for the two or
three most-moved teammates of a team missing a high scorer, some rows down a little (the base
sits below plain). Minutes middle up 0 to 3. For Philadelphia on 2026-12-04 (Jaylen Brown and
Dean Wade out, both in the expected rotation after four missed games): Tyrese Maxey, Joel
Embiid and LeBron James up 0.5 to 2 points each. Players out for more than five team games
(CJ McCollum, seven) change nothing.

Observed (2026-12-05, as-of 2026-12-04, list fetched 2026-12-05 12:28 UTC; 677 s on four
threads). 94 listed player-games counted as out over 39 team-games, but only 13 of them (7
teams, 11 team-games) were in an expected rotation: most listed players have been out for more
than five team games, so the plain forecast already has their absence. 142 teammate rows
redone. Against everyone playing (out minus base, means): points +0.59 on average (largest
+2.1), minutes +1.15, rebounds +0.21, assists +0.11. Against the plain forecast the middle
moves the other way: points -0.35 on average, minutes -0.96, because the scenario model with
nobody out sits 0.99 points below the plain forecast. Philadelphia on 2026-12-04, Jaylen
Brown and Dean Wade out, points against everyone playing: LeBron James +1.1, Joel Embiid
+0.9, VJ Edgecombe +0.9, Tyrese Maxey 0.0, Anfernee Simons +1.8 (minutes +3.2).
Against expectation: I expected about 20 to 30 team-games and 150 to 300 rows (11 and 142),
and a change against plain of 0 to +1 for most rows; it is negative on average. So "out minus
plain" cannot be put beside the published forecast as it stands: it would lower most
teammates when a player is ruled out. The page (eda/reader_page_mockup.py) uses the effect of
the absence instead, out minus base, scaled by 0.6: in the 2024-25 check the effect predicted
+0.92 points on such rows and the results came in +0.53 above the plain forecast.
Replaced the same day by adjust_shift (two parts, fitted on earlier seasons; catalog F8).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import forecast, injuries, scenarios, simulate, statmodel, upcoming, wide
from nbaprops.gamefeatures import eastern_date
from nbaprops.statmodel import STATS, TARGETS, VALIDATION

OUT_STATUSES = ("Out", "Suspension")
# The two-part correction (eda/absence_adjust.py --known, fitted on 2020-21 to 2023-24):
# shift of a published forecast = full + share x effect. `full` goes on every player: the
# plain forecast runs high when nobody the day-before picture knows about is out. `effect`
# is the scenario's mean with the listed players out minus its mean with nobody out (0 on a
# team with nobody out). Fitted with only the absences a day-ahead forecast could know (the
# player missed the previous game too), which is what an injury list read ahead gives.
ADJUST = {
    "minutes": (-0.450, 0.504),
    "pts": (-0.354, 0.654),
    "reb": (-0.063, 0.495),
    "ast": (-0.062, 0.627),
    "fg3m": (-0.038, 0.521),
}
SERIES = forecast.SERIES
LEVEL_NAMES = forecast.LEVEL_NAMES


def adjust_shift(series: str, effect: dict | None = None) -> float:
    """Points (or minutes, ...) to add to a published forecast of `series`: ADJUST's full-
    strength amount plus its share of the absence effect. `effect` maps each stat to the
    scenario's out-minus-nobody-out mean (None or missing: nobody out). A combined series
    ("pts+reb+ast") is the sum of its parts."""
    total = 0.0
    for part in series.split("+"):
        full, share = ADJUST[part]
        total += full + share * float((effect or {}).get(part, 0.0))
    return total


def out_for_games(listed: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (upcoming game, team, listed player) that counts as out for that game.

    listed: the injury list at one moment (injuries.status_asof). rows: upcoming rows with
    espn_game_id, team, tip_utc. Columns: espn_game_id, team, espn_player_id, player_name."""
    games = rows[["espn_game_id", "team", "tip_utc"]].drop_duplicates(["espn_game_id", "team"])
    games = games.assign(day=eastern_date(games.tip_utc).dt.date)
    hard = listed[listed.status.isin(OUT_STATUSES)]
    m = games.merge(hard, on="team")
    back = m.return_date.dt.date
    still_out = m.return_date.isna() | (back > m.day)
    known = m.updated_at.isna() | (m.updated_at < m.tip_utc)
    cols = ["espn_game_id", "team", "espn_player_id", "player_name"]
    return m.loc[still_out & known, cols].reset_index(drop=True)


def team_inputs(
    history: tuple, rows: pd.DataFrame, schedule: pd.DataFrame, outs: pd.DataFrame
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, list[dict]]:
    """The teammates-out features for the rows of every team-game in `outs`, with the listed
    players out and with nobody out. scenarios.teammate_inputs for several players and teams,
    one history load. Returns (positions in rows, out features, base features, one record per
    team-game: who was counted and who was not in the rotation)."""
    games, box, plays, stints = history
    pos, named, base, records = [], [], [], []
    for (gid, team), who in outs.groupby(["espn_game_id", "team"], sort=True):
        today = rows[(rows.espn_game_id == gid) & (rows.team == team)]
        ph = today[["espn_game_id", "team", "espn_player_id", "player_name"]]
        p, tg = scenarios.build_p(games, box, schedule[schedule.espn_game_id == gid], ph)
        sub = scenarios.restrict_players(p, [team])
        no = int(tg[(tg.espn_game_id == gid) & (tg.team == team)].team_game_no.iloc[0])
        rotation = wide.expected_rotation(sub, None)
        marked = pd.DataFrame(
            {"team": team, "team_game_no": no, "espn_player_id": who.espn_player_id.to_numpy()}
        )
        rot, found = scenarios.scenario_rotation(rotation, marked)
        found = found.to_numpy()
        rec = {
            "espn_game_id": gid,
            "team": team,
            "counted": who.player_name[found].tolist(),
            "not_in_rotation": who.player_name[~found].tolist(),
        }
        records.append(rec)
        if not found.any():
            continue
        feats = scenarios.group_features(sub, rot, plays, stints)
        zero = scenarios.nobody_out_features(sub, rotation, feats.columns)
        at = sub.index[(sub.espn_game_id == gid) & sub.espn_player_id.isin(today.espn_player_id)]
        at = at[~sub.loc[at, "espn_player_id"].isin(set(who.espn_player_id))]
        key = sub.loc[at, "espn_player_id"].to_numpy()
        order = pd.Series(today.index, index=today.espn_player_id.to_numpy()).loc[key].to_numpy()
        pos.extend(order)
        named.append(feats.loc[at].set_axis(order))
        base.append(zero.loc[at].set_axis(order))
    if not pos:
        return np.empty(0, int), pd.DataFrame(), pd.DataFrame(), records
    return rows.index.get_indexer(np.array(pos)), pd.concat(named), pd.concat(base), records


def result_table(rows, where, plain, base, out, names: dict) -> pd.DataFrame:
    keep = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "game_date"]
    t = rows.iloc[where][[c for c in keep if c in rows]].reset_index(drop=True)
    t["out_names"] = [
        "; ".join(names[(g, tm)]) for g, tm in zip(t.espn_game_id, t.team, strict=True)
    ]
    cols = {}
    for series in SERIES:
        for label, res in [("plain", plain), ("base", base), ("out", out)]:
            for i, q in enumerate(LEVEL_NAMES):
                cols[f"{series}_{label}_{q}"] = res.q[series][where, i]
            cols[f"{series}_{label}_mean"] = res.mean[series][where]
    return pd.concat([t, pd.DataFrame(cols)], axis=1)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.absent", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: the tidy dir")
    p.add_argument("--as-of", type=date.fromisoformat, required=True)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--injuries", type=Path, default=None, help="default: TIDY/injuries.parquet")
    p.add_argument("--at", default=None, help="read the list as it stood then (UTC); default: "
                   "its latest snapshot")  # fmt: skip
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--allow-after-2025", action="store_true",
                   help="lift the stop on test seasons (only on Steve's go-ahead)")  # fmt: skip
    return p.parse_args(argv)


def run_scenarios(
    tidy: Path,
    as_of: date,
    rows: pd.DataFrame,
    schedule: pd.DataFrame,
    listed: pd.DataFrame,
    n_draws: int = 2000,
    last_season: int = VALIDATION,
    tuned: bool = False,
    walk_name: str | None = None,
    lap=print,
    preds: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, list[dict], int]:
    """The injury scenarios of main, returned instead of written.

    rows, schedule: upcoming.build's rows and schedule for as_of. listed: the injury list at one
    moment (injuries.status_asof). Returns (result_table or None when no listed player is in an
    expected rotation, one record per team-game with a listed player out, listed player-games
    counted out). The history tables are let go before the models are fitted.

    preds: the plain ahead model's predictions for `rows` when the caller has them already
    (weeksheet.build_sheet fits the same model on the same player-games): the plain fit is then
    skipped. Only the plain_ columns depend on it; base, out and their difference (the effect
    adjust_shift takes) do not, since a row's draws depend on its position and its own inputs."""
    walk_name = walk_name or forecast.choose_walk_name(tidy, tuned)
    outs = out_for_games(listed, rows)
    history = scenarios.load_history(tidy, as_of, last_season)
    where, named, zero, records = team_inputs(history, rows, schedule, outs)
    del history
    n_counted = sum(len(r["counted"]) for r in records)
    lap(f"{len(outs)} listed player-games out, {n_counted} in an expected rotation, "
        f"{len(where)} teammate rows to redo")  # fmt: skip
    if len(where) == 0:
        return None, records, len(outs)

    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    ahead, scn = scenarios.scenario_kept(tidy, dictionary)
    need = sorted({c for lists in (ahead, scn) for n in lists for c in lists[n]})
    ids = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
    cut = pd.Timestamp(as_of + timedelta(days=1), tz="UTC")
    wide_rows = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=list(dict.fromkeys([*ids, "season", *TARGETS, "starting", *need])),
        filters=[("tip_utc", "<", cut), ("season", "<=", last_season)],
    )
    train = forecast.training_frame(wide_rows, as_of)
    del wide_rows
    walk = pd.read_parquet(tidy / walk_name)
    # the ranges' out-of-sample rows stop at VALIDATION even when last_season is later, as in
    # weeksheet.build_sheet: a test season never sizes a range
    walk = walk[walk.season <= min(last_season, VALIDATION)]
    oos = forecast.oos_rows(walk, as_of, int(rows.season.min()))
    params = simulate.fit_params(oos.assign(fold="walk"))
    if preds is None:
        preds = forecast.fit_and_predict(train, rows, ahead, tuned)
        lap(f"plain forecast fitted on {len(train):,} player-games")
    else:
        lap("plain forecast: the caller's predictions (no refit)")
    sub = rows.iloc[where].reset_index(drop=True)
    stack = pd.concat(
        [sub.assign(**{c: zero[c].to_numpy() for c in zero}),
         sub.assign(**{c: named[c].to_numpy() for c in named})],
        ignore_index=True,
    )  # fmt: skip
    both = forecast.fit_and_predict(train, stack, scn, tuned)
    del train
    lap("scenario model fitted")
    m = len(sub)
    a, b = both.iloc[:m], both.iloc[m:]
    pm = preds.pred_minutes.to_numpy(float)
    rcols = [f"pred_rate36_{s}" for s in STATS]
    rate = preds[rcols].to_numpy(float)
    n = n_draws
    plain, plain_minutes = scenarios.plain_run(params, pm, rate, n)
    base = scenarios.scenario_run(params, plain_minutes, pm, rate, n, where,
                                  new_pred_minutes=a.pred_minutes.to_numpy(float),
                                  new_rate36=a[rcols].to_numpy(float))  # fmt: skip
    res = scenarios.scenario_run(params, plain_minutes, pm, rate, n, where,
                                 new_pred_minutes=b.pred_minutes.to_numpy(float),
                                 new_rate36=b[rcols].to_numpy(float))  # fmt: skip
    names = {(r["espn_game_id"], r["team"]): r["counted"] for r in records}
    return result_table(rows, where, plain, base, res, names), records, len(outs)


def effects(table: pd.DataFrame | None) -> dict:
    """{(espn_game_id, espn_player_id): (names counted out, {stat: out mean - base mean})} from
    run_scenarios' (or injury_scenarios.parquet's) table: the `effect` adjust_shift takes."""
    out = {}
    if table is None:
        return out
    for d in table.to_dict("records"):
        shifts = {
            part: d[f"{part}_out_mean"] - d[f"{part}_base_mean"]
            for part in ("minutes", "pts", "reb", "ast", "fg3m")
        }
        out[(str(d["espn_game_id"]), str(d["espn_player_id"]))] = (d["out_names"], shifts)
    return out


def moved(usual: list[int], shift: list[float]) -> list[int]:
    """The published five numbers moved by the scenario's change, kept in order and >= 0
    (the reader page's rule)."""
    new = [max(0, round(u + s)) for u, s in zip(usual, shift, strict=True)]
    for i in range(1, len(new)):
        new[i] = max(new[i], new[i - 1])
    return new


def injury_note(e, game_date: str, tip_utc: pd.Timestamp) -> dict | None:
    """What the reader page says about one listed player for one game (e: a row of the injury
    list), or None if the entry was edited after that game's tip. "out" is True for Out or
    Suspension with no expected return or one after the game day."""
    if pd.notna(e.updated_at) and e.updated_at >= tip_utc:
        return None
    back = e.return_date.strftime("%Y-%m-%d") if pd.notna(e.return_date) else ""
    hard = e.status in OUT_STATUSES
    out = {
        "st": e.status,
        "what": (e.injury_type or "").lower(),
        "back": back,
        "note": e.short_comment,
        "season": e.fantasy_status == "OFS",
        "out": bool(hard and (not back or back > game_date)),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tidy, as_of = args.tidy_dir, args.as_of
    out_dir = args.out_dir or tidy
    if as_of > forecast.LAST_DAY_2025 and not args.allow_after_2025:
        print(f"STOP: as-of {as_of} is after {forecast.LAST_DAY_2025}; test seasons are closed."
              " Pass --allow-after-2025 when the go-ahead is given.")  # fmt: skip
        return 2
    last_season = 10**4 if args.allow_after_2025 else VALIDATION
    t0 = time.time()

    def lap(what: str) -> None:
        print(f"[{time.time() - t0:6.0f} s] {what}", flush=True)

    table = pd.read_parquet(args.injuries or tidy / "injuries.parquet")
    when = pd.Timestamp(args.at, tz="UTC") if args.at else table.snapshot_ts.max()
    listed = injuries.status_asof(table, when)
    if listed.empty:
        print(f"no injury list at or before {when}; nothing written")
        return 0
    list_time = listed.snapshot_ts.iloc[0]

    tuned_path = forecast.choose_tuned(tidy, None)
    if tuned_path is not None:
        statmodel.load_tuned(tuned_path)
    tuned = tuned_path is not None
    walk_name = forecast.choose_walk_name(tidy, tuned)
    rows, _, schedule = upcoming.build(tidy, as_of, args.days)
    if rows.empty:
        print(f"as of {as_of}: no scheduled games; nothing written")
        return 0
    if rows.season.max() > last_season:
        print("STOP: the schedule is in a test season.")
        return 2
    lap(f"upcoming: {len(rows):,} rows; injury list of {list_time}: {len(listed)} players")

    out, records, _ = run_scenarios(
        tidy, as_of, rows, schedule, listed, args.draws, last_season, tuned, walk_name, lap
    )
    info = {"as_of": str(as_of), "days": args.days, "injury_list_utc": str(list_time),
            "tuned": tuned, "walkforward_file": walk_name, "draws": args.draws,
            "team_games": records}  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    if out is None:
        (out_dir / "injury_scenarios_info.json").write_text(json.dumps(info, indent=1))
        print("no listed player is in an expected rotation: nothing to redo")
        return 0
    out.to_parquet(out_dir / "injury_scenarios.parquet", index=False)
    (out_dir / "injury_scenarios_info.json").write_text(json.dumps(info, indent=1))
    lap(f"wrote {out_dir / 'injury_scenarios.parquet'}: {len(out):,} rows")

    d = out.assign(
        pts_vs_plain=out.pts_out_q50 - out.pts_plain_q50,
        pts_vs_base=out.pts_out_mean - out.pts_base_mean,
        min_vs_plain=out.minutes_out_q50 - out.minutes_plain_q50,
    )
    print("\nchange in the middle against the plain forecast, all redone rows:")
    print(d[["pts_vs_plain", "min_vs_plain", "pts_vs_base"]].describe().round(2).to_string())
    top = d.reindex(d.pts_vs_base.abs().sort_values(ascending=False).index).head(15)
    show = ["player_name", "team", "game_date", "out_names", "pts_plain_q50", "pts_out_q50",
            "pts_vs_base", "minutes_plain_q50", "minutes_out_q50"]  # fmt: skip
    print("\nmost moved (by points against everyone playing, mean):")
    print(top[[c for c in show if c in top]].to_string(index=False, float_format="{:.1f}".format))
    return 0


if __name__ == "__main__":
    sys.exit(main())
