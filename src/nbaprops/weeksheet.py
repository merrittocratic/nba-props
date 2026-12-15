"""The week-ahead sheet: one table per week, one row per player and scheduled game.

    uv run --group model python -m nbaprops.weeksheet --tidy-dir data/tidy_long
        [--as-of DATE] [--days 7] [--out-dir DIR] [--draws 2000] [--jobs 4] [--tuned PATH]
        [--allow-after-2025]

One command that runs steps 2 to 6 of the week-ahead track (catalog Part F) in order, by calling the
modules' own functions, and writes ONE table to write from:

  weeksheet.parquet   the table (with --out-dir DIR: DIR; without it: <tidy-dir>)
  weeksheet.html      a self-contained page (no server, no CDN) that sorts, filters and defines
                      every column and flag (with --out-dir DIR: DIR; without it: eda/figures/)
  weeksheet_info.json what was fitted on, timings, flag rules in force

What is on a row (a UNIT is one player in one scheduled game):
  player, team, opponent, home/away, game date, tip-off (Eastern), days ahead;
  for minutes, pts, reb, ast, fg3m, pts+reb and pts+reb+ast the middle estimate and the 10%-90%
  and 25%-75% ranges, from the simulation, version B (nbaprops.simulate; a whole number: the
  smallest k whose chance of k or fewer reaches the level), and beside them the CURRENT method
  (nbaprops.forecast "cur": a count or skew shape chosen on a calibration season; minutes use
  "similar predictions"); chances (nbaprops.likelihoods, version B, same draws rule) of 20+ and
  30+ points, 10+ rebounds, 10+ assists, 3+ threes, a double-double and a triple-double; the
  largest reasons for minutes, pts, reb, ast and fg3m (nbaprops.reasons: feature meaning and
  feature group, with sign, in the stat's own units); the role scenarios for players whose role
  is in question (nbaprops.scenarios); and the flags below.
Everything is the ahead model: no late groups (availability, teammates out, game market), no
betting line, no tonight's inactive list.

Flags. All three are computed from games on Eastern-time days BEFORE the as-of day only
(forecast.played_before, the same cut as the forecast); the rows' own schedule (rest) is the
schedule as upcoming.py has it.
  (a) STARTER OUT (a guess about the coming game). Teammate X is "a regular starter who is out"
      if he started at least STARTER_STARTS (7) of his team's STARTER_WINDOW (10) games before an
      absence, AND he missed the team's most recent game and every game since the absence began,
      for 1 to MAX_ABSENCE (20) team games (20 is as far back as upcoming.py gives a player a
      row; the cap was 3 until 2026-12-05, which hid a starter out four games), AND his most
      recent game was for this team (a traded player is not "out"). The absence "began" at
      the first of the consecutive most recent team
      games he has no row in. The flag goes on his teammates' rows (not on his own); the ahead
      model cannot know tonight's inactive list, so this is a guess that the absence goes on,
      from history alone. Nothing is said about whether he returns. The starter's OWN row
      carries own_out (True), missed_last (1 to 20 team games in a row) and missed_last_text:
      his forecast is built from his usual games and reads as "if he plays". Edge cases, none a
      leak: (1) a starter traded away who has not yet played for his new team still counts as
      out for his old team (his latest game is for it); (2) the 10-game window is the team's
      last games of any season, so early in a season it reaches into the last one and the
      playoffs; (3) any game without a row counts as missed, including a coach's decision or a
      rest day. The flag is not narrowed to the highest-minute absentee: it is a team fact.
  (b) ROLE CHANGE. His own last ROLE_RECENT (5) games played against the ROLE_BEFORE (15) games
      played before them (at least ROLE_MIN_BEFORE (8) of those): the share of games he started
      differs by 0.4 or more, OR his average minutes differ by ROLE_MINUTES_DIFF (8.0, raised
      from 5.0 in the first version, see Observed) or more. Reported with direction ("up" or
      "down") and the figures. The windows are games played, of any age or team, so a player
      back from a long layoff compares against old games.
  (c) REST DISADVANTAGE. By schedule, his team's rest days (days since its previous game, played
      or scheduled earlier in the week, rounded to whole days) are fewer than the opponent's.
      A rest day count of 1 is a back-to-back (the team played yesterday) and is named. The rest
      figures are upcoming.py's team_rest_days and opp_rest_days.
Also shown: ROLE IN QUESTION = his share of starts in his last 10 games played is between 0.2
and 0.8 (at least 5 games played), or the role-change flag is on THROUGH ITS START-SHARE ARM (the
minutes-only arm does not count: it fires on players whose start share is exactly 0 or 1, for whom
"if he starts" or "if he sits" in their usual role is not a what-if and could contradict the plain
forecast; decision of this round's review); a start share of exactly 0 or 1 over the last 10
games is also left out whichever arm fired. Those rows get both role
scenarios ("if he starts", "if he sits"): minutes drawn as scenarios.py draws them (starts: his
own starts of the last 365 days when he has 5 or more, else a fitted relation; sits: the fitted
relation, the 2024-25 decision), then the same simulation. The scenarios are NOT a forecast of
what happens; they are the two cases, to read beside the plain forecast.

Fits, once where the modules allow. The five ahead models (minutes and four per-36 rates) are
fitted ONCE, by forecast.make_forecast, and their predictions feed the forecast table, the
likelihoods and the scenarios. A refit could not be avoided in two places: (1) nbaprops.reasons
explains the one-step boosted model (Poisson loss, one fit per stat plus minutes), a different
model from minutes x rate, so it fits five more models; (2) simulate.fit_params (the simulation's
parameters on the out-of-sample misses, a few seconds) is run again here because make_forecast
does not return them. The simulation's draws are made twice, once in the forecast and once for
the chances (and twice more for the two scenarios); they are the same draws by rule (seed 42, by
row position), so a likelihood and a quantile of one row agree.

Test seasons are closed. As in forecast.py, an as-of date after 2025-06-30 stops the run before
anything is built, a schedule in a season after 2025 stops it, and the reads of features_wide and
walkforward are cut at season 2025, unless --allow-after-2025 is given (the orchestrator's real run
only). upcoming.build (step 2's module) loads the whole games, box_scores, plays and stints files
into memory and prints the last game day of games.parquet before cutting history at the as-of day;
nothing on or after the cut is used (a rerun on a cut folder is identical), but the file is read.

Tuned settings. With --tuned (or a tuned_settings_ahead.json present) statmodel.TUNED is loaded:
the forecast's models use it, and so does the explained MINUTES model in reasons (it is
boosted(name="minutes")). The explained one-step stat models stay untuned (the ahead tuning job
has no one-step entries). The run prints the per-stat gap between the explained prediction and
the forecast mean (reasons.gap_summary) and keeps it in weeksheet_info.json.

The explained model's own prediction and baseline are on the sheet (explained_<stat>,
baseline_<stat>, hidden by default): the Why amounts add up to explained minus baseline, so
"+0.39 pts" has a number to be added to.

Expected (written before the first real run, 2026-12-03; trial as-of 2025-01-06, 7 days): one
row per upcoming player-game (about 1,370, the number upcoming.py gave for that date). Flags: the
starter-out flag on roughly 10% to 25% of rows (most teams have a starter missing at times), the
role-change flag on 3% to 10%, the rest-disadvantage flag on 15% to 30% (a back-to-back is one
game in six). Roughly 15% to 30% of rows have a role in question. Whole command about 15 to 20
minutes with the lock (upcoming and forecast about 5, the reasons fits about 4 to 8, the rest
a few). The reasons for points are led by the form group, as in the season table.

Observed (2026-12-03, trial as-of 2025-01-06, 7 days, fixed settings, 2,000 draws, through the
lock with no wait): 1,370 rows (the number upcoming.py gave), no duplicate player-game. Whole
command 9 min 33 s wall; inside it (seconds from the start): upcoming 110, forecast fits (the
ahead models, once) 161, likelihoods with the parameter refit 18, flags under 1, role scenarios
for 479 rows 53, reasons (five one-step models, 4 processes) 228, writing under 1. Flags: starter
out 630 rows (46.0%; 13 teams had a regular starter out, e.g. Jaden Ivey, Kyrie Irving, De'Aaron
Fox, Lauri Markkanen), role change 374 (27.3%), rest disadvantage 319 (23.3%; team back-to-back
17.0% of rows), role in question 479 (35.0%).
After review (2026-12-03, same trial, 9 min 28 s): ROLE_MINUTES_DIFF 5.0 -> 8.0 gives role change
216 rows (15.8%, from 374), role in question (start-share arms only, share 0 or 1 left out) 261
rows (19.1%, from 479), all with scenarios; own_out 61 rows (4.5%; missed_last 1: 30, 2: 14, 3:
17). Scenario rows with "if he starts" middle minutes below "if he sits": 12 of 261 (from 30 of
479), all players with a share of 0.2 to 0.9 whose own starts were shorter games (Ryan Dunn,
Nikola Jovic, Trayce Jackson-Davis in the first trial): left as the data says. The
forecast columns are identical to the first trial. Role change is still above the 3% to 10%
guessed.
Against expectation: (1) starter out 46% of rows against 10% to 25% expected: a team with one
regular starter out puts the flag on all its rotation players, and 13 of 30 teams qualified on
that Monday in January; the rows share is big because the flag is per team. (2) role change 27%
against 3% to 10% expected: the 5-vs-15 minutes rule (5.0 minutes) fires on ordinary noise for
rotation players (an average of 5 games moves by 2 to 3 minutes by chance alone); the share-of-
starts arm fires less often. The constant ROLE_MINUTES_DIFF is the one to raise if the flag is to
be rarer; it was not tuned on this run. (3) role in question 35% against 15% to 30% for the same
reason (it includes the role-change flag). (4) rest disadvantage and the time were inside the
guess (time: a little under the 15 to 20 minutes). The reasons for points of the rows seen are
led by form and role features as expected, but the single largest reason is often a role feature
("started his previous game"), not a form feature.
"""

from __future__ import annotations

import argparse
import html as htmllib
import json
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import forecast, likelihoods, reasons, scenarios, simulate, statmodel, upcoming
from nbaprops.statmodel import STATS, TARGETS, VALIDATION

STARTER_STARTS, STARTER_WINDOW, MAX_ABSENCE = 7, 10, 20
# How often a regular starter played his team's next game after missing this many in a row
# (regular seasons 2021-22 to 2024-25, 9,551 cases): the longer the absence, the less likely
# the return, so a cap on the flag has no basis. Printed with the flag.
RETURN_RATE = [(1, 1, 52), (2, 3, 27), (4, 5, 19), (6, 8, 11), (9, 12, 6), (13, 20, 4)]


def return_rate(streak: int) -> int:
    """Percent of such absences that ended at the next game (RETURN_RATE)."""
    for low, high, pct in RETURN_RATE:
        if low <= streak <= high:
            return pct
    return RETURN_RATE[-1][2]


ROLE_RECENT, ROLE_BEFORE, ROLE_MIN_BEFORE = 5, 15, 8
ROLE_SHARE_DIFF, ROLE_MINUTES_DIFF = 0.4, 8.0
QUESTION_LOW, QUESTION_HIGH, QUESTION_MIN_GAMES = 0.2, 0.8, 5
LOCAL_TZ = "America/New_York"
LADDERS = {"pts": [20, 30], "reb": [10], "ast": [10], "fg3m": [3]}
CHANCES = [("pts", 20), ("pts", 30), ("reb", 10), ("ast", 10), ("fg3m", 3)]
EVENT_NAMES = ["double_double", "triple_double"]
# The whole curve, for reading our chance at whatever line a sportsbook posts (step 2 work, used
# by nbaprops.sitepage): curve_<key> holds the chance of k or more for k = 1 .. CURVE_TOP, as
# whole thousandths joined by commas ("998,990,...", zeros at the end left off; "" when the
# chance of 1 or more rounds to nothing). Same draws as the chance_ columns, so
# chance_pts_20plus equals the 20th number of curve_pts.
CURVE_TOP = {"pts": 70, "reb": 30, "ast": 25, "fg3m": 12, "pts+reb": 90, "pts+reb+ast": 110}
SERIES = forecast.SERIES  # minutes, pts, reb, ast, fg3m, pts+reb, pts+reb+ast
SERIES_KEY = {"pts+reb": "ptsreb", "pts+reb+ast": "ptsrebast"}
SCENARIO_SERIES = ["minutes", "pts", "pts+reb+ast"]
LEVEL_KEEP = {"q10": 0, "q50": 2, "q90": 4}
UNIT = {"minutes": "min", "pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "threes"}
REASON_TOP = 3
OUT_NAME = "weeksheet.parquet"
HTML_NAME = "weeksheet.html"


def skey(series: str) -> str:
    """Column-name stem of a series (no '+' in column names)."""
    return SERIES_KEY.get(series, series)


# --------------------------------------------------------------------------- flags


def history_table(wide_rows: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Played player-games on Eastern days before as_of, oldest first: the only history any
    flag sees. Needs espn_game_id, espn_player_id, player_name, team, tip_utc, minutes, starting."""
    cols = [
        "espn_game_id",
        "espn_player_id",
        "player_name",
        "team",
        "tip_utc",
        "minutes",
        "starting",
    ]
    h = forecast.played_before(wide_rows[cols], as_of)
    return h.sort_values(["tip_utc", "espn_game_id"], kind="stable").reset_index(drop=True)


def starters_out(hist: pd.DataFrame, teams) -> dict[str, list[dict]]:
    """Flag (a): per team, the regular starters who look out (see the module docstring).

    Returns {team: [{"pid", "name", "streak", "starts"}]}."""
    last_team = hist.groupby("espn_player_id").team.last()
    out: dict[str, list[dict]] = {}
    for team in teams:
        t = hist[hist.team == team]
        games = t.drop_duplicates("espn_game_id").espn_game_id.tolist()  # chronological
        recent = games[-(STARTER_WINDOW + MAX_ABSENCE) :]
        if len(games) < STARTER_WINDOW + 1:
            continue
        sub = t[t.espn_game_id.isin(recent)]
        started = {
            (g, p): bool(s >= 0.5)
            for g, p, s in zip(sub.espn_game_id, sub.espn_player_id, sub.starting, strict=True)
        }
        names = dict(zip(sub.espn_player_id, sub.player_name, strict=True))
        found = []
        for pid in sorted(names):
            if last_team.get(pid) != team:
                continue
            present = [(g, pid) in started for g in games]
            streak = 0
            for p in reversed(present):
                if p:
                    break
                streak += 1
            if not 1 <= streak <= MAX_ABSENCE or streak == len(games):
                continue
            window = games[len(games) - streak - STARTER_WINDOW : len(games) - streak]
            if len(window) < STARTER_WINDOW:
                continue
            n = sum(started.get((g, pid), False) for g in window)
            if n >= STARTER_STARTS:
                found.append({"pid": pid, "name": names[pid], "streak": streak, "starts": n})
        if found:
            out[team] = found
    return out


def player_roles(hist: pd.DataFrame, pids) -> pd.DataFrame:
    """Flag (b) and the role-in-question figures per player (see the module docstring)."""
    h = hist[hist.espn_player_id.isin(set(pids))]
    h = h.groupby("espn_player_id").tail(ROLE_RECENT + ROLE_BEFORE)
    rows = []
    for pid, g in h.groupby("espn_player_id", sort=False):
        s = (g.starting.to_numpy(float) >= 0.5).astype(float)
        m = g.minutes.to_numpy(float)
        recent, before = slice(-ROLE_RECENT, None), slice(None, -ROLE_RECENT)
        n_before = max(len(g) - ROLE_RECENT, 0)
        rec = {
            "espn_player_id": pid,
            "start_share_10": np.nan,
            "role_change": False,
            "role_change_share": False,
            "role_change_text": "",
        }
        last10 = s[-10:]
        if len(last10) >= QUESTION_MIN_GAMES:
            rec["start_share_10"] = float(last10.mean())
        if len(g) >= ROLE_RECENT and n_before >= ROLE_MIN_BEFORE:
            d_share = s[recent].mean() - s[before].mean()
            d_min = m[recent].mean() - m[before].mean()
            if abs(d_share) >= ROLE_SHARE_DIFF or abs(d_min) >= ROLE_MINUTES_DIFF:
                up = (d_share + d_min / 25.0) > 0  # both measures normally agree
                rec["role_change"] = True
                rec["role_change_share"] = bool(abs(d_share) >= ROLE_SHARE_DIFF)
                rec["role_change_text"] = (
                    f"{'up' if up else 'down'}: started {int(s[recent].sum())} of last"
                    f" {ROLE_RECENT} vs {int(s[before].sum())} of the {n_before} before;"
                    f" {m[recent].mean():.1f} min vs {m[before].mean():.1f}"
                )
        rows.append(rec)
    return pd.DataFrame(
        rows,
        columns=[
            "espn_player_id",
            "start_share_10",
            "role_change",
            "role_change_share",
            "role_change_text",
        ],
    )


def whole_days(x: pd.Series) -> pd.Series:
    return np.floor(x.astype(float) + 0.5)


def rest_flag(rows: pd.DataFrame) -> pd.DataFrame:
    """Flag (c): columns team_rest, opp_rest (whole days), back_to_back_team, rest_disadvantage,
    rest_text."""
    team, opp = whole_days(rows.team_rest_days), whole_days(rows.opp_rest_days)
    out = pd.DataFrame(index=rows.index)
    out["team_rest"], out["opp_rest"] = team, opp
    out["team_back_to_back"] = team <= 1
    out["rest_disadvantage"] = team < opp
    text = []
    for t, o, d in zip(team, opp, out.rest_disadvantage, strict=True):
        if not d:
            text.append("")
        elif t <= 1:
            text.append(f"back-to-back (played yesterday); opponent rested {int(o)} days")
        else:
            text.append(f"{int(t)} days of rest vs the opponent's {int(o)}")
    out["rest_text"] = text
    return out


def compute_flags(hist: pd.DataFrame, rows: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """All flag columns for the upcoming `rows`, from `hist` cut at the as-of day.

    Columns: starter_out, starter_out_text, own_out, missed_last, missed_last_text, role_change,
    role_change_text, start_share_10, role_in_question, team_rest, opp_rest, team_back_to_back,
    rest_disadvantage, rest_text.
    Games on or after as_of in `hist` are dropped first (a defence; callers pass a cut table)."""
    hist = forecast.played_before(hist, as_of)
    rows = rows.reset_index(drop=True)
    outs = starters_out(hist, sorted(set(rows.team)))
    flag = np.zeros(len(rows), bool)
    text = [""] * len(rows)
    own = np.zeros(len(rows), bool)
    missed = np.full(len(rows), np.nan)
    own_text = [""] * len(rows)
    for i, (team, pid) in enumerate(zip(rows.team, rows.espn_player_id, strict=True)):
        me = [o for o in outs.get(team, []) if o["pid"] == pid]
        if me:  # the absent starter's own row: say that the sheet guesses he is out
            own[i], missed[i] = True, me[0]["streak"]
            own_text[i] = (
                f"missed the last {me[0]['streak']} team game{'s' if me[0]['streak'] > 1 else ''}"
                f" (started {me[0]['starts']} of {STARTER_WINDOW} before); starters out this long"
                f" played the next game {return_rate(me[0]['streak'])}% of the time; this forecast"
                " assumes nothing about his return, it is built from his usual games"
            )
        mates = [o for o in outs.get(team, []) if o["pid"] != pid]
        if mates:
            flag[i] = True
            text[i] = "; ".join(
                f"{o['name']} (started {o['starts']} of {STARTER_WINDOW} before; missed the last"
                f" {o['streak']} team game{'s' if o['streak'] > 1 else ''})"
                for o in mates
            )
    roles = player_roles(hist, rows.espn_player_id)
    out = rows[["espn_player_id"]].merge(roles, on="espn_player_id", how="left")
    out["role_change"] = out.role_change.fillna(False).astype(bool)
    out["role_change_text"] = out.role_change_text.fillna("")
    share = out.start_share_10
    # Only the share arm of the role change: the minutes-only arm fires on players whose start
    # share is exactly 0 or 1, where "if he starts / sits" is not a what-if.
    out["role_change_share"] = out.role_change_share.fillna(False).astype(bool)
    out["role_in_question"] = (
        ((share >= QUESTION_LOW) & (share <= QUESTION_HIGH)) | out.role_change_share
    ) & ~share.isin([0.0, 1.0])
    out = out.drop(columns="role_change_share")
    out.insert(1, "starter_out", flag)
    out.insert(2, "starter_out_text", text)
    out.insert(3, "own_out", own)
    out.insert(4, "missed_last", missed)
    out.insert(5, "missed_last_text", own_text)
    out = pd.concat([out, rest_flag(rows)], axis=1)
    return out.drop(columns="espn_player_id")


# --------------------------------------------------------------------------- the parts


def wide_by_series(fc: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """The forecast's long table as one row per upcoming row: <series>_<method>_<level>."""
    method = {"simB": "simB", "cur": "cur"}
    parts = []
    for series in SERIES:
        one = fc[fc.series == series].set_index(["espn_game_id", "espn_player_id"])
        cols = {}
        for m, mname in method.items():
            for lv in forecast.LEVEL_NAMES:
                cols[f"{m}_{lv}"] = f"{skey(series)}_{mname}_{lv}"
        one = one[list(cols)].rename(columns=cols)
        one[f"{skey(series)}_mean"] = (
            fc[fc.series == series].set_index(["espn_game_id", "espn_player_id"]).pred_mean
        )
        parts.append(one)
    both = pd.concat(parts, axis=1).reset_index()
    return rows[["espn_game_id", "espn_player_id"]].merge(
        both, on=["espn_game_id", "espn_player_id"], how="left"
    )


def curve_text(chances: np.ndarray) -> list[str]:
    """Rows of (n, K) chances of 1.., K or more as the text form of a curve_ column."""
    out = []
    for row in np.round(np.asarray(chances, float) * 1000).astype(int):
        keep = len(row) - int(np.argmax(row[::-1] > 0)) if (row > 0).any() else 0
        out.append(",".join(str(v) for v in row[:keep]))
    return out


def curve_chance(text, line: float) -> float | None:
    """Chance of more than `line` (24.5 -> 25 or more; 25 -> 26 or more) from a curve_ column's
    text. None when there is no curve (an old forecast file, a blank cell)."""
    if not isinstance(text, str):
        return None
    need = int(np.floor(line)) + 1
    if need < 1:
        return 1.0
    vals = text.split(",") if text else []
    return int(vals[need - 1]) / 1000 if need <= len(vals) else 0.0


def chance_columns(
    params, preds: pd.DataFrame, n_draws: int, version: str = "B", curves: bool = False
) -> pd.DataFrame:
    """chance_<stat>_<k>plus columns and chance_double_double / chance_triple_double; with
    curves=True also the curve_<key> columns (CURVE_TOP), from the same draws."""
    rate = preds[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    ladders = LADDERS
    if curves:
        ladders = {
            s: sorted(set(LADDERS.get(s, [])) | set(range(1, top + 1)))
            for s, top in CURVE_TOP.items()
        }
    got = likelihoods.ladder_chances(
        params, preds.pred_minutes.to_numpy(float), rate, ladders, n_draws, version
    )
    out = pd.DataFrame(index=range(len(preds)))
    for stat, k in CHANCES:
        out[f"chance_{stat}_{k}plus"] = got[(stat, k)]
    for ev in EVENT_NAMES:
        out[f"chance_{ev}"] = got[(ev, 1)]
    if curves:
        for s, top in CURVE_TOP.items():
            block = np.column_stack([got[(s, k)] for k in range(1, top + 1)])
            out[f"curve_{skey(s)}"] = curve_text(block)
    return out


def reason_columns(rows: pd.DataFrame, groups: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """why_<stat> (the REASON_TOP largest features, plain words, signed) and groups_<stat>
    (the two largest groups) per row of `rows`."""
    key = ["espn_game_id", "espn_player_id"]
    out = rows[key].copy()
    for stat in TARGETS:
        f = feats[feats.stat == stat].copy()
        f["a"] = f.contribution.abs()
        f = f.sort_values([*key, "a"], ascending=[True, True, False], kind="stable")
        f = f.groupby(key, sort=False).head(REASON_TOP)
        lines = {}
        for k, g in f.groupby(key, sort=False):
            parts = []
            for r in g.itertuples():
                val = "" if pd.isna(r.value) else f" = {r.value:.1f}"
                parts.append(f"{r.contribution:+.2f} {UNIT[stat]}: {r.meaning}{val} [{r.group}]")
            lines[k] = " | ".join(parts)
        out[f"why_{stat}"] = [
            lines.get((g, p), "") for g, p in zip(out[key[0]], out[key[1]], strict=True)
        ]
        gr = groups[groups.stat == stat].copy()
        gr["a"] = gr.contribution.abs()
        gr = gr.sort_values([*key, "a"], ascending=[True, True, False], kind="stable")
        gr = gr.groupby(key, sort=False).head(2)
        glines = {
            k: ", ".join(f"{r.group} {r.contribution:+.2f}" for r in g.itertuples())
            for k, g in gr.groupby(key, sort=False)
        }
        out[f"groups_{stat}"] = [
            glines.get((g, p), "") for g, p in zip(out[key[0]], out[key[1]], strict=True)
        ]
        one = groups[groups.stat == stat].drop_duplicates(key).set_index(key)
        for name, col in (("prediction", "explained"), ("baseline", "baseline")):
            if name in one:
                vals = one[name].reindex(pd.MultiIndex.from_frame(out[key])).to_numpy(float)
            else:
                vals = np.full(len(out), np.nan)
            out[f"{col}_{stat}"] = vals
    return out


@dataclass
class RoleInputs:
    """What the role scenarios need, all from before the as-of day."""

    params: simulate.Params
    plain_minutes: np.ndarray
    pred_minutes: np.ndarray
    rate36: np.ndarray
    hist: scenarios.RoleHistory
    relation: scenarios.Relation


def scenario_columns(
    rows: pd.DataFrame, pick: np.ndarray, inp: RoleInputs, as_of: date, n_draws: int
) -> pd.DataFrame:
    """if_starts_<series>_<level> and if_sits_<series>_<level> for the rows at positions
    `pick`; every other row is blank. Starts use the default minutes rule, sits the relation
    only (scenarios.resolve_rule)."""
    rows = rows.reset_index(drop=True)
    cols = {}
    for tag in ("starts", "sits"):
        for series in SCENARIO_SERIES:
            for lv in LEVEL_KEEP:
                cols[f"if_{tag}_{skey(series)}_{lv}"] = np.full(len(rows), np.nan)
    if len(pick):
        for tag, started in (("starts", True), ("sits", False)):
            kw = scenarios.MINUTES_RULES[scenarios.resolve_rule(None, started)]
            draws = np.array(
                [
                    scenarios.role_minutes(
                        inp.hist,
                        inp.relation,
                        rows.espn_player_id.iloc[i],
                        rows.espn_game_id.iloc[i],
                        as_of,
                        started,
                        float(inp.pred_minutes[i]),
                        n_draws,
                        **kw,
                    )[0]
                    for i in pick
                ]
            )
            res = scenarios.scenario_run(
                inp.params,
                inp.plain_minutes,
                inp.pred_minutes,
                inp.rate36,
                n_draws,
                pick,
                minutes=draws,
            )
            for series in SCENARIO_SERIES:
                for lv, j in LEVEL_KEEP.items():
                    cols[f"if_{tag}_{skey(series)}_{lv}"][pick] = res.q[series][pick, j]
    return pd.DataFrame(cols)


def assemble(
    rows: pd.DataFrame,
    fc: pd.DataFrame,
    chances: pd.DataFrame,
    why: pd.DataFrame,
    scen: pd.DataFrame,
    flags: pd.DataFrame,
) -> pd.DataFrame:
    """The sheet: one row per upcoming row, in the order of `rows` sorted by tip-off, team,
    player. chances, scen and flags are aligned with `rows` by position; why by game and player."""
    rows = rows.reset_index(drop=True)
    tip = pd.to_datetime(rows.tip_utc, utc=True).dt.tz_convert(LOCAL_TZ)
    base = pd.DataFrame(
        {
            "player_name": rows.player_name,
            "team": rows.team,
            "opponent": rows.opponent,
            "venue": np.where(rows.home.astype(float) >= 0.5, "home", "away"),
            "game_date": rows.game_date.astype(str),
            "tip_et": tip.dt.strftime("%a %Y-%m-%d %H:%M"),
            "days_ahead": rows.days_ahead.astype(int),
            "espn_game_id": rows.espn_game_id,
            "espn_player_id": rows.espn_player_id,
        }
    )
    ranges = wide_by_series(fc, rows)
    sheet = pd.concat(
        [
            base,
            ranges.drop(columns=["espn_game_id", "espn_player_id"]),
            chances.reset_index(drop=True),
        ],
        axis=1,
    )
    sheet = sheet.merge(why, on=["espn_game_id", "espn_player_id"], how="left")
    sheet = pd.concat([sheet, flags.reset_index(drop=True), scen.reset_index(drop=True)], axis=1)
    sheet["_tip"] = pd.to_datetime(rows.tip_utc, utc=True).to_numpy()
    sheet = sheet.sort_values(["_tip", "team", "player_name"], kind="stable").drop(columns="_tip")
    return sheet.reset_index(drop=True)


# --------------------------------------------------------------------------- the html


@dataclass
class Col:
    key: str
    label: str
    group: str
    kind: str  # str, int, num, pct, bool
    desc: str
    visible: bool = True


GROUPS = {
    "who": ("Player and game", True),
    "mid": ("Middle and 10%-90% range, simulation B", True),
    "iqr": ("25%-75% range, simulation B", False),
    "curmid": ("Middle estimate, current method", True),
    "currng": ("Ranges, current method", False),
    "mean": ("Expected value (mean of the model)", False),
    "chance": ("Chances", True),
    "flags": ("Flags", True),
    "why": ("Reasons for minutes and points", True),
    "whyother": ("Reasons for rebounds, assists, threes", False),
    "explained": ("Explained model: its prediction and its baseline", False),
    "scen": ("Role scenarios (if he starts / if he sits)", False),
}


def columns() -> list[Col]:
    cols = [
        Col("player_name", "Player", "who", "str", "Full name."),
        Col(
            "team",
            "Team",
            "who",
            "str",
            "His team (from box scores; a recent trade can be missing).",
        ),
        Col("opponent", "Opp", "who", "str", "The opponent."),
        Col("venue", "H/A", "who", "str", "Home or away for his team."),
        Col("game_date", "Date", "who", "str", "Game day, Eastern time."),
        Col("tip_et", "Tip-off (ET)", "who", "str", "Scheduled tip-off, Eastern time."),
        Col(
            "days_ahead",
            "Days",
            "who",
            "int",
            "Days between the as-of day and the game day. Features are frozen at the as-of day.",
        ),
    ]
    for series in SERIES:
        k = skey(series)
        unit = "minutes" if series == "minutes" else series
        for lv, pct in (("q50", "middle"), ("q10", "10%"), ("q90", "90%")):
            cols.append(
                Col(
                    f"{k}_simB_{lv}",
                    f"{series} {pct}",
                    "mid",
                    "int",
                    f"{unit}: {'middle estimate' if lv == 'q50' else pct + ' point'},"
                    " simulation version B (whole number: the smallest k whose chance of"
                    " k or fewer reaches the level).",
                )
            )
        for lv, pct in (("q25", "25%"), ("q75", "75%")):
            cols.append(
                Col(
                    f"{k}_simB_{lv}",
                    f"{series} {pct}",
                    "iqr",
                    "int",
                    f"{unit}: {pct} point, simulation version B.",
                    False,
                )
            )
        cols.append(
            Col(
                f"{k}_cur_q50",
                f"{series} middle (cur)",
                "curmid",
                "int",
                f"{unit}: middle estimate by the current method (a count or skew shape"
                " fitted on a calibration season; minutes: similar predictions).",
            )
        )
        for lv, pct in (("q10", "10%"), ("q25", "25%"), ("q75", "75%"), ("q90", "90%")):
            cols.append(
                Col(
                    f"{k}_cur_{lv}",
                    f"{series} {pct} (cur)",
                    "currng",
                    "int",
                    f"{unit}: {pct} point, current method.",
                    False,
                )
            )
        cols.append(
            Col(
                f"{k}_mean",
                f"{series} mean",
                "mean",
                "num",
                f"{unit}: the model's expected value (minutes; or rate x minutes / 36).",
                False,
            )
        )
    for stat, k in CHANCES:
        cols.append(
            Col(
                f"chance_{stat}_{k}plus",
                f"{k}+ {stat}",
                "chance",
                "pct",
                f"Chance of {k} or more {stat} in the game, simulation version B.",
            )
        )
    cols.append(
        Col(
            "chance_double_double",
            "Double-double",
            "chance",
            "pct",
            "Chance of 10 or more in at least two of points, rebounds, assists.",
        )
    )
    cols.append(
        Col(
            "chance_triple_double",
            "Triple-double",
            "chance",
            "pct",
            "Chance of 10 or more in all of points, rebounds, assists.",
            False,
        )
    )
    cols += [
        Col(
            "starter_out",
            "Starter out",
            "flags",
            "bool",
            "FLAG (a), a guess about the coming game: a teammate who started 7+ of the team's 10"
            " games before an absence has missed the team's last 1 to 20 games. The ahead model"
            " cannot know tonight's inactive list.",
        ),
        Col("starter_out_text", "Who is out", "flags", "str", "The teammates behind flag (a)."),
        Col(
            "own_out",
            "Himself likely out",
            "flags",
            "bool",
            "FLAG (a), his own row: he is the regular starter the sheet guesses is out (started"
            " 7+ of the team's 10 games before an absence, has missed the team's last 1 to 20"
            " games, latest game for this team). His forecast is built from his usual games and"
            " assumes he plays; read it as 'if he plays'. His teammates carry flag (a) above.",
        ),
        Col(
            "missed_last",
            "Team games missed in a row",
            "flags",
            "int",
            "For a player with 'Himself likely out': 1 to 20 team games missed in a row, up to the"
            " as-of day. Blank otherwise.",
        ),
        Col(
            "missed_last_text",
            "Himself out detail",
            "flags",
            "str",
            "Detail behind 'Himself likely out'.",
        ),
        Col(
            "role_change",
            "Role change",
            "flags",
            "bool",
            "FLAG (b): in his last 5 games played his share of starts differs by 0.4 or more from"
            " the 15 games before, or his average minutes differ by 8.0 or more.",
        ),
        Col(
            "role_change_text",
            "Role change detail",
            "flags",
            "str",
            "Direction and figures behind flag (b).",
        ),
        Col(
            "rest_disadvantage",
            "Rest disadvantage",
            "flags",
            "bool",
            "FLAG (c): by schedule his team has fewer rest days (whole days since its previous"
            " game, played or scheduled earlier this week) than the opponent.",
        ),
        Col(
            "rest_text",
            "Rest detail",
            "flags",
            "str",
            "Detail of flag (c); a back-to-back means the team played yesterday.",
        ),
        Col(
            "team_rest",
            "Team rest days",
            "flags",
            "int",
            "Whole days since his team's previous game (1 = played yesterday).",
            False,
        ),
        Col(
            "opp_rest",
            "Opp rest days",
            "flags",
            "int",
            "Whole days since the opponent's previous game.",
            False,
        ),
        Col(
            "start_share_10",
            "Start share, last 10",
            "flags",
            "pct",
            "Share of his last 10 games played that he started.",
        ),
        Col(
            "role_in_question",
            "Role in question",
            "flags",
            "bool",
            "Start share of the last 10 games is between 20% and 80% (5+ games), or flag (b) is"
            " on through its start-share part (not through minutes alone). These rows carry the"
            " scenario columns.",
        ),
    ]
    for stat in TARGETS:
        g = "why" if stat in ("minutes", "pts") else "whyother"
        cols.append(
            Col(
                f"why_{stat}",
                f"Why: {stat}",
                g,
                "str",
                f"The {REASON_TOP} largest features behind the explained model's"
                f" {stat} prediction, against his own previous 20 games: signed amount in"
                f" {UNIT[stat]}, what the feature is, its value, [its group]. The"
                " explained model is the one-step boosted model, not the minutes x rate"
                " forecast, so these explain a nearby number, not the middle estimate. The"
                f" amounts are added to the baseline_{stat} column to reach explained_{stat}"
                " (both hidden columns).",
                g == "why",
            )
        )
        cols.append(
            Col(
                f"groups_{stat}",
                f"Groups: {stat}",
                g,
                "str",
                f"The two largest feature groups for {stat} (same model, same baseline).",
                g == "why",
            )
        )
        for name, what in (
            ("explained", "the explained one-step model's prediction"),
            (
                "baseline",
                "its baseline: what that model gives for a typical game of his (his"
                " previous 20 games, geometric mean of the model's output over them)",
            ),
        ):
            cols.append(
                Col(
                    f"{name}_{stat}",
                    f"{name.capitalize()}: {stat}",
                    "explained",
                    "num",
                    f"{stat}: {what}. The amounts in the Why column add up to explained minus"
                    " baseline. Neither is the middle estimate or the mean above (the forecast"
                    " is minutes x rate); the average absolute gap between the explained"
                    " prediction and the forecast mean is printed in the run and kept in"
                    " weeksheet_info.json.",
                    False,
                )
            )
    for tag, phrase in (("starts", "he starts"), ("sits", "he comes off the bench")):
        for series in SCENARIO_SERIES:
            for lv, name in (("q50", "middle"), ("q10", "10%"), ("q90", "90%")):
                cols.append(
                    Col(
                        f"if_{tag}_{skey(series)}_{lv}",
                        f"if {tag}: {series} {name}",
                        "scen",
                        "int",
                        f"{series} {name} if {phrase}; blank unless the role is in"
                        " question. Minutes are drawn from his own games in that role"
                        " (starts, 5+ games in 365 days) or a fitted relation (sits,"
                        " 2024-25 decision), then the simulation.",
                        False,
                    )
                )
    return cols


LEGEND_NOTES = [
    "A unit is one player in one scheduled game. All counts and minutes are for that game.",
    "Ranges are whole numbers, ends included. In the forecast check (two as-of days in 2024-25,"
    " a small sample, the current method) the result landed inside 10%-90% in 0.84 to 0.87 of"
    " player-games for points, 0.87 to 0.90 rebounds, 0.89 to 0.94 assists, 0.93 to 0.95"
    " threes and 0.80 to 0.86 minutes; inside 25%-75% in 0.56 to 0.63 for points, 0.57 to 0.66"
    " rebounds and 0.67 to 0.81 assists and threes. So the ranges for assists and threes run"
    " wider than their label. A full 2024-25 check has not been run.",
    "Simulation B: minutes first, then negative-binomial counts for each stat tied together by a"
    " copula (nbaprops.simulate). Current method: the older per-stat shape fitted on a"
    " calibration season. They agree on the middle to about 0.1 for single stats.",
    "The model is the AHEAD model: it sees games through the day before the as-of day and the"
    " schedule, not tonight's inactive list, not the betting line.",
    "Chances come from the same simulation draws as version B.",
]


def render_html(sheet: pd.DataFrame, info: dict) -> str:
    """A self-contained page: sortable, filterable, with every column and flag defined."""
    cols = [c for c in columns() if c.key in sheet]
    data = sheet[[c.key for c in cols]].astype(object)
    data = data.where(data.notna(), None)
    recs = []
    for row in data.itertuples(index=False):
        out = []
        for c, v in zip(cols, row, strict=True):
            if v is None:
                out.append(None)
            elif c.kind in ("int",):
                out.append(int(v))
            elif c.kind in ("num", "pct"):
                out.append(round(float(v), 4))
            elif c.kind == "bool":
                out.append(1 if bool(v) else 0)
            else:
                out.append(str(v))
        recs.append(out)
    spec = [
        {"k": c.key, "l": c.label, "g": c.group, "t": c.kind, "v": c.visible, "d": c.desc}
        for c in cols
    ]
    groups = {k: {"label": lab, "on": on} for k, (lab, on) in GROUPS.items()}
    payload = json.dumps(
        {"cols": spec, "rows": recs, "groups": groups},
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    payload = payload.replace("</", "<\\/")
    head = htmllib.escape(
        f"Week-ahead sheet, as of {info['as_of']}: {info['rows']:,} player-games, "
        f"{info['days']} days, built {info['built_utc']}"
    )
    notes = "".join(f"<li>{htmllib.escape(n)}</li>" for n in LEGEND_NOTES)
    flags = (
        "<li><b>Starter out (a)</b>: a teammate who started at least 7 of the team's 10 games"
        " before an absence has missed the team's most recent 1 to 20 games and his latest game"
        " was for this team. A guess about the coming game from history; the ahead model cannot"
        " see tonight's inactive list.</li>"
        "<li><b>Role change (b)</b>: his last 5 games played against the 15 before them (8+):"
        " share of games started differs by 0.4 or more, or average minutes differ by 8.0 or"
        " more.</li>"
        "<li><b>Rest disadvantage (c)</b>: by schedule his team's rest days are fewer than the"
        " opponent's, in whole days since the previous game (played or scheduled earlier in the"
        " week). 1 day = back-to-back.</li>"
        "<li><b>Himself likely out (a)</b>: the same rule applied to the player's own row. The"
        " sheet guesses he is out; his forecast is built from his usual games and assumes he"
        " plays, so read it as 'if he plays'. Filter on it before sorting by points.</li>"
        "<li><b>Edge cases of (a)</b>: (1) a starter traded away who has not yet played for"
        " his new team still counts as out for his old team, because his latest game is for it;"
        " (2) the 10-game window is the team's last games of any season, so early in a season"
        " it reaches into the last one and the playoffs; (3) any game without a row counts as"
        " missed, including a coach's decision or a rest day.</li>"
        "<li><b>Role in question</b>: start share in the last 10 games played between 20% and"
        " 80%, or flag (b) through its start-share part. These rows get the scenario"
        " columns.</li>"
    )
    return (
        PAGE.replace("@@HEAD@@", head)
        .replace("@@NOTES@@", notes)
        .replace("@@FLAGS@@", flags)
        .replace("@@DATA@@", payload)
    )


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Week-ahead sheet</title>
<style>
body{font:13px/1.35 Helvetica,Arial,sans-serif;margin:12px;color:#222}
h1{font-size:18px;margin:0 0 6px} h2{font-size:14px;margin:14px 0 4px}
#bar{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:8px 0}
#bar label{white-space:nowrap}
#wrap{overflow:auto;max-height:78vh;border:1px solid #bbb}
table{border-collapse:collapse} th,td{border-bottom:1px solid #e3e3e3;padding:2px 6px;
white-space:nowrap}
th{position:sticky;top:0;background:#f0f0f0;cursor:pointer;z-index:2;text-align:left}
td.n{text-align:right} td.s{max-width:420px;overflow:hidden;text-overflow:ellipsis}
tr:hover td{background:#fffbe0}
td.b1{background:#ffe4b5;text-align:center}
#defs td,#defs th{white-space:normal;vertical-align:top;position:static}
small{color:#555}
</style></head><body>
<h1>Week-ahead sheet</h1>
<div><small>@@HEAD@@</small></div>
<ul>@@NOTES@@</ul>
<h2>Flags</h2><ul>@@FLAGS@@</ul>
<div id="bar">
 <label>Search <input id="q" size="18" placeholder="player, team, opponent"></label>
 <label>Team <select id="team"><option value="">all</option></select></label>
 <label>Days ahead up to <select id="days"></select></label>
 <label>Median minutes at least <input id="minq" size="3" value="0"></label>
 <label><input type="checkbox" id="f_starter_out"> starter out</label>
 <label><input type="checkbox" id="f_own_out"> himself likely out</label>
 <label><input type="checkbox" id="f_role_change"> role change</label>
 <label><input type="checkbox" id="f_rest_disadvantage"> rest disadvantage</label>
 <label><input type="checkbox" id="f_role_in_question"> role in question</label>
 <span id="count"></span>
</div>
<div id="groups"></div>
<div id="wrap"><table id="t"><thead></thead><tbody></tbody></table></div>
<h2>Columns</h2>
<table id="defs"><thead><tr><th>Column</th><th>Group</th><th>Definition</th></tr>
</thead><tbody></tbody></table>
<script>
var D=@@DATA@@;
var cols=D.cols, rows=D.rows, sortK=-1, sortDir=1, gOn={}, idx={};
for (var g in D.groups) { gOn[g] = D.groups[g].on; }
cols.forEach(function (c, i) { idx[c.k] = i; });
var FLAGS = ["starter_out", "own_out", "role_change", "rest_disadvantage", "role_in_question"];
function esc(x) {
  return String(x).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
function fmt(c, v) {
  if (v === null || v === undefined) { return ""; }
  if (c.t === "pct") { return Math.round(v * 100) + "%"; }
  if (c.t === "num") { return v.toFixed(1); }
  if (c.t === "bool") { return v ? "yes" : ""; }
  return String(v);
}
function visible() { return cols.map(function (c) { return gOn[c.g]; }); }
function build() {
  var vis = visible(), h = "<tr>";
  cols.forEach(function (c, i) {
    if (!vis[i]) { return; }
    var mark = (sortK === i) ? (sortDir > 0 ? " ^" : " v") : "";
    h += "<th data-i=\\"" + i + "\\" title=\\"" + esc(c.d) + "\\">" + esc(c.l) + mark + "</th>";
  });
  document.querySelector("#t thead").innerHTML = h + "</tr>";
  document.querySelectorAll("#t th").forEach(function (th) {
    th.onclick = function () {
      var i = +th.dataset.i;
      if (sortK === i) { sortDir = -sortDir; }
      else { sortK = i; sortDir = (cols[i].t === "str") ? 1 : -1; }
      build(); draw();
    };
  });
}
function pass(r) {
  var q = document.getElementById("q").value.toLowerCase();
  if (q) {
    var s = (r[idx.player_name] + " " + r[idx.team] + " " + r[idx.opponent]).toLowerCase();
    if (s.indexOf(q) < 0) { return false; }
  }
  var t = document.getElementById("team").value;
  if (t && r[idx.team] !== t && r[idx.opponent] !== t) { return false; }
  if (r[idx.days_ahead] > +document.getElementById("days").value) { return false; }
  var m = +document.getElementById("minq").value || 0;
  if ((r[idx.minutes_simB_q50] || 0) < m) { return false; }
  for (var i = 0; i < FLAGS.length; i++) {
    if (document.getElementById("f_" + FLAGS[i]).checked && !r[idx[FLAGS[i]]]) { return false; }
  }
  return true;
}
function draw() {
  var vis = visible(), use = rows.filter(pass);
  if (sortK >= 0) {
    var k = sortK, s = sortDir;
    use.sort(function (a, b) {
      var x = a[k], y = b[k];
      if (x === null) { return 1; }
      if (y === null) { return -1; }
      if (typeof x === "string") { return s * x.localeCompare(y); }
      return s * (x - y);
    });
  }
  var out = [];
  for (var r = 0; r < use.length; r++) {
    var row = use[r], h = "<tr>";
    for (var i = 0; i < cols.length; i++) {
      if (!vis[i]) { continue; }
      var c = cols[i], cls = (c.t === "str") ? "s" : "n";
      if (c.t === "bool" && row[i]) { cls = "b1"; }
      var tip = (c.t === "str" && row[i]) ? " title=\\"" + esc(row[i]) + "\\"" : "";
      h += "<td class=\\"" + cls + "\\"" + tip + ">" + esc(fmt(c, row[i])) + "</td>";
    }
    out.push(h + "</tr>");
  }
  document.querySelector("#t tbody").innerHTML = out.join("");
  document.getElementById("count").textContent =
    use.length + " of " + rows.length + " player-games";
}
function init() {
  var teams = {};
  rows.forEach(function (r) { teams[r[idx.team]] = 1; });
  var sel = document.getElementById("team");
  Object.keys(teams).sort().forEach(function (t) {
    var o = document.createElement("option");
    o.value = t; o.textContent = t; sel.appendChild(o);
  });
  var mx = 0;
  rows.forEach(function (r) { if (r[idx.days_ahead] > mx) { mx = r[idx.days_ahead]; } });
  var ds = document.getElementById("days");
  for (var i = 0; i <= mx; i++) {
    var o = document.createElement("option");
    o.value = i; o.textContent = i; ds.appendChild(o);
  }
  ds.value = mx;
  var gh = "<b>Show columns:</b> ";
  for (var g in D.groups) {
    if (g === "who") { continue; }
    gh += "<label><input type=\\"checkbox\\" data-g=\\"" + g + "\\"" + (gOn[g] ? " checked" : "");
    gh += "> " + esc(D.groups[g].label) + "</label> ";
  }
  document.getElementById("groups").innerHTML = gh;
  document.querySelectorAll("#groups input").forEach(function (e) {
    e.onchange = function () { gOn[e.dataset.g] = e.checked; build(); draw(); };
  });
  var ids = ["q", "team", "days", "minq"].concat(FLAGS.map(function (f) { return "f_" + f; }));
  ids.forEach(function (id) {
    var el = document.getElementById(id);
    el.oninput = draw; el.onchange = draw;
  });
  var dh = "";
  cols.forEach(function (c) {
    dh += "<tr><td>" + esc(c.l) + "</td><td>" + esc(D.groups[c.g].label) + "</td><td>"
      + esc(c.d) + "</td></tr>";
  });
  document.querySelector("#defs tbody").innerHTML = dh;
  build(); draw();
}
init();
</script></body></html>
"""


# --------------------------------------------------------------------------- the run


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.weeksheet", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--as-of", type=date.fromisoformat, default=None)
    p.add_argument("--days", type=int, default=7)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="write the parquet and the html here (default: tidy dir and eda/figures)",
    )
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=4, help="processes for the reasons split")
    p.add_argument("--tuned", type=Path)
    p.add_argument(
        "--allow-after-2025",
        action="store_true",
        help="lift the stop on test seasons (only on the go-ahead)",
    )
    return p.parse_args(argv)


class Stopped(Exception):
    """build_sheet refused to run (a closed test season); the message says why."""


@dataclass
class Built:
    """What build_sheet made: the sheet, its info, and the parts a caller may reuse.

    rows: the upcoming rows (upcoming.build), schedule: the scheduled games used, preds: the
    ahead model's point predictions (forecast.make_forecast), params: the simulation's
    parameters, fc: the long forecast table, finfo: make_forecast's info, tuned: whether tuned
    settings were in use, walk_name: the walk-forward file the ranges came from, train_span:
    first and last Eastern game day and seasons of the rows the ahead model was fitted on."""

    sheet: pd.DataFrame
    info: dict
    rows: pd.DataFrame
    schedule: pd.DataFrame
    preds: pd.DataFrame
    params: simulate.Params
    fc: pd.DataFrame
    finfo: dict
    tuned: bool
    walk_name: str
    train_span: dict


def build_sheet(
    tidy: Path,
    as_of: date,
    days: int = 7,
    draws: int = 2000,
    jobs: int = 4,
    tuned_arg: Path | None = None,
    allow_after_2025: bool = False,
    with_reasons: bool = True,
    lap=None,
    curves: bool = False,
) -> Built | None:
    """Steps 2 to 6 of the week-ahead track in one process (what main runs), returned instead
    of written. None when there is no scheduled game in the window. Raises Stopped for a
    closed test season (as-of after LAST_DAY_2025 or a schedule after VALIDATION) unless
    allow_after_2025. with_reasons=False skips the explained models (nbaprops.reasons): the
    why_, groups_, explained_ and baseline_ columns are then not on the sheet. lap(name) is
    called after each step (default: print the seconds since the start)."""
    t0 = time.time()
    marks: dict[str, float] = {}

    def mark(name: str) -> None:
        marks[name] = round(time.time() - t0, 1)
        if lap is None:
            print(f"[{marks[name]:8.1f}s] {name}", flush=True)
        else:
            lap(name)

    if as_of > forecast.LAST_DAY_2025 and not allow_after_2025:
        raise Stopped(
            f"STOP: as-of {as_of} is after the last day of season {VALIDATION}"
            f" ({forecast.LAST_DAY_2025}); test seasons are closed. Pass --allow-after-2025 when"
            " the go-ahead is given."
        )

    tuned_path = forecast.choose_tuned(tidy, tuned_arg)
    if tuned_path is None:
        print(f"settings: fixed (no --tuned and no {tidy / forecast.TUNED_DEFAULT})")
    else:
        statmodel.load_tuned(tuned_path)
        print(f"settings: tuned, from {tuned_path}: {sorted(statmodel.TUNED)}")
    tuned = tuned_path is not None

    rows, _left, schedule = upcoming.build(tidy, as_of, days)
    if rows.empty:
        print(f"as of {as_of}: no scheduled games in the {days} days; nothing written")
        return None
    if rows.season.max() > VALIDATION and not allow_after_2025:
        raise Stopped(f"STOP: the schedule is in season {rows.season.max()}, after {VALIDATION}.")
    rows = rows.reset_index(drop=True)
    mark(f"upcoming: {len(rows):,} rows")

    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    kept = statmodel.load_kept(tidy, dictionary, ahead=True)
    lists, note = reasons.feature_lists(tidy, dictionary, True)
    print(note)
    need = sorted(
        {c for name in ["minutes", *forecast.RATE_MODELS] for c in kept[name]}
        | {c for s in TARGETS for c in lists[statmodel.model_name(s)]}
    )
    cut = pd.Timestamp(as_of + timedelta(days=1), tz="UTC")
    filters = [("tip_utc", "<", cut)]
    if not allow_after_2025:
        filters.append(("season", "<=", VALIDATION))
    ids = list(dict.fromkeys([*forecast.IDS, *reasons.KEYS, "player_key", "season", "starting"]))
    wide_rows = pd.read_parquet(
        tidy / "features_wide.parquet", columns=[*ids, *TARGETS, *need], filters=filters
    )
    walk_name = forecast.choose_walk_name(tidy, tuned)
    walk = pd.read_parquet(tidy / walk_name, filters=[("season", "<=", VALIDATION)])
    if not allow_after_2025:
        walk = walk[walk.season <= VALIDATION]
    mark(f"read features_wide ({len(wide_rows):,} rows to {as_of}) and {walk_name}")

    # steps 3: the ahead models are fitted here, once
    fc, preds, finfo = forecast.make_forecast(wide_rows, rows, walk, kept, as_of, draws, tuned)
    mark(f"forecast: fitted on {finfo['train_rows']:,} player-games (ahead model, once)")
    gap = (as_of - date.fromisoformat(finfo["train_last_game_day"])).days
    if gap > 2:
        print("WARNING: the training rows are more than 2 days old; rebuild features_wide first")
    train = forecast.training_frame(wide_rows, as_of)
    train_days = forecast.eastern_date(train.tip_utc).dt.date
    train_span = {
        "first_game_day": str(train_days.min()),
        "last_game_day": str(train_days.max()),
        "seasons": sorted(int(s) for s in train.season.unique()),
        "rows_by_season": {
            str(int(k)): int(v) for k, v in train.season.value_counts().sort_index().items()
        },
    }
    del train, train_days

    # step 4 and 5 reuse the predictions; the simulation's parameters are refitted (seconds)
    season = int(rows.season.min())
    oos = forecast.oos_rows(walk, as_of, season)
    params = simulate.fit_params(oos.assign(fold="walk"))
    # curves=True (the daily forecast for the page) adds the curve_ columns; the weekly sheet
    # leaves them out
    chances = (
        chance_columns(params, preds, draws, curves=True)
        if curves
        else chance_columns(params, preds, draws)
    )
    mark("likelihoods")

    hist = history_table(wide_rows, as_of)
    flags = compute_flags(hist, rows, as_of)
    mark(
        f"flags: starter out {int(flags.starter_out.sum())}, role change"
        f" {int(flags.role_change.sum())}, rest disadvantage {int(flags.rest_disadvantage.sum())},"
        f" role in question {int(flags.role_in_question.sum())} of {len(rows):,}"
    )

    pm = preds.pred_minutes.to_numpy(float)
    rate = preds[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
    _, plain_minutes = scenarios.plain_run(params, pm, rate, draws)
    flagged = oos.merge(
        wide_rows[["espn_game_id", "espn_player_id", "starting"]],
        on=["espn_game_id", "espn_player_id"],
        how="left",
    ).dropna(subset=["starting"])
    relation = scenarios.fit_relation(
        flagged.pred_minutes.to_numpy(float),
        flagged.minutes.to_numpy(float),
        flagged.starting.to_numpy(float) >= 0.5,
    )
    inp = RoleInputs(
        params,
        plain_minutes,
        pm,
        rate,
        scenarios.RoleHistory(forecast.played_before(wide_rows, as_of)),
        relation,
    )
    pick = np.flatnonzero(flags.role_in_question.to_numpy())
    scen = scenario_columns(rows, pick, inp, as_of, draws)
    del inp, plain_minutes
    mark(f"role scenarios for {len(pick):,} rows")

    if with_reasons:
        # step 6: the explained models are fitted here (a different model from the forecast's)
        groups, feats = reasons.forecast_reasons(
            wide_rows, rows, as_of, lists, dictionary, None, REASON_TOP + 3, jobs
        )
        why = reason_columns(rows, groups, feats)
        gap_text = reasons.gap_summary(reasons.attach_forecast(groups, fc))
        print(gap_text)
        mark("reasons")
    else:
        why = rows[["espn_game_id", "espn_player_id"]].copy()
        gap_text = "reasons not run"
    del wide_rows

    sheet = assemble(rows, fc, chances, why, scen, flags)
    info = {
        "as_of": str(as_of),
        "days": days,
        "rows": len(sheet),
        "built_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "forecast": finfo,
        "explained_vs_forecast": gap_text,
        "seconds": marks,
        "rules": {
            "starter_out": [STARTER_STARTS, STARTER_WINDOW, MAX_ABSENCE],
            "role_change": [
                ROLE_RECENT,
                ROLE_BEFORE,
                ROLE_MIN_BEFORE,
                ROLE_SHARE_DIFF,
                ROLE_MINUTES_DIFF,
            ],
            "role_in_question": [QUESTION_LOW, QUESTION_HIGH, QUESTION_MIN_GAMES],
        },
    }
    return Built(
        sheet, info, rows, schedule, preds, params, fc, finfo, tuned, walk_name, train_span
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tidy = args.tidy_dir
    as_of = args.as_of or upcoming.parse_args([]).as_of
    t0 = time.time()
    try:
        built = build_sheet(
            tidy,
            as_of,
            args.days,
            args.draws,
            args.jobs,
            args.tuned,
            args.allow_after_2025,
        )
    except Stopped as e:
        print(e)
        return 2
    if built is None:
        return 0
    sheet, info = built.sheet, built.info
    pq_dir = args.out_dir or tidy
    html_dir = args.out_dir or Path("eda/figures")
    pq_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_parquet(pq_dir / OUT_NAME, index=False)
    (pq_dir / "weeksheet_info.json").write_text(json.dumps(info, indent=2))
    (html_dir / HTML_NAME).write_text(render_html(sheet, info), encoding="ascii")
    print(
        f"[{time.time() - t0:8.1f}s] wrote {pq_dir / OUT_NAME} ({len(sheet):,} rows) and"
        f" {html_dir / HTML_NAME}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
