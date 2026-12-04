"""Scenarios for the week-ahead forecast: "if he starts", "if he sits", "if a teammate is out".

    uv run --group model python -m nbaprops.scenarios --tidy-dir data/tidy_long
        --as-of DATE --player "NAME" (--starts | --sits | --teammate-out "NAME")
        [--days 7] [--inputs forecast_inputs.parquet] [--tuned PATH] [--draws 2000]
        [--minutes-rule RULE] [--allow-after-2025]     (rule default: own games for --starts,
                                                       "relation only" for --sits)
    uv run --group model python -m nbaprops.scenarios --tidy-dir data/tidy_long --check
        [roles|teammate|all]       (the 2024-25 check; see "The check")

Each scenario is printed (and written to <out-dir>/scenario_<as-of>_<player>_<scenario>.parquet)
beside the plain forecast of nbaprops.forecast: for minutes, pts, reb, ast, fg3m, pts+reb and
pts+reb+ast the middle (q50) and the 10%, 25%, 75% and 90% points, plain and scenario, and the
change in the middle. Plain forecast = the ahead model (no late groups, no betting line) and the
simulation, version B, as nbaprops.forecast makes it. Nothing after season 2025 is used for
fitting, scoring or printing (the history tables are loaded whole and cut to season <= 2025 in
memory, as upcoming.build does); an as-of date after 2025-06-30 stops the run unless
--allow-after-2025 is passed (test seasons are closed; the flag is for the go-ahead only, and then
the pair history, role history and walk-forward reads are not cut at 2025 either).
The plain columns use the same walk-forward file as the forecast: the file named in the
forecast_info.json beside --inputs, else forecast.choose_walk_name (tuned file when tuned
settings are in use and it exists). The settings (tuned or fixed) follow that info file too.

How the simulation takes a scenario. forecast.iter_draws / draws take the model's predicted
minutes and per-36 rates and a replaceable minutes input. Three decisions, each deliberate:

1. The minutes-to-rate link. simulate.draw multiplies a stat's mean by exp(beta x s), s = (drawn
   minutes - predicted minutes) / 10 clipped to +-2, and takes the spread tier (bench / rotation
   / starter) from the PREDICTED minutes. That link was fitted on within-game surprises (a short
   night is a cold night), not on role changes: if a bench player predicted at 15 minutes starts
   and plays 32, the link would raise his points rate by exp(0.112 x 1.7) = 21% and use the
   bench spread, as if 32 minutes were a lucky night. A role change is an expected shift, so for
   a role scenario the predicted minutes handed to the simulation are the MEAN of the scenario's
   own minutes draws: the link is then centred on the scenario (it still acts on the draw-to-draw
   spread inside the scenario, which is the within-game surprise it was fitted on) and the
   spread tier moves with the role. link="predicted" (the link measured against the
   unchanged ahead-model prediction) is run beside it in the check; the check below says which
   did better.
2. A set of minutes draws (n, N) per row is used instead of one number, so the scenario range
   is honest; with an (n, N) array forecast.iter_draws ignores n_draws, so here the array's
   width must equal n_draws and the wrapper raises otherwise.
3. Random numbers depend on a row's position in the call (forecast.iter_draws seeds a chunk by
   its first row). The plain run and the scenario run are made on the same rows in the same
   order; every row a scenario does not name is passed the plain run's own minutes draws and
   the plain prediction, so its draws are identical to the plain forecast's (a test checks
   it). The CLI therefore runs all the forecast's rows, not just the named player's.

Scenario minutes ("if he starts" / "if he sits"). A chosen input, taken from the player's own
history before the as-of day (Eastern date): his minutes in the last MAX_OWN_GAMES (20) games
he started (starts) or came off the bench (sits) within the last 365 days (the default rule;
the older rule, games of any age, is --minutes-rule "own games of any age (old default)").
With at least MIN_OWN_GAMES (5) such games the draws are a resample of them plus normal noise
with Silverman's bandwidth, 1.06 x sd x n^-0.2 (sd 0 -> 1 minute), rounded and clipped to 0..48
(own-history draws; 0..60 for the relation draws). The 365-day window and the 48 cap were
chosen after the 2024-25 check, on those same validation rows, on a review's finding that
a player's old games and the kernel noise gave 'if he starts' ranges up to 47+ minutes. The
notes line of a run names the dates of the own games used. With fewer than 5 such games the draws
come from a fitted relation between the ahead model's predicted minutes and actual minutes for
starters and for bench players separately: on walk-forward rows (the fold the ranges are
fitted on: games before the as-of day, seasons before the as-of season), equal-count bins of
predicted minutes (RELATION_BINS = 8 per role), and in each bin the quantiles of (actual -
predicted); a draw adds a random one to the player's predicted minutes. Draws are seeded by the
player and game ids (seed 42), so a rerun repeats and one row does not depend on the others.

Scenario "a named teammate is out". The scenario model is the ahead model's lists plus the
teammates-out group (nbaprops.pairs, 58 features), restricted for each of the five models
(minutes and the four per-36 rates) to the group features on that model's TIP-OFF kept list
(kept_features_<model>.txt); fitted, with the same settings as the plain model, on every
player-game before the as-of day, with the group's features as wide built them (who was
actually out). The group is the only late group it adds: the availability group (how many
minutes and points are out tonight, `starting`) and the game market are NOT given, so the
scenario carries what the pair histories say and not the total missing. The inputs for a
scenario row are recomputed with pairs.features itself on the history table cut at the as-of
day, plus a placeholder row for the game (as nbaprops.upcoming does), with the expected
rotation of wide.expected_rotation (played in one of the team's last 5 games and averaged
10+ minutes over his last 10) set to "playing" for everyone except the named teammate; only
games before the as-of day feed it. If the named player is not in that expected rotation
(for example he has already missed the team's last five games, which the plain forecast's
history already contains) the scenario is "no change" and says so. The report has three
columns of numbers: plain (ahead model), the scenario model with nobody out ("model base"),
and the scenario model with the named teammate out; the effect of the absence is the last
minus the base, and the base minus plain is the model change alone. Quote "vs everyone playing"
(scenario minus base) as the average effect of the absence, which is what the check supports;
beside the published forecast quote the change against plain (change_q50, and the "vs the
forecast" columns of the most-moved table), because the base sits below plain and the first
overstates the move against it. For the other teammates of
a game the scenario changes both minutes (the model's new prediction, then the range around
it) and the per-36 rates.

The check (2024-25 validation season; parameters, ranges and models from the walk fold
and earlier seasons; everything scored is a player-game that was played). Roles: starts rows =
players who did start but started under half of their previous 10 games (start_share_10 < 0.5);
sits rows = did not start but started at least half of their previous 10. As-of = the game's
own Eastern day (history strictly before). Plain = the walk-forward ahead prediction with the
simulation (walkforward_ahead.parquet, fold "validation"); scenario = the role scenario above;
scored by average miss of the middle estimate and the share of results inside 10%-90%
(ends included), for minutes, pts and pts+reb+ast. Teammates: team-games of 2024-25 where a
regular starter was in fact out, by wide's own rule (an expected-rotation player, started at
least half of his last 10, not available tonight; the highest-scoring one if several); the
scenario names that one player; rows are his teammates who played. Models are fitted on
seasons through 2024 (the 2024-25 season is not in any fit). Scored: predicted change in points
(scenario minus base, middle) against the realised gap (actual minus plain middle) on the same
rows, and the miss and 10%-90% share of plain, base and scenario; split by whether the player
out was the team's top scorer (highest attempts average over the last 10), and for the three
teammates with the largest predicted change per game.

Expected (written before any run, 2026-12-03). Starts rows: the plain ahead model does not know
he starts, so on these rows its minutes middle is too low by several minutes (they are players
whose average role is bench, and who started: expect minutes miss around 7 to 9 for plain) and
the starts scenario cuts the minutes miss by a lot (to about 5 to 6, a third or more below
plain), points by 15% to 25%; inside 10%-90% about 80% for minutes and pts (75% to 85%), where
plain is far under 80% (the shortfall is a bias). Sits rows: the mirror image, plain too high
on minutes, scenario fixes most of it. link="scenario" at least as good as link="predicted" for
points (the latter over-lifts the rate when the minutes change is large). Teammate out: the
effect is small on average, a point or less on points (predicted average change under 1.0 and
the realised gap of plain on these rows within 1 point of zero); larger when the team's top
scorer is out than when not, and larger for the three most affected teammates than for the
rest. The realised gap is noisy (a few thousand rows, sd of a miss about 5 points, so the
standard error of a mean about 0.1 points).

Observed, first run, with the OLD default rule (own games of any age, no cap; the rerun with the
new default is further down) (2026-12-03; 2024-25 validation fold; plain =
walkforward_ahead.parquet with the simulation, version B, 2,000 draws; "miss" = average
|actual - middle|, "in" = share inside
10%-90% with the ends included). STARTS, 1,891 player-games (1,557 with 5+ own starts, 334 from
the fitted relation): minutes miss plain 7.550 -> scenario 5.706 (-24%), in 0.665 -> 0.811;
points miss 5.500 -> 4.926 (-10%), in 0.767 -> 0.813; pts+reb+ast miss 7.675 -> 6.619, in 0.750
-> 0.821. Mean minutes: predicted 22.15, actual 27.83, scenario 27.11. SITS, 1,479 player-games
(1,429 own, 50 relation): minutes miss plain 5.057 -> scenario 5.412 (worse), in 0.815 -> 0.841;
points miss 4.259 -> 4.398 (worse), in 0.800 -> 0.826; mean minutes predicted 22.44, actual
19.96, scenario 19.47. Link: scenario vs predicted, points miss 4.926 vs 4.946 (starts) and
4.398 vs 4.436 (sits); in 0.813 vs 0.843 (starts) and 0.826 vs 0.796 (sits); neither dominates, the
scenario link is kept (lower miss in both, and it is the one that does not treat a role change as
a surprise). The points middle is still below the result on starts (bias +1.5 points; the
per-36 model has no role information, and a share of this is mean against median).
Own-history rule against alternatives (rerun 2026-12-03 after the review; minutes miss starts |
sits; points miss starts | sits): NEW DEFAULT (own games within 365 days, cap 48; own history
1,268 of 1,891 starts and 1,296 of 1,479 sits, the rest the relation) 5.647 | 5.261, points 4.996
| 4.356; old default (any age, no cap) 5.706 | 5.412, points 4.926 | 4.398; fitted relation only
5.697 | 4.737, points 5.032 | 4.196; plain 7.550 | 5.057, points 5.500 | 4.259. Inside 10-90
for minutes, new default 0.806 | 0.837 (old 0.811 | 0.841). So the new default is better on
minutes in both sets and on points for sits, a little worse on points for starts; on sits it is
still worse than plain on minutes and points, and 'relation only' is the one rule better than
plain on both. DECISION (2026-12-03, the orchestrator's call, made on these same 2024-25
validation rows, so the figures are in-sample for the choice): the default minutes rule for
--sits is "relation only"; --starts keeps the own-games rule. --minutes-rule still overrides.
The old bench games of a usual starter are a poor guide.
TEAMMATE OUT, 1,497 team-games with a regular starter out, 15,812 teammate player-games: the
58 group features rebuilt here equal features_wide's to 0.0 (max absolute difference) for the
2024-25 rows of 3 teams. Predicted change in points (mean of draws, scenario minus the scenario
model with nobody out) 0.92 on average (minutes +1.65), 1.36 when the out player was the team's
top scorer by attempts, 0.77 otherwise, 1.55 for the three teammates per game with the largest
predicted change and 0.67 for the rest, 0.97 in the starter's first game out and 0.89 later.
Realised (actual minus plain model mean): +0.53 points on these rows, against -0.64 on 12,453
control rows (team-games with no regular starter out): a net +1.17; top scorer out +1.22 (net
+1.86), not top +0.28 (net +0.92), first game out +0.90 (net +1.54), later +0.26 (net +0.90).
By fifths of predicted change (mean of draws) 0.15, 0.52, 0.80, 1.17, 1.99, the realised gap
(actual minus plain middle) was 0.70, 1.10, 1.42, 1.51, 2.54; row-level correlation 0.109.
Accuracy on these rows (plain | base | scenario): minutes miss 5.036 | 5.733 | 5.104, points
miss 4.629 | 4.844 | 4.634, in 0.830 | 0.806 | 0.827; pts+reb+ast miss 6.085 | 6.493 | 6.111.
Against expectation: (1) the points shift averages 0.92, about 1 point as expected, and is larger
for the top scorer and the most affected teammates, but the realised net gap (1.2 points) is a
little larger than predicted; (2) the scenario does not beat the plain forecast on these rows
(points miss 4.634 vs 4.629): the plain ahead model already carries the signal in recent games
and the named-out inputs add only the part the model learned from pair histories; the effect is
a shift of the middle that is about right on average, not a better row-level prediction (the
first-game-out rows, where the history cannot know, gain 4.769 -> 4.756); (3) the "nobody out"
base of the scenario model is itself worse than plain (4.844), because the model is fitted on
rows in which usually someone is out: the shift is read against that base. (4) For starts the
points miss falls 10%, not the 15% to 25% expected; for sits the scenario made minutes worse.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import forecast, pairs, simulate, statmodel, upcoming, wide
from nbaprops.gamefeatures import eastern_date
from nbaprops.rolling import prior
from nbaprops.statmodel import COMBOS, STATS, TARGETS, VALIDATION

SEED = 42
MIN_OWN_GAMES, MAX_OWN_GAMES = 5, 20
RELATION_BINS, RELATION_GRID = 8, 200
SERIES = forecast.SERIES
LEVEL_NAMES = forecast.LEVEL_NAMES
GAME_COLS = ["espn_game_id", "team", "opponent", "tip_utc", "season", "season_type", "post",
             "team_game_no", "team_season_game_no"]  # fmt: skip
LINKS = ["scenario", "predicted"]
# How a role scenario uses the player's own history. "default" = own games of the last 365
# days (fewer than MIN_OWN_GAMES -> the fitted relation), own-history draws capped at 48 minutes.
# Chosen on the 2024-25 validation rows themselves (the review's finding: the old rule, own
# games of any age with no cap, is kept as "own games of any age" for the check).
OWN_WINDOW_DAYS = 365
OWN_CAP_MINUTES = 48
MINUTES_RULES = {
    "default": {"window_days": OWN_WINDOW_DAYS, "cap": OWN_CAP_MINUTES},
    "own games of any age (old default)": {"window_days": None, "cap": simulate.MAX_MINUTES},
    "relation only": {"own": False},
}


# The rule used when none is named (--minutes-rule): "if he starts" uses his own starts; "if he
# sits" uses the fitted relation only. Chosen on the 2024-25 validation rows (see the docstring).
ROLE_DEFAULT_RULE = {True: "default", False: "relation only"}


def resolve_rule(named: str | None, started: bool) -> str:
    """The minutes rule for a role scenario: the one named, else ROLE_DEFAULT_RULE[started]."""
    return named if named is not None else ROLE_DEFAULT_RULE[started]


# --------------------------------------------------------------------------- scenario minutes


class RoleHistory:
    """Each player's earlier games: Eastern day, minutes, and whether he started."""

    def __init__(self, rows: pd.DataFrame) -> None:
        r = rows[["espn_player_id", "tip_utc", "minutes", "starting"]].dropna()
        r = r.sort_values(["espn_player_id", "tip_utc"], kind="stable").reset_index(drop=True)
        day = eastern_date(r.tip_utc).to_numpy("datetime64[D]")
        minutes = r.minutes.to_numpy(float)
        started = r.starting.to_numpy(float) >= 0.5
        self.by_player = {
            pid: (day[idx], minutes[idx], started[idx])
            for pid, idx in r.groupby("espn_player_id", sort=False).indices.items()
        }

    def _chosen(self, pid, as_of: date, started: bool, window_days: int | None):
        """(days, minutes) of the last MAX_OWN_GAMES games in the role, before as_of."""
        if pid not in self.by_player:
            return np.empty(0, "datetime64[D]"), np.empty(0)
        day, minutes, flag = self.by_player[pid]
        k = np.searchsorted(day, np.datetime64(as_of, "D"), side="left")
        keep = flag[:k] == started
        if window_days is not None:
            keep &= day[:k] >= np.datetime64(as_of, "D") - np.timedelta64(window_days, "D")
        return day[:k][keep][-MAX_OWN_GAMES:], minutes[:k][keep][-MAX_OWN_GAMES:]

    def minutes_in_role(
        self, pid, as_of: date, started: bool, window_days: int | None = None
    ) -> np.ndarray:
        """His minutes in the last MAX_OWN_GAMES games he started (or did not), played on a day
        BEFORE as_of (and, with window_days, no more than that many days before it)."""
        return self._chosen(pid, as_of, started, window_days)[1]

    def span(self, pid, as_of: date, started: bool, window_days: int | None = None) -> str:
        """First and last date of the games minutes_in_role uses (for the notes line)."""
        d = self._chosen(pid, as_of, started, window_days)[0]
        return "none" if len(d) == 0 else f"{d[0]} to {d[-1]}"


@dataclass
class Relation:
    """Actual minus predicted minutes by predicted-minutes bin, for starters and for the bench."""

    edges: dict[bool, np.ndarray]
    grid: dict[bool, np.ndarray]  # (bins, RELATION_GRID) sorted residual quantiles


def fit_relation(pred: np.ndarray, minutes: np.ndarray, started: np.ndarray) -> Relation:
    edges, grid = {}, {}
    for flag in (True, False):
        sel = started == flag
        p, resid = pred[sel], minutes[sel] - pred[sel]
        e = np.unique(np.quantile(p, np.linspace(0, 1, RELATION_BINS + 1)[1:-1]))
        bins = np.searchsorted(e, p, side="right")
        levels = (np.arange(RELATION_GRID) + 0.5) / RELATION_GRID
        grid[flag] = np.stack([np.quantile(resid[bins == b], levels) for b in range(len(e) + 1)])
        edges[flag] = e
    return Relation(edges, grid)


def role_minutes(
    hist: RoleHistory,
    rel: Relation,
    pid,
    gid,
    as_of: date,
    started: bool,
    pred_minutes: float,
    n_draws: int,
    window_days: int | None = None,
    own: bool = True,
    cap: int = simulate.MAX_MINUTES,
) -> tuple[np.ndarray, str, int]:
    """(draws of minutes (N,), source "own" or "relation", number of own games used).

    window_days: only his games this recent count as own history (None takes the last
    MAX_OWN_GAMES of any age). own=False always uses the fitted relation. cap: own-history
    draws are clipped to this many minutes (the kernel noise would otherwise put draws above a
    regulation game); relation draws are clipped at simulate.MAX_MINUTES."""
    key = [SEED, zlib.crc32(str(pid).encode()), zlib.crc32(str(gid).encode())]
    rng = np.random.default_rng(key)
    mine = hist.minutes_in_role(pid, as_of, started, window_days) if own else np.empty(0)
    if len(mine) >= MIN_OWN_GAMES:
        sd = mine.std(ddof=1)
        bandwidth = 1.06 * (sd if sd > 0 else 1.0) * len(mine) ** -0.2
        m = rng.choice(mine, n_draws) + rng.normal(0.0, bandwidth, n_draws)
        source = "own"
        m = np.minimum(m, cap)
    else:
        b = int(np.searchsorted(rel.edges[started], pred_minutes, side="right"))
        m = pred_minutes + rel.grid[started][b, rng.integers(0, RELATION_GRID, n_draws)]
        source = "relation"
    return np.clip(np.rint(m), 0, simulate.MAX_MINUTES), source, len(mine)


# --------------------------------------------------------------------------- the draws


@dataclass
class Result:
    """Quantiles (n, 5: q10 q25 q50 q75 q90) and means (n,) per series, for n rows."""

    q: dict[str, np.ndarray]
    mean: dict[str, np.ndarray]


def reduce_draws(
    params: simulate.Params,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    n_draws: int,
    version: str = "B",
    fixed: np.ndarray | None = None,
    keep_minutes: bool = False,
) -> tuple[Result, np.ndarray | None]:
    """forecast.iter_draws, reduced chunk by chunk to the five quantiles and the mean.

    fixed (n,) sets minutes per row; fixed (n, N) sets every draw and must have N == n_draws
    (forecast.iter_draws ignores n_draws then, so a mismatch would be silent)."""
    if fixed is not None and np.ndim(fixed) == 2 and np.shape(fixed)[1] != n_draws:
        raise ValueError(f"minutes draws are {np.shape(fixed)[1]} wide but n_draws is {n_draws}")
    q: dict[str, list] = {k: [] for k in SERIES}
    mean: dict[str, list] = {k: [] for k in SERIES}
    kept = []
    for _, minutes, counts in forecast.iter_draws(
        params, pred_minutes, rate36, n_draws, version, fixed
    ):
        for k, v in simulate.summarise(minutes, counts).items():
            q[k].append(v[:, forecast.LEVEL_INDEX])
        mean["minutes"].append(minutes.mean(axis=1))
        for j, stat in enumerate(STATS):
            mean[stat].append(counts[:, j].mean(axis=1))
        for name, parts in COMBOS.items():
            mean[name].append(sum(counts[:, STATS.index(p)] for p in parts).mean(axis=1))
        if keep_minutes:
            kept.append(np.array(minutes, dtype=float))
    result = Result(
        {k: np.concatenate(v) for k, v in q.items()},
        {k: np.concatenate(v) for k, v in mean.items()},
    )
    return result, (np.concatenate(kept) if keep_minutes else None)


def plain_run(params, pred_minutes, rate36, n_draws, version="B"):
    """The plain forecast's draws: (Result, minutes (n, N))."""
    return reduce_draws(params, pred_minutes, rate36, n_draws, version, keep_minutes=True)


def scenario_run(
    params: simulate.Params,
    plain_minutes: np.ndarray,
    pred_minutes: np.ndarray,
    rate36: np.ndarray,
    n_draws: int,
    idx: np.ndarray,
    version: str = "B",
    new_pred_minutes: np.ndarray | None = None,
    new_rate36: np.ndarray | None = None,
    minutes: np.ndarray | None = None,
    link: str = "scenario",
) -> Result:
    """Rerun ALL rows of the plain run with the rows `idx` changed; every other row gets its
    plain minutes draws and plain prediction, so its draws equal the plain ones exactly.

    new_pred_minutes (k,) / new_rate36 (k, 4): the scenario model's predictions for the rows.
    minutes (k, n_draws): a scenario's own minutes draws; link "scenario" hands the simulation
    their mean as the predicted minutes (no role-change lift of the rate, the spread tier follows
    the role), "predicted" keeps the prediction in pred_minutes / new_pred_minutes (the link
    measured against it)."""
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}")
    idx = np.asarray(idx, int)
    pm, rate = np.array(pred_minutes, float), np.array(rate36, float)
    if new_pred_minutes is not None:
        pm[idx] = new_pred_minutes
    if new_rate36 is not None:
        rate[idx] = new_rate36
    fixed = None
    if minutes is not None:
        minutes = np.asarray(minutes, float)
        if minutes.shape != (len(idx), n_draws):
            raise ValueError(f"minutes must be ({len(idx)}, {n_draws}), got {minutes.shape}")
        fixed = np.array(plain_minutes, float)
        fixed[idx] = minutes
        if link == "scenario":
            pm[idx] = minutes.mean(axis=1)
    return reduce_draws(params, pm, rate, n_draws, version, fixed)[0]


def comparison(meta: pd.DataFrame, plain: Result, scen: Result, base: Result | None = None):
    """Long table, one row per row of meta and series: plain and scenario quantiles, the change
    in the middle (and the model-base middle when given)."""
    frames = []
    for series in SERIES:
        f = meta.reset_index(drop=True).assign(series=series)
        f["plain_mean"], f["scenario_mean"] = plain.mean[series], scen.mean[series]
        for i, name in enumerate(LEVEL_NAMES):
            f[f"plain_{name}"] = plain.q[series][:, i]
            f[f"scenario_{name}"] = scen.q[series][:, i]
        f["change_q50"] = f.scenario_q50 - f.plain_q50
        if base is not None:
            f["modelbase_q50"] = base.q[series][:, 2]
            f["effect_q50"] = f.scenario_q50 - f.modelbase_q50
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------- teammates-out inputs


def load_history(tidy: Path, as_of: date | None = None, max_season: int = VALIDATION) -> tuple:
    """(games, box, plays, stints) of seasons through max_season (VALIDATION unless the
    go-ahead flag is given), and, with as_of, only games on an Eastern day before it. The
    tables are loaded whole and cut in memory (as upcoming.build does)."""
    games, box, plays, stints, _ = wide.load(tidy)
    games = games[games.season <= max_season]
    keep = set(games.espn_game_id.astype(str))
    box = box[box.espn_game_id.astype(str).isin(keep)]
    if plays is not None:
        plays = plays[plays.espn_game_id.astype(str).isin(keep)]
    if stints is not None:
        stints = stints[stints.espn_game_id.astype(str).isin(keep)]
    if as_of is None:
        return games.copy(), box, plays, stints
    return upcoming.cut_history((games, box, plays, stints, None), as_of)[:4]


def build_p(
    games: pd.DataFrame,
    box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    placeholders: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """wide.build's player-game table (before its feature columns) and the team-game table.

    schedule (games not yet played: the upcoming.SCHEDULE_COLUMNS) and placeholders (one row
    per scheduled player: espn_game_id, team, espn_player_id, player_name) add a blank row at
    the end of each player's history, as wide.build's `future` does."""
    future = None
    if schedule is not None and len(schedule):
        future = schedule[upcoming.SCHEDULE_COLUMNS].assign(
            post=(schedule.season_type != 2).astype(int).to_numpy()
        )
        games = pd.concat([games, future], ignore_index=True)
    tg = wide.team_games(games, box, future)
    keys = ["espn_game_id", "team"]
    p = box[~box.did_not_play & box.minutes.notna()].merge(tg[GAME_COLS], on=keys)
    if placeholders is not None and len(placeholders):
        ph = placeholders[[*keys, "espn_player_id", "player_name"]].merge(tg[GAME_COLS], on=keys)
        ph["starter"], ph["did_not_play"] = False, False
        p = pd.concat([p, ph], ignore_index=True)
    p = p.sort_values(["espn_player_id", "tip_utc"], kind="stable").reset_index(drop=True)
    return p, tg


def restrict_players(p: pd.DataFrame, teams) -> pd.DataFrame:
    """Rows of every player who ever played for one of `teams` (their other-team rows stay,
    so rolling figures are wide's), re-indexed 0..n-1."""
    ids = p.loc[p.team.isin(set(teams)), "espn_player_id"].unique()
    return p[p.espn_player_id.isin(ids)].reset_index(drop=True)


def scoring_attempts(p: pd.DataFrame) -> pd.Series:
    """fga_avg10 + 0.44 x fta_avg10 of wide: the average over his previous 10 games."""
    a = prior(p, ["espn_player_id"], ["fga", "fta"], 10, min_periods=2)
    return a.fga + 0.44 * a.fta


def group_features(p, rotation, plays, stints) -> pd.DataFrame:
    """The teammates-out group (pairs.features, as wide.build calls it) for every row of p."""
    out = pairs.features(p, rotation, plays, stints, scoring_attempts(p))
    return pd.DataFrame({k: v[0] for k, v in out.items()}, index=p.index).astype("float32")


def nobody_out_features(p, rotation, columns) -> pd.DataFrame:
    """The same group when nobody is out: the pair histories are zero (no teammate out), the
    scoring-order features are read with everyone playing."""
    everyone = rotation.assign(playing=True)
    out = pd.DataFrame(0.0, index=p.index, columns=columns, dtype="float32")
    for name, (values, _) in pairs.option_features(p, everyone, scoring_attempts(p)).items():
        if name in out:
            out[name] = np.asarray(values, dtype="float32")
    return out


def scenario_rotation(rotation: pd.DataFrame, outs: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The expected rotation with everyone playing except the (team, team_game_no, player)
    rows of `outs`; also, per row of outs, whether he was in the rotation (else no change)."""
    key = ["team", "team_game_no", "espn_player_id"]
    rot = rotation.assign(playing=True)
    marked = outs[key].drop_duplicates().assign(_out=True)
    rot = rot.merge(marked, on=key, how="left")
    rot["playing"] = ~rot.pop("_out").fillna(False).astype(bool)
    seen = outs[key].merge(rotation[key].drop_duplicates(), on=key, how="left", indicator=True)
    return rot, seen["_merge"].eq("both")


def group_names(dictionary: pd.DataFrame) -> list[str]:
    return dictionary[dictionary.group == pairs.GROUP].name.tolist()


def scenario_kept(tidy: Path, dictionary: pd.DataFrame) -> tuple[dict, dict]:
    """(ahead lists, scenario lists) per model: the scenario list adds the teammates-out
    features on the model's tip-off kept list."""
    ahead = statmodel.load_kept(tidy, dictionary, ahead=True)
    tip = statmodel.load_kept(tidy, dictionary, ahead=False)
    group = set(group_names(dictionary))
    names = ["minutes", *forecast.RATE_MODELS]
    extra = {n: [c for c in tip[n] if c in group and c not in ahead[n]] for n in names}
    return {n: ahead[n] for n in names}, {n: ahead[n] + extra[n] for n in names}


# --------------------------------------------------------------------------- scoring


def actual_series(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {k: frame[k].to_numpy(float) for k in TARGETS}
    for name, parts in COMBOS.items():
        out[name] = frame[parts].sum(axis=1).to_numpy(float)
    return out


def score(actual: dict, result: Result, series: list[str], mask=None) -> dict:
    """Average miss of the middle estimate and share inside 10%-90% (ends included) per series;
    `bias` = mean actual minus middle."""
    out = {}
    for s in series:
        a, q = actual[s], result.q[s]
        if mask is not None:
            a, q = a[mask], q[mask]
        out[f"{s} miss"] = float(np.abs(a - q[:, 2]).mean())
        out[f"{s} in10-90"] = float(((a >= q[:, 0]) & (a <= q[:, 4])).mean())
        out[f"{s} bias"] = float((a - q[:, 2]).mean())
    return out


# --------------------------------------------------------------------------- the check: roles


def read_wide(tidy: Path, columns: list[str], max_season: int = VALIDATION) -> pd.DataFrame:
    return pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=list(dict.fromkeys(columns)),
        filters=[("season", "<=", max_season)],
    )


def role_check(tidy: Path, n_draws: int = 2000, tuned: bool = False) -> pd.DataFrame:
    """The 2024-25 check of the starts and sits scenarios (see the docstring). The plain side
    reads the walk-forward file the forecast would use (tuned or fixed)."""
    walk = pd.read_parquet(tidy / forecast.choose_walk_name(tidy, tuned))
    walk = walk[walk.season <= VALIDATION]
    cols = ["espn_game_id", "espn_player_id", "tip_utc", "season", "minutes", "starting",
            "start_share_10"]  # fmt: skip
    w = read_wide(tidy, cols)
    hist = RoleHistory(w)
    flags = w[["espn_game_id", "espn_player_id", "starting", "start_share_10"]]
    walk = walk.merge(flags, on=["espn_game_id", "espn_player_id"], how="left")
    train = walk[walk.fold == "walk"]
    params = simulate.fit_params(train)
    rel = fit_relation(
        train.pred_minutes.to_numpy(float),
        train.minutes.to_numpy(float),
        train.starting.to_numpy(float) >= 0.5,
    )
    val = walk[walk.fold == "validation"].reset_index(drop=True)
    print(f"validation rows {len(val):,}; walk rows {len(train):,} (seasons 2021-2024)")
    sets = {
        "starts": (val.starting == 1) & (val.start_share_10 < 0.5),
        "sits": (val.starting == 0) & (val.start_share_10 >= 0.5),
    }
    rows = []
    for name, mask in sets.items():
        sub = val[mask].reset_index(drop=True)
        started = name == "starts"
        pm = sub.pred_minutes.to_numpy(float)
        rate = sub[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
        plain, plain_minutes = plain_run(params, pm, rate, n_draws)
        days = eastern_date(sub.tip_utc).dt.date
        actual = actual_series(sub)
        everyone = np.arange(len(sub))
        series = ["minutes", "pts", "pts+reb+ast"]

        def add(label, res, part="all", sel=None, name=name, sub=sub, actual=actual, series=series):
            n = len(sub) if sel is None else int(sel.sum())
            rows.append({"set": name, "version": label, "rows": part, "n": n}
                        | score(actual, res, series, sel))  # fmt: skip

        add("plain", plain)
        for tag, kw in MINUTES_RULES.items():
            draws, source = [], []
            for i, r in enumerate(sub.itertuples()):
                m, src, _ = role_minutes(
                    hist, rel, r.espn_player_id, r.espn_game_id, days.iloc[i], started, pm[i],
                    n_draws, **kw,
                )  # fmt: skip
                draws.append(m)
                source.append(src)
            draws, source = np.array(draws), np.array(source)
            for link in LINKS if tag == "default" else ["scenario"]:
                res = scenario_run(
                    params, plain_minutes, pm, rate, n_draws, everyone, minutes=draws, link=link
                )
                add(f"{tag}, link={link}", res)
                if tag == "default":
                    for part in ("own", "relation"):
                        if (source == part).any():
                            add(f"{tag}, link={link}", res, f"{part} ({(source == part).sum()})",
                                source == part)  # fmt: skip
            if tag == "default":
                print(
                    f"{name}: {len(sub):,} rows; default rule: own history"
                    f" {int((source == 'own').sum()):,}, fitted relation"
                    f" {int((source == 'relation').sum()):,}; mean predicted minutes"
                    f" {pm.mean():.2f}, mean actual {actual['minutes'].mean():.2f}, mean scenario"
                    f" minutes {draws.mean():.2f}"
                )
    table = pd.DataFrame(rows)
    return table


# --------------------------------------------------------------------------- the check: teammates


def teammate_check(tidy: Path, n_draws: int = 2000, tuned: bool = False) -> pd.DataFrame:
    """The 2024-25 check of the teammate-out scenario; returns the scored rows' table."""
    games, box, plays, stints = load_history(tidy)
    p, tg = build_p(games, box)
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    ahead, scn = scenario_kept(tidy, dictionary)
    names = group_names(dictionary)

    dressed = wide.dressed_tonight(box, tg)
    real = wide.expected_rotation(p, dressed)
    info = tg[["espn_game_id", "team", "team_game_no", "season"]]
    real = real.merge(info, on=["team", "team_game_no"], how="left")
    real["attempts"] = real.attempts.astype(float)
    top = real.groupby(["team", "team_game_no"]).attempts.transform("max")
    real["is_top"] = real.attempts >= top
    cands = real[(real.season == VALIDATION) & ~real.playing & (real.starts >= 0.5)]
    outs = (
        cands.sort_values(["pts", "espn_player_id"], ascending=[False, True], kind="stable")
        .drop_duplicates(["team", "team_game_no"])
        .reset_index(drop=True)
    )
    print(f"2024-25 team-games with a regular starter out: {len(outs):,}")
    rotation, found = scenario_rotation(real.drop(columns=["season", "espn_game_id"]), outs)
    assert found.all()
    named = group_features(p, rotation, plays, stints)
    base = nobody_out_features(p, rotation, named.columns)

    need = sorted({c for n in [*forecast.RATE_MODELS, "minutes"] for c in scn[n]})
    ids = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
    wide_rows = read_wide(tidy, [*ids, "season", *TARGETS, *need, "option_rank"])
    train = wide_rows[wide_rows.season < VALIDATION]
    # plain side = the walk-forward file of the same settings as the scenario models (tuned
    # models -> the tuned walk-forward file when it exists)
    walk = pd.read_parquet(tidy / forecast.choose_walk_name(tidy, tuned))
    walk = walk[walk.season <= VALIDATION]
    params = simulate.fit_params(walk[walk.fold == "walk"])
    val = walk[walk.fold == "validation"]

    key = ["espn_game_id", "espn_player_id"]
    pkey = p[[*key, "team", "team_game_no"]].join(named.add_prefix("n_"))
    pkey = pkey.join(base.add_prefix("b_"))
    chosen = outs[["team", "team_game_no", "espn_player_id", "is_top", "pts", "gap"]]
    chosen = chosen.rename(columns={"espn_player_id": "out_id", "pts": "out_pts", "gap": "out_gap"})
    rows = val.merge(pkey, on=key + ["team"], how="inner").merge(
        chosen, on=["team", "team_game_no"], how="inner"
    )
    rows = rows[rows.espn_player_id != rows.out_id]
    rows = rows.merge(wide_rows[wide_rows.season == VALIDATION][[*key, *need]], on=key, how="left")
    rows = rows.sort_values(["tip_utc", "espn_game_id", "team", "espn_player_id"], kind="stable")
    rows = rows.reset_index(drop=True)
    print(f"affected player-games (teammates who played): {len(rows):,}")

    def with_group(prefix: str) -> pd.DataFrame:
        out = rows.copy()
        for c in names:
            if f"{prefix}{c}" in rows:
                out[c] = rows[f"{prefix}{c}"]
        return out

    # fit the scenario models once; predict named-out and nobody-out feature sets together
    stacked = pd.concat([with_group("b_").assign(_set=0), with_group("n_").assign(_set=1)],
                        ignore_index=True)  # fmt: skip
    preds = forecast.fit_and_predict(train, stacked, scn, tuned)
    k = len(rows)
    pm0, pm1 = preds.pred_minutes.to_numpy(float)[:k], preds.pred_minutes.to_numpy(float)[k:]
    rcols = [f"pred_rate36_{s}" for s in STATS]
    r0, r1 = preds[rcols].to_numpy(float)[:k], preds[rcols].to_numpy(float)[k:]
    pm = rows.pred_minutes.to_numpy(float)
    rate = rows[rcols].to_numpy(float)
    plain, plain_minutes = plain_run(params, pm, rate, n_draws)
    everyone = np.arange(k)
    res_base = scenario_run(
        params, plain_minutes, pm, rate, n_draws, everyone, new_pred_minutes=pm0, new_rate36=r0
    )
    res_scn = scenario_run(
        params, plain_minutes, pm, rate, n_draws, everyone, new_pred_minutes=pm1, new_rate36=r1
    )
    actual = actual_series(rows)
    shift = res_scn.q["pts"][:, 2] - res_base.q["pts"][:, 2]
    shift_mean = res_scn.mean["pts"] - res_base.mean["pts"]
    realised = actual["pts"] - plain.q["pts"][:, 2]
    rows = rows.assign(
        shift_pts=shift, shift_pts_mean=shift_mean, realised_pts=realised,
        shift_minutes=res_scn.mean["minutes"] - res_base.mean["minutes"],
        plain_miss_pts=np.abs(actual["pts"] - plain.q["pts"][:, 2]),
        base_miss_pts=np.abs(actual["pts"] - res_base.q["pts"][:, 2]),
        scen_miss_pts=np.abs(actual["pts"] - res_scn.q["pts"][:, 2]),
    )  # fmt: skip
    rank = rows.groupby(["espn_game_id", "team"]).shift_pts_mean.transform(
        lambda s: s.abs().rank(ascending=False, method="first")
    )
    rows["most_affected"] = rank <= 3
    groups = {
        "all affected rows": np.ones(k, bool),
        "out player is the team's top scorer": rows.is_top.to_numpy(bool),
        "out player is not the top scorer": ~rows.is_top.to_numpy(bool),
        "3 teammates with the largest predicted change": rows.most_affected.to_numpy(bool),
        "other teammates": ~rows.most_affected.to_numpy(bool),
        "first game out (he played the team's previous game)": (rows.out_gap == 1).to_numpy(),
        "later game out (he missed the previous game too)": (rows.out_gap > 1).to_numpy(),
    }
    # control: 2024-25 rows of team-games with no regular starter out, same model means
    quiet = val.merge(pkey[[*key, "team_game_no"]], on=key)
    hit = cands[["team", "team_game_no"]].drop_duplicates().assign(_o=1)
    quiet = quiet.merge(hit, on=["team", "team_game_no"], how="left")
    quiet = quiet[quiet._o.isna()]
    control = {
        "n": len(quiet),
        "actual - model mean, pts": float((quiet.pts - quiet.pred_pts).mean()),
        "actual - model mean, minutes": float((quiet.minutes - quiet.pred_minutes).mean()),
    }
    gap_mean = {
        "pts": float((rows.pts - rows.pred_pts).mean()),
        "minutes": float((rows.minutes - rows.pred_minutes).mean()),
    }
    print(f"\ncontrol rows (no regular starter out): {control}")
    print(f"affected rows, same measure (actual - plain model mean): {gap_mean}")
    rows.drop(columns=[c for c in rows if c.startswith(("n_", "b_"))]).to_parquet(
        tidy / "scenario_check_teammate_rows.parquet", index=False
    )
    vs_mean = (rows.pts - rows.pred_pts).to_numpy()
    out = []
    for label, sel in groups.items():
        row = {"rows": label, "n": int(sel.sum()),
               "predicted change in pts (mean of draws)": float(shift_mean[sel].mean()),
               "predicted change in pts (middle)": float(shift[sel].mean()),
               "predicted change in minutes": float(rows.shift_minutes[sel].mean()),
               "realised: actual - plain middle": float(realised[sel].mean()),
               "realised: actual - plain model mean": float(vs_mean[sel].mean())}  # fmt: skip
        for tag, res in (("plain", plain), ("base", res_base), ("scenario", res_scn)):
            sc = score(actual, res, ["minutes", "pts", "pts+reb+ast"], sel)
            row |= {f"{tag} {k2}": v for k2, v in sc.items() if "bias" not in k2}
        out.append(row)
    table = pd.DataFrame(out)
    # the realised gap against the predicted change, in bands of the predicted change
    band = pd.qcut(rows.shift_pts_mean, 5, duplicates="drop")
    bands = rows.groupby(band, observed=True).agg(
        n=("shift_pts_mean", "size"), predicted=("shift_pts_mean", "mean"),
        realised=("realised_pts", "mean"),
        plain_miss=("plain_miss_pts", "mean"), scenario_miss=("scen_miss_pts", "mean"),
        base_miss=("base_miss_pts", "mean"),
    )  # fmt: skip
    print("\npredicted change in points (mean of draws, scenario minus model base), by fifths:")
    print(bands.to_string(float_format="{:.3f}".format))
    corr = float(np.corrcoef(rows.shift_pts_mean, rows.realised_pts)[0, 1])
    print(f"correlation of predicted change with realised gap (row level): {corr:.3f}")
    return table


def reconstruction_check(tidy: Path, teams: list[str]) -> pd.DataFrame:
    """The pairs features rebuilt here with the REAL rotation against features_wide's own, for
    the 2024-25 rows of a few teams: the maximum absolute difference per feature."""
    games, box, plays, stints = load_history(tidy)
    p, tg = build_p(games, box)
    sub = restrict_players(p, teams)
    dressed = wide.dressed_tonight(box, tg)
    real = wide.expected_rotation(sub, dressed)
    mine = group_features(sub, real, plays, stints)
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    names = [c for c in group_names(dictionary) if c in mine]
    key = ["espn_game_id", "espn_player_id"]
    theirs = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=[*key, "team", "season", *names],
        filters=[("season", "=", VALIDATION)],
    )
    theirs = theirs[theirs.team.isin(teams)]
    m = sub[[*key]].join(mine).merge(theirs, on=key, suffixes=("", "_w"))
    diff = pd.DataFrame({c: (m[c] - m[f"{c}_w"]).abs() for c in names})
    print(f"rebuilt {len(names)} features for {len(m):,} rows of {teams}")
    return pd.DataFrame({"max abs diff": diff.max(), "rows differing": (diff > 1e-4).sum()})


# --------------------------------------------------------------------------- printing


def print_comparison(table: pd.DataFrame, title: str) -> None:
    fmt = "{:.1f}".format
    print(f"\n=== {title} ===")
    keys = [c for c in ["game_date", "opponent", "days_ahead"] if c in table]
    for gkey, g in table.groupby(keys, sort=True):
        print(f"\n{dict(zip(keys, gkey if isinstance(gkey, tuple) else (gkey,), strict=True))}")
        show = ["series", *[f"plain_{n}" for n in LEVEL_NAMES]]
        show += [f"scenario_{n}" for n in LEVEL_NAMES] + ["change_q50"]
        if "effect_q50" in g:
            show += ["modelbase_q50", "effect_q50"]
        g = g.set_index("series").loc[SERIES].reset_index()
        print(g[show].to_string(index=False, float_format=fmt))


# ---------------------------------------------------------------------- live teammate inputs


def teammate_inputs(
    tidy: Path,
    as_of: date,
    rows: pd.DataFrame,
    schedule: pd.DataFrame,
    mate: str,
    team: str,
    max_season: int = VALIDATION,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, list[str]]:
    """The group's features for the upcoming rows of `team` with `mate` out, and with nobody out.

    One run per scheduled day, as upcoming.build_rows does it, so a later game of the week
    never sees an earlier one. Returns (positions in rows, named-out features, nobody-out
    features, notes); only rows that have the features are returned (the named player's own row
    and games where he is not in the expected rotation are left out, with a note)."""
    games, box, plays, stints = load_history(tidy, as_of, max_season)
    hit = box[(box.team == team) & (box.player_name.str.casefold() == mate.casefold())]
    if hit.empty:
        raise SystemExit(f"{mate!r} has no earlier game for {team} in the data")
    mate_id = hit.espn_player_id.iloc[-1]
    notes, pos, named, base = [], [], [], []
    mine = rows[rows.team == team]
    for gid, today in mine.groupby("espn_game_id", sort=True):
        ph = today[["espn_game_id", "team", "espn_player_id", "player_name"]]
        p, tg = build_p(games, box, schedule[schedule.espn_game_id == gid], ph)
        sub = restrict_players(p, [team])
        no = int(tg[(tg.espn_game_id == gid) & (tg.team == team)].team_game_no.iloc[0])
        rotation = wide.expected_rotation(sub, None)
        outs = pd.DataFrame({"team": [team], "team_game_no": [no], "espn_player_id": [mate_id]})
        rot, found = scenario_rotation(rotation, outs)
        if not found.iloc[0]:
            notes.append(
                f"game {gid}: {mate} is not in the team's expected rotation (played in none of"
                " its last 5 games, or averages under 10 minutes): no change"
            )
            continue
        feats = group_features(sub, rot, plays, stints)
        zero = nobody_out_features(sub, rotation, feats.columns)
        at = sub.index[(sub.espn_game_id == gid) & sub.espn_player_id.isin(today.espn_player_id)]
        at = at[sub.loc[at, "espn_player_id"] != mate_id]
        key = sub.loc[at, "espn_player_id"].to_numpy()
        order = pd.Series(today.index, index=today.espn_player_id.to_numpy()).loc[key]
        pos.extend(order.to_numpy())
        named.append(feats.loc[at].set_axis(order.to_numpy()))
        base.append(zero.loc[at].set_axis(order.to_numpy()))
    if not pos:
        return np.empty(0, int), pd.DataFrame(), pd.DataFrame(), notes
    where = rows.index.get_indexer(np.array(pos))
    return where, pd.concat(named), pd.concat(base), notes


# --------------------------------------------------------------------------- command line


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m nbaprops.scenarios", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: the tidy dir")
    p.add_argument("--as-of", type=date.fromisoformat, default=None)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--player", help="the player whose rows are shown")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--starts", action="store_true", help="scenario: he starts")
    which.add_argument("--sits", action="store_true", help="scenario: he comes off the bench")
    which.add_argument("--teammate-out", help="scenario: this teammate is out")
    p.add_argument(
        "--minutes-rule",
        choices=list(MINUTES_RULES),
        default=None,
        help="how the scenario minutes use his own history (see the check's table); default:"
        " 'default' (own games) for --starts, 'relation only' for --sits",
    )
    p.add_argument("--inputs", type=Path, help="forecast_inputs.parquet of the same as-of day")
    p.add_argument("--tuned", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument(
        "--allow-after-2025",
        action="store_true",
        help="lift the stop on test seasons (only on Steve's go-ahead)",
    )
    p.add_argument("--check", nargs="?", const="all", choices=["roles", "teammate", "all"])
    p.add_argument("--reconstruct", nargs="*", metavar="TEAM", help="rebuild check for teams")
    return p.parse_args(argv)


def run_scenario(args: argparse.Namespace) -> int:
    tidy, as_of = args.tidy_dir, args.as_of
    out_dir = args.out_dir or tidy
    if as_of > forecast.LAST_DAY_2025 and not args.allow_after_2025:
        print(
            f"STOP: as-of {as_of} is after {forecast.LAST_DAY_2025}; test seasons are closed."
            " Pass --allow-after-2025 when the go-ahead is given."
        )
        return 2
    last_season = 10**4 if args.allow_after_2025 else VALIDATION
    info = {}
    if args.inputs is not None and (args.inputs.parent / "forecast_info.json").exists():
        info = json.loads((args.inputs.parent / "forecast_info.json").read_text())
        if info.get("as_of") not in (None, str(as_of)):
            raise SystemExit(f"forecast_info.json is for as-of {info['as_of']}, not {as_of}")
    given = args.tuned
    if given is None and info.get("settings_file"):
        given = Path(info["settings_file"])  # the settings the forecast was made with
    tuned_path = forecast.choose_tuned(tidy, given) if (given or not info) else None
    if tuned_path is not None:
        statmodel.load_tuned(tuned_path)
    tuned = tuned_path is not None
    walk_name = info.get("walkforward_file") or forecast.choose_walk_name(tidy, tuned)
    settings = f"tuned, {tuned_path}" if tuned else "fixed"
    print(f"settings: {settings}; walk-forward: {walk_name}")

    rows, _, schedule = upcoming.build(tidy, as_of, args.days)
    if rows.empty:
        print(f"as of {as_of}: no scheduled games; nothing written")
        return 0
    if rows.season.max() > last_season:
        print("STOP: the schedule is in a test season.")
        return 2
    hit = rows[rows.player_name.str.casefold() == args.player.casefold()]
    if hit.empty:
        raise SystemExit(f"no upcoming row for a player named {args.player!r}")
    pos = np.flatnonzero(rows.espn_player_id.to_numpy() == hit.espn_player_id.iloc[0])

    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    ahead, scn = scenario_kept(tidy, dictionary)
    use = scn if args.teammate_out else ahead
    need = sorted({c for n in use for c in use[n]})
    ids = ["espn_game_id", "espn_player_id", "player_name", "team", "opponent", "tip_utc"]
    cut = pd.Timestamp(as_of + timedelta(days=1), tz="UTC")
    wide_rows = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=list(dict.fromkeys([*ids, "season", *TARGETS, "starting", *need])),
        filters=[("tip_utc", "<", cut), ("season", "<=", last_season)],
    )
    train = forecast.training_frame(wide_rows, as_of)
    walk = pd.read_parquet(tidy / walk_name)
    oos = forecast.oos_rows(walk[walk.season <= last_season], as_of, int(rows.season.min()))
    params = simulate.fit_params(oos.assign(fold="walk"))

    if args.inputs is not None:
        preds = pd.read_parquet(args.inputs)
        k = ["espn_game_id", "espn_player_id"]
        if len(preds) != len(rows) or not preds[k].equals(rows[k].reset_index(drop=True)):
            raise SystemExit("--inputs does not match the upcoming rows in order; rerun forecast")
        if "as_of" in preds and not (preds.as_of.astype(str) == str(as_of)).all():
            raise SystemExit(f"--inputs has an as_of column that is not {as_of}; rerun forecast")
    else:
        preds = forecast.fit_and_predict(train, rows, ahead, tuned)
    pm = preds.pred_minutes.to_numpy(float)
    rcols = [f"pred_rate36_{s}" for s in STATS]
    rate = preds[rcols].to_numpy(float)
    n = args.draws
    plain, plain_minutes = plain_run(params, pm, rate, n)
    notes, base_res, label = [], None, ""

    if args.teammate_out:
        label = f"{args.teammate_out} is out"
        team = str(hit.team.iloc[0])
        where, named, zero, notes = teammate_inputs(
            tidy, as_of, rows, schedule, args.teammate_out, team, last_season
        )
        if len(where) == 0:
            print("\n".join(notes) or "no rows affected")
            return 0
        sub = rows.iloc[where].reset_index(drop=True)
        stack = pd.concat(
            [sub.assign(**{c: zero[c].to_numpy() for c in zero}),
             sub.assign(**{c: named[c].to_numpy() for c in named})],
            ignore_index=True,
        )  # fmt: skip
        out = forecast.fit_and_predict(train, stack, scn, tuned)
        m = len(sub)
        a, b = out.iloc[:m], out.iloc[m:]
        base_res = scenario_run(params, plain_minutes, pm, rate, n, where,
                                new_pred_minutes=a.pred_minutes.to_numpy(float),
                                new_rate36=a[rcols].to_numpy(float))  # fmt: skip
        res = scenario_run(params, plain_minutes, pm, rate, n, where,
                           new_pred_minutes=b.pred_minutes.to_numpy(float),
                           new_rate36=b[rcols].to_numpy(float))  # fmt: skip
        move = pd.DataFrame(
            {
                "player": sub.player_name, "game_date": sub.game_date, "opponent": sub.opponent,
                "pts vs everyone playing (mean)": res.mean["pts"][where]
                - base_res.mean["pts"][where],
                "pts vs the forecast (mean)": res.mean["pts"][where] - plain.mean["pts"][where],
                "pts vs the forecast (middle)": res.q["pts"][where, 2]
                - plain.q["pts"][where, 2],
                "min vs everyone playing (mean)": res.mean["minutes"][where]
                - base_res.mean["minutes"][where],
                "min vs the forecast (mean)": res.mean["minutes"][where]
                - plain.mean["minutes"][where],
                "pts forecast (mean)": plain.mean["pts"][where],
            }
        )  # fmt: skip
        order = move["pts vs everyone playing (mean)"].abs().sort_values(ascending=False).index[:8]
        print(
            f"\nteammates most moved by {args.teammate_out} being out. 'vs everyone playing' ="
            " scenario minus the scenario model with nobody out (the effect of the absence);"
            " 'vs the forecast' = scenario minus the published plain forecast (quote this one"
            " beside the forecast)."
        )
        print(move.loc[order].to_string(index=False, float_format="{:.2f}".format))
    else:
        started = bool(args.starts)
        label = "starts" if started else "sits"
        w = wide_rows
        hist = RoleHistory(w)
        flags = oos.merge(
            w[["espn_game_id", "espn_player_id", "starting"]],
            on=["espn_game_id", "espn_player_id"],
            how="left",
        ).dropna(subset=["starting"])
        rel = fit_relation(flags.pred_minutes.to_numpy(float), flags.minutes.to_numpy(float),
                           flags.starting.to_numpy(float) >= 0.5)  # fmt: skip
        rule = resolve_rule(args.minutes_rule, started)
        draws, srcs = [], []
        for i in pos:
            r = rows.iloc[i]
            m_, src, k_ = role_minutes(
                hist, rel, r.espn_player_id, r.espn_game_id, as_of, started, float(pm[i]), n,
                **MINUTES_RULES[rule],
            )  # fmt: skip
            draws.append(m_)
            kw = MINUTES_RULES[rule]
            span = hist.span(r.espn_player_id, as_of, started, kw.get("window_days"))
            srcs.append(f"{r.game_date}: {src}, {k_} own games ({span})")
        notes.append("minutes drawn from -- " + "; ".join(srcs))
        res = scenario_run(params, plain_minutes, pm, rate, n, pos, minutes=np.array(draws))

    def pick(r: Result) -> Result:
        return Result({k: v[pos] for k, v in r.q.items()}, {k: v[pos] for k, v in r.mean.items()})

    keep = ["game_date", "espn_game_id", "espn_player_id", "player_name", "team", "opponent",
            "days_ahead"]  # fmt: skip
    table = comparison(rows.iloc[pos][keep].reset_index(drop=True), pick(plain), pick(res),
                       None if base_res is None else pick(base_res))  # fmt: skip
    print_comparison(
        table, f"{hit.player_name.iloc[0]}, as of {as_of}: scenario '{label}' vs plain"
    )
    for note in notes:
        print(note)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in args.player.lower())
    tag = "".join(ch if ch.isalnum() else "_" for ch in label.lower())
    path = out_dir / f"scenario_{as_of}_{slug}_{tag}.parquet"
    table.to_parquet(path, index=False)
    print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tidy = args.tidy_dir
    out_dir = args.out_dir or tidy
    pd.set_option("display.width", 250)
    fmt = "{:.3f}".format
    if args.reconstruct:
        print(reconstruction_check(tidy, args.reconstruct).to_string())
        return 0
    if args.check:
        if args.check in ("roles", "all"):
            tuned_path = forecast.choose_tuned(tidy, args.tuned)
            t = role_check(tidy, args.draws, tuned_path is not None)
            print(t.to_string(index=False, float_format=fmt))
            t.to_parquet(out_dir / "scenario_check_roles.parquet", index=False)
        if args.check in ("teammate", "all"):
            tuned_path = forecast.choose_tuned(tidy, args.tuned)
            if tuned_path is not None:
                statmodel.load_tuned(tuned_path)
            t = teammate_check(tidy, args.draws, tuned_path is not None)
            print(t.T.to_string(float_format=fmt, header=False))
            t.to_parquet(out_dir / "scenario_check_teammate.parquet", index=False)
        return 0
    if args.as_of is None or not args.player:
        raise SystemExit("--as-of and --player are required (or use --check)")
    if not (args.starts or args.sits or args.teammate_out):
        raise SystemExit("name a scenario: --starts, --sits or --teammate-out")
    return run_scenario(args)


if __name__ == "__main__":
    sys.exit(main())
