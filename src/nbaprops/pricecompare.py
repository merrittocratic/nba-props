"""Our chance of an over against the sportsbook's fair chance, on the same posted prop lines.

    uv run --group model python -m nbaprops.pricecompare --tidy-dir data/tidy_long
        [--draws 2000] [--workers 6] [--cache-dir DIR] [--no-figure]

Step 2 work (tie the predictions to markets). The model never takes a line as an input: our
chance comes from the stat model's walk-forward predictions and the simulation of
nbaprops.simulate, read off at the posted line afterwards. Catalog Part M (M1 to M3).

Seasons. Fold "validation" is 2024-25 (ESPN season 2025): every score here is on it. Fold "dev"
is 2023-24 (season 2024) and is used for one thing only: fitting the blend weight. Prop rows are
read with a commence-time filter (2023-08-01 to before 2025-07-01) inside the parquet read, so
nothing after 2024-25 is ever loaded. Nothing is refitted or re-tuned on 2024-25.

Our chance (the same machinery as nbaprops.likelihoods --check)
  Models: the AHEAD model (walkforward_ahead.parquet, the file likelihoods --check uses; no late
  groups) and the TIP-OFF model (walkforward.parquet; all 12 groups). Both are the fixed-setting
  walk-forward files; the tuned ahead file is not used, to stay on likelihoods' rows.
  Simulation parameters: simulate.fit_params on the walk fold (2020-21 to 2023-24) for the
  validation rows, exactly as likelihoods --check; on 2020-21 to 2022-23 for the dev rows.
  Draws: forecast.iter_draws over the fold's rows in file order (seed 42 by chunk), version B
  (the lead) and version A beside it, 2,000 draws. A and B share the points draws by design, so
  their points chances are identical. Each row's draws are reduced to a survival table
  S(k) = share of draws with total >= k, k = 0..TOP (likelihoods.chance_from_draws read off at
  every whole number); nothing else is kept. On the validation rows, ahead model, version B, the
  survival table equals likelihood_check_validation.parquet at every ladder mark (checked in the
  run, written to the notes file).
  Over rule (likelihoods'): over = total strictly more than the line. A half-point line has no
  push. On a whole-number line (1% of main lines) a total equal to the line is a push and the
  bet is refunded, so the book's fair chance is the chance of over given no push; ours is put
  in the same form, P(over) / (P(over) + P(under)), and push rows are left out of every score
  (both sides lose the same rows).

The book's fair chance
  Source odds_api_hist (main markets: points, rebounds, assists, threes, points+rebounds,
  points+rebounds+assists), kinds open, morning and close. One snapshot per game and kind.
  Kept: snapshot before the commence time and before the ESPN tip time, the book's last update
  before the commence time, both prices present, line above 0, not a DFS site (features.DFS,
  whose prices are placeholders). Main line: per book, kind, player-game and market, the line
  whose fair chance is nearest 50% (features.main_lines; ties to the lower line). Vig removal,
  per book and line: proportional (the lead) p = io / (io + iu) with io, iu the implied chances
  of the two American prices; power (beside it) p = io^k with k solving io^k + iu^k = 1. Vig =
  io + iu - 1.
  Consensus per player-game, market, line and timing: the median fair chance of the books at
  that line. The HEADLINE row per player-game, market and timing is the consensus at the modal
  line (the line most books hang; ties to the line nearest the median of the books' lines, then
  the lower line), as features.market_rows does. Per-book rows are kept beside it.
  Alternate lines (odds_api_alt_hist) carry an under price on 7% of rows (FanDuel 39%, almost no
  other book), so the vig cannot be removed line by line on the rest; only alternate rows with
  both prices are scored, in their own table, never in the headline.
  Timing: the ahead model is written one to three days ahead, so its nearest comparison is the
  open, labelled "fair" in the pairing column. What "open" is (backfill.find_open): the first
  15-minute point, inside the 30 hours before tip, at which any US book had a points line for the
  game; one snapshot per game. It is not each book's first price: a book that posted later has no
  open row, and where lines were already up 30 hours out the snapshot sits at that cap
  (share_at_30h_cap in the timing file). What the ahead model holds for a walk-forward row:
  box scores and play-by-play through the previous game of the player, his team and tonight's
  opponent, the schedule (rest, home), and the fact that he played tonight (a row exists only
  then, and rest_days and team_games_missed are counted up to tonight). The book's line is void
  if he does not play, so both sides are conditional on his playing. The tip-off model's nearest
  comparison is the close (about an hour before tip), but it is not clean, for two reasons. Its
  availability and teammates-out groups hold tonight's starting five and who was out as read
  from the box score after the game (later than any pre-game snapshot). Its game-market group is
  the game's closing spread and total from the same hour as the close snapshot: market
  information, though never a prop line. So it is labelled "nearest, model later".
  Every model is scored at every timing. Diagnostics: the rows where the previous game of his
  team or of the opponent had not ended at the snapshot (prev_game_open, tip + PREV_GAME_HOURS;
  the walk-forward features hold both), the rows where neither team played the night before
  (both_rested), and the rows where his start status differs from his previous game
  (start_changed, from features_wide).

Rows. Players who did not play have no outcome and are dropped from both sides: status dnp (in
the box score, did not play) and status absent (not in the box score; these are the rows "not
matched to an ESPN player", every one of them). Player-games with no walk-forward row go too. The
funnel file counts each drop and the voids file counts the dropped player-game-markets by timing
and status with their mean fair chance. This is the one outcome-dependent row choice; it cannot
be undone (no outcome exists) and it is the same for the book and for us. Every score is on the
same rows for every chance it lists.

Scores (validation, headline consensus rows unless named): log loss (chances clipped to
[0.00025, 0.99975], half a draw from 0 and 1; book chances never reach the clip), Brier, and
calibration by 10-point chance bins (0-10% ... 90-100%). Chances: book (proportional), book
(power), 50/50, ours (ahead and tip-off, B and A), and a blend: logit(p) = w logit(ours) +
(1 - w) logit(book), w on a 0.01 grid fitted by log loss on the dev season's headline rows for
each model and timing (version B), then applied unchanged to 2024-25.
Disagreement: d = ours - book (points of chance) by market, minutes tier (predicted minutes
under 15, 15 to under 28, 28 and over), line band (catalog A4's bands), book and timing; rows
where |d| >= 5, 10, 15, 20 points and which side was closer (log loss, and the share that went
over against both chances). Under lean: share over minus the mean chance, for the book and for
us, on the same rows.
Points scale: on half-point headline rows, the mean miss of the line against the mean miss of
our half-point estimate (statmodel's rule: the k + 0.5 whose cdf is nearest 50%); the log loss
gap; t, the shift in points that moves our range until its chance at the line equals the book's
(t > 0: the book expects more); and sigma, the sd of random line errors (normal, 20 fixed
quantiles, our shape shifted by t) that would raise the book's log loss to ours.
Returns (a secondary table, never the headline): a flat 1-unit stake on our side at that book's
posted price on per-book main rows where |d| >= X (d against that book's own fair chance, never
the consensus), mean return per unit staked with a standard error clustered by game and one
clustered by date; every over and every under beside it for the vig, and same_sides_blind, the
return of the same mix of overs and unders staked without a model. Both seasons are listed
(nothing here is fitted on either). pricecompare_returns_split.csv splits the ahead model's open
bets at |d| >= 10 points by side, market, month, book, hours and rest. Pushes return 0. An open
price is a posted price, not a bet that could have been placed at size.

Outputs, all in <tidy-dir>: pricecompare_rows.parquet (one row per fold, line type, timing,
book or "consensus", player-game, market and line: both fair chances, all our chances, the
blend, the outcome), and CSVs pricecompare_{funnel, voids, timing, vig, scores, calibration,
fixed_marks, blend, books, disagree, gaps, lean, points, returns, returns_split, alt}.csv,
pricecompare_notes.json; the figure
eda/figures/m2_pricecompare_calibration.html when plotly is installed (not committed).
seed 42; a rerun repeats exactly. --cache-dir keeps the survival tables between runs.

Expected (written 2026-12-10, before the first scoring run).
M1. Vig at the main line about 6.8% at the close (catalog A2), the same or a little more at the
open (7% to 8%). Proportional and power differ by under 1 point of chance on average, more on
lopsided prices; their log losses within 0.0005 of each other. The book's fair chance scores a
log loss of about 0.687 at the close (baseline module: 0.68745 on the test seasons) and slightly
worse at the open (about 0.689); 50/50 is 0.6931.
M2. Our chances are worse than the book's at every timing, for both models: log loss 0.695 to
0.705, at or above 50/50, because the line already sits near the middle and our differences
from it are mostly noise. The tip-off model is closer to the book than the ahead model. The
ahead model's gap is smallest at the open (its fair pairing) and largest at the close. Our
chances are calibrated against the outcome (within 2 points per bin in the middle bins, wider
at the extremes where few rows sit). The blend weight on ours is small, 0.05 to 0.25, and the
blend beats the book by 0.0005 or less at the open and by nothing at the close. Version A is
level with B (identical on points).
M3. d has mean near 0 (within 2 points) and an sd of 8 to 12 points; wider on points and the
combined totals than on threes, and widest for bench players (predicted minutes under 15).
Where |d| >= 10 points the outcome sits between the two chances, nearer the book (about a
third of the way toward ours); the book's log loss is lower there. The under lean (overs 1 to
1.9 points short of the book's fair chance) does not show in our chances: share over minus our
mean chance within 1 point, by market. In points: our half-point estimate misses by 2% to 4%
more than the line at the close (ahead), 1% to 2% (tip-off); t has a mean within 0.5 points of
0 and a mean size of 1.5 to 2.5 points on points; sigma about 2 to 3 points on points. Flat
stakes on our side return about -4% to -8% at every threshold, no better at larger gaps.

Observed (2026-12-10; 2,000 draws; 412 s, 10.7 GB peak; a fresh rerun gave byte-identical files;
survival tables equal likelihood_check_validation.parquet at 1,328,455 chances, largest gap 3e-08).
Rows: 243,081 headline rows in 2024-25 (open 55,395, morning 83,371, close 104,315; 18,493
player-games); no whole-number main line is left in 2024-25, so no push. The open is a median 22.6
hours before tip (94.2% at 18 hours or more) with 1.72 books per row (close 4.36).
M1 as expected: vig 7.02% open, 6.88% morning, 6.80% close; proportional and power within 0.0001 of
log loss; book log loss 0.68794 open, 0.68707 morning, 0.68645 close.
M2, log loss, all markets: ahead B 0.69084 open (fair pairing, 0.00289 behind the book, se
0.00113), 0.69941 close; tip-off B 0.68587 open, 0.68920 close; ahead A 0.69103 open. Blend weights
(fitted on 2023-24) 0.25 to 0.50; ahead blend at the open 0.68550 (0.00244 ahead of the book, se
0.00042), at the close 0.68618 (level within one se). Against expectation: the ahead model beats
50/50 at the open and is only 0.4% behind the open book (ahead of it on assists); the tip-off
model beats the book at the open and morning, mostly where the starting lineup changed (close,
7,226 changed rows: 0.67138 against 0.68684); our chances are too far from 50% given the line
(ahead, close: stated 30-40% happens 44.0%, stated 60-70% happens 55.6%).
M3: d (ahead, B) mean -1.38 points at the open, -1.87 at the close, sd 8.30 and 9.00; points and
combined totals -2.2 to -3.2, bench -7.9 to -11.5. At |d| >= 10 the book is closer; the share over
sits 0.29 to 0.43 of the way toward ours at the open, 0.12 to 0.19 at the close. The book's under
lean (-1.01 points at the close) is not in ours; ours understates overs on points by 2.36 points
and overstates threes by 1.43 at the close. Points: ahead model's half-point estimate misses 2.65%
more than the closing line on points (0.90% at the open; tip-off 0.95%); sigma 1.25 points at the
close. Returns (secondary): every over -8.44%, every under -4.40% at the close; our side at |d| >=
10, ahead model, +4.23% (se 1.46%) at the open and -0.86% (se 0.90%) at the close. Catalog Part M
has the tables, the review and the decision.

Review (2026-12-10, a second pass by a reviewer; catalog Part M, Review). Expected before the
rescore: every number above unchanged; with the opponent's previous game counted, about 583 open
rows flagged instead of 204 and the open scores without them the same to four places; the open
return present in 2023-24 with the same sign and on rows where neither team played the night
before; our chances on likelihoods' fixed marks within 2 points per bin on the same player-games.
Observed: all held. prev_game_open is 583 open rows (team 204, opponent 426); without them ours
is 0.69091 against the book's 0.68793. 20.1% of open rows sit at the 30-hour cap. No leak found
in the ahead/open pairing. The open return at |d| >= 10 is +4.23% (se 1.46% by game, 1.32% by
date) in 2024-25 and +6.51% (se 1.52%, 1.60%) in 2023-24; +4.04% where both teams were rested;
all of it from the under side in 2024-25 (unders +6.97%, overs -1.66%). On fixed marks our
stated 30-40% happens 34.6% to 34.8% and 60-70% happens 65.7% to 66.4%: the ranges are
calibrated, and the gap "at the line" is what knowing the book's line does to any forecast.
Added: prev_games (opponent, both_rested), the voids, fixed_marks and returns_split files, the
date-clustered error, the blind same-sides return, both seasons in the returns file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import special

from nbaprops import forecast, likelihoods, simulate
from nbaprops.features import DFS, implied, profit
from nbaprops.statmodel import STATS

MAIN_SOURCE, ALT_SOURCE = "odds_api_hist", "odds_api_alt_hist"
MAIN_MARKETS = {
    "player_points": "pts",
    "player_rebounds": "reb",
    "player_assists": "ast",
    "player_threes": "fg3m",
    "player_points_rebounds": "pts+reb",
    "player_points_rebounds_assists": "pts+reb+ast",
}
ALT_MARKETS = {
    "player_points_alternate": "pts",
    "player_rebounds_alternate": "reb",
    "player_assists_alternate": "ast",
    "player_threes_alternate": "fg3m",
}
SERIES = ["pts", "reb", "ast", "fg3m", "pts+reb", "pts+reb+ast"]
TIMINGS = ["open", "morning", "close"]
START = pd.Timestamp("2023-08-01", tz="UTC")  # the dev season starts here
END = pd.Timestamp("2025-07-01", tz="UTC")  # nothing at or after this commence time is read
SEASON_SPLIT = pd.Timestamp("2024-08-01", tz="UTC")  # 2023-24 before, 2024-25 from here
FOLDS = {2024: "dev", 2025: "validation"}
DEV_FIT = (2021, 2022, 2023)
MODELS = {"ahead": "walkforward_ahead.parquet", "tipoff": "walkforward.parquet"}
VERSIONS = ["B", "A"]
DRAWS = 2000
EPS = 0.5 / DRAWS
TOP = {"pts": 100, "reb": 45, "ast": 35, "fg3m": 20, "pts+reb": 120, "pts+reb+ast": 140}
GAPS = [0.05, 0.10, 0.15, 0.20]
PREV_GAME_HOURS = 3.0  # a game is taken as over this long after its tip
REST_HOURS = 40.0  # previous game this long before tonight's tip: not the night before
OPEN_CAP_HOURS = 29.9  # the backfill looks back 30 hours; an open at the cap is not a first price
CHANCE_EDGES = np.round(np.linspace(0, 1, 11), 2)
TIER_EDGES = [-np.inf, 15.0, 28.0, np.inf]
TIER_NAMES = ["under 15", "15 to 28", "28 and over"]
# Catalog A4's line bands (a band includes its lower edge).
BANDS = {
    "pts": [10, 15, 20, 25],
    "reb": [3, 5, 7, 9],
    "ast": [2, 4, 6, 8],
    "fg3m": [1, 2, 3],
    "pts+reb": [15, 20, 25, 30],
    "pts+reb+ast": [15, 20, 25, 30, 35],
}
NOISE_Z = special.ndtri((np.arange(20) + 0.5) / 20)
SIGMA_MAX = 15.0
GRID_W = np.round(np.arange(0, 1.0001, 0.01), 2)
PAIRING = {
    ("ahead", "open"): "fair",
    ("ahead", "morning"): "book later",
    ("ahead", "close"): "book later",
    ("tipoff", "open"): "model later",
    ("tipoff", "morning"): "model later",
    ("tipoff", "close"): "nearest, model later",
}
OURS = [f"{m}_{v}" for m in MODELS for v in VERSIONS]  # ahead_B, ahead_A, tipoff_B, tipoff_A
PG = ["espn_game_id", "espn_player_id", "market"]


# --------------------------------------------------------------------------- prices


def devig_proportional(io: np.ndarray, iu: np.ndarray) -> np.ndarray:
    """Fair over chance, proportional method: io / (io + iu)."""
    io, iu = np.asarray(io, float), np.asarray(iu, float)
    return io / (io + iu)


def devig_power(io: np.ndarray, iu: np.ndarray, iters: int = 80) -> np.ndarray:
    """Fair over chance, power method: io^k with k solving io^k + iu^k = 1 (bisection)."""
    io, iu = np.asarray(io, float), np.asarray(iu, float)
    lo, hi = np.full(io.shape, 0.01), np.full(io.shape, 50.0)
    for _ in range(iters):
        k = (lo + hi) / 2
        f = io**k + iu**k - 1  # falls as k rises
        lo, hi = np.where(f > 0, k, lo), np.where(f > 0, hi, k)
    k = (lo + hi) / 2
    a, b = io**k, iu**k
    return a / (a + b)


def add_prices(po: pd.DataFrame) -> pd.DataFrame:
    io, iu = implied(po.over_price), implied(po.under_price)
    return po.assign(
        vig=io + iu - 1, fair=devig_proportional(io, iu), fair_power=devig_power(io, iu)
    )


def main_lines(po: pd.DataFrame) -> pd.DataFrame:
    """Each book's main line per kind and player-game-market: fair chance nearest 50% (ties to
    the lower line). Chosen from prices only."""
    po = po.assign(dist=(po.fair - 0.5).abs())
    keys = ["book", "timing", *PG]
    po = po.sort_values([*keys, "dist", "point"], kind="mergesort")
    return po.drop_duplicates(keys).drop(columns="dist")


def consensus(main: pd.DataFrame) -> pd.DataFrame:
    """One row per timing, player-game, market and line: the books' median fair chance. The
    modal line per timing and player-game-market is flagged (most books; ties to the line
    nearest the median line, then the lower line)."""
    keys = ["timing", *PG]
    con = (
        main.groupby([*keys, "point"], observed=True)
        .agg(
            n_books=("book", "size"),
            fair=("fair", "median"),
            fair_power=("fair_power", "median"),
            vig=("vig", "mean"),
            hours=("hours", "first"),
            snapshot_ts=("snapshot_ts", "first"),
        )
        .reset_index()
    )
    med = main.groupby(keys, observed=True).point.median().rename("med_line").reset_index()
    con = con.merge(med, on=keys)
    con["off"] = (con.point - con.med_line).abs()
    order = con.sort_values(
        [*keys, "n_books", "off", "point"], ascending=[True] * len(keys) + [False, True, True]
    )
    modal = order.drop_duplicates(keys)[[*keys, "point"]].assign(modal=True)
    con = con.merge(modal, on=[*keys, "point"], how="left")
    con["modal"] = con.modal.fillna(False).astype(bool)
    return con.drop(columns=["med_line", "off"])


# --------------------------------------------------------------------------- loading


def read_props(path: Path, start=START, end=END) -> pd.DataFrame:
    """Main and alternate pre-game rows with a commence time in [start, end); the filter is
    applied inside the read, so nothing outside it is loaded."""
    cols = [
        "source", "kind", "snapshot_ts", "commence_time", "last_update", "book", "market",
        "point", "over_price", "under_price", "espn_game_id", "espn_player_id",
        "player_key", "player_status", "actual",
    ]  # fmt: skip
    flt = (
        (ds.field("commence_time") >= start)
        & (ds.field("commence_time") < end)
        & ds.field("source").isin([MAIN_SOURCE, ALT_SOURCE])
        & ds.field("kind").isin(TIMINGS)
        & ds.field("market").isin([*MAIN_MARKETS, *ALT_MARKETS])
    )
    po = ds.dataset(path).to_table(columns=cols, filter=flt).to_pandas()
    for c in ("source", "kind", "book", "market", "player_status"):
        po[c] = po[c].astype(str)
    po = po[(po.commence_time >= start) & (po.commence_time < end)]  # belt and braces
    po = po.rename(columns={"kind": "timing"})
    po["line_type"] = np.where(po.source == MAIN_SOURCE, "main", "alt")
    po["market"] = po.market.map({**MAIN_MARKETS, **ALT_MARKETS})
    return po.reset_index(drop=True)


def void_table(po: pd.DataFrame) -> pd.DataFrame:
    """Priced main rows just before the unmatched and did-not-play drops, by season, timing and
    player status (played; dnp = in the box score without playing; absent = not in the box
    score, which also leaves him unmatched; no_game): book-lines, player-game-markets (by the
    prop table's player key) and the mean fair chance of each book's main line. Shows what the
    two drops remove; a row without a played game has no outcome to score."""
    m = po[po.line_type == "main"]
    if len(m) == 0:
        return pd.DataFrame()
    m = add_prices(m.assign(espn_game_id=m.espn_game_id.fillna("")))
    keys = ["espn_game_id", "player_key", "market"]
    m = m.assign(dist=(m.fair - 0.5).abs())
    m = m.sort_values(["book", "timing", *keys, "dist", "point"], kind="mergesort")
    m = m.drop_duplicates(["book", "timing", *keys])
    m = m.assign(season=np.where(m.commence_time < SEASON_SPLIT, 2024, 2025))
    out = []
    for (season, timing, status), g in m.groupby(["season", "timing", "player_status"]):
        out.append(
            {
                "fold": FOLDS[int(season)],
                "timing": timing,
                "player_status": status,
                "book_lines": len(g),
                "player_game_markets": int(g[keys].drop_duplicates().shape[0]),
                "matched_share": float(g.espn_player_id.notna().mean()),
                "mean_fair": float(g.fair.mean()),
                "mean_vig": float(g.vig.mean()),
            }
        )
    res = pd.DataFrame(out)
    tot = res.groupby(["fold", "timing"]).player_game_markets.transform("sum")
    return res.assign(share_of_player_game_markets=res.player_game_markets / tot)


def clean_props(
    po: pd.DataFrame, tips: pd.Series, funnel: list, voids: list | None = None
) -> pd.DataFrame:
    """Pre-game, priced, matched, played rows. tips: ESPN tip time by espn_game_id. Every drop
    is counted in funnel (list of dicts). voids, if given, receives void_table of the rows as
    they stand just before the unmatched and did-not-play drops."""

    def step(name: str, keep) -> None:
        nonlocal po
        before = po.groupby("line_type").size()
        po = po[keep]
        after = po.groupby("line_type").size()
        for lt in ("main", "alt"):
            funnel.append(
                {
                    "step": name,
                    "line_type": lt,
                    "dropped": int(before.get(lt, 0) - after.get(lt, 0)),
                    "left": int(after.get(lt, 0)),
                }
            )

    for lt in ("main", "alt"):
        n = int((po.line_type == lt).sum())
        funnel.append({"step": "read (2023-08-01 to 2025-06-30)", "line_type": lt,
                       "dropped": 0, "left": n})  # fmt: skip
    tip = pd.to_datetime(po.espn_game_id.map(tips.to_dict()), utc=True)
    step(
        "snapshot at or after commence or ESPN tip, or last update at or after commence",
        (po.snapshot_ts < po.commence_time)
        & (tip.isna() | (po.snapshot_ts < tip))
        & (po.last_update.isna() | (po.last_update < po.commence_time)),
    )
    step("DFS site (placeholder prices)", ~po.book.isin(DFS))
    step("missing over or under price", po.over_price.notna() & po.under_price.notna())
    step("line not above 0", po.point > 0)
    if voids is not None:
        voids.append(void_table(po))
    step("player not matched to an ESPN id", po.espn_player_id.notna() & po.espn_game_id.notna())
    step("did not play (void: absent or dnp)", po.player_status == "played")
    po = po.assign(hours=(po.commence_time - po.snapshot_ts).dt.total_seconds() / 3600)
    return po.reset_index(drop=True)


# --------------------------------------------------------------------------- our chances


def survival_from_totals(total: np.ndarray, top: int) -> np.ndarray:
    """(n, top + 2) table S[i, k] = share of row i's draws with total >= k, k = 0..top + 1
    (the last column holds everything above top)."""
    n, n_draws = total.shape
    t = np.clip(total, 0, top + 1) + (top + 2) * np.arange(n)[:, None]
    hist = np.bincount(t.ravel(), minlength=n * (top + 2)).reshape(n, top + 2)
    return (hist[:, ::-1].cumsum(axis=1)[:, ::-1] / n_draws).astype(np.float32)


def survival_tables(
    params: simulate.Params, pm: np.ndarray, rate: np.ndarray, n_draws: int, version: str
) -> dict[str, np.ndarray]:
    """Survival table per series for every row, from forecast.iter_draws (likelihoods' draws)."""
    parts: dict[str, list[np.ndarray]] = {s: [] for s in SERIES}
    for _, minutes, counts in forecast.iter_draws(params, pm, rate, n_draws, version):
        for s in SERIES:
            total = likelihoods.series_total(minutes, counts, s)
            parts[s].append(survival_from_totals(total, TOP[s]))
    return {s: np.concatenate(v) for s, v in parts.items()}


def chance_from_survival(surv: np.ndarray, idx: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Chance of over (total > line) given no push, for rows idx of a survival table. On a
    half-point line this is S(floor + 1); on a whole line P(over) / (P(over) + P(under))."""
    top = surv.shape[1] - 2
    line = np.asarray(line, float)
    over = surv[idx, np.minimum(np.floor(line).astype(int) + 1, top + 1)].astype(float)
    under = 1.0 - surv[idx, np.minimum(np.ceil(line).astype(int), top + 1)].astype(float)
    both = over + under
    return np.where(both > 0, over / np.where(both > 0, both, 1.0), 0.5)


def half_point(surv: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """statmodel's half-point estimate: k + 0.5 with cdf(k) = P(total <= k) nearest 50%."""
    cdf = 1.0 - surv[idx, 1:].astype(float)  # cdf(k) for k = 0..top
    return np.abs(cdf - 0.5).argmin(axis=1) + 0.5


def ours_at(surv: np.ndarray, idx: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Our chance of finishing above x for any real x: straight lines between the half-point
    values F(k - 0.5) = S(k); 1 below -0.5, flat above the top."""
    top = surv.shape[1] - 2
    pos = np.clip(np.asarray(x, float) + 0.5, 0.0, top + 1.0)
    j = np.minimum(np.floor(pos).astype(int), top)
    frac = pos - j
    a = surv[idx, j].astype(float)
    b = surv[idx, j + 1].astype(float)
    return a + frac * (b - a)


def shift_to_match(surv: np.ndarray, idx: np.ndarray, line, p_book) -> np.ndarray:
    """t: points to move our range so its chance at the line equals p_book (t > 0: the book
    expects more). Uses ours_at's straight lines; capped at the table's ends."""
    s = surv[idx].astype(float)
    p = np.asarray(p_book, float)[:, None]
    top = s.shape[1] - 2
    below = s <= p
    k = np.where(below.any(axis=1), below.argmax(axis=1), top + 1)
    k = np.maximum(k, 1)
    rows = np.arange(len(s))
    hi, lo = s[rows, k - 1], s[rows, k]
    frac = np.where(hi > lo, (hi - p[:, 0]) / np.where(hi > lo, hi - lo, 1.0), 0.0)
    x = (k - 1 - 0.5) + np.clip(frac, 0.0, 1.0)
    return np.asarray(line, float) - x


def _job(args):
    """One survival run (for the process pool)."""
    key, params, pm, rate, n_draws, version = args
    return key, survival_tables(params, pm, rate, n_draws, version)


def model_rows(tidy: Path) -> dict[str, pd.DataFrame]:
    """Walk-forward rows per model, seasons through 2025 only (filtered in the read)."""
    out = {}
    for model, name in MODELS.items():
        wf = pd.read_parquet(tidy / name, filters=[("season", "<=", 2025)])
        out[model] = wf[wf.season <= 2025].reset_index(drop=True)
    return out


def fold_frames(wf: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """(rows fitted on, rows drawn for) per fold. validation: likelihoods --check exactly."""
    walk = wf[wf.fold == "walk"].reset_index(drop=True)
    val = wf[wf.fold == "validation"].reset_index(drop=True)
    dev_fit = walk[walk.season.isin(DEV_FIT)].reset_index(drop=True)
    dev = wf[wf.season == 2024].reset_index(drop=True)
    return {"validation": (walk, val), "dev": (dev_fit, dev)}


def all_survival(
    frames: dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame]]],
    n_draws: int,
    workers: int,
    cache: Path | None,
) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
    """Survival tables keyed (model, fold, version): validation B and A, dev B."""
    jobs = []
    out = {}
    for model, folds in frames.items():
        for fold, (fit, held) in folds.items():
            versions = VERSIONS if fold == "validation" else ["B"]
            params = simulate.fit_params(fit.assign(fold="walk"))
            pm = held.pred_minutes.to_numpy(float)
            rate = held[[f"pred_rate36_{s}" for s in STATS]].to_numpy(float)
            for v in versions:
                key = (model, fold, v)
                path = cache / f"surv_{model}_{fold}_{v}_{n_draws}.npz" if cache else None
                if path is not None and path.exists():
                    with np.load(path) as z:
                        out[key] = {s: z[s.replace("+", "_")] for s in SERIES}
                    continue
                jobs.append((key, params, pm, rate, n_draws, v))
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
            for key, tables in ex.map(_job, jobs):
                out[key] = tables
                if cache is not None:
                    cache.mkdir(parents=True, exist_ok=True)
                    path = cache / f"surv_{key[0]}_{key[1]}_{key[2]}_{n_draws}.npz"
                    np.savez(path, **{s.replace("+", "_"): a for s, a in tables.items()})
    return out


def check_against_likelihoods(tidy: Path, surv: dict[str, np.ndarray]) -> dict:
    """Largest gap between our survival table (ahead, validation, B) and likelihoods' check
    file at every ladder mark, if that file exists."""
    path = tidy / likelihoods.CHECK_FILE
    if not path.exists():
        return {"checked": False}
    lk = pd.read_parquet(path, columns=["series", "at_least", "chance"])
    worst, n = 0.0, 0
    for (series, k), g in lk.groupby(["series", "at_least"], sort=False):
        if series not in surv:
            continue
        ours = surv[series][:, int(k)].astype(float)
        worst = max(worst, float(np.abs(ours - g.chance.to_numpy(float)).max()))
        n += len(g)
    return {"checked": True, "chances_compared": n, "largest_gap": worst}


# --------------------------------------------------------------------------- scoring helpers


def clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def log_loss(y, p) -> float:
    p, y = clip(p), np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(y, p) -> float:
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def logit(p) -> np.ndarray:
    p = clip(p)
    return np.log(p / (1 - p))


def blend(ours, book, w: float) -> np.ndarray:
    return special.expit(w * logit(ours) + (1 - w) * logit(book))


def fit_blend(y, ours, book) -> tuple[float, float]:
    """Weight on ours (0.01 grid) with the lowest log loss, and that log loss."""
    losses = [log_loss(y, blend(ours, book, w)) for w in GRID_W]
    i = int(np.argmin(losses))
    return float(GRID_W[i]), float(losses[i])


def clustered_mean_se(x: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """Mean and its standard error with clusters (game)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    m = x.mean()
    s = pd.Series(x - m).groupby(np.asarray(groups)).sum().to_numpy()
    return float(m), float(np.sqrt((s**2).sum()) / len(x))


def chance_bin(p: np.ndarray) -> pd.Categorical:
    lo, hi = CHANCE_EDGES[:-1], CHANCE_EDGES[1:]
    labels = [f"{int(a * 100)}-{int(b * 100)}%" for a, b in zip(lo, hi, strict=True)]
    return pd.cut(np.asarray(p, float), CHANCE_EDGES, labels=labels, include_lowest=True)


def tier_of(pred_minutes) -> pd.Categorical:
    return pd.cut(np.asarray(pred_minutes, float), TIER_EDGES, labels=TIER_NAMES, right=False)


def band_of(series: pd.Series, line: pd.Series) -> pd.Series:
    """Catalog A4's line band names ("under 10", "10 to <15", ..., "25+")."""
    out = pd.Series("", index=line.index, dtype=object)
    for s, cuts in BANDS.items():
        m = series == s
        names = [f"under {cuts[0]}"]
        names += [f"{a} to <{b}" for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
        names += [f"{cuts[-1]}+"]
        idx = np.searchsorted(np.asarray(cuts, float), line[m].to_numpy(float), side="right")
        out[m] = np.asarray(names, dtype=object)[idx]
    return out


# --------------------------------------------------------------------------- build the rows


def attach_ours(
    rows: pd.DataFrame,
    frames: dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame]]],
    surv: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Add pred minutes, our chances, our half-point estimates and the outcome. Rows whose
    player-game has no walk-forward row in both models are dropped."""
    rows = rows.reset_index(drop=True)
    pos = {}
    for model, folds in frames.items():
        parts = []
        for fold, (_, held) in folds.items():
            parts.append(
                held[["espn_game_id", "espn_player_id"]].assign(
                    fold=fold, **{f"pos_{model}": np.arange(len(held))}
                )
            )
        pos[model] = pd.concat(parts, ignore_index=True)
    keys = ["espn_game_id", "espn_player_id"]
    rows = rows.drop(columns=["fold"], errors="ignore")
    rows = rows.merge(pos["ahead"], on=keys, how="inner")
    rows = rows.merge(pos["tipoff"], on=[*keys, "fold"], how="inner")
    rows["pred_minutes_ahead"] = np.nan
    rows["pred_minutes_tipoff"] = np.nan
    rows["actual"] = np.nan
    rows["player_name"] = ""
    rows["season"] = 0
    for c in OURS:
        rows[c] = np.nan
    for model in MODELS:
        rows[f"half_{model}"] = np.nan
    for fold in FOLDS.values():
        fm = (rows.fold == fold).to_numpy()
        for model, folds in frames.items():
            held = folds[fold][1]
            p = rows.loc[fm, f"pos_{model}"].to_numpy(int)
            rows.loc[fm, f"pred_minutes_{model}"] = held.pred_minutes.to_numpy(float)[p]
            if model == "ahead":
                rows.loc[fm, "player_name"] = held.player_name.astype(str).to_numpy()[p]
                rows.loc[fm, "season"] = held.season.to_numpy(int)[p]
                for s in SERIES:
                    sm = fm & (rows.market == s).to_numpy()
                    ps = rows.loc[sm, "pos_ahead"].to_numpy(int)
                    total = held[likelihoods.parts_of(s)].sum(axis=1).to_numpy(float)
                    rows.loc[sm, "actual"] = total[ps]
            for v in VERSIONS:
                key = (model, fold, v)
                if key not in surv:
                    continue
                for s in SERIES:
                    sm = fm & (rows.market == s).to_numpy()
                    ps = rows.loc[sm, f"pos_{model}"].to_numpy(int)
                    line = rows.loc[sm, "point"].to_numpy(float)
                    rows.loc[sm, f"{model}_{v}"] = chance_from_survival(surv[key][s], ps, line)
                    if v == "B":
                        rows.loc[sm, f"half_{model}"] = half_point(surv[key][s], ps)
    rows["push"] = rows.actual == rows.point
    rows["over"] = (rows.actual > rows.point).astype(np.int8)
    return rows


def prev_games(rows: pd.DataFrame, frames) -> pd.DataFrame:
    """Per row of `rows`, from the walk-forward rows' teams and tip times:
    prev_game_open_team / _opp: the previous game of the player's team / of tonight's opponent
    had not ended (its tip + PREV_GAME_HOURS) at the snapshot. The walk-forward features hold
    both teams' previous games (team and opponent groups), the book's snapshot held neither.
    prev_game_open: either. (A player's own previous game is later than his team's only
    after a trade; no 2024-25 open row is flagged by it alone.)
    both_rested: both teams' previous games tipped REST_HOURS or more before tonight's tip (no
    game the night before for either), so every feature is older than any open snapshot."""
    wf = pd.concat(
        [held for folds in frames["ahead"].values() for held in folds], ignore_index=True
    )
    pg = wf.drop_duplicates(["espn_game_id", "espn_player_id"])[
        ["espn_game_id", "espn_player_id", "team", "opponent", "tip_utc"]
    ]
    games = wf.drop_duplicates(["team", "espn_game_id"]).sort_values(["team", "tip_utc"])
    games = games.assign(prev_tip=games.groupby("team").tip_utc.shift())
    prev = games[["team", "espn_game_id", "prev_tip"]]
    k = rows[["espn_game_id", "espn_player_id", "snapshot_ts"]].merge(
        pg, on=["espn_game_id", "espn_player_id"], how="left"
    )
    k = k.merge(prev, on=["team", "espn_game_id"], how="left")
    k = k.merge(
        prev.rename(columns={"team": "opponent", "prev_tip": "opp_prev_tip"}),
        on=["opponent", "espn_game_id"],
        how="left",
    )
    ended = pd.Timedelta(hours=PREV_GAME_HOURS)
    team = (k.prev_tip + ended > k.snapshot_ts).fillna(False).to_numpy(bool)
    opp = (k.opp_prev_tip + ended > k.snapshot_ts).fillna(False).to_numpy(bool)
    rest = pd.Timedelta(hours=REST_HOURS)
    rested = (k.prev_tip.isna() | (k.tip_utc - k.prev_tip >= rest)) & (
        k.opp_prev_tip.isna() | (k.tip_utc - k.opp_prev_tip >= rest)
    )
    return pd.DataFrame(
        {
            "prev_game_open_team": team,
            "prev_game_open_opp": opp,
            "prev_game_open": team | opp,
            "both_rested": rested.to_numpy(bool),
        },
        index=rows.index,
    )


def start_change(tidy: Path) -> pd.DataFrame:
    """Whether his start status tonight differs from his previous game (features_wide's
    `starting`, read from tonight's lineup, against `started_last`). A diagnostic only: the
    tip-off model sees `starting`; the close snapshot comes before lineups are out."""
    fw = pd.read_parquet(
        tidy / "features_wide.parquet",
        columns=["espn_game_id", "espn_player_id", "season", "starting", "started_last"],
        filters=[("season", "in", list(FOLDS))],
    )
    fw = fw[fw.season.isin(list(FOLDS))].drop_duplicates(["espn_game_id", "espn_player_id"])
    changed = (fw.starting != fw.started_last) & fw.starting.notna() & fw.started_last.notna()
    out = fw[["espn_game_id", "espn_player_id"]].assign(start_changed=changed.to_numpy())
    return out.astype({"espn_game_id": str, "espn_player_id": str})


def build_rows(
    tidy: Path, frames, surv, funnel: list, voids: list | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows table, per-book main rows before consensus with timing facts)."""
    games = pd.read_parquet(
        tidy / "games.parquet", columns=["espn_game_id", "tip_utc", "game_date_et"]
    )
    games = games.drop_duplicates("espn_game_id")
    tips = games.set_index("espn_game_id").tip_utc
    po = clean_props(read_props(tidy / "prop_outcomes.parquet"), tips, funnel, voids)
    po = add_prices(po)
    main = main_lines(po[po.line_type == "main"])
    n_main_before = int((po.line_type == "main").sum())
    funnel.append({"step": "not the book's main line (another rung of a ladder)",
                   "line_type": "main", "dropped": n_main_before - len(main),
                   "left": len(main)})  # fmt: skip
    alt = po[po.line_type == "alt"]
    con = consensus(main)
    keep = ["timing", *PG, "point", "fair", "fair_power", "vig", "hours", "snapshot_ts"]
    book_rows = pd.concat(
        [
            main[[*keep, "book", "over_price", "under_price", "line_type", "actual"]],
            alt[[*keep, "book", "over_price", "under_price", "line_type", "actual"]],
        ],
        ignore_index=True,
    ).rename(columns={"actual": "prop_actual"})
    con_rows = con.assign(book="consensus", line_type="main")
    rows = pd.concat([book_rows, con_rows], ignore_index=True)
    rows["modal"] = rows.modal.fillna(False).astype(bool)
    rows["n_books"] = rows.n_books.fillna(1).astype(int)
    before = rows[rows.book != "consensus"].groupby("line_type").size()
    rows = attach_ours(rows, frames, surv)
    after = rows[rows.book != "consensus"].groupby("line_type").size()
    for lt in ("main", "alt"):
        funnel.append({"step": "no walk-forward row in both models",
                       "line_type": lt, "dropped": int(before.get(lt, 0) - after.get(lt, 0)),
                       "left": int(after.get(lt, 0))})  # fmt: skip
    rows["tier_ahead"] = tier_of(rows.pred_minutes_ahead).astype(str)
    rows["tier_tipoff"] = tier_of(rows.pred_minutes_tipoff).astype(str)
    rows["band"] = band_of(rows.market, rows.point)
    rows = pd.concat([rows, prev_games(rows, frames)], axis=1)
    rows = rows.merge(start_change(tidy), on=["espn_game_id", "espn_player_id"], how="left")
    dates = games.assign(game_date=games.game_date_et.astype(str))[["espn_game_id", "game_date"]]
    rows = rows.merge(dates.astype({"espn_game_id": str}), on="espn_game_id", how="left")
    rows["half"] = 0.5
    order = ["fold", "line_type", "timing", "book", "espn_game_id", "espn_player_id", "market"]
    rows = rows.sort_values([*order, "point"], kind="mergesort").reset_index(drop=True)
    return rows, main


# --------------------------------------------------------------------------- tables


def headline(rows: pd.DataFrame, fold: str = "validation") -> pd.DataFrame:
    return rows[
        (rows.fold == fold) & (rows.book == "consensus") & rows.modal & ~rows.push
    ].reset_index(drop=True)


def per_book(rows: pd.DataFrame, fold: str = "validation", line_type: str = "main"):
    return rows[
        (rows.fold == fold) & (rows.book != "consensus") & (rows.line_type == line_type)
        & ~rows.push
    ].reset_index(drop=True)  # fmt: skip


def blend_table(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dev, val = headline(rows, "dev"), headline(rows, "validation")
    out, weights = [], {}
    for model in MODELS:
        for t in TIMINGS:
            d, v = dev[dev.timing == t], val[val.timing == t]
            w, ll_dev = fit_blend(d.over, d[f"{model}_B"], d.fair)
            weights[(model, t)] = w
            out.append(
                {
                    "model": model,
                    "timing": t,
                    "pairing": PAIRING[(model, t)],
                    "weight_on_ours": w,
                    "dev_rows": len(d),
                    "dev_ll_book": log_loss(d.over, d.fair),
                    "dev_ll_ours": log_loss(d.over, d[f"{model}_B"]),
                    "dev_ll_blend": ll_dev,
                    "val_rows": len(v),
                    "val_ll_book": log_loss(v.over, v.fair),
                    "val_ll_ours": log_loss(v.over, v[f"{model}_B"]),
                    "val_ll_blend": log_loss(v.over, blend(v[f"{model}_B"], v.fair, w)),
                    **paired_gap(v, blend(v[f"{model}_B"], v.fair, w), "blend"),
                    **paired_gap(v, v[f"{model}_B"].to_numpy(float), "ours"),
                }
            )
    return pd.DataFrame(out), weights


def row_log_loss(y, p) -> np.ndarray:
    p, y = clip(p), np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_gap(v: pd.DataFrame, p: np.ndarray, name: str) -> dict:
    """Log loss of p minus the book's on the same rows, with a standard error clustered by game
    (negative = p better)."""
    d = row_log_loss(v.over, p) - row_log_loss(v.over, v.fair)
    m, se = clustered_mean_se(d, v.espn_game_id.to_numpy())
    return {f"val_{name}_minus_book": m, f"val_{name}_minus_book_se": se}


def add_blend(rows: pd.DataFrame, weights: dict) -> pd.DataFrame:
    for model in MODELS:
        col = f"blend_{model}"
        rows[col] = np.nan
        for t in TIMINGS:
            m = (rows.timing == t).to_numpy()
            rows.loc[m, col] = blend(
                rows.loc[m, f"{model}_B"], rows.loc[m, "fair"], weights[(model, t)]
            )
    return rows


CHANCES = ["fair", "fair_power", "half", *OURS, "blend_ahead", "blend_tipoff"]


def score_table(h: pd.DataFrame) -> pd.DataFrame:
    """Log loss and Brier of every chance, by timing and market (plus all markets), on the
    headline rows; the open timing also split by hours before tip."""
    out = []
    h = h.assign(
        hours_band=pd.cut(h.hours, [0, 18, 24, np.inf], right=False,
                          labels=["under 18 h", "18 to 24 h", "24 h and over"]).astype(str)
    )  # fmt: skip
    for t in TIMINGS:
        ht = h[h.timing == t]
        groups = [("market", "all", ht)] + [("market", s, ht[ht.market == s]) for s in SERIES]
        if t == "open":
            groups += [("hours", b, ht[ht.hours_band == b]) for b in sorted(ht.hours_band.unique())]
            groups += [("previous game over at snapshot", "yes", ht[~ht.prev_game_open])]
        sc = ht.start_changed.fillna(False).astype(bool)
        groups += [("start status vs previous game", "changed", ht[sc]),
                   ("start status vs previous game", "same", ht[~sc])]  # fmt: skip
        for dim, name, g in groups:
            y = g.over.to_numpy(float)
            for c in CHANCES:
                model = c.split("_")[1] if c.startswith("blend") else c.split("_")[0]
                out.append(
                    {
                        "timing": t,
                        "dim": dim,
                        "group": name,
                        "chance": c,
                        "pairing": PAIRING.get((model, t), ""),
                        "n": len(g),
                        "log_loss": log_loss(y, g[c]),
                        "brier": brier(y, g[c]),
                        "mean_chance": float(g[c].mean()),
                        "share_over": float(y.mean()),
                    }
                )
    return pd.DataFrame(out)


def calibration_table(h: pd.DataFrame) -> pd.DataFrame:
    out = []
    for t in TIMINGS:
        ht = h[h.timing == t]
        for mk in ["all", *SERIES]:
            g = ht if mk == "all" else ht[ht.market == mk]
            for c in ["fair", "ahead_B", "tipoff_B", "blend_ahead", "blend_tipoff"]:
                b = chance_bin(g[c])
                agg = (
                    g.assign(bin=b)
                    .groupby("bin", observed=False)
                    .agg(n=("over", "size"), mean_chance=(c, "mean"), share_over=("over", "mean"))
                    .reset_index()
                )
                agg.insert(0, "chance", c)
                agg.insert(0, "market", mk)
                agg.insert(0, "timing", t)
                out.append(agg)
    res = pd.concat(out, ignore_index=True)
    res["bin"] = res.bin.astype(str)
    return res


def describe_d(d: np.ndarray) -> dict:
    if len(d) == 0:
        return {"mean_d": np.nan, "sd_d": np.nan, "p10_d": np.nan, "p50_d": np.nan,
                "p90_d": np.nan, "mean_abs_d": np.nan}  # fmt: skip
    q = np.quantile(d, [0.1, 0.5, 0.9])
    return {
        "mean_d": float(d.mean()),
        "sd_d": float(d.std()),
        "p10_d": float(q[0]),
        "p50_d": float(q[1]),
        "p90_d": float(q[2]),
        "mean_abs_d": float(np.abs(d).mean()),
    }


def disagree_table(h: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """d = ours (B) - book fair, by market, minutes tier, line band and timing (headline rows),
    and by book (per-book main rows, each against its own fair chance)."""
    out = []
    for model in MODELS:
        c = f"{model}_B"
        for t in TIMINGS:
            ht = h[h.timing == t]
            bt = books[books.timing == t]
            dims = [
                ("all", ht.assign(g="all")),
                ("market", ht.assign(g=ht.market)),
                ("minutes tier", ht.assign(g=ht[f"tier_{model}"])),
                ("line band", ht.assign(g=ht.market + " " + ht.band)),
                ("book", bt.assign(g=bt.book)),
            ]
            for dim, frame in dims:
                for name, g in frame.groupby("g", sort=True):
                    d = (g[c] - g.fair).to_numpy(float)
                    y = g.over.to_numpy(float)
                    out.append(
                        {
                            "model": model,
                            "timing": t,
                            "pairing": PAIRING[(model, t)],
                            "dim": dim,
                            "group": name,
                            "n": len(g),
                            **describe_d(d),
                            "mean_book": float(g.fair.mean()),
                            "mean_ours": float(g[c].mean()),
                            "share_over": float(y.mean()),
                            "ll_book": log_loss(y, g.fair),
                            "ll_ours": log_loss(y, g[c]),
                        }
                    )
    return pd.DataFrame(out)


def gaps_table(h: pd.DataFrame) -> pd.DataFrame:
    """Rows where |ours - book| >= X: which side was closer to what happened."""
    out = []
    for model in MODELS:
        c = f"{model}_B"
        for t in TIMINGS:
            ht = h[h.timing == t]
            d = (ht[c] - ht.fair).to_numpy(float)
            for x in GAPS:
                for side, m in [("both", np.abs(d) >= x), ("ours above", d >= x),
                                ("ours below", d <= -x)]:  # fmt: skip
                    g = ht[m]
                    head = {"model": model, "timing": t, "pairing": PAIRING[(model, t)],
                            "gap_at_least": x, "side": side, "n": len(g)}  # fmt: skip
                    out.append({**head, **_gap_cells(g, c, side)})
    return pd.DataFrame(out)


def _gap_cells(g: pd.DataFrame, c: str, side: str) -> dict:
    if len(g) == 0:
        return {}
    y = g.over.to_numpy(float)
    ours, book = g[c].to_numpy(float), g.fair.to_numpy(float)
    share, ll_o, ll_b = float(y.mean()), log_loss(y, ours), log_loss(y, book)
    gap = float(ours.mean() - book.mean())
    return {
        "mean_ours": float(ours.mean()),
        "mean_book": float(book.mean()),
        "share_over": share,
        # where the share over sits between the two mean chances (0 = book's, 1 = ours)
        "toward_ours": (share - float(book.mean())) / gap if side != "both" else np.nan,
        "ll_book": ll_b,
        "ll_ours": ll_o,
        "closer": "ours" if ll_o < ll_b else "book",
    }


def lean_table(h: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Share over minus the mean chance (book fair, ours B), same rows; consensus headline rows
    (player-games) and per-book main rows (book-lines, catalog A2's unit)."""
    out = []
    for unit, frame in [("player-game (consensus)", h), ("book-line", books)]:
        for t in TIMINGS:
            ft = frame[frame.timing == t]
            for mk in ["all", *SERIES]:
                g = ft if mk == "all" else ft[ft.market == mk]
                share = float(g.over.mean())
                out.append(
                    {
                        "unit": unit,
                        "timing": t,
                        "market": mk,
                        "n": len(g),
                        "share_over": share,
                        "mean_book": float(g.fair.mean()),
                        "mean_ahead_B": float(g.ahead_B.mean()),
                        "mean_tipoff_B": float(g.tipoff_B.mean()),
                        "lean_book": share - float(g.fair.mean()),
                        "lean_ahead_B": share - float(g.ahead_B.mean()),
                        "lean_tipoff_B": share - float(g.tipoff_B.mean()),
                    }
                )
    return pd.DataFrame(out)


def noise_log_loss(surv, idx, line, t, y, sigma: float) -> float:
    """The book's log loss if its line carried a normal error of sd sigma: our shape moved by
    t, read at line + sigma z for 20 fixed z, averaged."""
    total = 0.0
    for z in NOISE_Z:
        p = ours_at(surv, idx, np.asarray(line, float) + sigma * z - t)
        total += log_loss(y, p)
    return total / len(NOISE_Z)


def equivalent_sigma(surv, idx, line, t, y, target: float) -> float:
    """Smallest sigma whose noise_log_loss reaches target (bisection); 0 if the book's own log
    loss is already at or above it, inf if not reached by SIGMA_MAX."""
    if noise_log_loss(surv, idx, line, t, y, 0.0) >= target:
        return 0.0
    if noise_log_loss(surv, idx, line, t, y, SIGMA_MAX) < target:
        return float("inf")
    lo, hi = 0.0, SIGMA_MAX
    for _ in range(30):
        mid = (lo + hi) / 2
        if noise_log_loss(surv, idx, line, t, y, mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def points_table(h: pd.DataFrame, surv) -> pd.DataFrame:
    """Points-scale yardstick on half-point headline rows, by model (B), timing and market."""
    out = []
    hh = h[h.point != np.floor(h.point)]
    for model in MODELS:
        c = f"{model}_B"
        for t in TIMINGS:
            ht = hh[hh.timing == t]
            for s in SERIES:
                g = ht[ht.market == s]
                tab = surv[(model, "validation", "B")][s]
                idx = g[f"pos_{model}"].to_numpy(int)
                line = g.point.to_numpy(float)
                y = g.over.to_numpy(float)
                shift = shift_to_match(tab, idx, line, g.fair.to_numpy(float))
                line_miss = float(np.abs(g.actual - g.point).mean())
                our_miss = float(np.abs(g.actual - g[f"half_{model}"]).mean())
                ll_b, ll_o = log_loss(y, g.fair), log_loss(y, g[c])
                sig = equivalent_sigma(tab, idx, line, shift, y, ll_o)
                out.append(
                    {
                        "model": model,
                        "timing": t,
                        "pairing": PAIRING[(model, t)],
                        "market": s,
                        "n": len(g),
                        "line_miss": line_miss,
                        "our_miss": our_miss,
                        "miss_gap_pct": 100 * (our_miss / line_miss - 1),
                        "ll_book": ll_b,
                        "ll_ours": ll_o,
                        "ll_gap": ll_o - ll_b,
                        "ll_gap_pct": 100 * (ll_o / ll_b - 1),
                        "ll_book_at_t": log_loss(y, ours_at(tab, idx, line - shift)),
                        "mean_t": float(shift.mean()),
                        "mean_abs_t": float(np.abs(shift).mean()),
                        "sigma_equiv": sig,
                    }
                )
    return pd.DataFrame(out)


def bet_returns(bt: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return per 1 staked on the over and on the under at the row's posted prices; a push
    returns 0."""
    win_over = (bt.actual > bt.point).to_numpy()
    win_under = (bt.actual < bt.point).to_numpy()
    po, pu = profit(bt.over_price), profit(bt.under_price)
    r_over = np.where(win_over, po, np.where(win_under, -1.0, 0.0))
    r_under = np.where(win_under, pu, np.where(win_over, -1.0, 0.0))
    return r_over, r_under


def _return_cells(r, m_over, r_over, r_under, game, date) -> dict:
    """Mean return of the chosen bets r (m_over: which of them are overs), its standard error
    clustered by game and by date, and the mean return of the same mix of sides staked blind
    (every over's and every under's mean return on the rows the bets were chosen from)."""
    if len(r) == 0:
        return {"bets": 0}
    m, se = clustered_mean_se(r, game)
    _, se_date = clustered_mean_se(r, date)
    share = float(m_over.mean())
    same = share * float(r_over.mean()) + (1 - share) * float(r_under.mean())
    return {
        "bets": len(r),
        "share_over_side": share,
        "mean_return": m,
        "se": se,
        "se_by_date": se_date,
        "same_sides_blind": same,
        "minus_same_sides_blind": m - same,
    }


def returns_table(rows_all: pd.DataFrame) -> pd.DataFrame:
    """Flat 1-unit stake on our side at the book's posted price where |ours - its fair| >= X;
    every over and every under beside it. Pushes return 0 (rows_all keeps them). Both folds:
    the dev season (2023-24) is a second look at the sign, nothing is fitted on either."""
    out = []
    for fold in FOLDS.values():
        for t in TIMINGS:
            bt = rows_all[(rows_all.fold == fold) & (rows_all.timing == t)]
            if len(bt) == 0:
                continue
            r_over, r_under = bet_returns(bt)
            game, date = bt.espn_game_id.to_numpy(), bt.game_date.to_numpy()
            vig = bt.vig.to_numpy(float)
            head = {"fold": fold, "timing": t}
            for name, r in [("every over", r_over), ("every under", r_under)]:
                m, se = clustered_mean_se(r, game)
                _, se_date = clustered_mean_se(r, date)
                out.append({**head, "model": "", "pairing": "", "rule": name,
                            "gap_at_least": np.nan, "bets": len(r), "share_over_side": np.nan,
                            "mean_return": m, "se": se, "se_by_date": se_date,
                            "mean_vig": float(vig.mean())})  # fmt: skip
            for model in MODELS:
                d = (bt[f"{model}_B"] - bt.fair).to_numpy(float)
                for x in GAPS:
                    m_over, m_under = d >= x, d <= -x
                    take = m_over | m_under
                    r = np.where(m_over, r_over, r_under)[take]
                    out.append(
                        {
                            **head,
                            "model": model,
                            "pairing": PAIRING[(model, t)],
                            "rule": "our side",
                            "gap_at_least": x,
                            **_return_cells(r, m_over[take], r_over, r_under, game[take],
                                            date[take]),
                            "mean_vig": float(vig[take].mean()) if take.any() else np.nan,
                        }
                    )  # fmt: skip
    return pd.DataFrame(out)


def returns_split_table(rows_all: pd.DataFrame, gap: float = 0.10) -> pd.DataFrame:
    """The ahead model's our-side bets at the open with |d| >= gap, split by side, market,
    month, book, hours before tip and whether both teams were rested (both_rested), for both
    folds. same_sides_blind is taken on the group's own rows."""
    out = []
    for fold in FOLDS.values():
        bt = rows_all[(rows_all.fold == fold) & (rows_all.timing == "open")]
        r_over, r_under = bet_returns(bt)
        d = (bt.ahead_B - bt.fair).to_numpy(float)
        m_over, take = d >= gap, np.abs(d) >= gap
        ret = np.where(m_over, r_over, r_under)
        hours = pd.cut(bt.hours, [0, 18, 24, OPEN_CAP_HOURS, np.inf], right=False,
                       labels=["under 18 h", "18 to 24 h", "24 to 29.9 h",
                               "29.9 h and over (lookback cap)"]).astype(str)  # fmt: skip
        dims = {
            "all": np.full(len(bt), "all", dtype=object),
            "side": np.where(m_over, "over", "under"),
            "market": bt.market.to_numpy(),
            "month": bt.game_date.str.slice(0, 7).to_numpy(),
            "book": bt.book.to_numpy(),
            "hours before tip": hours.to_numpy(),
            "both teams rested": np.where(bt.both_rested, "yes", "no"),
            "previous game over at snapshot": np.where(bt.prev_game_open, "no", "yes"),
        }
        game, date = bt.espn_game_id.to_numpy(), bt.game_date.to_numpy()
        for dim, lab in dims.items():
            for name in sorted(pd.unique(lab[take])):
                grp = lab == name
                m = grp & take
                cells = _return_cells(ret[m], m_over[m], r_over[grp], r_under[grp], game[m],
                                      date[m])  # fmt: skip
                out.append({"fold": fold, "model": "ahead", "timing": "open",
                            "gap_at_least": gap, "dim": dim, "group": name, **cells})  # fmt: skip
    return pd.DataFrame(out)


def fixed_marks_table(tidy: Path, h: pd.DataFrame) -> pd.DataFrame:
    """likelihoods' fixed-mark check (ahead model, B, 2024-25; marks chosen without any line)
    on the player-game-markets that have a headline row at each timing, by 10-point bin of the
    stated chance. Beside pricecompare_calibration.csv it separates "our ranges are off" from
    "our chance regresses once the book's line is known"."""
    path = tidy / likelihoods.CHECK_FILE
    if not path.exists():
        return pd.DataFrame()
    cols = ["espn_game_id", "espn_player_id", "series", "chance", "happened"]
    lk = pd.read_parquet(path, columns=cols)
    lk = lk[lk.series.isin(SERIES)].astype({"espn_game_id": str, "espn_player_id": str})
    out = []
    for t in TIMINGS:
        keys = h.loc[h.timing == t, PG].drop_duplicates().rename(columns={"market": "series"})
        sub = lk.merge(keys, on=["espn_game_id", "espn_player_id", "series"])
        for mk in ["all", *SERIES]:
            g = sub if mk == "all" else sub[sub.series == mk]
            agg = (
                g.assign(bin=chance_bin(g.chance))
                .groupby("bin", observed=False)
                .agg(n=("happened", "size"), mean_chance=("chance", "mean"),
                     share_happened=("happened", "mean"))
                .reset_index()
            )  # fmt: skip
            agg.insert(0, "market", mk)
            agg.insert(0, "timing", t)
            out.append(agg)
    res = pd.concat(out, ignore_index=True)
    res["bin"] = res.bin.astype(str)
    return res


def vig_table(main_books: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """Vig and the two de-vig methods by timing and market (per-book main rows), with the
    headline log loss of each method."""
    out = []
    for t in TIMINGS:
        bt, ht = main_books[main_books.timing == t], h[h.timing == t]
        for mk in ["all", *SERIES]:
            b = bt if mk == "all" else bt[bt.market == mk]
            g = ht if mk == "all" else ht[ht.market == mk]
            gap = (b.fair - b.fair_power).abs()
            out.append(
                {
                    "timing": t,
                    "market": mk,
                    "book_lines": len(b),
                    "mean_vig": float(b.vig.mean()),
                    "median_vig": float(b.vig.median()),
                    "mean_abs_prop_minus_power": float(gap.mean()),
                    "p95_abs_prop_minus_power": float(gap.quantile(0.95)),
                    "mean_prop_minus_power": float((b.fair - b.fair_power).mean()),
                    "headline_rows": len(g),
                    "ll_prop": log_loss(g.over, g.fair),
                    "ll_power": log_loss(g.over, g.fair_power),
                    "brier_prop": brier(g.over, g.fair),
                    "brier_power": brier(g.over, g.fair_power),
                }
            )
    return pd.DataFrame(out)


def timing_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Hours from snapshot to commence on the headline consensus rows, by fold and timing."""
    out = []
    for fold in FOLDS.values():
        for t in TIMINGS:
            g = rows[(rows.fold == fold) & (rows.book == "consensus") & rows.modal
                     & (rows.timing == t)]  # fmt: skip
            q = g.hours.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_numpy()
            out.append(
                {
                    "fold": fold,
                    "timing": t,
                    "rows": len(g),
                    "games": int(g.espn_game_id.nunique()),
                    "hours_p05": q[0],
                    "hours_p25": q[1],
                    "hours_p50": q[2],
                    "hours_p75": q[3],
                    "hours_p95": q[4],
                    "share_24h_plus": float((g.hours >= 24).mean()),
                    "share_18h_plus": float((g.hours >= 18).mean()),
                    "share_at_30h_cap": float((g.hours >= OPEN_CAP_HOURS).mean()),
                    "prev_game_open_team": int(g.prev_game_open_team.sum()),
                    "prev_game_open_opp": int(g.prev_game_open_opp.sum()),
                    "prev_game_open": int(g.prev_game_open.sum()),
                    "mean_books": float(g.n_books.mean()),
                }
            )
    return pd.DataFrame(out)


def books_table(books: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (t, b), g in books.groupby(["timing", "book"], sort=True):
        y = g.over.to_numpy(float)
        out.append(
            {
                "timing": t,
                "book": b,
                "n": len(g),
                "mean_vig": float(g.vig.mean()),
                "share_over": float(y.mean()),
                "mean_book": float(g.fair.mean()),
                "ll_book": log_loss(y, g.fair),
                "ll_ahead_B": log_loss(y, g.ahead_B),
                "ll_tipoff_B": log_loss(y, g.tipoff_B),
                "mean_d_ahead": float((g.ahead_B - g.fair).mean()),
                "mean_d_tipoff": float((g.tipoff_B - g.fair).mean()),
            }
        )
    return pd.DataFrame(out)


def alt_table(alt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for t in TIMINGS:
        at = alt[alt.timing == t]
        for mk in ["all", *[s for s in SERIES if s in ALT_MARKETS.values()]]:
            g = at if mk == "all" else at[at.market == mk]
            y = g.over.to_numpy(float)
            out.append(
                {
                    "timing": t,
                    "market": mk,
                    "n": len(g),
                    "books": ", ".join(sorted(g.book.unique())),
                    "mean_vig": float(g.vig.mean()) if len(g) else np.nan,
                    "share_over": float(y.mean()) if len(g) else np.nan,
                    "mean_book": float(g.fair.mean()) if len(g) else np.nan,
                    "ll_book": log_loss(y, g.fair) if len(g) else np.nan,
                    "ll_ahead_B": log_loss(y, g.ahead_B) if len(g) else np.nan,
                    "ll_tipoff_B": log_loss(y, g.tipoff_B) if len(g) else np.nan,
                }
            )
    return pd.DataFrame(out)


def figure(cal: pd.DataFrame, path: Path) -> bool:
    """One Plotly calibration chart (all markets): stated chance against share that went over,
    one panel per timing. Returns False when plotly is not installed."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return False
    names = {"fair": "book fair chance (proportional)", "ahead_B": "ours, ahead model (B)",
             "tipoff_B": "ours, tip-off model (B)"}  # fmt: skip
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"{t} line" for t in TIMINGS])
    for i, t in enumerate(TIMINGS, start=1):
        for c, color in [("fair", "#444444"), ("ahead_B", "#1f77b4"), ("tipoff_B", "#d62728")]:
            g = cal[(cal.timing == t) & (cal.market == "all") & (cal.chance == c) & (cal.n >= 50)]
            fig.add_trace(
                go.Scatter(x=g.mean_chance, y=g.share_over, mode="lines+markers", name=names[c],
                           line={"color": color}, showlegend=i == 1,
                           customdata=np.c_[g.bin, g.n],
                           hovertemplate="bin %{customdata[0]}<br>rows %{customdata[1]}"
                           "<br>stated %{x:.3f}<br>went over %{y:.3f}"),
                row=1, col=i,
            )  # fmt: skip
        diag = go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                          line={"color": "#bbbbbb", "dash": "dot"})  # fmt: skip
        fig.add_trace(diag, row=1, col=i)
    fig.update_xaxes(title_text="mean stated chance of over in the bin", range=[0, 1])
    fig.update_yaxes(title_text="share that went over", range=[0, 1], col=1)
    fig.update_layout(
        title="2024-25 main prop lines, one row per player-game and market (consensus at the"
        " modal line). Bins: 10-point ranges of the stated chance (0-10% ... 90-100%), bins with"
        " under 50 rows left out.",
        height=480,
        width=1350,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path)
    return True


# --------------------------------------------------------------------------- run


def run(tidy: Path, n_draws: int, workers: int, cache: Path | None, make_figure: bool) -> dict:
    t0 = time.time()
    wfs = model_rows(tidy)
    frames = {m: fold_frames(wf) for m, wf in wfs.items()}
    surv = all_survival(frames, n_draws, workers, cache)
    notes: dict = {"draws": n_draws, "seed": simulate.SEED, "models": MODELS}
    notes["likelihoods_check"] = (
        check_against_likelihoods(tidy, surv[("ahead", "validation", "B")])
        if n_draws == DRAWS
        else {"checked": False}
    )
    notes["seconds_draws"] = round(time.time() - t0, 1)
    funnel: list = []
    voids: list = []
    rows, main = build_rows(tidy, frames, surv, funnel, voids)
    notes["prop_actual_mismatch_rows"] = int(
        (rows.prop_actual.notna() & (rows.prop_actual != rows.actual)).sum()
    )
    weights_tab, weights = blend_table(rows)
    rows = add_blend(rows, weights)

    h = headline(rows)
    books = per_book(rows)
    alt = per_book(rows, line_type="alt")
    books_all = rows[(rows.book != "consensus") & (rows.line_type == "main")]
    notes["push_rows_headline_validation"] = int(
        ((rows.fold == "validation") & (rows.book == "consensus") & rows.modal & rows.push).sum()
    )
    notes["headline_rows_validation"] = len(h)
    notes["headline_player_games_validation"] = int(
        h[["espn_game_id", "espn_player_id"]].drop_duplicates().shape[0]
    )

    out = {
        "funnel": pd.DataFrame(funnel),
        "timing": timing_table(rows),
        "vig": vig_table(books, h),
        "scores": score_table(h),
        "calibration": calibration_table(h),
        "blend": weights_tab,
        "books": books_table(books),
        "disagree": disagree_table(h, books),
        "gaps": gaps_table(h),
        "lean": lean_table(h, books),
        "points": points_table(h, surv),
        "returns": returns_table(books_all),
        "returns_split": returns_split_table(books_all),
        "voids": voids[0],
        "fixed_marks": fixed_marks_table(tidy, h),
        "alt": alt_table(alt),
    }
    keep = [c for c in rows.columns if not c.startswith("pos_")]
    rows[keep].to_parquet(tidy / "pricecompare_rows.parquet", index=False)
    for name, tab in out.items():
        tab.to_csv(tidy / f"pricecompare_{name}.csv", index=False, float_format="%.6g")
    if make_figure:
        fig_path = Path("eda/figures/m2_pricecompare_calibration.html")
        notes["figure"] = str(fig_path) if figure(out["calibration"], fig_path) else None
    notes["seconds_total"] = round(time.time() - t0, 1)
    notes["rows_written"] = len(rows)
    (tidy / "pricecompare_notes.json").write_text(json.dumps(notes, indent=2, default=str))
    return {"rows": rows, **out, "notes": notes}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nbaprops.pricecompare", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--cache-dir", type=Path, default=None, help="keep survival tables here")
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args(argv)
    res = run(args.tidy_dir, args.draws, args.workers, args.cache_dir, not args.no_figure)
    pd.set_option("display.width", 200)
    s = res["scores"]
    print(
        s[(s.dim == "market") & (s.group == "all")]
        .pivot(index="chance", columns="timing", values="log_loss")
        .round(5)
        .to_string()
    )
    print(res["blend"].round(5).to_string())
    print(json.dumps(res["notes"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
