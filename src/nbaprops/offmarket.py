"""Off-market prop lines: when one book hangs a line away from the others, opportunity or noise?

    uv run --group model python -m nbaprops.offmarket --tidy-dir data/tidy_long
        [--cache-dir DIR]

Step 2 work (catalog Part M builds the rows; this reads them). The betting line is never a model
input: our chance of the over is the ahead model's, exactly as nbaprops.pricecompare makes it
(walk-forward predictions, simulate's draws, likelihoods' over rule), read at a book's line
afterwards. Nothing is refitted, re-tuned or re-pruned.

Inputs. data/tidy_long/pricecompare_rows.parquet, per-book main rows only (each book's main
line per timing, player-game and market, its own vig-removed proportional fair chance, its
posted prices, our ahead-model chance at its line, the outcome). Two seasons: fold "dev" is
2023-24 (every development look: slopes, the translation chosen for the blends, blend weights)
and fold "validation" is 2024-25 (scored with what was chosen on 2023-24). Nothing after
2025-06-30 is read (pricecompare filters its read; the rows file holds nothing later). The
survival tables of the ahead model (version B) come from pricecompare.all_survival; pass the
same --cache-dir as pricecompare to load them in seconds (without it the draws are rerun, about
7 minutes and 10.7 GB). The within-book ladder slope (a diagnostic) re-reads
prop_outcomes.parquet through pricecompare.read_props and clean_props, 2023-24 rows only.

Definitions
  Prop: timing (open, morning, close), player-game and market. Books posting it: books with a
  main line for it. A prop qualifies with MIN_BOOKS (3) or more books; the funnel counts the
  props and book-rows lost.
  Modal line: pricecompare.consensus's rule (most books; ties to the line nearest the median of
  the books' lines, then the lower line). Consensus fair chance: the median fair chance of the
  books at the modal line (the off book is never in it).
  Gap: book line minus modal line, in steps of 0.5. Off-market book-row: gap not 0. Classes by
  size 0.5, 1.0, 1.5+; signed classes -1.5+ (book line 1.5 or more below the modal line) to
  +1.5+.
  Translations of the consensus to the off line:
   (i) empirical ("con_emp"): logit p(L) = logit p(M) + slope x (L - M) / 0.5, slope per market
       and line band (catalog A4's bands, of the modal line), fitted on 2023-24 props (all
       timings) whose books split across exactly two lines: the logit of the median fair chance
       at the other line minus that at the modal line, per half point, least squares through 0.
       A cell with under MIN_CELL (50) props uses the market's slope. Read with care: the
       split props' second line is the off books' own price, so this slope is "how an off book
       usually prices a different line", not the shape of the outcome.
   (ladder) diagnostic ("con_ladder"): the same estimator on each book's own main-market ladder
       in 2023-24 (lines within 1.5 of the book's main line, same snapshot, both prices): the
       pure shape as the books price it, no change of opinion inside it.
   (ii) our model's shape ("con_shape"): our simulated distribution is shifted (pricecompare.
       shift_to_match) until its chance at the modal line equals the consensus fair chance, then
       read at the off line (pricecompare.ours_at).
  Chances scored at the off line: the off book's own fair chance ("book"); the consensus at the
  modal line not translated ("con_raw", a strawman); con_emp, con_ladder, con_shape; ours (the
  ahead model, B); two logit blends with one weight per timing fitted on 2023-24 (all gap sizes
  together): "blend_book" (the off book with the consensus translation) and "blend_ours" (ours
  with it).
  The translation used in the blends is the one of (i) and (ii) with the lower 2023-24 log loss
  over all off rows (chosen once; notes file). Pushes (a whole-number line hit exactly) are left
  out of every score, as in pricecompare; in returns a push returns 0.
  Price lean: lean = book fair minus consensus fair (at different lines). Share of the line gap
  offset by price: mean(book - con_raw) / mean(translated - con_raw) per group (1: the book
  holds the consensus's opinion and only moved the line; 0: it moved the line and kept a 50/50
  price, a different opinion). In points: t_book - t_con, the shift of our shape that matches
  the book at its line minus the one that matches the consensus at the modal line (> 0: the
  off book expects more); offset_points = 1 - mean(t_book - t_con) / mean(gap).
  Moves: an off row at the open (or morning) followed to the same book's line at the morning
  and close: closed by the book moving, by the consensus moving, by both, still off (narrower,
  same, wider, other side), book gone, or under 3 books later.
  Returns (SECONDARY): a flat 1-unit stake at the off book's posted price, on the consensus side
  (over when the off line is below the modal line, under when above), the reverse side (a
  control), our side (over when ours > the book's fair), and our side where |ours - book| >= 10
  points; standard errors clustered by game day (and by game beside it). Posted prices, possibly
  not bettable at size.
  Best posted line: per qualifying prop and timing, for the over the lowest posted line (ties:
  the best over price, then the book name), for the under the highest (ties: best under price).
  Compared with the modal line at the median and the best price there: line gain, our chance,
  the decimal price, and the return expected under the translated consensus (con_shape at the
  best line times the decimal price, minus 1). Secondary: realized returns of the best posted
  line, and Part M's gap-of-10-points rule (pricecompare_returns.csv) on these props by book
  row, against one bet per prop on our side at the modal line (best price there, or the average
  modal book) and at the best posted line.
  Pairing: the ahead model is written one to three days ahead, so the open is its timing
  ("fair (ahead model's timing)"); morning and close are listed in every table, labelled "book
  later (not the ahead model's timing)". The open is the game's first 15-minute snapshot with
  any points line inside 30 hours (backfill.find_open), not each book's first price: a book that
  posted later has no open row; a book's open line may be hours old or minutes old.

Outputs in <tidy-dir>: offmarket_rows.parquet (every qualifying book-row with gap, modal line,
consensus and translations, ours, blends, outcome), offmarket_{funnel, shares, slopes, lean,
scores, calibration, blend, right, moves, returns, bestline, bestline_returns}.csv and
offmarket_notes.json. No randomness: a rerun repeats exactly (seed 42 is the draws' seed in
pricecompare).

Expected (written 2026-12-11 before any run)
Off by a half point: 15% to 30% of book-rows; by a full point or more: 3% to 8% at the open,
about half that at the close. The off book compensates partly with price: about half of the
line gap is offset. At the off line the translated consensus beats the off book's own fair
chance on log loss by 0.002 to 0.006 for full-point gaps and is level for half-point gaps;
outcomes go the consensus's way (for a line a full point below the modal one, the over hits 3
to 6 points more often than the off book's fair chance says). 60% to 80% of full-point gaps at
the open are closed by the close, mostly by the off book moving. Our model adds little beyond
the consensus direction. Flat stake on the consensus side at the off book's price: about
break-even for half-point gaps, 0% to +4% for full-point gaps at the open with standard errors
near 2%, and smaller at the close. The best posted line differs from the modal line for a fifth
to a third of props.

Observed (2026-12-11; 27 s, 6.8 GB peak with the survival cache; a rerun gave byte-identical
CSVs and rows file). Changed after the first run: the blend weights were first fitted per timing
and gap class; the 1.5+ cells (48 dev rows at the open) went to weights of 0 and 1, so one weight
per timing is fitted instead (still on 2023-24 only). Every 2024-25 number below is scored once
with what 2023-24 chose. The modal line equals pricecompare's on all 330,750 props; the shifted
shape reads the consensus back at the modal line within 5e-7 on every row.
Rows. Props with 3+ books: 2023-24 open 20,858 of 47,723, morning 57,098 of 61,574, close 86,293
of 96,688; 2024-25 open 8,759 of 55,395 (84% of open props lost: 1.7 books a row), morning
70,441 of 83,371, close 87,301 of 104,315. Off book-rows (2024-25): open 4,716, morning 40,531,
close 64,123.
Against expectation, shares: main lines sit on the half point, so a book off by a half point is
almost absent (0 to 0.04% of book-rows; 263 rows in all, all 2023-24). Off by a full point:
2024-25 10.1% open, 9.9% morning, 12.6% close; 1.5+ 0.2%, 0.2%, 0.5% (2023-24: 4.6%, 7.4%,
8.6%; 1.5+ 0.05% to 0.14%). More off at the close, not less; points and the combined totals
12% to 21%, threes 2% to 3%. By book (2024-25 close) 7% to 17%: betrivers, fanatics,
draftkings, fanduel highest; betonlineag, williamhill_us lowest.
Price lean: larger than expected. A book a full point off shades its over chance by 5.2 to 6.3
points toward the consensus: 70% to 77% of the line gap is offset by price on our shape (68% to
77% on the books' own ladders), so the off book's opinion is about 0.3 to 0.4 points from the
consensus, not a full point. Gaps of 1.5+ are offset 24% to 47% (an opinion 1.1 to 1.7 points
away). The split-prop slope (i) is about 60% of the ladder slope (points: -0.078 against -0.132
logit per half point), because the second line of a split prop is the off books' own price.
Log loss at the off line (2024-25, minus the off book's; se by game day). Full point: the
translated consensus is level with the off book (open: con_shape -0.0005, se 0.0013; con_emp
-0.0008, se 0.0009; close: -0.0002, se 0.0004 and -0.0003, se 0.0002), not 0.002 to 0.006 ahead.
1.5+: the consensus is ahead by 0.006 to 0.021 (close -0.0136, se 0.0046, 2,224 rows; morning
-0.0207, 584 rows; open -0.0056, 88 rows), as in 2023-24. The untranslated consensus is 0.015 to
0.019 behind (translation matters). Ours alone: at the open level with the off book (-0.0004,
se 0.0046), 0.006 to 0.014 behind it later. The blend of ours with the consensus (weight on ours
0.45 open, 0.28 to 0.29 later, fitted on 2023-24): open 0.68224 against the book's 0.68720
(-0.0050, se 0.0025; 2023-24 -0.0062); close -0.0005 (se 0.0006). The book blend gains 0.0008
to 0.0010 at every timing.
Who was right: not symmetric. Above the modal line by a full point the under hits 2.2 to 4.3
points more than the off book says (2024-25: open 4.3, morning 2.4, close 2.2), and the
consensus's translation is closer; below it, the over hits 1.2 points less than the book says at
the open and 0.7 more at the morning and close, so the over side gets less than the 3 to 6
expected (2023-24: 0.3 to 1.9 points less). The general under lean (catalog Part M) is part of
this. For 1.5+ gaps both sides went the consensus's way at the morning and close.
Moves (2024-25, open to close, full point, 4,517 followed): 75% closed (book moved 38%,
consensus moved to the book 30%, both 7%); 19% still off by the same point; 6% flipped side; 2%
of all had no line later. 2023-24: 72% closed (36%, 29%, 7%). Inside the expected 60% to 80%,
but the consensus moving to the off book is almost as common as the book moving. Base rate:
10% of rows on the modal line at the open are off at the close. Where the consensus moved to
the book, the off book's chance scored better than the translated consensus (0.6958 against
0.6970); where the book moved, the consensus was better (0.6750 against 0.6783).
Returns (SECONDARY; posted prices). Consensus side, full point: 2024-25 -3.0% open (se 1.6%),
-3.5% morning, -3.6% close (se 0.5%); 2023-24 -2.2%, -3.1%, -4.7%. Below the expected 0% to +4%;
the reverse side is -8% to -11%. 1.5+: +1.2% open (88 bets), +10.3% morning (se 4.6%), +4.3%
close (se 2.8%); 2023-24 +3.9% morning, +1.2% close. Our side at |ours - book| >= 10 points:
+5.4% at the open (se 4.1%, 1,249 bets; 2023-24 +10.2%, se 3.6%), -0.7% at the close.
Best posted line: differs from the modal line for 16% (over) and 19% (under) of props at the
open in 2024-25 and 21% and 23% at the close (2023-24: 5% to 17%). When it differs it is a full
point better and our chance is 7.1 to 8.6 points higher, at a worse price (decimal 1.78 against
1.98). Valued with the translated consensus it returns -3.5% (open) and -2.6% to -2.9% (close)
against -6.4% at the modal line's median price and -3.2% to -4.1% at the modal line's best
price: most of the gain is from shopping the price; the line adds 0.4 to 0.6 points. Part M's
gap rule on these props (per book row, open) returns +4.1% (se 2.4%) in 2024-25; one bet a prop
on our side at the best posted line +6.9% (se 2.4%), at the modal line's best price +5.8%, at the
average modal book +3.4% (2023-24 open: rule +7.5%; +8.5%, +8.7%, +6.9%).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

from nbaprops import pricecompare as pc
from nbaprops.features import profit

MIN_BOOKS = 3
MIN_CELL = 50
LADDER_MAX = 1.5
FOLD_ORDER = ["dev", "validation"]
SEASON = {"dev": "2023-24", "validation": "2024-25"}
TIMINGS = pc.TIMINGS
PG = pc.PG
PROP = ["timing", *PG]
PAIRING = {
    "open": "fair (ahead model's timing)",
    "morning": "book later (not the ahead model's timing)",
    "close": "book later (not the ahead model's timing)",
}
ABS_CLASSES = ["0.5", "1.0", "1.5+"]
SIGNED_CLASSES = ["-1.5+", "-1.0", "-0.5", "+0.5", "+1.0", "+1.5+"]
CHANCES = ["book", "con_raw", "con_emp", "con_ladder", "con_shape", "ours", "blend_book",
           "blend_ours"]  # fmt: skip
BIG_D = 0.10
ROW_COLS = [
    "fold", "timing", "book", "line_type", "espn_game_id", "espn_player_id", "market", "point",
    "fair", "vig", "fair_power", "hours", "snapshot_ts", "over_price", "under_price", "actual",
    "ahead_B", "push", "over", "game_date", "pred_minutes_ahead", "player_name",
]  # fmt: skip


# --------------------------------------------------------------------------- gaps


def abs_class(gap) -> np.ndarray:
    a = np.abs(np.asarray(gap, float))
    return np.select([a == 0, a == 0.5, a == 1.0, a >= 1.5], ["0", "0.5", "1.0", "1.5+"], "")


def signed_class(gap) -> np.ndarray:
    g = np.asarray(gap, float)
    a = abs_class(g)
    return np.where(a == "0", "0", np.char.add(np.where(g < 0, "-", "+"), a))


def round_half(x) -> np.ndarray:
    return np.round(np.asarray(x, float) * 2) / 2


def modal_table(books: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(consensus rows per prop and line with n_total and n_lines, one row per prop: the modal
    line, the consensus fair chance there, books at it, books in all, lines in all)."""
    con = pc.consensus(books)
    grp = con.groupby(PROP, observed=True)
    con = con.assign(n_total=grp.n_books.transform("sum"), n_lines=grp.point.transform("size"))
    modal = con[con.modal][[*PROP, "point", "fair", "n_books", "n_total", "n_lines"]]
    modal = modal.rename(columns={"point": "modal_line", "fair": "con_raw", "n_books": "n_modal"})
    return con, modal.reset_index(drop=True)


def attach_gaps(books: pd.DataFrame, modal: pd.DataFrame) -> pd.DataFrame:
    b = books.merge(modal, on=PROP, how="left", validate="many_to_one")
    b["gap"] = round_half(b.point - b.modal_line)
    b["abs_class"] = abs_class(b.gap)
    b["signed_class"] = signed_class(b.gap)
    b["qualifies"] = b.n_total >= MIN_BOOKS
    return b


# --------------------------------------------------------------------------- translations


def fit_slopes(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Per market and band: slope of logit chance per half point, least squares through 0
    (sum(delta h) / sum(h^2)); cells under MIN_CELL use the market's slope. df: market, band,
    delta, h."""
    out = []
    for mk, g in df.groupby("market", sort=True):
        m_slope = float((g.delta * g.h).sum() / (g.h**2).sum())
        out.append({"source": source, "market": mk, "band": "all", "n": len(g),
                    "slope": m_slope, "slope_used": m_slope})  # fmt: skip
        for band, c in g.groupby("band", sort=True):
            s = float((c.delta * c.h).sum() / (c.h**2).sum())
            out.append({"source": source, "market": mk, "band": band, "n": len(c), "slope": s,
                        "slope_used": s if len(c) >= MIN_CELL else m_slope})  # fmt: skip
    return pd.DataFrame(out)


def slope_lookup(slopes: pd.DataFrame, market, band) -> np.ndarray:
    """slope_used for each (market, band); the market's slope for a band not in the table."""
    cell = {(r.market, r.band): r.slope_used for r in slopes.itertuples()}
    mk = {r.market: r.slope_used for r in slopes[slopes.band == "all"].itertuples()}
    return np.array(
        [cell.get((m, b), mk.get(m, np.nan)) for m, b in zip(market, band, strict=True)], float
    )


def split_pairs(con: pd.DataFrame) -> pd.DataFrame:
    """Props with MIN_BOOKS or more books split across exactly two lines: delta = logit(median
    fair at the other line) - logit(median fair at the modal line), h = half points apart."""
    two = con[(con.n_lines == 2) & (con.n_total >= MIN_BOOKS)]
    mod = two[two.modal][[*PROP, "point", "fair"]].rename(columns={"point": "m", "fair": "pm"})
    oth = two[~two.modal][[*PROP, "point", "fair"]].rename(columns={"point": "l", "fair": "pl"})
    p = mod.merge(oth, on=PROP)
    return pd.DataFrame(
        {
            "market": p.market.to_numpy(),
            "band": pc.band_of(p.market, p.m).to_numpy(),
            "delta": pc.logit(p.pl) - pc.logit(p.pm),
            "h": round_half(p.l - p.m) / 0.5,
        }
    )


def ladder_pairs(tidy: Path) -> pd.DataFrame:
    """Each book's main-market ladder in 2023-24 (cleaned as pricecompare cleans): every line
    within LADDER_MAX of the book's main line against the main line, same book and snapshot."""
    games = pd.read_parquet(tidy / "games.parquet", columns=["espn_game_id", "tip_utc"])
    tips = games.drop_duplicates("espn_game_id").set_index("espn_game_id").tip_utc
    po = pc.read_props(tidy / "prop_outcomes.parquet", end=pc.SEASON_SPLIT)
    po = po[po.line_type == "main"]
    po = pc.add_prices(pc.clean_props(po, tips, []))
    main = pc.main_lines(po)[["book", *PROP, "point", "fair"]]
    main = main.rename(columns={"point": "m", "fair": "pm"})
    p = po[["book", *PROP, "point", "fair"]].merge(main, on=["book", *PROP])
    d = round_half(p.point - p.m)
    p = p[(d != 0) & (np.abs(d) <= LADDER_MAX)]
    return pd.DataFrame(
        {
            "market": p.market.to_numpy(),
            "band": pc.band_of(p.market, p.m).to_numpy(),
            "delta": pc.logit(p.fair) - pc.logit(p.pm),
            "h": round_half(p.point - p.m) / 0.5,
        }
    )


def translate_empirical(p_modal, slope, gap) -> np.ndarray:
    """Consensus chance at the modal line moved along the logit slope to the off line."""
    h = np.asarray(gap, float) / 0.5
    return special.expit(pc.logit(p_modal) + np.asarray(slope, float) * h)


def translate_shape(surv, idx, modal_line, p_modal, line) -> tuple[np.ndarray, np.ndarray]:
    """(chance at `line`, t): our range shifted by t so its chance at the modal line equals
    p_modal, read at `line`."""
    t = pc.shift_to_match(surv, idx, modal_line, p_modal)
    return pc.ours_at(surv, idx, np.asarray(line, float) - t), t


def survival(tidy: Path, cache: Path | None):
    """Ahead model, version B survival tables per fold (pricecompare's), and the walk-forward
    position of each player-game per fold."""
    wf = pd.read_parquet(tidy / pc.MODELS["ahead"], filters=[("season", "<=", 2025)])
    wf = wf[wf.season <= 2025].reset_index(drop=True)
    frames = pc.fold_frames(wf)
    surv = pc.all_survival({"ahead": frames}, pc.DRAWS, 1, cache)
    pos = pd.concat(
        [
            held[["espn_game_id", "espn_player_id"]]
            .astype(str)
            .assign(fold=fold, pos=np.arange(len(held)))
            for fold, (_, held) in frames.items()
        ],
        ignore_index=True,
    )
    return {f: surv[("ahead", f, "B")] for f in FOLD_ORDER}, pos


def add_translations(b: pd.DataFrame, surv, pos, emp, lad) -> pd.DataFrame:
    """Qualifying rows get con_emp, con_ladder, con_shape, t_con, t_book, ours_modal."""
    b = b.merge(pos, on=["fold", "espn_game_id", "espn_player_id"], how="left")
    band = pc.band_of(b.market, b.modal_line).to_numpy()
    b["band_modal"] = band
    b["con_emp"] = translate_empirical(b.con_raw, slope_lookup(emp, b.market, band), b.gap)
    b["con_ladder"] = translate_empirical(b.con_raw, slope_lookup(lad, b.market, band), b.gap)
    for c in ("con_shape", "t_con", "t_book", "ours_modal"):
        b[c] = np.nan
    for fold in FOLD_ORDER:
        for s in pc.SERIES:
            m = ((b.fold == fold) & (b.market == s)).to_numpy() & b.pos.notna().to_numpy()
            if not m.any():
                continue
            tab, idx = surv[fold][s], b.loc[m, "pos"].to_numpy(int)
            ml, cf = b.loc[m, "modal_line"].to_numpy(float), b.loc[m, "con_raw"].to_numpy(float)
            line, bf = b.loc[m, "point"].to_numpy(float), b.loc[m, "fair"].to_numpy(float)
            p, t = translate_shape(tab, idx, ml, cf, line)
            b.loc[m, "con_shape"] = p
            b.loc[m, "t_con"] = t
            b.loc[m, "t_book"] = pc.shift_to_match(tab, idx, line, bf)
            b.loc[m, "ours_modal"] = pc.chance_from_survival(tab, idx, ml)
    return b


# --------------------------------------------------------------------------- tables


def funnel_table(b: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = b[(b.fold == fold) & (b.timing == t)]
            props = g.drop_duplicates(PG)
            q = g[g.qualifies]
            off = q[q.gap != 0]
            out.append(
                {
                    "fold": fold,
                    "season": SEASON[fold],
                    "timing": t,
                    "pairing": PAIRING[t],
                    "props": len(props),
                    "props_3_books_plus": int(props.qualifies.sum()),
                    "props_lost": int((~props.qualifies).sum()),
                    "props_with_off_book": int(off.drop_duplicates(PG).shape[0]),
                    "book_rows": len(g),
                    "book_rows_in_3_book_props": len(q),
                    "book_rows_lost": len(g) - len(q),
                    "off_rows": len(off),
                    "off_rows_push_left_out_of_scores": int(off.push.sum()),
                    "off_rows_no_walkforward_position": int(off.pos.isna().sum()),
                    "mean_books_per_qualifying_prop": float(props[props.qualifies].n_total.mean()),
                }
            )
    return pd.DataFrame(out)


def shares_table(q: pd.DataFrame) -> pd.DataFrame:
    """Share of qualifying book-rows off by 0.5, 1.0, 1.5+, by fold, timing, market and book."""
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = q[(q.fold == fold) & (q.timing == t)]
            dims = [("all", g.assign(k="all")), ("market", g.assign(k=g.market)),
                    ("book", g.assign(k=g.book))]  # fmt: skip
            for dim, f in dims:
                for name, c in f.groupby("k", sort=True):
                    ac = c.abs_class.to_numpy()
                    out.append(
                        {
                            "fold": fold, "timing": t, "pairing": PAIRING[t], "dim": dim,
                            "group": name, "book_rows": len(c),
                            "share_off_any": float((ac != "0").mean()),
                            "share_off_0.5": float((ac == "0.5").mean()),
                            "share_off_1.0": float((ac == "1.0").mean()),
                            "share_off_1.5+": float((ac == "1.5+").mean()),
                            "share_below_modal": float((c.gap < 0).mean()),
                            "share_above_modal": float((c.gap > 0).mean()),
                            "share_of_book_rows_on_modal_line_with_1_book": float(
                                (c.n_modal == 1).mean()
                            ),
                        }
                    )  # fmt: skip
    return pd.DataFrame(out)


def _offset(num, den) -> float:
    d = float(np.mean(den))
    return float(np.mean(num)) / d if d != 0 else np.nan


def lean_table(off: pd.DataFrame) -> pd.DataFrame:
    """How the off book's price leans, by signed gap class (and market)."""
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = off[(off.fold == fold) & (off.timing == t)]
            for dim, f in [
                ("signed gap", g.assign(k=g.signed_class)),
                ("signed gap x market", g.assign(k=g.signed_class + " " + g.market)),
            ]:
                for name, c in f.groupby("k", sort=True):
                    lean = c.fair - c.con_raw
                    opinion = c.t_book - c.t_con
                    out.append(
                        {
                            "fold": fold, "timing": t, "pairing": PAIRING[t], "dim": dim,
                            "group": name, "n": len(c), "mean_gap": float(c.gap.mean()),
                            "mean_con_raw": float(c.con_raw.mean()),
                            "mean_book": float(c.fair.mean()),
                            "mean_lean_book_minus_con_raw": float(lean.mean()),
                            "mean_con_emp": float(c.con_emp.mean()),
                            "mean_con_ladder": float(c.con_ladder.mean()),
                            "mean_con_shape": float(c.con_shape.mean()),
                            "offset_by_price_emp": _offset(lean, c.con_emp - c.con_raw),
                            "offset_by_price_ladder": _offset(lean, c.con_ladder - c.con_raw),
                            "offset_by_price_shape": _offset(lean, c.con_shape - c.con_raw),
                            "mean_opinion_points_book_minus_con": float(opinion.mean()),
                            "offset_points": 1 - float(opinion.mean()) / float(c.gap.mean()),
                        }
                    )  # fmt: skip
    return pd.DataFrame(out)


def choose_translation(dev_off: pd.DataFrame) -> tuple[str, dict]:
    y = dev_off.over.to_numpy(float)
    ll = {c: pc.log_loss(y, dev_off[c]) for c in ("con_emp", "con_shape")}
    return min(ll, key=ll.get), ll


def fit_blends(off: pd.DataFrame, con_col: str) -> tuple[pd.DataFrame, dict]:
    """Weights per timing (all gap sizes together: nearly every off row is a full point, and
    the other classes are too small to fit alone), fitted on dev (2023-24) off rows."""
    dev = off[off.fold == "dev"]
    rows, w = [], {}
    for t in TIMINGS:
        g = dev[dev.timing == t]
        y = g.over.to_numpy(float)
        wb, llb = pc.fit_blend(y, g.book_p, g[con_col])
        wo, llo = pc.fit_blend(y, g.ahead_B, g[con_col])
        w[t] = (wb, wo)
        rows.append({"timing": t, "pairing": PAIRING[t], "translation": con_col,
                     "dev_rows": len(g), "weight_on_book": wb, "dev_ll_blend_book": llb,
                     "weight_on_ours": wo, "dev_ll_blend_ours": llo,
                     "dev_ll_translation": pc.log_loss(y, g[con_col]),
                     "dev_ll_book": pc.log_loss(y, g.book_p),
                     "dev_ll_ours": pc.log_loss(y, g.ahead_B)})  # fmt: skip
    return pd.DataFrame(rows), w


def add_blends(off: pd.DataFrame, con_col: str, w: dict) -> pd.DataFrame:
    off = off.copy()
    off["blend_book"] = np.nan
    off["blend_ours"] = np.nan
    for t, (wb, wo) in w.items():
        m = (off.timing == t).to_numpy()
        off.loc[m, "blend_book"] = pc.blend(off.loc[m, "book_p"], off.loc[m, con_col], wb)
        off.loc[m, "blend_ours"] = pc.blend(off.loc[m, "ahead_B"], off.loc[m, con_col], wo)
    return off


def chance_cols(df: pd.DataFrame) -> dict[str, np.ndarray]:
    src = {"book": "book_p", "ours": "ahead_B"}
    return {c: df[src.get(c, c)].to_numpy(float) for c in CHANCES}


def scores_table(off: pd.DataFrame) -> pd.DataFrame:
    """Log loss and Brier at the off line, every chance, with the paired gap to the off book's
    own fair chance (negative: better than the book) and its se by game day and by game."""
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = off[(off.fold == fold) & (off.timing == t)]
            dims = [("all", g.assign(k="all")), ("abs gap", g.assign(k=g.abs_class)),
                    ("signed gap", g.assign(k=g.signed_class)),
                    ("market", g.assign(k=g.market)),
                    ("abs gap x market", g.assign(k=g.abs_class + " " + g.market))]  # fmt: skip
            for dim, f in dims:
                for name, c in f.groupby("k", sort=True):
                    y = c.over.to_numpy(float)
                    ch = chance_cols(c)
                    base = pc.row_log_loss(y, ch["book"])
                    day, game = c.game_date.to_numpy(), c.espn_game_id.to_numpy()
                    for name_c, p in ch.items():
                        d = pc.row_log_loss(y, p) - base
                        m, se_day = pc.clustered_mean_se(d, day)
                        _, se_game = pc.clustered_mean_se(d, game)
                        out.append({"fold": fold, "timing": t, "pairing": PAIRING[t],
                                    "dim": dim, "group": name, "chance": name_c, "n": len(c),
                                    "log_loss": pc.log_loss(y, p), "brier": pc.brier(y, p),
                                    "mean_chance": float(p.mean()), "share_over": float(y.mean()),
                                    "ll_minus_book": m, "se_by_day": se_day,
                                    "se_by_game": se_game})  # fmt: skip
    return pd.DataFrame(out)


def calibration_table(off: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = off[(off.fold == fold) & (off.timing == t)]
            for ac in ["all", *ABS_CLASSES]:
                c = g if ac == "all" else g[g.abs_class == ac]
                for name, p in chance_cols(c).items():
                    if name == "con_raw":
                        continue
                    agg = (
                        pd.DataFrame({"p": p, "y": c.over.to_numpy(float), "bin": pc.chance_bin(p)})
                        .groupby("bin", observed=False)
                        .agg(n=("y", "size"), mean_chance=("p", "mean"), share_over=("y", "mean"))
                        .reset_index()
                    )
                    agg.insert(0, "chance", name)
                    agg.insert(0, "abs_class", ac)
                    agg.insert(0, "pairing", PAIRING[t])
                    agg.insert(0, "timing", t)
                    agg.insert(0, "fold", fold)
                    out.append(agg)
    res = pd.concat(out, ignore_index=True)
    res["bin"] = res.bin.astype(str)
    return res


def right_table(off: pd.DataFrame) -> pd.DataFrame:
    """Who was right: share over at the off line against each chance, by signed gap class."""
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = off[(off.fold == fold) & (off.timing == t)]
            for name, c in g.groupby("signed_class", sort=True):
                y = c.over.to_numpy(float)
                share = float(y.mean())
                cells = {"fold": fold, "timing": t, "pairing": PAIRING[t], "signed_class": name,
                         "n": len(c), "share_over": share}  # fmt: skip
                for k, p in chance_cols(c).items():
                    if k.startswith("blend"):
                        continue
                    cells[f"mean_{k}"] = float(p.mean())
                    cells[f"over_minus_{k}"] = share - float(p.mean())
                    cells[f"ll_{k}"] = pc.log_loss(y, p)
                # where the share over sits between the book (0) and the translated consensus (1)
                gap = cells["mean_con_shape"] - cells["mean_book"]
                cells["toward_con_shape"] = (share - cells["mean_book"]) / gap if gap else np.nan
                gap = cells["mean_con_emp"] - cells["mean_book"]
                cells["toward_con_emp"] = (share - cells["mean_book"]) / gap if gap else np.nan
                out.append(cells)
    return pd.DataFrame(out)


MOVE_ORDER = [
    "closed: book moved to modal", "closed: consensus moved to book", "closed: both moved",
    "still off: narrower", "still off: same size", "still off: wider", "still off: other side",
    "book has no line later", "under 3 books later",
]  # fmt: skip


def move_category(gap1, line1, modal1, line2, modal2, ok2, present) -> np.ndarray:
    """One label per off row followed to a later timing (MOVE_ORDER)."""
    gap2 = round_half(line2 - modal2)
    book_moved = line2 != line1
    con_moved = modal2 != modal1
    a1, a2 = np.abs(gap1), np.abs(gap2)
    return np.select(
        [
            ~present,
            ~ok2,
            (gap2 == 0) & book_moved & ~con_moved,
            (gap2 == 0) & ~book_moved & con_moved,
            gap2 == 0,
            np.sign(gap2) != np.sign(gap1),
            a2 < a1,
            a2 == a1,
        ],
        [
            MOVE_ORDER[7],
            MOVE_ORDER[8],
            MOVE_ORDER[0],
            MOVE_ORDER[1],
            MOVE_ORDER[2],
            MOVE_ORDER[6],
            MOVE_ORDER[3],
            MOVE_ORDER[4],
        ],  # fmt: skip
        MOVE_ORDER[5],
    )


def moves_frame(b: pd.DataFrame, t1: str, t2: str) -> pd.DataFrame:
    """Qualifying rows at t1 (off and on the modal line) joined to the same book's row at t2."""
    keys = ["fold", "book", *PG]
    a = b[(b.timing == t1) & b.qualifies]
    later = b[b.timing == t2][[*keys, "point", "modal_line", "qualifies"]].rename(
        columns={"point": "line2", "modal_line": "modal2", "qualifies": "ok2"}
    )
    j = a.merge(later, on=keys, how="left", validate="one_to_one")
    present = j.line2.notna().to_numpy()
    j["move"] = move_category(
        j.gap.to_numpy(float), j.point.to_numpy(float), j.modal_line.to_numpy(float),
        j.line2.to_numpy(float), j.modal2.to_numpy(float),
        j.ok2.fillna(False).to_numpy(bool), present,
    )  # fmt: skip
    j["book_toward"] = present & (np.sign(j.line2 - j.point) == -np.sign(j.gap)) & (j.gap != 0)
    j["con_toward"] = present & (np.sign(j.modal2 - j.modal_line) == np.sign(j.gap)) & (j.gap != 0)
    j["off_later"] = present & j.ok2.fillna(False) & (round_half(j.line2 - j.modal2) != 0)
    return j


def moves_table(b: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    """Shares of each move by gap class, and the outcome by move (from the open to the close
    and to the morning, and from the morning to the close)."""
    sc = off.set_index(["fold", "timing", "book", *PG])
    out = []
    for t1, t2 in [("open", "morning"), ("open", "close"), ("morning", "close")]:
        j = moves_frame(b, t1, t2)
        for fold in FOLD_ORDER:
            jf = j[j.fold == fold]
            on = jf[jf.gap == 0]
            for ac in ["all off", *ABS_CLASSES]:
                g = jf[jf.gap != 0] if ac == "all off" else jf[jf.abs_class == ac]
                if len(g) == 0:
                    continue
                followed = g[~g.move.isin(MOVE_ORDER[7:])]
                head = {"fold": fold, "from": t1, "to": t2, "abs_class": ac, "n": len(g),
                        "n_followed": len(followed),
                        "share_book_moved_toward_modal": float(g.book_toward.mean()),
                        "share_consensus_moved_toward_book": float(g.con_toward.mean()),
                        "base_rate_on_modal_rows_off_later": float(on.off_later[
                            ~on.move.isin(MOVE_ORDER[7:])].mean()),
                        }  # fmt: skip
                idx = pd.MultiIndex.from_frame(g.assign(timing=t1)[["fold", "timing", "book", *PG]])
                sub = sc.reindex(idx)
                for mv in MOVE_ORDER:
                    m = (g.move == mv).to_numpy()
                    cell = {**head, "move": mv, "rows": int(m.sum()),
                            "share_of_all": float(m.mean()),
                            "share_of_followed": float(m.sum() / max(len(followed), 1))
                            if mv not in MOVE_ORDER[7:] else np.nan}  # fmt: skip
                    s = sub[m]
                    s = s[s.over.notna()]
                    if len(s):
                        y = s.over.to_numpy(float)
                        cell.update({"scored": len(s), "share_over": float(y.mean()),
                                     "mean_book": float(s.book_p.mean()),
                                     "mean_con_shape": float(s.con_shape.mean()),
                                     "ll_book": pc.log_loss(y, s.book_p),
                                     "ll_con_shape": pc.log_loss(y, s.con_shape),
                                     "ll_con_emp": pc.log_loss(y, s.con_emp)})  # fmt: skip
                    out.append(cell)
    return pd.DataFrame(out)


def _ret_cells(r, over_side, day, game) -> dict:
    if len(r) == 0:
        return {"bets": 0}
    m, se = pc.clustered_mean_se(r, day)
    _, se_g = pc.clustered_mean_se(r, game)
    return {"bets": len(r), "share_over_side": float(np.mean(over_side)), "mean_return": m,
            "se_by_day": se, "se_by_game": se_g}  # fmt: skip


def side_rule(gap) -> np.ndarray:
    """Consensus side: True = over (off line below the modal line), False = under (above)."""
    return np.asarray(gap, float) < 0


def returns_table(off_all: pd.DataFrame) -> pd.DataFrame:
    """SECONDARY. Flat 1-unit stakes at the off book's posted price (pushes return 0)."""
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            g = off_all[(off_all.fold == fold) & (off_all.timing == t)]
            dims = [("all", g.assign(k="all")), ("abs gap", g.assign(k=g.abs_class)),
                    ("market", g.assign(k=g.market)),
                    ("abs gap x market", g.assign(k=g.abs_class + " " + g.market))]  # fmt: skip
            for dim, f in dims:
                for name, c in f.groupby("k", sort=True):
                    r_over, r_under = pc.bet_returns(c)
                    con = side_rule(c.gap)
                    d = (c.ahead_B - c.fair).to_numpy(float)
                    ours = d > 0
                    big = np.abs(d) >= BIG_D
                    day, game = c.game_date.to_numpy(), c.espn_game_id.to_numpy()
                    rules = [
                        ("consensus side", np.ones(len(c), bool), con),
                        ("reverse side (control)", np.ones(len(c), bool), ~con),
                        ("our side, every off row", np.ones(len(c), bool), ours),
                        ("our side, |ours - book| >= 10 points", big, ours),
                        ("consensus side and our side agree", ours == con, con),
                        ("every over", np.ones(len(c), bool), np.ones(len(c), bool)),
                        ("every under", np.ones(len(c), bool), np.zeros(len(c), bool)),
                    ]
                    for rule, take, over_side in rules:
                        r = np.where(over_side, r_over, r_under)[take]
                        out.append({"fold": fold, "timing": t, "pairing": PAIRING[t],
                                    "dim": dim, "group": name, "rule": rule,
                                    **_ret_cells(r, over_side[take], day[take], game[take]),
                                    "mean_vig": float(c.vig[take].mean()) if take.any()
                                    else np.nan})  # fmt: skip
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- best posted line


def best_lines(q: pd.DataFrame) -> pd.DataFrame:
    """One row per qualifying prop, timing and side: the best posted line and price for that
    side against the modal line (median and best price there)."""
    q = q.assign(prof_over=profit(q.over_price), prof_under=profit(q.under_price))
    r_over, r_under = pc.bet_returns(q)
    q = q.assign(r_over=r_over, r_under=r_under)
    parts = []
    for side in ("over", "under"):
        prof, ret = f"prof_{side}", f"r_{side}"
        asc_line = side == "over"
        best = q.sort_values([*PROP, "fold", "point", prof, "book"],
                             ascending=[True] * (len(PROP) + 1) + [asc_line, False, True],
                             kind="mergesort").drop_duplicates(["fold", *PROP])  # fmt: skip
        at_modal = q[q.gap == 0]
        mod = at_modal.groupby(["fold", *PROP], observed=True).agg(
            modal_prof_median=(prof, "median"), modal_prof_best=(prof, "max"),
            modal_ret_mean=(ret, "mean"))  # fmt: skip
        mb = at_modal.sort_values([*PROP, "fold", prof, "book"],
                                  ascending=[True] * (len(PROP) + 1) + [False, True],
                                  kind="mergesort").drop_duplicates(["fold", *PROP])  # fmt: skip
        mod = mod.join(mb.set_index(["fold", *PROP])[[ret]].rename(columns={ret: "modal_ret_best"}))
        bb = best.set_index(["fold", *PROP])
        oriented = 1.0 if side == "over" else -1.0
        res = pd.DataFrame(
            {
                "side": side,
                "best_line": bb.point,
                "modal_line": bb.modal_line,
                "best_book": bb.book,
                "line_gain": oriented * (bb.modal_line - bb.point),
                "best_prof": bb[prof],
                "best_ret": bb[ret],
                "ours_best": bb.ahead_B if side == "over" else 1 - bb.ahead_B,
                "ours_modal": bb.ours_modal if side == "over" else 1 - bb.ours_modal,
                "con_shape_best": bb.con_shape if side == "over" else 1 - bb.con_shape,
                "con_emp_best": bb.con_emp if side == "over" else 1 - bb.con_emp,
                "con_modal": bb.con_raw if side == "over" else 1 - bb.con_raw,
                "ours_d_modal": oriented * (bb.ours_modal - bb.con_raw),
                "game_date": bb.game_date,
                "push": bb.push,
            }
        ).join(mod)
        parts.append(res.reset_index())
    return pd.concat(parts, ignore_index=True)


def bestline_table(bl: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            for side in ("over", "under"):
                g = bl[(bl.fold == fold) & (bl.timing == t) & (bl.side == side)]
                for mk in ["all", *pc.SERIES]:
                    c = g if mk == "all" else g[g.market == mk]
                    if len(c) == 0:
                        continue
                    diff = c.line_gain != 0
                    dec_b, dec_mm, dec_mb = 1 + c.best_prof, 1 + c.modal_prof_median, \
                        1 + c.modal_prof_best  # fmt: skip
                    out.append(
                        {
                            "fold": fold, "timing": t, "pairing": PAIRING[t], "side": side,
                            "market": mk, "props": len(c),
                            "share_best_line_differs": float(diff.mean()),
                            "mean_line_gain": float(c.line_gain.mean()),
                            "mean_line_gain_when_differs": float(c.line_gain[diff].mean()),
                            "mean_ours_gain": float((c.ours_best - c.ours_modal).mean()),
                            "mean_ours_gain_when_differs": float(
                                (c.ours_best - c.ours_modal)[diff].mean()),
                            "mean_con_shape_gain": float((c.con_shape_best - c.con_modal).mean()),
                            "mean_con_shape_gain_when_differs": float(
                                (c.con_shape_best - c.con_modal)[diff].mean()),
                            "mean_decimal_best": float(dec_b.mean()),
                            "mean_decimal_modal_median": float(dec_mm.mean()),
                            "mean_decimal_modal_best": float(dec_mb.mean()),
                            "mean_decimal_best_when_differs": float(dec_b[diff].mean()),
                            "mean_decimal_modal_median_when_differs": float(dec_mm[diff].mean()),
                            "exp_return_con_shape_best": float(
                                (c.con_shape_best * dec_b - 1).mean()),
                            "exp_return_con_emp_best": float((c.con_emp_best * dec_b - 1).mean()),
                            "exp_return_con_modal_median": float((c.con_modal * dec_mm - 1).mean()),
                            "exp_return_con_modal_best": float((c.con_modal * dec_mb - 1).mean()),
                        }
                    )  # fmt: skip
    return pd.DataFrame(out)


def bestline_returns_table(bl: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """SECONDARY. Realized flat-stake returns: every prop's side at the best posted line, at
    the modal line's best price and the average modal book; and Part M's gap-of-10-points rule
    on these props (per book row, d against that book's fair) against one bet per prop on our
    side (d = ours - consensus at the modal line) at the modal line and at the best line."""
    out = []
    r_over, r_under = pc.bet_returns(q)
    qd = (q.ahead_B - q.fair).to_numpy(float)
    for fold in FOLD_ORDER:
        for t in TIMINGS:
            head = {"fold": fold, "timing": t, "pairing": PAIRING[t]}
            for side in ("over", "under"):
                g = bl[(bl.fold == fold) & (bl.timing == t) & (bl.side == side)]
                day, game = g.game_date.to_numpy(), g.espn_game_id.to_numpy()
                ones = np.full(len(g), side == "over")
                for rule, col in [
                    ("every prop, best posted line", "best_ret"),
                    ("every prop, modal line best price", "modal_ret_best"),
                    ("every prop, modal line average book", "modal_ret_mean"),
                ]:
                    out.append(
                        {
                            **head,
                            "rule": f"{rule} ({side})",
                            **_ret_cells(g[col].to_numpy(float), ones, day, game),
                        }
                    )
            m = ((q.fold == fold) & (q.timing == t)).to_numpy()
            take = m & (np.abs(qd) >= BIG_D)
            r = np.where(qd > 0, r_over, r_under)[take]
            out.append({**head, "rule": "Part M rule on these props: per book row, |ours - its "
                        "fair| >= 10 points",
                        **_ret_cells(r, (qd > 0)[take], q.game_date.to_numpy()[take],
                                     q.espn_game_id.to_numpy()[take])})  # fmt: skip
            g = bl[(bl.fold == fold) & (bl.timing == t)]
            pick = g[g.ours_d_modal >= BIG_D]  # the side ours favours by 10+ at the modal line
            day, game = pick.game_date.to_numpy(), pick.espn_game_id.to_numpy()
            over = (pick.side == "over").to_numpy()
            for rule, col in [("per prop, our side by 10+ at the modal line, best posted line",
                               "best_ret"),
                              ("per prop, our side by 10+ at the modal line, modal line best "
                               "price", "modal_ret_best"),
                              ("per prop, our side by 10+ at the modal line, modal line average "
                               "book", "modal_ret_mean")]:  # fmt: skip
                out.append(
                    {**head, "rule": rule, **_ret_cells(pick[col].to_numpy(float), over, day, game)}
                )
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- run


def load_books(tidy: Path) -> pd.DataFrame:
    r = pd.read_parquet(tidy / "pricecompare_rows.parquet", columns=ROW_COLS)
    r = r[(r.line_type == "main") & (r.book != "consensus")].drop(columns="line_type")
    return r.reset_index(drop=True)


def build(tidy: Path, cache: Path | None, ladder: pd.DataFrame | None = None) -> dict:
    t0 = time.time()
    notes: dict = {"min_books": MIN_BOOKS, "min_cell": MIN_CELL}
    books = load_books(tidy)
    con, modal = modal_table(books)
    b = attach_gaps(books, modal)
    surv, pos = survival(tidy, cache)
    notes["seconds_load"] = round(time.time() - t0, 1)

    dev_con = con[con.timing.isin(TIMINGS)].merge(
        b[["timing", *PG, "fold"]].drop_duplicates(), on=PROP
    )
    emp = fit_slopes(split_pairs(dev_con[dev_con.fold == "dev"]), "split props (i)")
    lad = fit_slopes(ladder if ladder is not None else ladder_pairs(tidy), "book ladders")
    slopes = pd.concat([emp, lad], ignore_index=True)

    q = b[b.qualifies].reset_index(drop=True)
    q = add_translations(q, surv, pos, emp, lad)
    q["book_p"] = q.fair
    off_all = q[(q.gap != 0) & q.pos.notna()].reset_index(drop=True)
    off = off_all[~off_all.push].reset_index(drop=True)
    con_col, ll_choice = choose_translation(off[off.fold == "dev"])
    notes["translation_for_blends"] = con_col
    notes["dev_log_loss_by_translation"] = ll_choice
    blend_tab, w = fit_blends(off, con_col)
    off = add_blends(off, con_col, w)
    bl = best_lines(q[q.pos.notna()])
    out = {
        "funnel": funnel_table(b.merge(q[["fold", "timing", "book", *PG, "pos"]],
                                       on=["fold", "timing", "book", *PG], how="left")),
        "shares": shares_table(q),
        "slopes": slopes,
        "lean": lean_table(off),
        "scores": scores_table(off),
        "calibration": calibration_table(off),
        "blend": blend_tab,
        "right": right_table(off),
        "moves": moves_table(b, off),
        "returns": returns_table(off_all),
        "bestline": bestline_table(bl),
        "bestline_returns": bestline_returns_table(bl, q[q.pos.notna()]),
    }  # fmt: skip
    notes["seconds_total"] = round(time.time() - t0, 1)
    return {"rows": q.merge(off[["fold", "timing", "book", *PG, "blend_book", "blend_ours"]],
                            on=["fold", "timing", "book", *PG], how="left"),
            **out, "notes": notes}  # fmt: skip


def write(res: dict, tidy: Path) -> None:
    rows = res["rows"].drop(columns=["book_p"])
    rows.to_parquet(tidy / "offmarket_rows.parquet", index=False)
    for name, tab in res.items():
        if isinstance(tab, pd.DataFrame) and name != "rows":
            tab.to_csv(tidy / f"offmarket_{name}.csv", index=False, float_format="%.6g")
    (tidy / "offmarket_notes.json").write_text(json.dumps(res["notes"], indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nbaprops.offmarket", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    p.add_argument("--cache-dir", type=Path, default=None, help="pricecompare's survival cache")
    args = p.parse_args(argv)
    res = build(args.tidy_dir, args.cache_dir)
    write(res, args.tidy_dir)
    pd.set_option("display.width", 220)
    f = res["funnel"]
    print(f.to_string())
    s = res["scores"]
    print(
        s[(s.dim == "abs gap")]
        .pivot_table(index=["fold", "timing", "group"], columns="chance", values="ll_minus_book")
        .round(5)
        .to_string()
    )
    print(json.dumps(res["notes"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
