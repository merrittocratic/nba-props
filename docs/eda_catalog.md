# EDA Catalog

One entry per candidate feature (and per outcome-profile question). Each entry has a
hypothesis and an expected result written **before** plotting, then the figures, the
observed result and a decision: include / transform / exclude / revisit, or
"include (override)" when Steve keeps a feature against the evidence.

This is documentation, not a gate. Figures are Plotly HTML under `eda/figures/`
(gitignored; regenerate with the script named in each entry).

Targets: `actual` (the stat) and `margin` (`actual - line`). The market line is the
benchmark: a feature only helps a betting model if it explains `margin`, not just
`actual`.

## Leakage rule

Every feature must be computable as of the snapshot it is paired with. Season totals
from NBA.com may only be used for games in a *later* season unless pulled with
`DateFrom`/`DateTo` ending the day before the game.

---

## Part A: outcome profile (no features yet)

Script: `eda/01_outcome_profile.py`. Every chart carries its own small print (unit, axes,
groups, what was left out); the shared terms are defined here.

### Definitions used in every Part A chart

| Term | Meaning |
|---|---|
| Player-game | One player in one game in one market, players who played only. |
| Book-line | One book's main line for one player-game. A player priced by 8 books is 8 book-lines, so book-line counts overstate the independent sample. |
| Main line | The one line per book and snapshot priced nearest 50/50 (smallest gap between no-vig over probability and 50%). 87% of book-lines have only one line posted; Unibet, BetRivers, MyBookie, Barstool and Bovada post ladders. For 0.5% of book-lines no line has both prices (mostly Pick6 and MyBookie) and the first listed is used. |
| No-vig over probability | Over implied probability / (over + under implied probabilities), from American odds. |
| Consensus line | Median of the books' main lines for that player-game and snapshot. Median 7 books at close; 7% of player-games have one book and 6% have two, where "consensus" is just that book or the midpoint. A median of an even number of books can be a whole number (1-5% of lines). |
| Margin | Actual stat minus the line. Above 0 = over. |
| Snapshot | `open` (first time lines are posted), `morning` (11:00 ET), `close` (one hour before tip). Base table is `close` unless stated. |
| Season | ESPN's label is the end year; charts show it as 2023-24. Regular season, play-in and playoffs are pooled in A1-A5 (A6 splits them). Preseason is not in the data: the Odds API lists it under a separate sport key that was never pulled. 2022-23 is playoffs only (35 games) and 2026-27 runs to 2026-10-29. |
| Line level on an x-axis | The line value itself, one group per half-point line (a whole-number consensus such as 12.0 is grouped with 12.5). Groups under a stated minimum count are left out. |

Chart audit, 2026-11-15 (after the A4 quintile problem): three more build errors fixed.
`a1_sd_vs_line` grouped lines with `round()`, which rounds halves to even, so each even
number pooled two lines (2.5 with 1.5) and odd numbers held only whole-number lines; it now
uses one group per line. `a1_margin_hist` used automatic bins that did not line up with
half-point margins; bins are now one unit wide. `a3_open_vs_close_mae` drew open and close
as side-by-side bars that could not show a 1% difference; it now plots the change. No
number quoted in A1-A3 below changed.

### A1. Margin distribution by market
- **Question:** what does `actual - consensus close line` look like per market?
- **Expected (written before plotting):** median slightly below 0 and right-skewed in
  every market, because stats are counts bounded at 0 with a long upper tail. Skew is
  strongest for threes and assists (many low lines, many zeros). Spread grows with the
  line, roughly like a count variable (sd ~ sqrt(line) or wider).
- **Figures:** `a1_margin_hist.html`, `a1_sd_vs_line.html`
- **Observed (2026-11-01, close, ~50-57K player-games per market):** confirmed. The median
  margin is -0.5 in every market and the mean is slightly positive (points +0.20,
  assists +0.15, threes +0.11), so lines sit at the median, below the mean. Skew is
  biggest for threes (0.81), then assists (0.59) and rebounds (0.50), and smallest for
  PRA (0.17). The margin sd is 1.4 (threes), 2.0 (assists), 2.6 (rebounds), 6.3 (points),
  7.9 (PRA).
- **Decision:** model the full distribution (quantiles or a count likelihood such as
  negative binomial), not a point estimate, and price over/under from it. Using the mean
  as the line would lean every pick over.

### A2. Over rate by market, season and line level
- **Question:** do overs hit 50% at main lines? Does it depend on how high the line is?
- **Expected:** overall under rate around 51-53%. The under edge is biggest on low
  lines (0.5-4.5 threes/assists/rebounds) and close to zero on high points lines.
- **Figures:** `a2_over_rate_market_season.html`, `a2_over_rate_by_line.html`,
  `a2_calibration_by_line.html` (over rate minus no-vig implied probability: this is the
  edge measure, because the raw over rate ignores price)
- **Observed (2026-11-01, books' main close lines, 2.07M book-lines):** overall over rate
  48.0%, so 52% under, inside the expected range. Against the no-vig price, overs come
  in 1.0-1.9 points short in every market: assists -1.0, points -1.5, rebounds -1.8,
  threes -1.9. Line level matters in places I didn't expect. Threes get worse as the line
  rises (2.5: -3.0, 3.5: -4.3, 4.5: -8.7 points). Low points lines (2.5-4.5) are -2 to -5.
  The 0.5 assists line is the one bucket where overs beat the price (+2.5).
  Seasons: ESPN labels a season by its end year (2024 = 2023-24); "2023" is only the
  2023 playoffs (35 games) and "2027" is the first 10 days of the 2026-27 regular season
  (2026-10-20 to 10-29, 71 games), so ignore their extremes.
- **Caveats:** the rows are book-lines, not independent player-games, so the CIs are too
  narrow. A ~1.5-point lean under is smaller than the vig, so on its own it
  isn't a bet. Measured 2026-11-15: sportsbook over and under implied probabilities sum to
  106.8% at the close in every market (FanDuel 106.0%, Caesars 107.8%; typical prices -115
  / -115 or -110 / -120), so a side has to beat its no-vig price by about 3.4 points to
  break even. An earlier version of this entry said "~4.5% vig", which was too low.
- **Decision:** keep line level x market as a model input (or apply a calibration layer
  after the model). The threes 3.5+ under is worth a closer look once B1 (3PA share) is
  built.

### A3. Book vs consensus and open vs close
- **Question:** which books are off consensus, and is the close more accurate than
  the open?
- **Expected:** close MAE below open MAE in every market (the close carries injury
  news). DFS sites (PrizePicks, Underdog, Pick6) sit closest to consensus because they
  copy lines; offshore books (Bovada, MyBookie, BetOnline) differ most.
- **Figures:** `a3_open_vs_close_mae.html`, `a3_book_offset.html`
- **Observed (2026-11-01):** the close is more accurate than the open in every market,
  but only by about 1% (points MAE 5.25 -> 5.20, threes 1.201 -> 1.199). Big news mostly
  pulls a player's line rather than moving it. The book ranking only partly matches the
  guess. Underdog and William Hill (Caesars) track consensus most closely. The
  Kambi-powered books (BetRivers, Unibet), FanDuel and BetMGM move furthest from it.
  PrizePicks is close on points but loose on rebounds and assists. Offshore books are
  not the outliers I expected.
- **Decision:** use the consensus close as the benchmark line. Line shopping and
  book-specific stale lines are worth their own study (BetRivers/FanDuel vs consensus)
  later; not a model feature.

### A4. Pregame line movement by opening-line band
- **Question:** how do lines move from open to morning to close, split by the level of the
  opening line, and does the move predict the result?
- **Definitions:**
  - *Unit:* one player-game-market with a consensus line at both `open` and `close`
    (consensus = median of the books' main lines, as above).
  - *Move:* consensus line at the snapshot minus the consensus opening line, in stat
    units. Lines that didn't move count as 0 in every average.
  - *Opening-line band:* a fixed range of the consensus opening line, set per market in
    `BANDS` in the script. Each band includes its lower edge.

    | Market | Bands |
    |---|---|
    | Points | under 10, 10 to <15, 15 to <20, 20 to <25, 25+ |
    | Rebounds | under 3, 3 to <5, 5 to <7, 7 to <9, 9+ |
    | Assists | under 2, 2 to <4, 4 to <6, 6 to <8, 8+ |
    | Threes | under 1 (the 0.5 line), 1 to <2, 2 to <3, 3+ |
    | Pts+Reb | under 15, 15 to <20, 20 to <25, 25 to <30, 30+ |
    | Pts+Reb+Ast | under 15, 15 to <20, 20 to <25, 25 to <30, 30 to <35, 35+ |

  - A band describes the line that night, not the player: most players appear in more
    than one band over the sample. "Low band = bench player, top band = star" is a loose
    reading, not something the chart measures.
  - Replaced 2026-11-15: the first version used quintiles of the opening line within
    each market ("Q1 lowest" .. "Q5 highest"). Prop lines take few distinct values, so
    equal-count groups split one line value across groups by row order (threes Q2 and Q3
    were both entirely the 1.5 line; 59-77% of rebounds, assists and threes rows sat on a
    value shared between groups).
- **Expected (written before plotting):** most lines don't move (median 0). Moves get
  bigger as the line rises. Average drift is about 0. Lines that moved up go over more
  often when measured against the open line, but not against the close line.
- **Figures:** `a4_move_path.html`, `a4_move_vs_result.html` (blue dot = actual over rate,
  grey dash = rate implied by the no-vig price; the gap between them is the edge)
- **Observed (2026-11-01, 170K player-games with an open and close consensus):**
  - Share of lines that moved: about half of points lines, 55-58% of combo lines, 19-23%
    of rebounds/assists, and only 8% of threes. In the count markets the price moves
    instead of the line.
  - Size: the mean absolute move is 0.6 for points and 0.8 for PRA.
  - Direction: points and combo lines drift **up** on average (+0.12 to +0.15). The
    drift is biggest for the lowest bands (points under 10: +0.18, PRA under 15: +0.24)
    and about 0 for the top band (points 25+: -0.00, PRA 35+: -0.01). High lines do move
    more often (points: 41% of lines under 10 moved, 57% of lines 25+), as guessed, but
    their moves cancel out, where low lines move mostly up.
  - The count markets show the same ordering at a smaller scale: threes +0.06 on the 0.5
    line down to -0.10 at 3+, assists +0.04 under 2 down to -0.08 at 8+, rebounds +0.11
    under 3 down to -0.03 at 9+.
  - Result: against the open line, up-moves go over 55-62% of the time and down-moves
    37-42%, so the moves carry real information. Against the close line, points and
    combo overs are flat by direction (48-49%), so the close takes it in. Threes,
    rebounds and assists looked like they overshoot (after an up-move only 39% of threes
    went over the new line), but that was the price. Against the no-vig close price the
    gap is -1.6 (threes up), +0.7 (threes down) and -1.1 (assists up), the same 1-2 point
    under lean as A2. Rebounds up (-2.9, se 0.9) is the only cell slightly worse than
    baseline, which isn't enough to act on.
  - Against the open price the moves are a real edge: up-moves beat the open price by
    +4 to +7 points and down-moves fall short by -7 to -9 (points, combos, rebounds,
    assists); threes are smaller (+2.4 / -2.8). That edge exists only for a bet placed at
    the open that anticipates the move.
- **Decision:** candidate features: open-to-close move (direction and size) and opening-line
  level (the opening line itself, not a band). Only three pregame snapshots are available; denser intraday moves need the
  live capture (from 2026-10) or the in-play table.

### A5. How price and line trade off (price per point of line)
- **Question:** when news moves a player's expected output, how much price is one point of
  line worth, and how do books split a move between line and price?
- **Expected (written before plotting):** near the middle of the distribution, a point
  of line is worth roughly the density there: about 1/(sd x 2.5), so ~6% for points
  (sd ~6.3) and far more for threes (sd ~1.4), where one step is most of the move.
- **Observed (2026-11-01, close ladders at Bovada, BetRivers, Unibet):** mean no-vig over
  probability by distance from the main line:

  | Market | -2 | -1 | main | +1 | +2 |
  |---|---|---|---|---|---|
  | Points | 62.7% | 56.3% | 49.9% | 43.7% | 37.7% |
  | PRA | 59.8% | 54.9% | 49.9% | 45.0% | 40.6% |
  | Rebounds | 68.0% | 62.8% | 49.6% | 37.2% | 32.3% |
  | Assists | 69.0% | 64.3% | 49.4% | 35.5% | 31.2% |
  | Threes | | 69.0% | 49.0% | 30.9% | |

  For points, one point of line is worth 8.2% at lines up to 10, 6.8% at 10-15, 5.8% at
  15-20, 5.3% at 20-25, 4.8% at 25-30 and 4.5% above 30 (wider distributions spread the
  probability thinner). In the count markets the first step off the main line is worth
  13-20%, which is why those books move the price instead of the line (A4: 92% of
  threes lines never moved).
- **Decision:** next, follow the same book's line *and* price across open -> morning ->
  close to classify moves (price only; line moves and price resets; both) and to measure
  how big a price move has to get before the line moves. Finer than three pregame
  snapshots would need more frequent pregame capture (costs credits).

### A6. Regular season vs postseason
- **Question:** do the Part A results differ by phase of the season? (Asked as "split out
  preseason"; there is no preseason data, so the split is regular season vs postseason =
  play-in + playoffs.)
- **Expected (written before running):** preseason is a small share of lines, so pooled
  numbers barely move; preseason itself leans further under. Wrong on the premise: zero
  preseason rows. No expectation was written for the postseason before seeing it.
- **Figure:** `a6_phase_gap.html` (over rate minus no-vig over probability, by market and
  phase, one row per player-game)
- **Observed (2026-11-15, close, books' main lines, 299K regular-season and 27K postseason
  player-games):**
  - Overs fall short of the price by 3.4 points in the postseason (se 0.3) against 1.3 in
    the regular season (se 0.1). All four postseasons agree: -4.0, -2.4, -4.4, -3.0.
  - By market (postseason vs regular season): assists -5.2 vs -0.2, PRA -3.9 vs -1.2,
    points -3.6 vs -1.2, threes -3.1 vs -1.7, Pts+Reb -3.1 vs -1.4. Rebounds show no
    difference (-1.4 vs -1.9).
  - Betting every sportsbook under at the close returned +0.0% in the postseason (se 0.6%)
    against -4.1% in the regular season. That is break-even, not a profit; assists alone
    were +3.5% (se 1.4%), the best of six markets, so treat it as a lead, not a result.
  - Pooled A1-A5 numbers are regular-season numbers in practice (92% of player-games).
    Postseason lines also move less (points: 38% of lines moved vs 49% overall).
- **Why (Steve's hypothesis, 2026-11-15: playoff rotations shrink from 10-12 players to
  7-8), tested ad hoc against `box_scores.parquet`, players with 20+ regular-season games:**
  - The shrink is real but smaller than that in the average game: players with 10+ minutes
    per team-game go from 9.1 to 8.3, and the top five's share of minutes from 66% to 72%.
    Players averaging under 18 minutes sit out 48% of postseason games.
  - Minutes against the player's own regular-season average: -4.2 (under 18 min), -3.8
    (18-24), -0.9 (24-30), +2.5 (30-34), +3.5 (34+).
  - The extra under lean is **not** where minutes were cut. It is largest for 30-34 minute
    players (-4.3 postseason vs -0.3 regular), who play more, and absent for 18-24 minute
    players (-1.9 vs -2.1).
  - What drops is production per minute: points per 36 minutes fall about 2.5 in every
    tier (30-34 tier: 20.5 to 17.9). Starters play 2.5 more minutes and still score 0.9
    fewer points; their points line sits only 0.5 below their season average.
  - Holding minutes fixed (within 2 of the player's average), the gap is -4.6 in the
    postseason vs -1.6 in the regular season.
  - Reading: books appear to price the minutes change and under-adjust for lower output
    per minute (slower pace, tougher defense, or both; not separated here).
- **Caveats:** four postseasons, 300 games; the under-return figure was looked at after
  the gap was found; the rotation test is not yet in a script.
- **Decision:** include a postseason indicator as a model input, and build the Part B
  minutes features (B3) so they can interact with it. Next: split per-minute output into
  pace and efficiency using game totals (B6), and move the rotation test into the B-series
  script.

### A7. How one book's line and price move together (A5 follow-up)
- **Question:** when a book's view of a player changes, when does it change the price
  and when does it move the line? How far does it shade the price first?
- **Script:** `eda/02_line_price_moves.py`. Points only.
- **Definitions:**
  - *Chain:* one sportsbook's points line for one player-game, followed across the
    2-hourly snapshots (30 hours to 4 hours before tip) and the 15-minute snapshots (2
    hours to 15 minutes before tip).
  - *Step:* two consecutive snapshots in a chain. 15-minute steps and 2-hour steps are
    reported separately and are not comparable in height.
  - *Line moved:* the main line differs between the two snapshots. *Price only:* same
    line, over or under price differs. Everything else is no change.
  - *Books:* the pooled charts use the nine sportsbooks that post one points line per
    player (BetMGM, BetOnline, DraftKings, Fanatics, FanDuel, MyBookie, PointsBet,
    Caesars, Wynn). Ladder books (Unibet, BetRivers, Barstool, Bovada: more than one line
    in 80%+ of snapshots) are shown only in the by-book chart, because their main line
    is just the rung nearest 50/50. DFS sites are left out (placeholder prices).
- **Expected (written before plotting):** most steps show no change; price-only changes
  outnumber line moves several times over; line moves concentrate in the last 2 hours;
  a book shades the over to about 54-56% before raising a line, then resets to about
  50%; books differ in style.
- **Figures:** `a7_move_type_by_time.html`, `a7_move_chance_by_price.html`,
  `a7_book_style.html`
- **Observed (2026-11-15, 3.9M steps at single-line books):**
  - Frequency: in a 15-minute step in the last 2 hours, 26-36% are price-only changes
    and 5.5-10% are line moves, both rising toward tip-off (final step: 36% and 10%).
    Price-only changes are about four times as common as line moves. As expected.
  - Timing: per 2-hour step, line moves run 6-8% from 28 to 14 hours out and 15-16% from
    6 to 2 hours out. That is under 2% per 15 minutes, against 5.5-10% per 15 minutes in
    the last 2 hours, so line moves are several times denser near tip. As expected.
  - Threshold: lower and sharper than I guessed. With the over at 50% the line moves up
    in 1.7% of 15-minute steps; at 51%, 3.7%; at 52%, 8.5%; at 53% and beyond it sits
    flat at about 11%. Moves down mirror this at 48% and below. So the trigger is about
    2 points of probability off 50%, not 4-6, and shading further does not make a move
    more likely.
  - Reset: 95-98% of line moves are exactly one point. The median price goes from 52%
    on the old line to 48% on the new one (and 48% to 52% for moves down): the book
    flips to the other side of 50%, it does not return to 50%.
  - Translation: a point of line is worth about 5-6% of over probability at these levels
    (A5). A move from "24.5 at 52%" to "25.5 at 48%" is therefore a change of only about
    1.5-2 points of probability, a third of a point of line. The line moves in whole
    points; the price carries the fraction. One line move usually means a small change
    of view crossed a threshold, not a full point of new information.
  - Books: all books trigger at the same 48% / 52%. Style differs in how often they act:
    Fanatics and PointsBet change price in 45% of steps and move lines in 12-14%;
    FanDuel changes price as often (46%) but moves lines in 6%; Caesars and BetMGM
    change price in only 17-22% of steps; DraftKings is in between (26% and 10%).
- **Caveats:** a "no change" step includes a book that simply had not refreshed. Steps
  from the same player-game and from different books are correlated, so no CIs are
  shown. Main line for the nine books is their only line, so no ladder choice is involved.
- **Decision:** treat a book's position as line plus price, not line alone. Candidate
  feature: a price-adjusted line (line + (no-vig over probability - 50%) / price per
  point from A5), and its change from open, in place of the raw line move from A4. Next:
  (1) redo A4's "does the move predict the result" with the price-adjusted line; (2)
  lead-lag across books (who moves first); (3) the same analysis for the count markets
  once the near-tip pull for the other five markets is tidied.

### A8. Price-adjusted line, and whether its move predicts the result
- **Question:** if a book's position is line plus price (A7), does the open-to-close move
  of a price-adjusted line predict results better than the raw line move from A4, and is
  anything left at the close?
- **Script:** `eda/03_adjusted_line.py`. Points only, sportsbooks only (DFS prices are
  placeholders).
- **Definitions:**
  - *Price per point:* over probability that one point of line is worth at a given line
    level, measured from pairs of ladder rungs one point apart on either side of 50%
    (BetRivers, Bovada, Unibet; 67K pairs). 8.7% at a line of 7, 7.3% at 11, 6.1% at 16,
    5.4% at 21, 5.0% at 26, 4.5% at 31; interpolated between. This reproduces the A5 table.
  - *Adjusted line (one book):* line + (no-vig over probability - 50%) / price per point.
    24.5 with the over at 52% is about 24.8.
  - *Consensus adjusted line:* median across sportsbooks at that snapshot. *Adjusted move:*
    consensus at close minus consensus at open, in points.
  - *Move bands:* down 1+, down 0.5 to 1, down 0.15 to 0.5, within 0.15, up 0.15 to 0.5,
    up 0.5 to 1, up 1+ (each includes its lower edge).
  - *Gap:* share of player-games over the consensus raw line minus the mean no-vig over
    probability at the books whose main line equals it; pushes and player-games with no
    such book left out.
- **Expected (written before running):** (1) the adjusted move predicts the result against
  the open better than the raw move; (2) where the raw line never moved, the price-only
  move still predicts; (3) nothing is left against the close price; (4) a one-point
  adjusted move is worth about one point of result.
- **Figures:** `a8_move_vs_result.html`, `a8_edge_by_move.html`
- **Observed (2026-11-15, 28,325 player-games with an open and a close):**
  - (1) Better, but only slightly: correlation with (actual - open line) is 0.142 for the
    adjusted move against 0.134 for the raw move.
  - (2) Confirmed. The raw consensus line did not move in 53% of player-games, and the
    price-only move still sorts them: against the opening price, overs fall short by 6.7
    points after a 0.5-1 point adjusted move down and beat the price by 3.1 after the same
    move up (no move: -3.0).
  - (3) Mostly confirmed. Against the closing price the gap is -0.7 to -2.9 in every band
    with no trend by size. A faint leftover: after up-moves the under lean is 1.5-2.5
    points smaller than after no move or down-moves (about 2 standard errors in the
    line-unchanged group). Not enough to act on; retest on other markets.
  - (4) Confirmed. Result lands 1.08 points further for each point of adjusted move
    (down 1+: moved -1.60, landed -1.96; up 1+: moved +1.78, landed +1.91). For price-only
    moves the slope is 1.55 (se about 0.16): a shade in price understates the change in
    view by about a third.
  - Betting at the open in the direction of the eventual move: +9.4 points over the price
    for up 1+, -11.7 for down 1+. That needs the move to be known in advance.
- **Caveats:** at the open the median player-game has one sportsbook posted (seven at the
  close), so the "open consensus" is usually a single book and part of the move is the
  difference between that book and the field. The no-move baseline here (-3.0) is lower
  than the all-games points figure in A2 (-1.5) because only player-games with an open
  snapshot are included. Open-to-close only; the intraday path is not used yet.
- **Decision:** include the adjusted line and its move from open as model inputs in place
  of the raw line and raw move; keep the raw move only as a check. Next: (a) rebuild the
  move on a same-book basis (each book against its own open) to remove the one-book-open
  problem; (b) use the intraday and near-tip path to ask how early the move is visible;
  (c) repeat for the count markets, where price carries almost all the movement.

### A9. One sportsbook's line against the other sportsbooks' line
- **Question:** when a sportsbook's closing line differs from the line most other
  sportsbooks have, does betting toward the others pay at that sportsbook's price? Asked
  because the pinned skew-normal model (README, "Skew-normal model and the ladder lead")
  made +8.9% at ladder rungs, almost all at Bovada when its main line was off the market.
- **Script:** `eda/10_book_vs_market.py`. No model and nothing fitted, so every season is
  used. Close snapshot, sportsbooks only, pushes left out.
- **Definitions:**
  - *Market line:* the most common main line among the other sportsbooks for that player
    and market; needs at least 3 others and one line that is clearly the most common.
  - *Toward the market:* the sportsbook's line is higher than the market line, so bet the
    under there; lower, bet the over. Always at that sportsbook's own price.
  - *Blind:* cases where the sportsbook has the market line, average of betting the over
    and betting the under.
  - *Alternate rungs:* the separate alternate markets (points, rebounds, assists, threes),
    every rung priced between 15% and 85%. Overs when the sportsbook's main line is lower
    than the market line, unders when it is higher. Only FanDuel, and DraftKings on 7% of
    rungs, price alternate unders.
- **Expected (written before running):** a main line differs from the market line in
  15-25% of cases. Toward the market beats blind (about -4.5%) everywhere but stays
  between -3% and 0% at DraftKings, FanDuel, BetMGM and Caesars, and is +2% to +6% at
  Bovada and the other offshore sportsbooks. A bigger gap does better. Alternate overs
  return -8% to -12% in general and -5% to 0% toward the market at DraftKings and FanDuel.
  FanDuel alternate unders toward the market return -3% to +2%.
- **Figures:** `a9_main_line_toward_market.html`, `a9_alternate_toward_market.html`
- **Observed (2026-11-29, 1,585,258 sportsbook main lines with a clear market line):**
  - A main line differs from the market line in 13.1% of cases (Caesars 7%, FanDuel and
    BetRivers 18%).
  - Toward the market returns -3.7% (se 0.3%) on 206,195 bets against -6.4% blind. Better
    than blind at every sportsbook, profitable at none: DraftKings -3.8%, FanDuel -5.0%,
    BetMGM -2.5%, Caesars -4.7%, BetRivers -4.0%, Bovada -2.0%, BetOnline -3.9%.
  - Both sides improve by about 3 points and neither gets to zero. Unders where the line
    is higher return -0.9% (se 0.5%) against -3.4% for unders at the market line; overs
    where the line is lower return -6.4% against -9.5%. The 6-point difference between
    unders and overs is the under lean from A2.
  - Gap size matters. A gap of one stat unit (95% of the bets) returns -3% to -5% in
    every market. A gap of 1.5 or more returns +5.6% (se 3.1%) for points, +4.5% (se 2.4%)
    for points+rebounds and +4.6% (se 2.2%) for points+rebounds+assists, on 4,627 bets.
  - Checks: unchanged with quotes at most 10 minutes old (99.5% of them), with 3 in 4
    other sportsbooks on the market line (-3.5%), and with one bet per player and game
    (-3.2%). By season -5.1%, -3.6%, -2.4% for 2023-24 to 2025-26.
  - Alternate overs are expensive: -15.9% with no selection, -12.1% toward the market
    (DraftKings -7.4%, Bovada -8.0%, BetRivers -7.6%, FanDuel -11.3%). Toward the market
    at a rung below the market line: -7.3%.
  - FanDuel alternate unders: -1.4% (se 1.4%) toward the market against -4.4% with no
    selection.
- **Against the expectation:** wrong on the blind level (-6.4%, not -4.5%), wrong on
  Bovada and the offshore sportsbooks (negative, not positive), wrong on alternate overs
  (far worse than guessed). Right that toward the market beats blind, that a bigger gap
  does better, and on FanDuel alternate unders.
- **What it means for the model result:** a line that differs from the market's is not an
  edge by itself, at Bovada or anywhere else. The sportsbook's price mostly makes up for
  the line. The pinned model's bets are the smaller set where line and price together
  are off by more than 5%, which this rule cannot see because it ignores the price.
- **Decision:** exclude "line differs from the market line" as a betting rule. Revisit as
  a model input in price-adjusted form (A8's adjusted line: the sportsbook's adjusted
  line minus the market's). Next test: run the pinned model against every sportsbook's
  main line and alternate rungs, not just the two that post ladders.

---

## Part B: candidates from box scores and game lines (data in hand)

| ID | Feature | Hypothesis | Expected vs `margin` | Status |
|---|---|---|---|---|
| B1 | 3PA share of FGA (previous 20 games) | Three-heavy scorers have wider outcome spread | No mean shift; larger variance, so ladder/alt lines mispriced | **done 2026-11-29, see B1, B2, B4, B5, B7 below** |
| B2 | FT rate (FTA/FGA) | Free throws are steady, self-created points | Lower variance of points margin | **done 2026-11-29** |
| B3 | Minutes level, volatility, trend (previous 10 games) | Unstable roles make lines less reliable | Wider margin spread; under lean for bench players | **done 2026-11-15, see B3 below** |
| B4 | Teammate out (top-usage teammate DNP) | Usage moves to whoever is left | Positive margin if lines adjust late or too little | **done 2026-11-29** (minutes side in B9) |
| B5 | Spread / blowout risk | Big favourites' starters sit late | Under lean for starters when abs(spread) is large | **done 2026-11-29** (minutes side in B9) |
| B6 | Game total | Higher total, more possessions | Mostly priced in; little left vs margin | **done 2026-11-17, see B6 below** |
| B7 | Rest / back-to-back | Tired legs, rest days for stars | Small under lean on the second night | **done 2026-11-29** (minutes side in B9) |
| B8 | Recent form vs line (last 5 minus line) | Books overreact or underreact to hot streaks | Unknown; test both directions | **done 2026-11-15, see B8 below** |

### B3. Minutes: level, volatility and trend
- **Script:** `eda/04_minutes_features.py`. Regular season, close snapshot, all six markets.
- **Definitions (all from the player's previous 10 games played, at least 5, never the
  game itself; games he sat out are skipped; seasons are not separated):**
  - *Level:* mean minutes. Groups: under 18, 18 to <24, 24 to <30, 30 to <34, 34+.
  - *Volatility:* standard deviation of minutes. Groups: under 3, 3 to <5, 5 to <7, 7 to
    <9, 9+.
  - *Trend:* mean of the previous 3 games minus the mean of the previous 10. Groups: down
    4+, down 2 to 4, within 2, up 2 to 4, up 4+.
  - *Gap:* over rate minus mean no-vig over probability, one row per player-game-market
    (mean over its books, pushes excluded). 291K player-game-markets.
- **Expected (written before plotting):** volatility widens the spread of results and adds
  a 1-2 point under lean at the top; trend is mostly priced in, with slight under-reaction
  (rising minutes, overs do a little better); low-minute players lean under most (about
  -4.7 under 18 minutes, from the A6 check).
- **Figures:** `b3_level_gap.html`, `b3_volatility_gap.html`, `b3_trend_gap.html`,
  `b3_volatility_spread.html`
- **Observed (2026-11-15):**
  - *Level, opposite of expected.* The under lean is largest for the heaviest-minute
    players, not the lightest. Points: -1.2 (under 18), -0.6, -0.4, -1.5, -2.8 (34+, se
    0.6). Pts+Reb (-3.3), Pts+Reb+Ast (-2.8) and threes (-2.8) show the same at 34+.
    Rebounds are flat at about -2. Assists run the other way (-1.5 under 18, +0.5 at 34+).
    The -4.7 from A6 used full-season minutes including the game itself, so it was not a
    clean number.
  - Players at 34+ go on to play 1.0 minute less than their level and score 0.29 below
    the points line on average; players under 18 who have a line play 3.5 minutes more
    than their level (lines are posted for bench players on nights they are expected to
    play more) and score 0.43 above it.
  - *Volatility, weakly as expected.* Spread of the points margin rises with volatility
    for lines under 20 (10 to <15: sd 5.7 at volatility under 3, 6.5 at 9+) and not for
    lines of 20+. The gap is U-shaped for points: -2.6 under 3 (these are mostly the
    34+ players again), -0.8 in the middle, -2.9 at 9+ (se 0.9).
  - *Trend, opposite of expected.* No under-reaction. After minutes rise the under lean
    is slightly bigger, not smaller: Pts+Reb -0.5 (down 4+) to -1.9 (up 4+), rebounds
    +0.1 to -2.8, points -1.2 to -1.7. Differences are 1-3 points at about 2 standard
    errors each.
  - Every effect here is 1-3 points of probability, inside the vig.
- **Caveats:** the six markets share the same player-games, so agreement across markets
  is not independent confirmation. Level, volatility and trend are correlated (level and
  volatility -0.21). Groups were fixed before looking, but three features and six markets
  is many comparisons.
- **Decision:**
  - Level: **include**, with a market interaction (scoring markets vs assists).
  - Volatility: **include** as an input to the spread of the predicted distribution; weak
    for the mean.
  - Trend: **include** as a model input, low priority; the direction (overs slightly worse
    after a rise) should be rechecked once expected minutes is modelled.
  - Next: these three all describe one thing, expected minutes tonight. Build a minutes
    projection (level, trend, starter status, rest, teammate absences from B4) and test
    "projected minutes vs what the line implies" as a single feature.

### B9. Minutes projection, and projected minutes vs what the line implies
- **Script:** `eda/05_minutes_projection.py`. Regular season. Covers the minutes side of
  B4 (teammates out), B5 (spread) and B7 (rest) as inputs to one projection.
- **Model:** ordinary least squares (numpy `lstsq`; no extra dependency, and each
  coefficient reads as minutes per unit). Fitted on 2023-24 and 2024-25 (49,669
  player-games), tested on 2025-26 onward (30,067), which the model never saw.
- **Definitions:**
  - *Inputs (all known before the game):* mean minutes over the previous 10, 3 and 1
    games played; share of the previous 10 started; started last game; back-to-back (under
    1.5 days since his last game); long rest (4+ days); team games missed since he last
    played; home; absolute closing point spread; rotation minutes the team was missing in
    its previous game. Spread and missing minutes also enter multiplied by (level - 24)
    / 10 so their effect can differ by role.
  - *Rotation minutes missing:* players who played at least 2 of the team's previous 5
    games and did not play; each counts his average minutes in those games.
  - *Hindsight version:* adds rotation minutes missing **tonight**, read from tonight's box
    score. Not usable as a feature; it bounds what an injury report could add.
  - *Line-implied minutes (points only):* points line / the player's points per minute
    over his previous 10 games. *Projected minus line-implied* groups: 4+ below, 2 to 4
    below, within 2, 2 to 4 above, 4+ above.
  - *Projected minus level* groups: 3+ below, 1 to 3 below, within 1, 1 to 3 above, 3+
    above (projection minus the 10-game average).
- **Expected (written before building):** average miss falls from about 4.9 minutes (10-game
  average) to about 4.5, and to about 4.2 with hindsight on absences; against the price,
  roughly flat, 1-2 points at the extremes.
- **Figures:** `b9_projection_accuracy.html`, `b9_proj_vs_level_gap.html`,
  `b9_proj_vs_line_gap.html`, `b9_hindsight_vs_line_gap.html`
- **Observed (2026-11-15, test seasons only):**
  - Accuracy, as expected. Average miss for players with a points line: 5.51 minutes
    (last game), 4.80 (10-game average), 4.49 (projection), 4.40 (hindsight). Knowing
    exactly who sat out adds only 0.09, less than I guessed. Calibrated within 0.3 minutes
    in every projected band except 34+ (projects 35.4, actual 34.6).
  - Coefficients worth knowing: started last game +2.2 minutes; long rest -1.2; each team
    game just missed -0.2; a 34-minute player in a game with a 10-point spread -1.0
    (blowout risk). Level, last 3 and last game carry weights of 0.55, 0.23 and 0.15.
  - Projected above the player's average: overs fall short more, not less. At 3+ above:
    points -2.2, Pts+Reb -4.0, Pts+Reb+Ast -3.5, rebounds -4.3, threes -3.8, against about
    -1.1 within 1 (se 1.3 each). Those players do play the extra minutes (0.8 more than
    projected), so the market is not wrong about minutes; it prices the extra minutes at
    the player's usual rate and they are worth less. Same direction as the B3 trend result.
  - Projected vs line-implied (points): flat at -1.5 to -2.0 in four groups, then +2.5
    (se 0.9, n 3,339) at 4+ above, where the line implies at least 4 fewer minutes than
    projected. Those players did play less than projected (-1.7 minutes), so books had a
    reason to lower the line, and lowered it too far. With hindsight on absences the
    figure is +2.2: knowing who sat out does not add to it.
  - What that last feature really is: projection x points per minute is close to the
    player's 10-game scoring average, so "4+ above" mostly means "the line is well below
    his recent scoring average". That is B8 (recent form vs line), not a minutes effect.
- **Postseason (added 2026-11-15, after Steve asked whether playoff minutes were handled;
  they were not: the projection above is fitted and tested on regular-season games only):**
  - *Expected (written before running):* the regular-season model over-projects bench
    players by 3-4 minutes in the postseason and under-projects starters by 2-3; postseason
    terms remove most of that and cut the average miss by about 0.3 minutes.
  - *Test:* postseason terms = an indicator for play-in and playoff games, on its own and
    multiplied by level, by started-last-game and by the spread. Fitted on everything
    through 2024-25 (53,653 player-games, 3,984 of them postseason); tested on the 2026
    postseason (1,948 player-games). Figure: `b9_postseason_bias.html`.
  - *Observed:* the regular-season model over-projects players averaging under 18 minutes
    by 3.2 and those at 18 to <24 by 1.6, and under-projects everyone from 24 up by about
    1.5. With postseason terms those become 0.8, 0.6 and, from 30 up, under 0.5; the 24 to
    <30 group is still under-projected by 1.5. Average miss 5.46 to 5.07. The key
    coefficient: in the postseason each 10 minutes of level is worth 1.4 more minutes.
    Regular-season accuracy is unchanged (4.95).
  - *Limits:* only players who appeared are scored, and players under 18 minutes sit out
    about half of postseason games, so the bench error is understated. One postseason of
    testing.
- **Postseason against the price (2026-11-17):**
  - *Definitions:* unit = one postseason player-game (play-in and playoffs, 2023 from May
    3 to 2026) in one market at the close. *Role* = 10-game average minutes, same groups
    as B3. *Adjustment* = projection with postseason terms minus the regular-season
    model's projection, in minutes; groups: 2+ fewer, 1 to 2 fewer, within 1, 1 to 2 more,
    2+ more. Each postseason is projected by models fitted on every other season (so all
    four postseasons can be scored; the fit uses later seasons, which a live model could
    not). 25,374 player-game-markets.
  - *Expected (written before building):* no usable edge. The postseason under lean
    (about -3.4, A6) appears in every minutes tier, not only the bench; players adjusted
    up do 1 to 2 points worse on overs, within noise. A gap of 4+ points confined to
    bench players would mean books carry regular-season minutes into the playoffs.
  - *Figures:* `b9_postseason_gap_by_level.html`, `b9_postseason_adjustment_gap.html`
  - *Observed:* as expected; the bench is not where the lean is.
    - By role, the extra postseason under lean sits with heavy-minute players in the
      scoring markets. Points: -5.6 (30 to <34) and -4.8 (34+) against -1.7 and -2.3 in
      the regular season; -1.1 to -3.2 below 30 minutes (se 1.5 to 2.0 each). Pts+Reb+Ast
      at 34+ misses the line by 1.0 on average (regular season 0.45).
    - Assists lean under in every tier, -4.1 to -6.0, against about 0 in the regular
      season. Rebounds show no postseason effect (-2 in both phases).
    - By adjustment, points go from -2.5 (within 1) to -5.2 (1 to 2 more) and -5.5 (2+
      more, se 2.2); the combined markets are similar. The step is about 3 points, a
      little over one standard error. Rebounds and assists are flat.
    - Bench players who get a line are not over-priced: those adjusted down 2+ minutes
      played 1.8 more than projected and points overs ran +1.9 (se 3.1, n 252). Books
      post a line for a bench player when he is expected to play.
  - *Reading (interpretation, not measured):* books do not carry regular-season minutes
    into the playoffs. Starters get the extra minutes and still fall short, so the miss
    is in output per minute, in line with A6. The postseason terms improve the minutes
    forecast but are not an edge against the price by themselves.
- **Caveats:** one test period (2025-26 plus ten days of 2026-27). The +2.5 was the one
  extreme group of five and is about break-even after vig, not a profit. Linear model:
  no interactions beyond the two listed. The six markets share player-games.
- **Decision:**
  - Projected minutes: **include** as a model input in place of the three B3 features.
  - Postseason terms in the projection: **include** (better minutes forecast); as a price
    signal by themselves, **exclude**. The postseason lean for 30+ minute players and for
    assists is a phase-by-role effect to carry into the model (A6), not a minutes effect.
  - Injury-report data for minutes: **exclude for now**; hindsight on absences improved
    the projection by 0.09 minutes and did not change the price test.
  - Projected-minus-level: **include**; a consistent 1-3 point under lean when minutes are
    projected up.
  - Line vs recent scoring average: **revisit as B8**, tested directly (10-game points
    average minus the line, by market) rather than through minutes.

### B8. The line against the player's recent average
- **Script:** `eda/06_recent_form.py`. Regular season, close snapshot, all six markets,
  288K player-game-markets. No model is fitted, so all seasons are used; 2023-24 and
  2024-25 are reported apart from 2025-26 onward because B9 found the hint in the later
  period.
- **Definitions:**
  - *10-game average:* the player's mean of that stat over his previous 10 games played
    (at least 5, never the game itself). Left out when it is under 0.5.
  - *Line vs average:* consensus close line / 10-game average - 1. Groups: 20%+ below, 10
    to 20% below, within 10%, 10 to 20% above, 20%+ above (each includes its lower edge).
  - *Streak:* 10-game average / 30-game average - 1 (at least 15 of the 30). Hot = 10%+
    above, cold = 10%+ below, steady = between.
  - *Gap:* over rate minus mean no-vig over probability. *Return:* profit per 1 staked at
    each sportsbook's price, averaged per player-game-market (DFS left out).
- **Expected (written before running):** line well below the average: overs beat the price
  by 2-3 points; line well above: the usual 1-2 point under lean, no mirror effect;
  similar across scoring markets; shows up in the earlier seasons too. Also tested: are
  books fading hot streaks too hard?
- **Figures:** `b8_line_vs_average_gap.html`, `b8_streak_split.html`
- **Observed (2026-11-15):**
  - A gradient, smaller than expected and the same in both periods. All markets pooled:
    line 20%+ below the average, gap +0.2 (2023-25) and 0.0 (2025-26); within 10%, -1.5
    and -1.5; 20%+ above, -1.6 and -2.4. So a line well below recent form removes the
    usual under lean; it does not make overs profitable (return -6.4% against -9.1%
    within 10%).
  - B9's +2.5 for points does not hold up as stated: the direct points figure is +0.1 in
    2023-25 and +1.4 (se 1.0) in 2025-26.
  - Hot streaks: the opposite of the idea tested. Books do not over-fade hot players;
    overs on hot players do worse in every line group (within 10%: hot -2.5, steady -1.4,
    cold -0.5).
  - The largest effect: hot players whose line is set 20%+ above even their 10-game
    average (the market expects a bigger role still). Gap -4.3 (se 0.6; -4.4 in 2023-25
    and -4.0 in 2025-26). Unders there returned +1.8% (se 1.0; +1.7% and +1.8% by
    period), against -3.6% for unders in general. By market the under return is +5.8%
    rebounds, +5.0% threes, +1.6% assists, about 0 for the scoring markets. 7,048
    player-game-markets from 3,542 player-games.
  - Sportsbook prices are wider than the catalog assumed: over and under returns sum to
    about -13% at baseline, i.e. roughly -115 / -115, not the 4.5% vig quoted in A2.
- **Reading across B3, B9 and B8:** one pattern three ways. When the market prices in a
  step up (minutes trending up, minutes projected above average, a line above recent
  production), overs fall short by 2-4 points more than usual. The market is right about
  the direction and overshoots the size.
- **Caveats:** the hot / 20%+ above cell is one of fifteen and was picked after looking;
  its positive return is under 2 standard errors and comes mostly from two markets. The
  six markets share player-games.
- **Decision:** **include** line-vs-10-game-average and the streak measure as model
  inputs, with their interaction. Not a standalone bet. The A2 vig figure needs
  correcting (see Observed).

---

### B6. The prop line against the team's expected scoring
- **Script:** `eda/08_line_vs_team_total.py`. Close snapshot, six markets, postseason
  with the regular season as a control. Follow-up to B10, which found the closing game
  total prices the whole postseason scoring drop.
- **Definitions:**
  - *Player average:* mean of the stat over the player's regular-season games played
    this season before the game (the whole regular season for a postseason game, season
    to date for a regular-season game). At least 20 games and an average of at least 1.
  - *Team's implied points:* (closing total minus the team's closing spread) / 2, medians
    across books. *Team average:* the team's regular-season points per game before the
    game, at least 20 games.
  - *Line change* = log(line / player average). *Team change* = log(implied points / team
    average). *Shortfall* = line change minus team change; above 0 = the line came down
    less than the team's expected scoring did.
  - *Groups (shortfall):* 15%+ more, 5-15% more, within 5%, 5-15% less, 15%+ less, read
    as "the line fell ... than the team's expected scoring". Each includes its lower edge.
  - *Heavy-minutes cut:* players averaging 30+ regular-season minutes, whose role changes
    least between phases. Chosen before looking at its results, to separate the effect
    from playoff minutes cuts.
  - 212,673 player-game-markets (23,038 postseason). The postseasons are 2024, 2025 and
    2026: the data starts in May 2023, so the 2023 playoffs have no regular season to
    compare with.
- **Expected (written before building):** postseason lines drop 2 to 4 points less than
  the team's implied scoring on average; the under lean grows with the shortfall, from
  -1 to -2 where the line fell as much as the team to -5 to -6 where it fell 15+ less;
  same sign but weaker in the regular season; standard errors near 2, so suggestive.
- **Figures:** `b6_line_vs_team_total_gap.html` (all players),
  `b6_lead_under_return_by_year.html` (the lead group's under returns)
- **Observed (2026-11-17):**
  - *Averages, all players: wrong.* Postseason lines fall more than the team's implied
    scoring, not less: points line -9.7% against team -8.2% (actual points -9.0%, actual
    team scoring -8.0%). Assists line -13.5% (actual -15.8%), threes line -16.2% (actual
    -12.5%). The all-player average is dominated by bench players whose minutes are cut.
  - *Averages, 30+ minute players:* the line barely moves and the result falls further.
    Points: line -2.3%, actual -3.8%. Pts+Reb+Ast: line -0.8%, actual -3.4%. Assists:
    line -7.0%, actual -10.8%. Rebounds: line +1.9%, actual +3.1% (no shortfall, and no
    under lean). Their gap is -4.3 for points and -6.1 for assists in the postseason,
    against -2.0 and +0.6 in the regular season.
  - *By group, all players: direction as expected, size inside the noise.* In the
    postseason the most negative group is "15%+ less" in five of six markets: points
    -5.7 against -2.8 within 5% (se 1.9), Pts+Reb+Ast -5.9 against -3.7, assists -8.9
    against -6.3, Pts+Reb -4.1 against -1.9, rebounds -3.3 against -1.2. Each difference
    is about one standard error; the markets share player-games.
  - *By group, 30+ minute players:* points -9.3 at "15%+ less" (se 2.9, n 285) against
    -3.4 within 5%; Pts+Reb+Ast -8.1 (se 2.8, n 307) against -2.7; Pts+Reb -6.5 (se 2.7).
    The regular season shows nothing in the same group (-0.5, -0.1, -1.0).
  - *Regular-season control:* flat for points, assists and the combined markets. Rebounds
    and threes slope down in the regular season too (-4.5 and -3.5 at "15%+ less"), which
    is the B8 result (line above the player's average leans under), not a postseason one.
- **Reading (interpretation, not measured):** books cut bench players' lines hard for the
  playoffs and get those about right. For the players who keep their role, the line stays
  close to the regular-season average while the team's expected scoring is 8% lower, and
  the extra minutes do not make up the difference. The lean is largest exactly where the
  line ignored the lower total.
- **Under returns for the lead group (same day, second pass):**
  - *Group, fixed from the first pass:* postseason, 30+ regular-season minutes, shortfall
    "15%+ less". *Under return* = profit per 1 staked on the under at each sportsbook's
    closing price, averaged over the sportsbooks pricing that player-game-market; push =
    0; DFS sites left out.
  - *Expected (written before running):* +8 to +12% pooled in points and the combined
    markets (se 5 to 6%); positive in most years with at least one near zero; the lead
    dies if one year carries it.
  - *Observed:* points +11.2% (se 5.4%, n 285, unders won 59.5%); by year +12.2% (2024),
    +13.6% (2025), +4.3% (2026). Pts+Reb+Ast +8.9% (se 5.2%): +8.0%, +7.2%, +14.1%.
    Pts+Reb +5.9% (se 5.0%): +10.1%, +0.1%, +5.3%. Taking one row per player-game (mean
    of the three scoring markets): +10.4% (se 4.4%, n 379): +11.4%, +7.1%, +13.6%. No
    year carries it.
  - *Controls:* the same group in the regular season returned -5.7% (points). The same
    players in every other postseason band returned -2.2%, -3.3% and +4.4% by year
    (points). Rebounds +0.1% and threes 0.0% in the lead group; assists +9.5% but uneven
    (+11.3%, +29.5%, -11.4%) and assists unders did well in every postseason band.
  - *Concentration:* 379 player-games from 65 players; one player has 31 of them. The
    standard errors treat player-games as independent, so they are too small.
- **Caveats:** three postseasons and about 300 player-games per market. Each year's
  interval includes 0; only the pooled figure is about 2 standard errors from it. The
  group was picked on the gap in this same data, so the return is not an out-of-sample
  test; the 2027 postseason will be the first one. Closing prices: no check yet that the
  same holds at prices available earlier in the day. Shortfall is noisy for low averages
  (assists, threes).
- **Decision:**
  - Team's implied points relative to the team's average: **include** as a model input,
    with the postseason indicator and the player's minutes role.
  - Shortfall for 30+ minute players in the postseason: **include** as a model input
    (scoring markets). As a standalone bet it stays a lead: positive in each of three
    postseasons at sportsbook prices, but found and measured on the same data. Record the
    rule now and score it on the 2027 postseason before treating it as a result.

### B1, B2, B4, B5, B7. The remaining Part B candidates against the price
- **Script:** `eda/09_part_b_remaining.py`. Regular season, close snapshot, six markets,
  293,040 player-game-markets. Baseline gap -1.2 (over rate minus no-vig over probability).
- **Definitions:**
  - *3-point share (B1):* 3-point attempts / field-goal attempts over the player's previous
    20 games played (at least 10 games and 50 attempts; never the game itself). Groups:
    under 20%, 20 to <35%, 35 to <50%, 50 to <65%, 65%+.
  - *Free-throw rate (B2):* free-throw attempts / field-goal attempts, same window. Groups:
    under 0.15, 0.15 to <0.25, 0.25 to <0.35, 0.35 to <0.50, 0.50+.
  - *Top-usage teammate (B4):* the player with the most possessions used per game (FGA +
    0.44 x FTA + turnovers) over the team's previous 10 games this season, among players
    in at least 3 of them. Groups for his teammates: playing; out, played the game before;
    out, also missed the game before. "Out" is read from tonight's box score, so this is
    hindsight: the most an injury report could be worth. His own lines are left out.
  - *Team spread (B5):* the team's closing point spread, median across books. Groups:
    favoured by 9.5+, favoured by 3.5 to 9, within 3, underdog by 3.5 to 9, underdog by 9.5+.
  - *Rest (B7):* days since the player's own previous game. Groups: back-to-back (under
    1.5 days), 1 day off, 2 days off, 3 to 6 days off, 7+ days off (mostly injury returns).
    Gaps over 30 days (the off-season) are left out.
  - *Role (B5, B7):* average minutes over the previous 10 games played, under 30 or 30+.
  - *Line vs average:* consensus close line / the player's 10-game average of that stat - 1.
- **Expected (written before running):** B1 gap flat, points margin 5-10% wider for
  three-heavy scorers at the same line level. B2 gap flat, margin about 5% narrower at
  high free-throw rates. B4 line 5-10% above the 10-game average with the top-usage
  teammate out, overs 1-2 points worse on the first game he misses. B5 30+ minute players
  on teams favoured by 9.5+ lean under 1-2 points more than in close games. B7
  back-to-backs within 1 point of one day off.
- **Figures:** `b1_three_share_gap.html`, `b2_ft_rate_gap.html`,
  `b1_b2_points_spread.html`, `b4_top_usage_teammate_gap.html`, `b5_spread_gap.html`,
  `b7_rest_gap.html`
- **Observed (2026-11-29):**
  - *B1, as expected.* Gap flat for points (-0.3 to -1.6 across groups). At the same
    points line the margin is wider for three-heavy scorers: sd 5.6 (under 20%) against
    6.3 (50 to <65%) at lines of 10 to <15; 6.7 against 7.2 at 15 to <20; 7.4 against 8.0
    at 20 to <25; 8.3 against 9.3 at 25+ (n 336). That is 7 to 13% wider.
  - *B2, not confirmed.* Gap flat. No steady narrowing of the points margin with
    free-throw rate: 6.2 to 5.6 at lines of 10 to <15, flat at 15 to <25, 8.8 to 7.7 at
    25+ (300 to 470 player-games in the end groups).
  - *B4, lines adjust and get it right.* With the top-usage teammate out, the line sits 19%
    above the player's 10-game average on the first game missed and 14% above when he also
    missed the game before (-1% when he plays). Gap: -0.8 on the first game missed, -1.8
    (se 0.3) when the absence is ongoing, -1.1 when he plays. The first-game guess was
    wrong: nothing there. Ongoing absences are 0.7 worse than baseline, largest for threes
    (-3.1) and rebounds (-2.6). Even with hindsight on who sat there is no edge.
  - *B5, no blowout effect.* 30+ minute players on teams favoured by 9.5+: points -1.9
    against -2.6 within 3; Pts+Reb -3.3 against -2.5; Pts+Reb+Ast -2.8 against -2.2 (se
    0.9 each). Big underdogs are no different either, except threes (-4.7, se 1.1).
  - *B7, about as expected.* Back-to-backs run about 1 point worse than one day off in
    most markets and both roles (30+ minutes: points -2.5 against -2.1, Pts+Reb+Ast -3.0
    against -1.8, threes -3.8 against -2.4; under 30: points -1.3 against -0.4, rebounds
    -3.1 against -2.1, assists -2.3 against -0.3). Each difference is about one standard
    error. 30+ minute players miss the Pts+Reb+Ast line by 0.61 on back-to-backs against
    0.25 after a day off.
- **Caveats:** the six markets share player-games, so agreement across markets is not
  independent. Five features and several groups each is many comparisons. A traded
  top-usage player counts as "out" for his old team until he leaves the 10-game window.
- **Decision:**
  - B1 3-point share: **include** as an input to the spread of the predicted distribution
    (points and the combined markets). Nothing for the mean.
  - B2 free-throw rate: **exclude**. No effect on gap or spread.
  - B4 top-usage teammate out: **exclude** as a price signal; the line carries it. Days
    since the absence began is a **revisit** if injury-report data is ever added.
  - B5 spread: **exclude** as a direct input against the price; it stays in the minutes
    projection (B9) and in the team's implied points (B6).
  - B7 back-to-back: **include** as a model input, low priority (about 1 point, inside
    the vig).
- **Part B is closed.** Every effect found in Part B is 1 to 4 points of probability
  against a break-even of about 3.4; the one lead that clears it is B6's postseason group.

### B10. Why output per minute drops in the postseason: pace, usage or efficiency
- **Script:** `eda/07_postseason_output.py`. Follow-up to A6 and the B9 price test, which
  both pointed at output per minute, not minutes, as the source of the postseason under
  lean. No model is fitted and no prices are used except the closing game total.
- **Definitions:**
  - *Possessions a player ends ("used"):* field-goal attempts + 0.44 x free-throw attempts
    + turnovers (0.44 is the standard share of free throws that end a possession).
  - *Team possessions in a game:* the same sum for the team, minus offensive rebounds,
    averaged over the two teams. *Possessions while he is on the floor:* game possessions
    x his minutes / game minutes.
  - *Pace:* on-floor possessions per minute. *Usage:* used / on-floor possessions.
    *Efficiency:* points / used. Points per minute = pace x usage x efficiency exactly.
  - *Comparison:* each player's postseason against his own regular season of the same
    year, with the regular season rescaled to his postseason minutes, then summed over
    the players in a group. 760 player-seasons with 20+ regular-season games and
    postseason minutes (2023 playoffs from May 3, then 2024 to 2026).
  - *Groups:* regular-season minutes per game that season: under 18, 18 to <24, 24 to
    <30, 30 to <34, 34+.
  - *Change:* log change (-0.05 is about -5%), so the three parts add to the total.
    Intervals: 95% from resampling player-seasons 1,000 times.
- **Expected (written before building):** points per minute down 10 to 12% in each tier;
  pace -3 to -4%; efficiency about -3%; usage about -5% and the largest part (starters
  sharing the floor more); closing game total unbiased in the postseason (within 1
  point).
- **Figure:** `b10_postseason_decomposition.html`
- **Observed (2026-11-17):**
  - Total as expected: points per minute fall 12.5% over all players (18.2 to 16.1 per
    36 minutes), between 9.9% and 14.3% by tier.
  - Pace as expected: -3.8% in every tier (100.4 to 96.6 possessions per 48 minutes),
    tightly measured.
  - Efficiency is the largest part, not usage: -5.4% overall (1.053 to 0.997 points per
    possession used), -4.5% to -7.9% by tier. It is shot-making: effective field-goal
    percentage falls from 55.9% to 52.7%. Free-throw rate and turnover share barely move.
  - Usage -3.3% overall, but only for the middle: about -5% at 24 to <34 minutes, -1.9%
    at 34+ (interval includes 0), and 0 for players under 24 minutes.
  - Assists fall most: 5.67 to 4.78 per 100 on-floor possessions (-17%), -21% per minute.
    Rebounds per minute fall 5%, about the pace change. That lines up with A6: assists
    had the largest postseason under lean and rebounds none.
  - Game totals price all of it. For teams that reached the postseason, the closing total
    falls 6.1% (228.5 to 215.1) and actual scoring falls 6.1% (228.7 to 215.2).
    Postseason games finished 0.2 above the closing total on average (se 1.0, 300 games).
- **Reading (interpretation, not measured):**
  - The market knows playoff games are slower and lower-scoring; the game total is
    unbiased. The prop lines do not pass all of that through to the player (A6: starters'
    points lines sit 0.5 below their season average while they score 0.9 fewer).
  - Players lose 12.5% per minute while games lose 6.1%. The difference is who plays:
    playoff minutes go to the better scorers, so each of them has to give some up (usage)
    and the baseline they are compared with is higher than the full-season team.
- **Caveats:** possessions are estimated from box scores (the 0.44 weight, minutes rounded
  to whole numbers), not counted. Only players who appeared in the postseason. Four
  postseasons. The decomposition describes what happened; nothing here is tested against
  prop prices yet.
- **Decision:**
  - Postseason indicator: **include**, interacted with market (assists and scoring
    markets, not rebounds).
  - Closing game total: **include** as a model input (B6); it carries the pace and
    scoring-level change in one pregame number. Test next whether a prop line's drop from
    the player's regular-season average is smaller than the game total's drop, and
    whether that shortfall predicts the under.
  - Separate pace and efficiency inputs from box scores: **exclude for now**; the game
    total already summarises both.

### B11. How fast form fades: the best half-life by stat and tier of player
- **Question:** the recency-weighted average with a 5-game half-life is the model's most
  important feature for every stat. Is 5 the right half-life, and does the right one
  differ for stars, mid-level players, bench players and role players whose minutes have
  just jumped? (Raised by Steve, 2026-12-01.)
- **Script:** `eda/21_half_life.py`. Box scores only, nine seasons.
- **Definitions:**
  - *Recency-weighted average:* an average of all a player's earlier games in which a game
    h games back counts half as much as the most recent one; h is the half-life. Half-lives
    tried: 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, and the plain career average.
  - *Miss:* average absolute gap between that average and what he did tonight, on games
    with 10+ earlier games.
  - *Points per 36:* recency-weighted points over recency-weighted minutes; scored on
    games of 10+ minutes, weighted by minutes.
  - *Tiers, from the previous 20 games:* Star = 30+ minutes and 18+ points a game; Regular
    = 24+ minutes, not a star; Mid-level = 14-24 minutes; Bench = under 14.
  - *Elevated role player:* his previous 3 games average 6+ minutes above the 20 games
    before those, from an earlier average under 24. A state, not a tier.
- **Expected (written before running):** best half-life 3-5 games for minutes, 8-12 for
  points, 10-15 for rebounds and assists, 15-25 for threes, 20+ for points per 36. Stars
  longest (15+ for points), mid-level 5-8, elevated role players 2-3 for minutes. The
  miss changes by under 1% across a doubling of half-life near the best. A short and a
  long half-life fitted together beat the best single one by 0.5-1.5%.
- **Figures:** `b11_half_life_by_stat.html`, `b11_half_life_by_tier.html`
- **Observed (2026-12-02, 209,270 player-games):**
  - Best half-life, all players (range within 1% of the best in brackets): minutes 2
    (2-3), points 5 (3-10), rebounds 7 (5-15), assists 7 (5-20), threes 10 (5-30), points
    per 36: 15 (7-50).
  - By tier, minutes / points / rebounds / assists / threes: Star 7 / 15 / 20 / 10 / 20;
    Regular 3 / 7 / 15 / 10 / 20; Mid-level 2 / 5 / 5 / 5 / 7; Bench 1 / 3 / 5 / 5 / 3;
    Elevated role player 2 / 5 / 5 / 7 / 10. Points per 36 is 15-20 for every tier.
  - Cost of a 5-game half-life for everyone, against each tier's own best. Minutes: Star
    0.1%, Regular 1.0%, Mid-level 3.9%, Bench 4.6%, Elevated 7.6%. Every other stat:
    1.5% or less in every tier.
  - Two half-lives together (2 and 20), fitted through 2023-24 and scored after, against
    the best single one: minutes +0.0%, points +0.2%, rebounds +0.3%, assists +0.1%,
    threes -0.6% (worse).
- **Against the expectation:** form fades faster than guessed for every stat (minutes 2,
  not 3-5; points 5, not 8-12; threes 10, not 15-25). Right on the ordering of the stats,
  on stars holding form longest and on points per 36 being slow and flat. Wrong on the
  gain from two half-lives together: 0.3% at most. Minutes is the exception to the
  flatness: only 2 and 3 are within 1% of the best.
- **Decision:** include. Add recency-weighted averages at half-lives 2, 10 and 20 next to
  the existing 5 for the box-score stats, and at 15 for the per-36 rates; add the tier
  and the elevated flag so a model can choose between them. The case is strongest for
  minutes at half-life 2 (the table has a 3-game average and the last game, but no
  short recency-weighted one) and for long half-lives for stars.

- **In the table (2026-12-02):** built in `nbaprops.wide`: recency-weighted averages at
  half-lives 2, 10 and 20 for the 17 box-score stats (form, 51 features), per-36 rates
  at half-lives 5 and 15 (rates, 26), and `tier`, `minutes_jump_3v20` and `elevated`
  (role, 3). Not yet run through a model.

## Part C: tracking and self-creation (NBA.com, not yet pulled)

Source: NBA.com stats API via the `nba_api` package.

**Probe results (2026-11-01, from the laptop):** every endpoint below answered for
2023-24, 2024-25, 2025-26 and 2026-27, responding in 0.1-1 s.
- `DateFrom`/`DateTo` works on the league dashboards (Brunson 2024-25: 65 GP for the
  full season, 20 GP to 2024-12-01) and on `playerdashptshots` (single-game shot groups).
  So season-to-date, as-of-the-day-before values can be built without leakage.
- `synergyplaytypes` has **no date parameters**: season-level only, so C7 must use the
  prior season.
- Per-game boxes (`boxscoreplayertrackv3`, `boxscorehustlev2`, `boxscorematchupsv3`,
  `playbyplayv3`) work back to 2023-24 and for 2026-27 games already played. The
  player-tracking box has contested/uncontested FGA, touches, passes, secondary assists,
  speed, distance and rebound chances. The hustle box has screen assists, screen-assist
  points, deflections and box outs. The matchups box has every offense-defense pair's
  matchup minutes, partial possessions, points, FGA and switches. The play-by-play has
  shot x/y, distance and shot subtype (pull-up, driving, step back), and the assister is
  in the description text.
- NBA.com game IDs (e.g. `0022400264`) differ from ESPN's; join on date + teams.
- Works from the Mini too (Earnest, 2026-11-01: `boxscoreplayertrackv3` returned (35, 37)).
  Not yet tested: how hard NBA.com throttles a long run.
- Rough backfill size: 4 per-game boxes x ~4,100 games = ~16K requests (~7 h at a
  1.5 s pause). For defender-distance shot groups, use the league-wide per-day version
  (`leaguedashplayerptshot` with a defender-distance filter, not yet tested) instead of
  per-player calls.

| ID | Feature | Endpoint | Hypothesis | Status |
|---|---|---|---|---|
| C1 | Unassisted % of FGM (2PT, 3PT) | `leaguedashplayerstats` MeasureType=Scoring | Self-creators hold up when teammates/scheme change; assisted scorers don't | not started |
| C2 | Catch-and-shoot vs pull-up FGA share | `leaguedashptstats` CatchShoot / PullUpShot | Same split, by shot type | not started |
| C3 | Drives per game, drive points | `leaguedashptstats` Drives | Rim pressure, FT generation | not started |
| C4 | Touches, time of possession, dribbles per touch | `leaguedashptstats` Possessions | Ball-dominant vs finisher roles | not started |
| C5 | Wide-open shot share (closest defender 6+ ft) | `playerdashptshots` | Players who need others to get them open are scheme-dependent | not started |
| C6 | Potential assists, assist points created | `leaguedashptstats` Passing | Better assist predictor than raw assists | not started |
| C7 | Play-type frequency (iso, P&R handler, spot-up, transition, putback) | `synergyplaytypes` | Game-plan dependence; pair with opponent play-type defense | not started; probably season-level only, use prior season |
| C8 | Shot location mix (rim / mid / corner 3 / above-break 3) | `shotchartdetail` (per shot x, y, distance, zone) | Shot diet predicts variance and matchup sensitivity | not started |
| C9 | Opponent allowed rates (C&S FGA, rim FGA, defender distance) | team-level versions of C2, C5, C8 | Matchup effect on the shooters who rely on others | not started |
| C10 | C1 x B4 interaction | derived | Assisted scorers drop when main creator sits; self-creators rise | not started |
| C11 | Contested vs uncontested FGA per game | `boxscoreplayertrackv3` | Shooters who need open looks are hurt by switching or long defenders | not started |
| C12 | Screen assists, box outs, deflections | `boxscorehustlev2` | Who creates space for others; a screener out should hurt the shooters he frees | not started |
| C13 | Primary defender faced (matchup minutes, points allowed) | `boxscorematchupsv3` | Defender quality explains the points margin the line misses | not started |

### Tracking data sources (researched 2026-11-01)

The goal: shot location, defender distance at the shot, and who creates space.

| Source | What it has | Cost | Use |
|---|---|---|---|
| NBA.com `shotchartdetail` | Every shot: x/y, distance, zone, action type, made/missed | free | **Yes** (C8, C9) |
| NBA.com `playbyplayv3` | Every action, shot x/y, who assisted | free | **Yes**: build assisted % per game ourselves, no leakage |
| NBA.com per-game box scores: `boxscoreplayertrackv3`, `boxscorehustlev2`, `boxscorematchupsv3` | Touches, passes, contested/uncontested FG, distance run; screen assists, deflections; who guarded whom | free | **Yes** (C4, C11-C13). Per game, so we roll our own as-of-date averages |
| NBA.com `playerdashptshots` | Shots grouped by closest-defender distance (0-2, 2-4, 4-6, 6+ ft), dribbles, touch time | free | **Yes** (C5). Groups only; run it per game with `DateFrom = DateTo` |
| PBP Stats (pbpstats.com) | Possession-level data: on/off, lineups, assisted/unassisted, shot-clock splits | free, has an API | Maybe: cross-check and on/off splits |
| Basketball-Reference | Shooting by distance, % assisted, on/off | free, strict scraping limits | No, NBA.com covers it |
| Cleaning the Glass | Location-based shooting, garbage time removed | paid, no API | No for now |
| BBall Index | Tracking-derived ratings (gravity, openness, matchup difficulty) | paid | Revisit if C-series features pay off |
| Synergy | Full play-type data | paid | No; NBA.com's play-type summary (C7) first |
| Raw optical tracking (Hawk-Eye / Second Spectrum) | Player x/y 25+ times a second | not public | Not available |

**Not available publicly:** the distance from shooter to defender for each individual
shot. NBA.com once had a per-shot log with closest-defender distance
(`playerdashptshotlog`), but it was pulled years ago. The best public substitute is
the defender-distance groups above, pulled per game.

---

## Part D: play-by-play and who is on the floor (data in hand)

From `plays.parquet` and `stints.parquet` (ESPN, nine seasons from 2018-19, in
`data/tidy_long/`). The target here is the stat itself, not `margin`: these entries feed
the stat model, which takes no prop line. The stat model's first 71 play-by-play features
(the "shots" and "on floor" groups in `docs/feature_dictionary.md`) went in on
2026-11-29 without entries; the entries below cover that ground as they are done. The D1-D4 and D6-D9 features went into the table on 2026-12-02 (`nbaprops.gamefeatures`; see Part E2).

| ID | Question | Expected | Status |
|---|---|---|---|
| D1 | Do players who create their own shots score more steadily than players who rely on assists? | Assisted scorers vary more game to game and drop more when a playmaker is out | **done 2026-11-30, see D1 below** |
| D2 | Does shot mix by zone predict next-game points beyond the scoring average? | Small effect; rim-heavy players steadier, three-heavy players swing more | **done 2026-11-30, see D2 below** |
| D3 | How much output comes in garbage time (margin of 20 or more in the fourth quarter)? | Bench players gain, starters lose | **done 2026-11-30, see D3 below** |
| D4 | Does early foul trouble cut minutes and output, and is it predictable by player? | Clear cut in minutes that night; a modest player tendency that carries over | **done 2026-11-30, see D4 below** |
| D5 | How do a player's rates change with a given teammate off the floor? | Largest effect in the list; the second option gains most | **done 2026-11-30, see D5 below** |
| D6 | Does a stable starting lineup make minutes more predictable? | Yes for minutes; little for per-minute rates | **done 2026-11-30, see D6 below** |
| D7 | Does a lineup's pace differ from the team's average enough to matter? | Small but real for rebounds and assists | **done 2026-11-30, see D7 below** |
| D8 | Does scoring by quarter show a pattern (fast starters, closers)? | Weak for full-game stats; more use for in-game models | **done 2026-11-30, see D8 below** |
| D9 | Do rebound chances (missed shots while on the floor) predict rebounds better than rebounds? | Yes, modestly | **done 2026-11-30, see D9 below** |
| D10 | Do potential assists (passes to shots, made or missed) predict assists better than assists? | Cannot be measured: ESPN names the passer on made shots only | gap, no data |

### D5. A player's output with a given teammate off the floor
- **Question:** when a teammate sits, how much do a player's points, shots, assists and
  rebounds per 36 minutes change, who gains most, and does a change measured in earlier
  games show up in games that teammate misses entirely? The stat model's most valuable
  feature group is who is out tonight; it counts absences and does not know which
  teammate matters to which player.
- **Script:** `eda/11_teammate_on_off.py`. Nine seasons, regular season and postseason.
- **Definitions:**
  - *Per 36:* a player's count while on the floor, scaled to 36 minutes.
  - *Together / apart:* within games both players appeared in, the player's floor time
    with the teammate also on the floor, and with the teammate sitting.
  - *Change:* per-36 rate apart minus per-36 rate together, for one pair in one
    team-season. Pairs need 300+ minutes together and 100+ apart. Averages over pairs
    are weighted by minutes apart.
  - *Scoring option:* rank within the team-season by scoring attempts per game (shots +
    0.44 x free throws), players with 20+ games. Groups: 1st, 2nd, 3rd, 4th or 5th, 6th
    or lower. It uses the whole season, so it describes; it is not a pre-game feature.
  - *Out:* a teammate who did not play tonight but played in at least 3 of the team's
    previous 5 games, averaging 15+ minutes in them.
  - *Carry-over test:* each pair's earlier games are split in two by alternating games.
    The earlier change comes from one half and the baseline (rate together) from the
    other, so no noisy number sits on both sides. Each half needs 250+ minutes together
    and 75+ apart. The player needs 10+ minutes in the missed game.
- **Expected (written before running):** with the 1st option off the floor, teammates
  score 1.5-2.5 more points per 36 and take 1.5-2 more shots; with a 6th-or-lower option
  off, about zero. The 2nd option gains most (2.5-3.5 points per 36); low-usage players
  0.5-1. Assists rise 0.2-0.5; rebounds barely move. The earlier change carries over to
  missed games at 30-50% of its size.
- **Figures:** `d5_gain_by_option.html`, `d5_who_gains.html`, `d5_carry_over.html`
- **Observed (2026-11-30, 20,334 pairs; 50,250 player-games with a rotation teammate
  out):**
  - Change per 36 with the teammate off the floor, by that teammate's scoring option:

    | Teammate off the floor | Points | Shots | Assists | Rebounds | Pairs |
    |---|---|---|---|---|---|
    | 1st option | +2.21 | +1.92 | +0.52 | +0.32 | 2,072 |
    | 2nd option | +1.72 | +1.42 | +0.31 | +0.23 | 1,959 |
    | 3rd option | +1.26 | +0.99 | +0.23 | +0.10 | 1,960 |
    | 4th or 5th | +0.51 | +0.38 | +0.01 | +0.05 | 3,655 |
    | 6th or lower | -1.09 | -0.84 | -0.18 | -0.09 | 10,688 |

    The negative last row is a lineup effect: a low option is usually off the floor when
    the starters are on, and the player shares the ball with them.
  - With the 1st option off the floor, by the player's own option (points per 36): 2nd
    option +4.47, 3rd +3.41, 4th or 5th +2.63, 6th or lower +1.34.
  - Rebounds: +0.51 per 36 when the team's top rebounder is off the floor, -0.05 for any
    other teammate.
  - Pairs differ widely. The middle half of pairs change by between -1.8 and +2.0 points
    per 36; one in ten gains 4.0 or more. Largest gains with the 1st option sitting (400+
    minutes apart): Tyrese Maxey without Joel Embiid in 2023-24 (+13.6), Lou Williams
    without Kawhi Leonard in 2019-20 (+13.0), Khris Middleton without Giannis
    Antetokounmpo in three separate seasons (+11.3 to +12.9).
  - Carry-over to games the teammate misses (share of the earlier change that shows up;
    standard errors treat rows as independent, so they are too small):

    | | Average change in missed games | Share of earlier change carried over |
    |---|---|---|
    | Points per 36 | +1.34 | 0.32 (se 0.011) |
    | Shots per 36 | +0.96 | 0.44 (se 0.009) |
    | Assists per 36 | +0.35 | 0.34 (se 0.013) |
    | Rebounds per 36 | +0.01 | 0.12 (se 0.014) |

  - A full absence is worth more than sitting within a game. The same pairs average
    +0.57 points per 36 when the teammate sits and +1.34 when he misses the game.
- **Against the expectation:** right on the 1st-option effect, on assists and on the
  carry-over share for points, shots and assists. Wrong on the 2nd option (gains 4.5, not
  2.5-3.5) and on low-usage players (1.3, not 0.5-1). Wrong that a 6th-or-lower teammate
  is neutral (-1.1, a lineup effect). Not expected: the top-rebounder effect, and a full
  absence being worth more than twice the within-game change.
- **Limits:** scoring option is defined on the whole season. The pair must have history,
  so new teammates and early-season games are left out. "Out" is read from who played,
  as in the stat model's availability group, so it includes coach's decisions. In
  2018-19 and 2019-20 about 1.5% of stints do not show five a side.
- **Decision:** include. Features for the stat model, all from earlier games only: for
  each rotation teammate out tonight, the pair's per-36 change apart (points, shots,
  assists, rebounds), shrunk toward the average for that teammate's scoring option when
  the pair has little time apart; summed over the teammates out; plus the scoring option
  and rebounding rank of each teammate out, computed from earlier games.

- **In the model (2026-12-01):** built as the "teammates out" group, 58 features
  (`nbaprops.pairs`): shrunk on/off changes and whole-game differences per teammate out,
  summed and for the highest-scoring one, over all shared games and this season, plus the
  player's place in the scoring order usually and tonight. Shrinkage is toward zero, not
  toward the scoring-option average. Expected before the run: leaving the group out
  worsens minutes by 0.5-1.5% and points by 0.3-0.8%. Observed on the 2024-25 validation
  season (boosted model): minutes 0.79%, points 0.22%, rebounds 0.18%, assists 0.07%,
  threes 0.03%. By permutation importance `option_rank_tonight` is 5th of 765 features
  for minutes and 3rd for points; the pair-history features rank well below it, against
  the expectation that "minutes without" would lead the group. Kept; nothing pruned. These figures predate the leak fix in Part E1 (the "without" span ran past the current game), so read them as optimistic. Pruning on 2026-12-02 kept 8 of the 58 teammates-out features for minutes and 4 for points (Part E5).

### D4. Early foul trouble
- **Question:** how often do regulars get into early foul trouble, what does it cost them
  that night, and can it be seen coming from the player's foul rate or the opponent?
- **Script:** `eda/12_foul_trouble.py`. Nine seasons, regular season and postseason.
  Personal fouls by period come from the plays table (technicals left out); they match
  the box score's foul count exactly in 99.7% of player-games.
- **Definitions:**
  - *Regular:* a player whose previous 10 games average 24+ minutes.
  - *Foul trouble:* 2 or more personal fouls in the first quarter, or 3 or more by
    half-time.
  - *Against his usual:* tonight's figure minus his average over his previous 10 games.
  - *Earlier foul rate:* personal fouls per 36 minutes over his previous 20 games.
  - *Opponent draws:* the opponent's free throw attempts per game over its previous 20.
- **Expected (written before running):** foul trouble in 8-12% of regulars' games. That
  night 3-4 fewer minutes than usual and 1.5-2.5 fewer points; points per 36 unchanged.
  The highest fifth by earlier foul rate gets into foul trouble 2-3 times as often as the
  lowest. A high foul rate does not lower minutes against his usual but widens their
  spread by 10-15%. Opponents that draw more free throws raise the rate 1.2 times.
- **Figures:** `d4_cost_of_first_half_fouls.html`, `d4_foul_trouble_predictable.html`
- **Observed (2026-11-30, 104,884 regulars' games):**
  - Foul trouble in 11.4% of games (2+ in the first quarter 7.4%, 3+ by half-time 6.7%).
  - That night: 2.0 fewer minutes than usual and 0.9 fewer points, against 0.3 and 0.2
    fewer without foul trouble. Points per 36 are the same either way.
  - The cost starts at the third foul. Minutes against his usual by fouls at half-time:
    1 foul -0.1, 2 fouls -0.1, 3 fouls -2.6, 4 or more -5.3 (210 games). Zero fouls shows
    -0.9, which is cause running the other way: a player who left early had no time to
    foul.
  - By earlier foul rate, lowest fifth to highest (0.3-2.1 up to 3.4-6.5 fouls per 36):
    foul trouble in 6.0%, 8.7%, 10.8%, 13.1%, 18.2% of games; fouled out in 0.4% up to
    3.5%. Minutes against his usual are the same in every fifth (-0.4 to -0.6). The
    spread of minutes is 6% wider in the highest fifth (6.4 against 6.0).
  - By what the opponent draws, lowest fifth to highest (14-20 up to 25-31 free throws
    per game): foul trouble in 10.2% up to 13.2% of games.
  - Foul trouble explains little of the night-to-night miss in minutes: the 10-game
    average misses by 4.9 minutes with foul trouble and 4.7 without.
- **Against the expectation:** right on how often, on the per-36 rate, on predictability
  (3 times) and on the opponent (1.3 times). Too high on the cost (2.0 minutes, not 3-4;
  0.9 points, not 1.5-2.5) and on the spread (6% wider, not 10-15%).
- **Limits:** big men foul more and play different minutes; position is not controlled.
- **Decision:** include, low priority. For the stat model: the player's earlier
  foul-trouble rate and fouls per 36 (previous 20 games), and the opponent's free throws
  drawn. They should help the range of minutes more than its middle. Foul count is a
  first-order input for in-game models: three fouls by half-time costs 2.6 minutes.

In the table (2026-12-02): `early_foul_trouble_5`, `_10`, `_20` (share of his previous N games with 2+ personal fouls in the first quarter or 3+ by half-time) and `first_half_fouls_avg5`, `avg10`, `avg20`; game flow group. The older `foul_trouble_20` (5+ fouls in a game) is a different measure.

### D3. Garbage time
- **Question:** how much of the game is garbage time, who plays it, what does it do to
  minutes, can it be seen coming, and do numbers put up in it say less about the next
  game?
- **Script:** `eda/13_garbage_time.py`. Nine seasons, regular season and postseason.
- **Definitions:**
  - *Garbage time:* fourth-quarter game time while the margin is 20 or more points.
  - *Minutes rank:* a player's rank on his team that season by minutes per game (20+
    games): top 5, 6th to 9th, 10th or lower. It uses the whole season, so it describes.
  - *Against his usual:* tonight's minutes minus his average over his previous 10 games.
  - *Strength gap:* the absolute difference between the two teams' average point margin
    over their previous 20 games.
- **Expected (written before running):** garbage time is 3-4% of all minutes; 15-20% of
  games have 3+ minutes of it. The top 5 get about 1% of their points in it, players
  ranked 10th or lower 15-25%. With 6+ garbage minutes the top 5 play 3-5 fewer minutes
  than usual. The top fifth of strength gap has garbage time about three times as often
  as the bottom fifth. Garbage-time points carry a weight of about 0.3 against 0.9 for
  other points when predicting the next game.
- **Figures:** `d3_share_in_garbage_time.html`, `d3_minutes_in_blowouts.html`,
  `d3_garbage_time_by_strength_gap.html`
- **Observed (2026-11-30, 10,430 games):**
  - Garbage time is 4.9% of game time. 35% of games have some, 25% have 3+ minutes, 19%
    have 6+ minutes. It is all or nothing: 1,360 games have 9-12 minutes, more than the
    1,146 games with 3-9.
  - Share of each group's totals that comes in garbage time:

    | Minutes rank | Minutes | Points | Rebounds | Assists |
    |---|---|---|---|---|
    | Top 5 | 2.0% | 2.0% | 1.9% | 2.0% |
    | 6th to 9th | 4.3% | 4.7% | 4.2% | 5.1% |
    | 10th or lower | 10.8% | 12.5% | 10.9% | 13.1% |

  - Minutes against his usual, by garbage minutes in the game:

    | Minutes rank | None | Up to 3 | 3 to 6 | 6 to 9 | 9 to 12 |
    |---|---|---|---|---|---|
    | Top 5 | +1.5 | -0.3 | -1.5 | -2.5 | -4.5 |
    | 6th to 9th | +0.5 | -0.2 | -0.4 | -0.6 | -1.0 |
    | 10th or lower | -0.1 | -0.8 | -0.9 | -0.2 | +1.0 |

    A top-5 player's 10-game average understates his minutes in a close game by 1.5.
  - By strength gap, lowest fifth to highest (0-2 up to 10.6-27.6 points per game): 3+
    garbage minutes in 23%, 21%, 22%, 26%, 32% of games.
  - Weight on each 10-game average when predicting next-game points (outside garbage
    time, in garbage time): top 5 0.86 and 0.95; 6th to 9th 0.71 and 0.64; 10th or lower
    0.66 and 0.50. Rebounds and assists look the same. For minutes the garbage-time
    weight drops to 0.41 for players ranked 10th or lower (0.71 outside).
- **Against the expectation:** right that blowouts cost the top 5 three to five minutes
  (at 9+ garbage minutes; 2.5 at 6-9). Wrong on almost everything else: there is more
  garbage time than guessed (4.9%, a quarter of games); bench players get 12.5% of their
  points in it, not 15-25%; the strength gap barely predicts it (1.4 times, not 3); and
  garbage-time numbers are nearly as informative as the rest (0.50-0.95, not 0.3).
- **Decision:** include the minutes side, exclude the discount. For the stat model: each
  player's 10-game average of minutes outside garbage time, his garbage-time minutes per
  game, and the share of his team's recent games with 3+ garbage minutes. Do not
  down-weight garbage-time points, rebounds or assists: they predict the next game
  almost as well as other production. The strength gap is a weak predictor on its own;
  the closing spread (in the game market group, from May 2023) should do better and is
  worth testing in D3's place when the entry is revisited.

In the table (2026-12-02): `clean_minutes_avg5`, `_10`, `_20` and `garbage_share_5`, `_10`, `_20` (his minutes outside garbage time, his share of minutes in it), and `team_garbage_games_N`, `opp_garbage_games_N`, `team_garbage_minutes_N`, `opp_garbage_minutes_N` for N = 5, 10, 20 (share of the team's, and the opponent's, previous N games with 3+ garbage minutes, and average garbage minutes); game flow group.

### D9. Rebound chances
- **Question:** is a player's share of the rebounds available while he is on the floor a
  better predictor than his rebound count, and do games with more chances give him more
  rebounds?
- **Script:** `eda/14_rebound_chances.py`. Nine seasons.
- **Definitions:**
  - *Chance:* any rebound by either team while the player is on the floor (team rebounds
    included). *Rebound share:* his rebounds divided by his chances.
  - *Expected chances:* the average of the two teams' chances per 48 minutes over their
    previous 20 games, scaled to 36 minutes.
  - Three predictions of tonight's rebounds per 36, from his previous 10 games: his rate;
    his share x league-average chances; his share x tonight's expected chances. Scored on
    player-games of 10+ minutes, weighted by minutes.
- **Expected (written before running):** share only is level with rate; share x chances
  tonight is 1-2% better. Share is slightly steadier block to block (0.80 against 0.78).
  The top fifth of expected chances gives about 5% more rebounds per 36 than usual, the
  bottom fifth 4% fewer.
- **Figure:** `d9_rebounds_by_expected_chances.html`
- **Observed (2026-11-30, 181,936 player-games):**
  - Average miss of rebounds per 36: rate 2.498, share only 2.495 (0.1% better), share x
    chances tonight 2.492 (0.2% better).
  - One 10-game block to the next: rebounds per 36 correlate 0.882, rebound share 0.889.
  - Expected chances per 36 run from 70-76 in the lowest fifth to 80-86 in the highest.
    Rebounds per 36 against usual: -0.5%, -0.5%, +0.2%, -0.2%, +0.1%.
- **Against the expectation:** right that share is level with rate. Wrong that tonight's
  chances help (0.2%, not 1-2%) and that high-chance games lift rebounds by 5%: games do
  not differ enough in chances, and a player's rate already carries his share.
- **Decision:** exclude as a new feature idea. The stat model's on-floor group already
  holds rebound share; nothing more to add here.

In the table (2026-12-02), although the EDA said exclude: `exp_reb_chances_N` (expected rebound chances per 36 minutes tonight), `reb_chance_share_N`, `reb_chances_per36_N` and `reb_share_x_exp_chances_N` for N = 5, 10, 20; on floor group.

### D1. Self-created against assisted scoring
- **Question:** do players who rely on assists score less steadily, and do they lose more
  when the team's top playmaker is out?
- **Script:** `eda/15_shot_creation.py`. Nine seasons.
- **Definitions:**
  - *Assisted share:* the share of a player's made field goals that were assisted, over
    his previous 20 games (30+ makes). Thirds: 6-56%, 56-73%, 73-100%.
  - *Regular:* previous 10 games average 20+ minutes. *Usual:* his 10-game points
    average. *Miss:* the absolute difference between tonight's points and his usual.
  - *Top playmaker:* the rotation player with the most assists per game over the team's
    previous 20 games; out as defined in D5.
- **Expected (written before running):** at the same scoring level the mostly-assisted
  third misses by 3-6% more than the mostly-self-created third. With the top playmaker
  out, self-creators gain about 1.5 points per 36 and mostly-assisted players about 0.3,
  whose field goal percentage drops 1-2 points.
- **Figures:** `d1_steadiness_by_assisted_share.html`, `d1_playmaker_out.html`
- **Observed (2026-11-30, 132,105 regulars' games):**
  - Average miss by usual points (self-created third, middle, assisted third): 5 to 10
    points 4.51, 4.32, 4.30; 10 to 15: 5.36, 5.15, 5.09; 15 to 20: 6.01, 5.78, 5.71; 20
    or more: 6.81, 6.49, 6.23. The mostly-assisted third is 4.5% to 8.5% steadier.
  - With the top playmaker out, points per 36 against usual: +1.15, +1.18, +0.77 from the
    self-created third to the assisted third; shots per 36 +1.04, +1.03, +0.77. Field
    goal percentage falls about 0.8 points in every third.
- **Against the expectation:** wrong on steadiness, and in the opposite direction:
  self-creators are the less steady scorers. Right in direction on the playmaker being
  out, but the gap is 0.4 points per 36, not 1.2, and accuracy falls equally for all.
- **Limits:** within "20 or more" the self-created third also scores more, which widens
  its miss; the bands only partly hold scoring level fixed.
- **Decision:** include. Assisted share of makes (previous 20 games) as a feature for the
  width of the range, and with the top playmaker out as a companion to the D5 pair
  features.

In the table (2026-12-02): `self_created_share_5`, `_10`, `_20` (share of his points not scored off an assist; shots group) and, as late features in availability, `team_playmaker_out`, `team_playmaker_out_ast`, `playmaker_out_x_assisted_share_10`, `playmaker_out_x_assisted_share_20` (top playmaker judged from the team's previous 20 games this season).

### D2. Shot mix by zone
- **Question:** does where a player shoots from tell us anything beyond his scoring
  average, about either the level or the steadiness of his points?
- **Script:** `eda/16_shot_mix.py`. Nine seasons; every shot has a location.
- **Definitions:**
  - *Zones:* rim (within 4 feet), short (4 to 14 feet), mid-range (a two from 14 feet or
    more), corner three, above-the-break three.
  - *Shot mix:* the share of his shots from each zone over his previous 20 games (100+
    shots). *Regular*, *usual* and *miss* as in D1.
  - *Shot quality:* the points per shot his mix would give at the previous season's
    league accuracy from each zone.
- **Expected (written before running):** no shift in the average (within 0.2 points). At
  the same scoring level the most three-heavy third misses by 3-6% more and the most
  rim-heavy third by about 3% less. For tonight's points per shot, shot quality carries a
  weight of 0.4-0.6 next to 0.2-0.4 for his own earlier points per shot.
- **Figure:** `d2_steadiness_by_three_share.html`
- **Observed (2026-11-30, 125,584 regulars' games; 1.96 million shots):**
  - League by zone: rim 28% of shots, 66% made, 1.32 points per shot; short 22%, 43%,
    0.86; mid-range 10%, 41%, 0.83; corner three 12%, 38%, 1.15; above-the-break three
    28%, 35%, 1.05.
  - No shift in the average: tonight minus usual is -0.22 to -0.28 in every third of
    three share and of rim share.
  - Three share (thirds 0-33%, 33-49%, 49-96%): the most three-heavy third misses by
    5.0%, 6.7%, 8.0% and 8.9% more than the least, from the lowest scoring band to the
    highest.
  - Rim share (thirds 0-20%, 20-31%, 31-100%): the most rim-heavy third misses by 5.1% to
    8.0% less.
  - Points per shot tonight: weight 0.42 on his own earlier points per shot and 0.35 on
    shot quality (0.48 on his own alone). Players differ about half as much in shot
    quality (sd 0.054) as in points per shot (sd 0.115).
- **Against the expectation:** right that the average does not move. The steadiness
  effects are larger than guessed (5-9%, not 3-6%). Shot quality matters but carries
  less weight than his own record, not more.
- **Decision:** include. The zone shares are already in the stat model's shots group;
  their use is for the width of the range, which the current range shapes do not take
  from features. Add shot quality as a feature.

In the table (2026-12-02): `shot_quality_5`, `_10`, `_20`, `points_per_shot_5`, `_10`, `_20` and `shot_quality_gap_5`, `_10`, `_20` (shots group). The league points-per-shot table by zone is a running table over games on earlier calendar days only (Eastern time), all seasons, not last season's whole-year table; zones are the EDA's five.

### D6. Starting lineup stability
- **Question:** are minutes easier to predict on a team with a settled starting five?
- **Script:** `eda/17_lineup_stability.py`. Nine seasons; starters from the box score.
- **Definitions:**
  - *Starting lineups:* the number of different starting fives the team used in its
    previous 10 games.
  - *Rotation player:* previous 10 games average 15+ minutes.
  - *Miss:* the absolute difference between tonight's minutes and his 10-game average;
    for points per 36, against his previous 20 games on nights of 10+ minutes.
  - *Starting role:* how many of his previous 10 games he started.
- **Expected (written before running):** minutes miss about 4.0 with 1-2 lineups rising
  to 5.5 with 7 or more; points-per-36 miss the same within 3%. Started all 10: about
  4.2; part-time starters 6.0; bench 4.8.
- **Figure:** `d6_miss_by_lineup_stability.html`
- **Observed (2026-11-30, 165,860 rotation players' games):**
  - Teams rarely stay settled: 17% of team-games follow 10 games with 1 or 2 starting
    lineups, 39% with 3 or 4, 30% with 5 or 6, 14% with 7 or more. The same five start
    consecutive games 53% of the time.
  - Minutes miss by starting lineups: 4.63, 4.91, 5.23, 5.52. Points-per-36 miss: 5.74,
    5.84, 5.90, 5.91 (3% apart).
  - By the player's own role: started all 10, 4.33; started 1 to 9, 5.90; started none,
    5.13. Lineup churn barely touches full-time starters (4.31 to 4.44) and hits the
    bench hardest (4.73 to 5.70).
  - If tonight's five is the same as last game the miss is 4.84, otherwise 5.29.
- **Against the expectation:** right throughout; the settled-team figure is 4.6, not 4.0.
- **Limits:** lineup churn is mostly injuries, which the availability group also sees.
- **Decision:** include. Number of starting lineups in the team's previous 10 games, the
  player's starts in his previous 10, and whether tonight's five matches the last game's
  (a late feature, like availability). Mainly for minutes and its range.

In the table (2026-12-02): `team_lineups_5`, `_10`, `_20` (different starting fives in the team's previous N games), `team_last_two_fives_same`, `part_time_starter` (started 1 to 9 of his previous 10), and, late in availability, `team_five_same_as_last`.

### D7. Pace, by game and by lineup
- **Question:** does a faster game lift per-minute output, and does a player's own
  lineups' pace matter beyond his team's?
- **Script:** `eda/18_pace.py`. Nine seasons.
- **Definitions:**
  - *Possessions:* shots + turnovers + 0.44 x free throws - offensive rebounds; pace is
    the two teams' average per 48 minutes (95.5 on this count, a little under official
    figures).
  - *Expected pace:* the average of the two teams' pace over their previous 20 games.
    *Pace against usual:* expected pace divided by the player's own team's pace, minus 1.
  - *On-floor pace:* pace in the player's stints over his previous 20 games minus his
    team's over the same games (300+ minutes).
- **Expected (written before running):** fastest fifth about +3% in points, rebounds and
  assists per 36, slowest fifth -3%; 1% of pace worth about 0.8% in points per 36.
  On-floor pace differs from the team's by 1.0-1.5 possessions (sd) and carries over
  block to block at 0.3-0.4.
- **Figure:** `d7_output_by_expected_pace.html`
- **Observed (2026-11-30, 181,948 player-games):**
  - Per-36 output against usual, slowest fifth of pace against usual (-6.0% to -1.4%) to
    fastest (+1.4% to +6.9%): points -2.5%, -0.6%, +0.5%, +1.4%, +2.8%; rebounds -2.2% to
    +2.5%; assists -1.9% to +3.4%.
  - 1% more expected pace is worth 1.2% in points per 36, 1.0% in rebounds, 1.2% in
    assists.
  - On-floor pace against the team's: sd 1.0 possessions per 48; block-to-block
    correlation 0.26.
- **Against the expectation:** right on the size of the game effect and on on-floor
  pace. The pace effect is stronger than one for one (1.2, not 0.8); fast opponents are
  probably also weaker defences, which this does not separate.
- **Decision:** include expected pace against the team's usual as an explicit feature
  (the team and opponent groups hold pace separately; the model has to find the ratio).
  Exclude the player's own on-floor pace: small and not persistent.

In the table (2026-12-02): `exp_pace_N` and `exp_pace_ratio_N` (the two teams' average pace over their previous N games, and as a ratio to his team's pace), `exp_pace_vs_league_N` and `exp_pace_vs_league_ratio_N` (league pace plus each team's gap to it), for N = 5, 10, 20, and `league_pace_prior` (league pace over the 365 days before, not counting today's games). Pace is counted from box scores, not plays.

### D8. Scoring by quarter and the game so far
- **Question:** do players have a lasting pattern of scoring early or late, does it
  matter for the full game, and how fast does the game so far settle the final total?
- **Script:** `eda/19_scoring_by_quarter.py`. Nine seasons.
- **Definitions:**
  - *Quarter share:* the share of a player's points scored in a quarter over his previous
    20 games (150+ points). *Regular* and *usual* as in D1.
  - *In-game model:* a straight-line fit of points in the rest of the game on his usual,
    his points so far and his minutes so far. Fitted on seasons through 2023-24, scored
    on 2024-25 onward.
- **Expected (written before running):** block-to-block correlation about 0.4 for
  first-quarter share and 0.3 for fourth-quarter share; neither shifts tonight's points
  by more than 0.2. In-game miss 4.7 before the game, 4.2 after one quarter, 3.3 at
  half-time, 2.0 after three. Each point so far adds 0.15-0.3 to the rest of the game.
- **Figure:** `d8_in_game_miss.html`
- **Observed (2026-11-30, 116,808 regulars' games for the shares; in-game model fitted on
  97,610 games and scored on 37,129):**
  - Scoring is even by quarter: 25.2%, 25.1%, 25.1%, 24.1% of all points.
  - First-quarter share: the middle 80% of regulars sit between 19% and 34%;
    block-to-block correlation 0.37. Fourth-quarter share: 14% to 30%; correlation 0.39.
  - Tonight minus usual by fifth of first-quarter share: -0.42 (lowest) to -0.11
    (highest); by fourth-quarter share: -0.04 (lowest) to -0.50 (highest). A spread of
    0.3 to 0.5 points.
  - Average miss of final points: 5.41 before the game, 4.60 after one quarter, 3.68 at
    half-time, 2.63 after three quarters.
  - Each point already scored adds 0.10 to the rest of the game after one quarter, 0.09
    at half-time and 0.05 after three. Each minute already played adds 0.11 and 0.15
    points at the first two checkpoints.
- **Against the expectation:** right on the persistence. Wrong on the size of the shift
  (up to 0.5 points, not 0.2): high fourth-quarter scorers run below their usual. The
  in-game misses are higher than guessed at every checkpoint, and a point already scored
  says less about the rest of the game than guessed (0.05-0.10, not 0.15-0.3).
- **Decision:** include first-quarter and fourth-quarter share as low-priority features
  for the pregame model. The in-game result is the baseline any sequence model on live
  action has to beat: 4.60, 3.68 and 2.63 at the three checkpoints.

In the table (2026-12-02): `q1_points_share_5`, `_10`, `_20` and `q4_points_share_5`, `_10`, `_20` (share of his points scored in the first and fourth quarters over his previous N games); game flow group.

## Part E: model build, leak audit and tuning (2026-12-02)

Stat-model work after Part D, all dated 2026-12-02. Entries follow the layout of Parts A
to D: question, expected (written before the run), observed, against expectation, and
decision. Where no expectation was written down before a run, the entry says so.

Season wording: the validation season is 2024-25. Test seasons (2025-26 onward) were not
scored on 2026-12-02. Every test-season figure quoted before this date predates the leak
fixes in E1, so it is optimistic. It has not been re-run.

### E1. Leak audit and fixes
- **Question:** does any stat-model feature use something not known before tip-off?
- **Method:** an independent review of the feature code, then fixes, then a re-audit. The
  re-audit found no remaining leak.
- **Expected:** none written down. This is a correctness check, not a feature test.
- **Leaks fixed:**

  | Leak | Code | What it did | Fix |
  |---|---|---|---|
  | a | `pairs.pair_games` | The "with/without teammate" span ran to the teammate's last game in the whole data set, so 26 "without" features looked ahead. | Bounded at the current game plus LOOKBACK_GAMES (5). |
  | b | `gamefeatures.playmaker_out` | Read tonight's minutes to decide who was out. | Uses the pre-game dressed list. |
  | c | Game market (spread, total) | Took the median over every "close" snapshot, including in-game ones after tip. | Uses the last snapshot before tip_utc, median across books. |
  | d | Availability | Coach's-decision DNPs counted as "out tonight", about a third of the "out" rotation players. A healthy scratch is not known before tip. | Counted as available. The mean of `team_out_n` went from 2.205 to 1.526. |

- **Effect:** 83 features changed (57 teammates out, 20 availability, 6 game market).
  Regression tests are in `tests/test_leaks.py`. A non-reproducible sort was also fixed,
  so a rebuild is now bit-identical.
- **Observed:** no leak left after the re-audit. Leaks a, c and d were in the code that
  produced the earlier test-season scores. Leak b is in `gamefeatures`, which is new
  today, so those scores did not contain it.
- **Against expectation:** not applicable.
- **Decision:** fixes in. Earlier test-season scores are optimistic and have not been
  re-run.

### E2. Feature table: 922 features in 12 groups
- **Question:** do the remaining Part D entries (D1-D4, D6-D9) add usable inputs to the
  stat model?
- **Module:** `nbaprops.gamefeatures` (new), with the shared rolling helpers in
  `nbaprops.rolling`. `nbaprops.wide` now builds 922 features for 222,030 player-games.
  Six 2021 play-in games with blank box scores are dropped from team games.
- **Expected (written before building):** about 100 new features. Most are blank only in a
  player's first 3 to 10 games, or where a ratio has too little behind it. Shares sit
  between 0 and 1; pace ratios within about 0.95 to 1.05; shot quality near 1.0 points per
  shot; expected rebound chances near 17 per 36 minutes. No claim about how much any of
  them helps. D3 and D9 said exclude; they are in anyway (start wide).
- **Observed:** 77 new features: 47 in a new game flow group, 12 more in shots, 12 more on
  floor, 1 more in role and 5 more in availability. Blank shares run from 0.3% to 33%
  (shot quality needs 5 shots a game over 10 or 20 games). Expected rebound chances come
  out near 78 per 36 minutes, not 17: a chance is every rebound by either team, and a game
  has about 95 of them.
- **Against expectation:** yes, on the count (77, not about 100) and on rebound chances.
  The other guesses held.
- **Decision:** include all 77, as the start-wide rule requires. Pruning (E5) removes what
  the model does not use.

### E3. Validation scores: 845 and 922 features, and pruned lists
- **Question:** what does the stat model score on the validation season, before and after
  the leak fixes and pruning?
- **Expected:** none written down before these runs.
- **Observed:** average miss on 2024-25, minutes / points / rebounds / assists / threes:

  | Model and table | Minutes | Points | Rebounds | Assists | Threes |
  |---|---|---|---|---|---|
  | Boosted, 845 features, before leak fixes | 4.331 | 4.399 | 1.834 | 1.293 | 0.877 |
  | Minutes x rate, 845, before leak fixes | 4.331 | 4.390 | 1.830 | 1.290 | 0.875 |
  | Ridge, 845, before leak fixes | 4.477 | 4.428 | 1.853 | 1.298 | 0.888 |
  | Boosted, 922, leaks fixed (honest baseline) | 4.367 | 4.407 | 1.839 | 1.292 | 0.876 |
  | Minutes x rate, 922, leaks fixed | 4.367 | 4.393 | 1.833 | 1.290 | 0.875 |
  | Ridge, 922, leaks fixed | 4.510 | 4.428 | 1.854 | 1.296 | 0.884 |
  | Boosted, pruned lists | 4.346 | 4.400 | 1.839 | 1.291 | 0.876 |
  | Minutes x rate, pruned lists | 4.346 | 4.383 | 1.828 | 1.286 | 0.873 |
  | Ridge, pruned lists | 4.525 | 4.430 | 1.856 | 1.300 | 0.882 |
  | 10-game average (reference) | 5.283 | 4.734 | 1.968 | 1.368 | 0.906 |

  Points plus rebounds: 5.259 on the 922 table, 5.244 on pruned lists (minutes x rate).
  Points, rebounds and assists: 5.689 and 5.668. Boosted on pruned lists with the late
  groups (availability, teammates out, game market) left out: 4.753, 4.507, 1.879, 1.310,
  0.886, which is 9.4%, 2.4%, 2.2%, 1.5% and 1.2% worse.
- **Reading:** the 845 to 922 comparison mixes the new features with the leak fixes, so it
  does not isolate either. Best family on validation: boosted trees for minutes, minutes x
  rate for the four stats.
- **Against expectation:** not applicable.
- **Decision:** best family as above. The pruned lists are the validation set-up for the
  rest of this part. Test seasons were not scored.

### E4. Group test on the 922 table
- **Question:** how much does each group matter when it is left out?
- **Method:** leave one group out at a time, boosted model, validation season. Figures are
  the % rise in average miss when the group is left out. A negative value means the miss
  is lower without the group.
- **Expected:** none written down before the run.
- **Observed:**

  | Group (features) | Minutes | Points | Rebounds | Assists | Threes |
  |---|---|---|---|---|---|
  | form (244) | 1.24 | 0.42 | 0.12 | 0.45 | 0.14 |
  | rates (126) | -0.04 | 0.06 | 0.22 | 0.00 | 0.10 |
  | role (21) | 0.84 | 0.20 | 0.22 | 0.10 | 0.10 |
  | shots (39) | -0.10 | -0.05 | -0.04 | 0.01 | 0.14 |
  | on floor (56) | -0.15 | 0.01 | -0.07 | -0.11 | -0.11 |
  | team (148) | -0.07 | -0.03 | -0.04 | 0.02 | -0.00 |
  | opponent (148) | -0.10 | 0.23 | 0.07 | -0.14 | -0.58 |
  | availability (22) | 3.72 | 0.65 | 1.02 | 0.77 | 0.49 |
  | teammates out (58) | 0.28 | 0.29 | 0.06 | -0.02 | 0.12 |
  | context (7) | 0.18 | 0.17 | 0.04 | 0.02 | 0.06 |
  | game market (6) | 0.01 | 0.01 | 0.06 | -0.21 | 0.05 |
  | game flow (47, new) | 0.37 | 0.08 | 0.11 | -0.07 | 0.11 |

- **Reading:** availability is the largest group (3.72% on minutes, 0.5% to 1.0% on the
  stats). Form matters for minutes (1.24%) and a little for points and assists. Leaving
  out opponent lowers the threes miss by 0.58%; leaving out on floor lowers the assists
  and threes miss by 0.11% each. Most other moves are under 0.2%.
- **Against expectation:** not applicable.
- **Decision:** no group is removed on this test alone. Removal is done by pruning (E5),
  on the model's own evidence.

### E5. Pruning (`nbaprops.prune`)
- **Question:** which features can come out with no loss in validation miss, for minutes
  and the four per-36 rate models?
- **Method:** whole groups whose group shuffle does not raise the miss come out first.
  Then rounds remove the lowest 30% by permutation importance, with a refit each round. A
  round is kept if the validation miss is no worse than the full table; the cut halves
  after a failed round. The list kept is the smallest one within 0.05% of the best round's
  miss. The last kept round, which only ties the full table, is saved as
  `kept_features_<model>_smallest.txt`. One-step models get the union of the minutes list
  and the stat's rate list. The optional arfs first cut was not run.
- **Expected (written before the first run):** well over half the features come out of
  every model, with the miss unchanged to three decimals. The rate models keep fewer
  features than minutes. Team, opponent and game market go as whole groups for the rate
  models, or lose most of their features; form, rates, availability and teammates out
  stay. The miss improves slightly (under 0.3%) rather than staying level.
- **Observed:**

  | Model | Features in | Kept | Miss before | Miss after | Smallest list that ties |
  |---|---|---|---|---|---|
  | Minutes | 922 | 107 | 4.3672 | 4.3462 (0.48% better) | 29 |
  | rate_pts | 922 | 51 | 4.3933 | 4.3865 | 24 |
  | rate_reb | 922 | 35 | 1.8330 | 1.8303 | 15 |
  | rate_ast | 922 | 69 | 1.2895 | 1.2869 | 15 |
  | rate_fg3m | 922 | 483 | 0.8748 | 0.8732 | 133 |

  Groups removed whole in round 1 (group shuffle did not raise the miss): role and game
  flow from rate_ast; role, on floor, team and game market from rate_fg3m. Groups left
  with no features after the feature rounds: shots from minutes; game flow and team from
  rate_pts; team from rate_reb.

  Features kept per group:

  | Group (in table) | Minutes | rate_pts | rate_reb | rate_ast | rate_fg3m |
  |---|---|---|---|---|---|
  | availability 22 | 13 | 3 | 3 | 7 | 19 |
  | context 7 | 3 | 3 | 2 | 4 | 7 |
  | form 244 | 34 | 6 | 9 | 12 | 178 |
  | game flow 47 | 14 | 0 | 2 | 0 | 39 |
  | game market 6 | 2 | 1 | 1 | 1 | 0 |
  | on floor 56 | 5 | 9 | 3 | 1 | 0 |
  | opponent 148 | 2 | 7 | 3 | 15 | 104 |
  | rates 126 | 8 | 15 | 8 | 14 | 69 |
  | role 21 | 10 | 1 | 1 | 0 | 0 |
  | shots 39 | 0 | 2 | 2 | 1 | 22 |
  | team 148 | 8 | 0 | 0 | 10 | 0 |
  | teammates out 58 | 8 | 4 | 1 | 4 | 45 |
  | total 922 | 107 | 51 | 35 | 69 | 483 |

  Lists: `data/tidy_long/kept_features_<model>.txt`. Each removal, with its round and
  importance, is in `data/tidy_long/prune_removed.parquet`; the rounds are in
  `prune_rounds.parquet`. This entry is the catalog record of those removals.

- **Against expectation:** partly.
  - Well over half removed: yes for minutes (815 of 922 gone), rate_pts, rate_reb and
    rate_ast. No for rate_fg3m (439 of 922 gone, 48%).
  - Rate models keep fewer than minutes: yes for points, rebounds and assists. No for
    threes (483 against 107).
  - Team, opponent and game market go or mostly go for rate models: yes for team and game
    market, and for opponent in points, rebounds and assists. No for threes, which kept
    104 opponent features.
  - Miss improves by under 0.3%: yes for the four rate models (0.15% to 0.20%). No for
    minutes (0.48%).
  - Form, rates, availability and teammates out keep some features in every model: yes.
- **Caveat:** the pruning rounds and the family comparison both use the 2024-25 validation
  season, so the pruned validation scores (E3) are a little optimistic.
- **Decision:** use the pruned lists for validation runs (`statmodel --kept`). The removals
  are recorded above and feature by feature in `prune_removed.parquet`.

### E6. Permutation importance on the pruned models
- **Module:** `nbaprops.importance` now covers nine models: the five one-step models and
  the four rate models. It is much faster: features the trees never split on score 0
  without predicting, and the shuffles are done in place. `--kept` scores each model on
  its pruned list and writes `feature_importance_kept.parquet` and
  `group_importance_kept.parquet`. The chart script `eda/20_feature_importance.py --kept`
  writes `eda/figures/importance_kept_<model>.html`.
- **Expected (written before the first run, in the module docstring):** for the rate
  models, each leans on its own stat's per-36 and per-minute recency-weighted averages;
  minutes features and `starting` matter much less than in the one-step models; the share
  of features scoring under 0.01% is higher than for the one-step models.
- **Observed** (% rise in miss when shuffled):
  - minutes: starting 32.8, minutes_ewm2 21.9, minutes_ewm 11.5, option_rank_tonight 3.4,
    minutes_last 2.3, minutes_season 1.9.
  - rate_pts: pts_per36_ewm15 4.2, pts_per36_ewm5 0.43, option_rank_tonight 0.41,
    usage_5 0.28.
  - rate_reb: reb_per36_ewm15 9.5, reb_per36_career 2.6, reb_share_x_exp_chances_20 0.33.
  - rate_ast: ast_per36_ewm15 10.7, ast_per36_ewm5 3.2, ast_per36_career 1.3.
  - rate_fg3m: fg3a_per36_ewm15 3.4, fg3a_per36_ewm5 2.2, fg3m_per36_ewm15 0.69.
- **Against expectation:** no. The rate models lean on their own stat's per-36 averages,
  and minutes features matter little.
- **Decision:** none beyond pruning. Importance is the evidence pruning used (E5).

### E7. PyTorch network, model 1 (`nbaprops.torchmodel`, experiment)
- **Question:** can one network for the five targets match boosted trees on the average
  miss, and do its ranges do better?
- **Set-up:** one network for minutes, points, rebounds, assists and threes. Each target
  has 19 quantiles (5% to 95%) trained with pinball loss, plus a learned vector per player.
  Inputs are the union of the kept lists (585 features). Epochs were chosen on seasons
  through 2022-23 with 2023-24 as the check (7 epochs). The network was then refit through
  2023-24 and scored once on 2024-25. There is no test-season code path. Needs the `torch`
  dependency group.
- **Expected (written before any training):** about level with boosted trees on the
  average miss, not better. Any gain shows in the ranges: the share of results inside the
  10% to 90% range closer to 80%, and lower pinball loss, because the EDA found features
  that change the spread without moving the average (D1, D2, D4, D6).
- **Observed, whole 2024-25 season:** miss of the 50% point: minutes 4.453, points 4.384,
  rebounds 1.828, assists 1.275, threes 0.842. Share inside the 10% to 90% range: 78.7%,
  77.7%, 77.2%, 78.3% and 81.1% (target 80%).
- **Observed, second half of 2024-25, against boosted trees with the best range shape**
  (same rows, same scoring):

  | Stat | Network miss | Boosted miss | Network pinball | Boosted pinball |
  |---|---|---|---|---|
  | Points | 4.447 | 4.421 | 1.649 | 1.636 |
  | Rebounds | 1.864 | 1.836 | 0.693 | 0.681 |
  | Assists | 1.291 | 1.251 | 0.477 | 0.462 |
  | Threes | 0.848 | 0.820 | 0.313 | 0.303 |

  Boosted ranges held 79% to 81% inside the 80% range. The network held 77% to 78%, and
  threes 81%.
- **Against expectation:** yes, on both counts. The network is behind boosted trees on the
  miss and on pinball loss, and its ranges are not closer to 80% than the boosted ones.
- **Limits:** one configuration, not tuned.
- **Decision:** keep as an experiment. Boosted trees stay the main model.

### E8. In-game checkpoint table (`nbaprops.ingame`, data only)
- **Question:** can the data for an in-game model be built with nothing from after each
  checkpoint?
- **Output:** `data/tidy_long/ingame_checkpoints.parquet` has 1,671,684 rows over 11,040
  games, one row per player per checkpoint at game minutes 6, 12, 18, 24, 30, 36 and 42.
  Each row holds the stats so far, the last-stretch stats, and the rest-of-game and final
  targets. Only plays before the checkpoint are used. A review fixed plays stamped at the
  first instant of the next period, which had leaked in. No model is fitted.
- **Expected (written before the first build, module docstring):** the so-far total plus
  the rest of the game reconciles to the box score for 99%+ of player-games per season for
  points, rebounds, assists and threes, and for minutes within 0.5. Minutes a little lower
  in 2018-19 and 2019-20, where about 1.5% of stints do not show five a side.
- **Observed:** points, assists and threes at 99%+ in every season. Rebounds 98.41% in
  2018-19 and 99.09% to 99.30% after. Minutes within 0.5 for 98.28% to 99.25% of
  player-games. Personal fouls about 95% to 96% once technical fouls are left out (the box
  score leaves them out too; no expectation was written for fouls). The gaps come from
  `plays` and `stints`, not from this module.
- **Against expectation:** partly. Points, assists and threes met it. Rebounds in 2018-19
  and minutes in some seasons fell just short of 99%.
- **Decision:** data only. The bar a sequence model has to beat is the D8 straight-line
  fit: average miss 4.60, 3.68 and 2.63 at the first-quarter, half-time and
  three-quarter checkpoints.

### E9. Tuning (Databricks Optuna search)
- **Question:** do tuned boosted settings beat the fixed settings on a season they were
  not chosen on?
- **Set-up:** `deploy/databricks/tune.py` runs one model per task with an Optuna TPE
  search: 50 trials per model, 25 per target for ridge. Trials fit on seasons through
  2022-23 and score on 2023-24. At the end of a study, the best settings and the fixed
  settings are refitted through 2023-24 and scored once on 2024-25. Rows after 2025 are
  dropped when they load. `tune_job.json` runs 10 serverless tasks: minutes, four rate
  models, four one-step models and ridge. `collect.py` writes
  `data/tidy_long/tuned_settings.json`. See `deploy/databricks/README.md` for the job.
  Used with `statmodel --validation-only --kept --tuned data/tidy_long/tuned_settings.json`.
- **Expected (written before any run; gates nothing):** the fixed setting is close to a
  reasonable boosted setting, so tuning shaves about 1% to 3% off the inner miss for
  minutes and points, and less for threes. The 2024-25 miss of the tuned setting should
  land within about 1% of its inner-split gain, and could be slightly worse. Ridge gains
  little; its penalty of 300 was picked by hand.
- **Observed:** not yet. Results are pending.
- **Against expectation:** pending.
- **Decision:** pending.

Tuning (Databricks Optuna search), first pass, 2026-12-02. Expected: gains under 1%
per model. Observed: the minutes model ran all 50 trials and its 2024-25 miss went from
4.346 to 4.330 (0.4% better); ridge ran 25 trials per target and moved by 0.002 or less.
Seven of the eight rate and one-step models hit the 60-minute search limit after 3 to 20
trials (the eighth, one-step threes, ran 48), so their settings are barely searched and
their tuned scores are level with the fixed settings. Minutes x rate on pruned lists
with these settings: minutes 4.330, points 4.376, rebounds 1.827, assists 1.284, threes
0.872, points+rebounds 5.236, points+rebounds+assists 5.660 (pruned, untuned: 4.346,
4.383, 1.828, 1.286, 0.873, 5.244, 5.668). Against expectation: no. A second pass
gave the seven cut-short models a three-hour search each: rebounds rate ran all 50
trials, the others 24 to 44, threes rate only 8 (its 483-feature list makes a trial take
about 22 minutes). With the second-pass settings minutes x rate scores minutes 4.330,
points 4.379, rebounds 1.827, assists 1.285, threes 0.872, points+rebounds 5.238,
points+rebounds+assists 5.662: level with the first pass (points is 0.003 worse). Outside
the minutes model, tuning is worth 0.1% or less to minutes x rate. Decision: keep the
tuned settings (`data/tidy_long/tuned_settings.json`); no further search planned. The
search is judged on the inner split, but the settings are then used on a table whose
features were pruned on 2024-25, so these scores carry the same small optimism as E5.

### E10. Ahead model and tip-off model
- **Question:** what does the model score when it knows nothing from the night of the
  game? Steve writes a day or two ahead, when starting lineups and the inactive list are
  not known. `starting` (in tonight's lineup, read from the box score) is the largest
  single feature of the minutes model (E6), so the scores in E3 only hold at tip-off.
- **Two named models:** the **tip-off model** has the late groups (availability, teammates
  out, game market) and is kept for the closing-line comparison. The **ahead model** has
  none of them and is the one for content.
- **Method:** `python -m nbaprops.prune --ahead` prunes the 836 non-late features the same
  way as E5 and writes `kept_features_ahead_<model>.txt`.
- **Expected (written before the run):** full-table minutes miss near 4.75; minutes keeps
  more features than the tip-off model's 107; the rate models' lists change little.
- **Observed:** minutes 98 features (4.770 -> 4.743); rate_pts 55 (4.514 -> 4.505);
  rate_ast 47 (1.312 -> 1.308); rate_fg3m 454 (0.886 -> 0.885). rate_reb removed nothing
  at zero tolerance (its first cut missed by 0.0002, which is noise), so it was rerun with
  `--tolerance 0.0005`: 15 features (1.8763 -> 1.8745). Walk-forward 2024-25 miss of the
  ahead model (minutes x rate): minutes 4.743, points 4.498, rebounds 1.872, assists
  1.307, threes 0.884, against 4.346 / 4.383 / 1.828 / 1.286 / 0.873 at tip-off.
- **Against expectation:** yes on the minutes list (98, fewer than 107, not more).
- **Decision:** both models kept. Headline content numbers come from the ahead model.
  The ahead model is not tuned. Same caveat as E5: pruned on 2024-25.

### E11. Walk-forward predictions and the simulation (`nbaprops.walkforward`, `nbaprops.simulate`)
- **Question:** does drawing a player's whole game (minutes first, then each stat) give
  better ranges for combined totals than what `statmodel` does today (a range shape
  fitted to the summed prediction) or than treating the stats as unrelated?
- **Method:** `walkforward` predicts each of 2020-21 to 2023-24 from the seasons before
  it, and 2024-25 from all earlier seasons. Everything the simulation fits (minutes
  residuals by predicted-minutes bin, spread per stat and minutes tier, the link between
  a minutes surprise and the scoring rate, the copula) uses the walk seasons only;
  2024-25 is only scored. Version A: shared minutes draw. Version B: A plus a Gaussian
  copula between the four stats. 2,000 draws per player-game. Version C (network
  quantiles), charts and the teammates step were not built.
- **Expected:** misses of points, rebounds and assists move together (0.1 to 0.3),
  mostly through minutes; the independent version is too narrow; B is nearer 80% than A.
- **Observed, walk seasons:** residual correlations minutes-points 0.52, points-rebounds
  0.28, points-assists 0.14, points-threes 0.66 (tip-off; ahead 0.54, 0.30, 0.17, 0.66).
  When minutes come in 8 or more under the prediction, points per minute is 0.83 of
  expected and threes 0.78; 8 or more over, 1.07 and 1.12.
- **Observed, 2024-25, share of results inside the 10%-90% range (target 80%):**

  | Model | Total | A | B | statmodel | independent |
  |---|---|---|---|---|---|
  | Tip-off | pts+reb | 78.3 | 79.1 | 81.2 | 75.0 |
  | Tip-off | pts+reb+ast | 78.4 | 79.6 | 81.0 | 72.6 |
  | Ahead | pts+reb | 78.4 | 79.2 | 80.9 | 74.6 |
  | Ahead | pts+reb+ast | 78.6 | 79.6 | 80.8 | 71.7 |

  Average miss of the middle estimate, pts+reb+ast: tip-off B 5.633, statmodel 5.651;
  ahead B 5.852, statmodel 5.870. Pinball loss is level (ahead 2.175 both). The
  simulation's points range is a little narrow (78.0% inside, 13.0% under its 10% point,
  ahead) and its combined ranges are narrow for players predicted under 15 minutes (B
  76.9% against statmodel 80.4%, ahead). The share columns rebuild a curve from 19
  whole-number quantiles; all models are measured the same way.
- **Caveats:** the walk seasons before 2023-24 have no game-market data, so the tip-off
  walk residuals come from models without it. The pruned lists were chosen on 2024-25.
- **Against expectation:** no. Not expected: statmodel's direct range is as well
  calibrated as it is.
- **Decision (Steve, 2026-12-02):** run both side by side; `statmodel` keeps giving
  combined totals their range and the simulation's are written next to them.

### E12. Reasons behind one prediction (`nbaprops.reasons`)
- **Question:** can one prediction be split into a handful of reasons a reader can follow?
- **Method:** SHAP contributions for the one-step boosted model, against the player's own
  previous 20 games as the baseline, converted from the log scale to the stat's units so
  that they add up exactly, rolled up by feature group (with what moved up and what
  moved down) and listed by feature. Falls back to a rougher method, and says so, when
  the row has blank features (early season).
- **Expected:** for ahead points, rates plus form carry more than half the gap.
- **Observed:** direction yes, size no. The gaps against a player's own recent games are
  small: Stephen Curry, 2025-01-09, ahead model: baseline 23.4, prediction 24.4; form
  +1.0, game flow +0.5, opponent -0.2, rates -0.2. Typical gaps are a point or less.
- **Against expectation:** partly (form, not rates, carries it).
- **Decision:** keep as a writing tool. Read each block with the method line it prints.


### E13. Reasons for every 2024-25 player-game (`nbaprops.reasons --season-table`)
- **Question:** across a whole season, which feature groups move the predictions, and by
  how much?
- **Method:** the E12 split for every 2024-25 player-game and every target, written as a
  table: `reasons_groups[_ahead].parquet` (one row per player-game, stat and group) and
  `reasons_features[_ahead].parquet` (the six largest features per player-game and stat).
  Same model, baseline games and method as the one-game command; the method is a column.
- **Expected (2026-12-03, before the run, ahead model):** for points, form and rates have
  the largest average absolute contribution, each 0.3 to 0.6 points; opponent, team and
  context are each under 0.2; the median absolute gap between prediction and baseline is
  0.5 to 1.0 points. About 40% of points rows have a blank feature and use the rougher
  method.
- **Observed (ahead model, 28,265 player-games per target):** for points, average absolute
  contribution by group: form 1.09, role 0.28, opponent 0.23, context 0.19, game flow
  0.13, rates 0.12, team 0.10, on floor 0.10, shots 0.01. The median absolute gap between
  prediction and baseline is 1.04 points; 10.6% of player-games have a gap of 3 points or
  more. Method: 57.4% of points rows use the interventional split, 40.8% the
  path-dependent difference (a blank feature), 1.8% the league baseline (under 5 earlier
  games). The two main methods give similar group sizes for points except opponent (0.31
  interventional, 0.13 path-dependent). Minutes: form 2.15, role 0.67, context 0.42;
  median gap 1.84 minutes.
- **Against expectation:** yes. Form is about twice the size expected and rates is far
  smaller (0.12, expected 0.3 to 0.6): the model reads a player's level from the recent
  averages in the form group, not from the per-36 rates. Opponent is slightly above the
  0.2 expected; the median gap is just above the expected range.
- **Decision:** keep the table as the source for slate-wide sorting. Compare rows within
  one method, or filter on `method`, when ranking opponent effects.

---

## Part F: predictions for the week ahead (2026-12-03)

The week-ahead track turns the ahead model into a forecast for
games not yet played. Every number here is from the ahead model (no late groups: availability,
teammates out, game market; no betting line) unless a line says tip-off.

Shared setup for F1 to F6:
- **Trial dates:** 2025-01-06 and 2025-02-08, both in 2024-25, 7 days ahead, fixed settings
  (no tuned ahead file yet), 2,000 draws, seed 42. Nothing after season 2025 is fitted, scored
  or printed (see F7).
- **Expectations** are written in each module's docstring before the first real run and are
  quoted as written there.
- **Feature groups** (`docs/feature_dictionary.md`: 922 features in 12 groups; the ahead model
  uses the 836 that are not late):
  - form (244): his own counting stats averaged over his previous 3, 5, 10 or 20 games.
  - rates (126): his per-36-minute rates over his previous 3 to 20 games.
  - role (21): starts and minutes tier, e.g. start share over his last 5 or 10 games; tier from
    his previous 20 games (3 = star, 2 = regular, 1 = mid-level, 0 = bench).
  - shots (39): his shot mix and average distance over his previous 10 games.
  - on floor (56): his rates and shares while he is on the floor with his team, over 5 games.
  - team (148) and opponent (148): his team's averages, and tonight's opponent's averages, over
    the previous 5, 10 or 20 games.
  - context (7): home, play-in or playoff game, team and opponent rest days (capped at 10),
    games into the season.
  - game flow (47): expected and league-wide pace, starting-lineup stability, garbage time and
    related game-state figures.
  - availability (22), teammates out (58), game market (6): the late groups, left out of the
    ahead model (`statmodel.LATE_GROUPS`).

### F0. Tuning the ahead model on Databricks (`deploy/databricks/`, plan step 0)
- **Question:** does an Optuna search over the ahead models' settings beat the fixed settings
  on 2024-25?
- **Built:** `tune.py --ahead` reads `kept_features_ahead_<model>.txt` and writes to
  `tuned_ahead/` on the volume, so the tip-off results are untouched. `tune_job_ahead.json` runs
  five tasks (minutes, then the four rate models) with 50 trials and 180-minute studies. Then
  `collect.py --ahead` writes `data/tidy_long/tuned_settings_ahead.json`.
  Cost: worst case 22.5 task-hours, about $32 at the assumed 4 DBU per hour (unverified). The
  2026-12-02 pass billed about $8 for about 24 task-hours.
- **Expected (written before the run, 2026-12-03):** minutes improves by about 0.4% (4.743 to
  about 4.72); the four stats by 0.1% or less, as on the tip-off model. If the gain is that
  small, keep the settings anyway; no second search.
- **Observed (run 757870976074123, finished 2026-12-03):** all five tasks succeeded, about 9
  task-hours in total (minutes 57 min, points 114, rebounds 63, assists 112, threes 191; the
  threes study hit its 180-minute limit after 31 of 50 trials, the others ran all 50). Average
  miss on 2024-25, fixed then tuned (both fitted through 2023-24): minutes 4.7429 to 4.7324
  (0.22% lower); per-36 rate models: points 3.8518 to 3.8498 (0.05%), rebounds 1.6557 to 1.6553
  (0.03%), assists 1.2504 to 1.2490 (0.11%), threes 0.8495 to 0.8490 (0.06%). The settings chosen
  are slow and deep (learning rate about 0.017, 2,000 rounds). Billing lags by hours: 0.76 DBU
  showed for 2026-12-03 when this was written; at the 2026-12-02 rate (about $8 for 24
  task-hours) this run is about $3.
- **Against expectation:** the minutes gain is about half the 0.4% expected (4.732, not 4.72).
  The four stats are as expected, at about 0.1% or less.
- **Decision:** keep the settings (`data/tidy_long/tuned_settings_ahead.json`); no second search.
  `forecast` and `weeksheet` pick the file up by default when it exists, and
  `walkforward --ahead --tuned` writes `walkforward_ahead_tuned.parquet` for the ranges. The
  trial figures in F2 to F6 were produced before this file existed, with fixed settings.
  The tuned walk-forward file was written on 2026-12-03. Its 2024-25 average miss for the final
  stats (minutes x rate), fixed then tuned: minutes 4.743 to 4.732, points 4.498 to 4.492,
  rebounds 1.872 to 1.870, assists 1.307 to 1.305, threes 0.884 to 0.883.

### F1. Rows for games not yet played (`nbaprops.upcoming`)
- **Question:** can the ahead model's features be built for games not yet played, using only
  games before the as-of day, with no game on or after it?
- **Built:** one row per rotation player per scheduled game. Rotation rule: his most recent game
  was for that team, and he played (not a DNP) in at least 3 of the team's last 10 games. Left
  out, with the reason in `upcoming_left_out.parquet`: traded since, or fewer than 3 of the last
  10. Schedule: `games.parquet` when it reaches far enough, else ESPN's public scoreboard (the
  source `outcomes` uses). Features are built by `wide.build` itself: 836 of its 922 (the 86
  late-group features are not written). Placeholder rows are added for one day's scheduled games
  at a time, so a second game in the week cannot see the first. Items that come from the schedule:
  rest days, the team's games in the last 7 and 14 days (counted as if he plays the earlier
  scheduled games), home, post, month, and the opponent's figures.
- **Expected:** for each team's first scheduled game, rows equal the `features_wide` rows on every
  feature (same code, same earlier games). For later games almost every player feature differs by
  a little (a 10-game average moves by about a tenth of one game's change). Rows with no match in
  `features_wide`: a few percent. Accuracy falls with days ahead by less than the 9% the late
  groups cost on minutes (not scored here).
- **Observed (as of 2025-01-06, 7 days):** 51 scheduled games, 1,370 rows, 404 players, 836
  features, 91 players left out. 1,013 rows matched a `features_wide` row. Both teams' first game
  on the as-of day (176 rows): all 836 features equal. Both teams' first game on a later day (78
  rows): only the 13 league-wide features differ (median 0.002 sd). The opponent's first game
  only (38 rows): 174 features differ, median 0.23 sd. A team's later games (721 rows): 824 of 836
  features differ in some row, median 0.14 sd. Second date, 2025-02-08 (after the review fixes):
  1,292 rows, 876 matched; exact 205, first-game-both 32, first-game-own 37, later 602, the same
  pattern.
  - Review fix (2026-12-03): `games_last_7d` and `games_last_14d` fell with days ahead (day 5 mean
    0.62 against 3.07 in `features_wide`) because they counted only played games. They now add the
    team's earlier scheduled games, as rest days already did. The ESPN path also crashed on a
    no-game day; fixed.
- **Against expectation:** yes, in two ways. (1) 357 of 1,370 rows (26%) have no `features_wide`
  row, not a few percent: the rotation rule counts a bench player who played 3 of 10, and players
  averaging 25+ minutes still played in 82% of games. (2) The exact-match expectation held only
  on the as-of day. Later games carry the league-wide and opponent figures, which are frozen, so
  the exact set is narrower. Around the trade deadline (2025-02-08), 34 of 404 players had rows on
  their old team, and 143 of 1,019 played player-games had no row.
- **Leak test:** the plan's test (past-date rows equal `features_wide` on every ahead feature) is
  met for the first game on the day: 205 rows equal on all 836. For later games it cannot hold by
  design, because `features_wide` has the week's earlier games in its history. An independent
  review found no upcoming row that uses its own game or a later one. An altered-inputs rerun
  (every game on or after 2025-02-08 changed) gave identical upcoming and left-out files.
- **Decision:** keep. A missing row means "no information", not "will not play". A live run needs
  a data refresh first: `games.parquet` ends 2026-11-14, and the module prints a warning when the
  history is more than 2 days old.

### F2. Forecast table and the 2024-25 trial by days ahead (`nbaprops.forecast`)
- **Question:** how far does the middle estimate miss at 0 to 7 days ahead, and do the 10%-90% and
  25%-75% ranges hold?
- **Built:** the five ahead models (minutes, and the four per-36 rate models, each on its own ahead
  list) fitted on every player-game played on an Eastern day before the as-of date (172,184 rows
  for 2025-01-06; latest 2025-01-05). A stat's prediction is rate x minutes / 36. Two range
  methods side by side: `cur`, the current method (a shape per series chosen by log loss on a
  calibration season; minutes always use "similar predictions"), and `simA` / `simB`, the Monte
  Carlo. Output `forecast.parquet`, long: one row per player, game and series (minutes, pts, reb,
  ast, fg3m, pts+reb, pts+reb+ast), with whole-number quantiles at 10, 25, 50, 75 and 90. An
  as-of date after 2025-06-30 stops the run.
- **Expected (before the runs):** average miss of the middle estimate at days 4 to 7 about 1% to
  5% above days 0 to 1, for every series; pts miss near 4.4 and minutes near 4.5; share inside
  10%-90% close to 80% and inside 25%-75% close to 50% at every days ahead; the simB points range a
  little narrow (about 78%); `cur` and `simB` middles within 0.1 for single stats.
- **Observed:** pooled over both dates, played rows only (381, 192, 355, 214 and 747 rows at days
  0, 1, 2, 3 and 4-7). Average miss of the middle estimate, `cur` unless named:

  | Series | day 0 | day 1 | day 2 | day 3 | days 4-7 |
  |---|---|---|---|---|---|
  | pts | 4.59 | 4.58 | 4.35 | 4.69 | 4.78 |
  | pts, simB | 4.51 | 4.57 | 4.38 | 4.67 | 4.79 |
  | reb | 1.99 | 2.03 | 1.77 | 2.02 | 1.90 |
  | ast | 1.25 | 1.45 | 1.24 | 1.30 | 1.31 |
  | fg3m | 0.83 | 0.86 | 0.78 | 0.89 | 0.89 |
  | pts+reb+ast | 6.13 | 5.88 | 5.59 | 5.78 | 6.23 |
  | pts+reb+ast, simB | 6.07 | 5.85 | 5.60 | 5.82 | 6.24 |
  | minutes (stale, see below) | 4.89 | 4.78 | 4.61 | 4.75 | 4.97 |

  Inside 10%-90%, pts `cur`: 0.86, 0.87, 0.86, 0.84, 0.84; pts simB: 0.85, 0.85, 0.85, 0.84, 0.80.
  Inside 25%-75%, pts `cur`: 0.59, 0.58, 0.63, 0.61, 0.56. Minutes `cur` inside 10%-90%: 0.84,
  0.81, 0.86, 0.82, 0.80 (stale).
  - The minutes row is stale. It was made while minutes' range shape was chosen by log loss;
    minutes now always use "similar predictions", and the trial has not been rerun.
  - Reference, the ahead model on 2024-25 (walk-forward, E10): minutes 4.743, pts 4.498, reb
    1.872, ast 1.307, fg3m 0.884. That measure is the decimal prediction against every box-score
    row, not the whole-number middle against rotation players who played, so compare with care.
- **Against expectation:** (1) The fall with days ahead is small and not steady. Pts and
  pts+reb+ast are about 4% worse at days 4-7 than at days 0-1, and minutes about 3%. Reb, ast and
  fg3m show no fall, and day 2 is best for every series. With 190 to 750 rows per bucket the noise
  is as large as the trend. (2) The ranges are wider than 80% and 50%. Inside 10%-90%: 0.84 to 0.87
  for pts, 0.87 to 0.90 for reb, 0.89 to 0.94 for ast, 0.93 to 0.95 for fg3m. Inside 25%-75%: 0.56
  to 0.63 for pts, 0.57 to 0.66 for reb, 0.67 to 0.81 for ast and fg3m. Part of that is range ends
  counted as inside for whole numbers (assists, threes); part is that the ranges were fitted on
  2021-24 models with less history. The simB points range was not narrow here (0.80 to 0.85). (3)
  `cur` and simB agree to about 0.1 for single stats, as expected. (4) Day 0 is no better than
  days 1 to 3, though nothing happened in between: the tip-off day is also the first game of every
  team, so the buckets differ in which players play.
- **Caveats:** the ahead lists were pruned on 2024-25, so these misses may be a touch flattering
  (forecast docstring). The minutes row is stale (above).
- **Decision:** keep the forecast as built. No change to the ranges on this evidence. The
  trial is to be rerun for the minutes row before any minutes figure is published.

### F3. Likelihoods for markets and the calibration check (`nbaprops.likelihoods`)
- **Question:** when the model says 30%, does it happen about 30% of the time?
- **Built:** the chance of clearing a mark is the share of 2,000 simulation draws (version B) that
  clears it. Draws are reduced chunk by chunk and never stored. "Over" means the total is strictly
  above the mark (24.5 needs 25 or more; the whole mark 25 needs 26 or more); "at least" means the
  total is the mark or more. Series: minutes, pts, reb, ast, fg3m, or any sum of them. Ladders
  (at least k): pts 10 to 40 by 5; reb 4 to 14; ast 4 to 12; fg3m 1 to 6; pts+reb 15 to 45 by 5;
  pts+reb+ast 20 to 50 by 5; double-double and triple-double (10+ in two, or all three, of pts,
  reb, ast; steals and blocks are not simulated). Monte Carlo noise is up to 1.1 points per chance
  at 2,000 draws.
- **Check:** the ahead model's 2024-25 validation fold (28,265 player-games, 1,384,985 stated
  chances), with the simulation's parameters fitted on the walk fold only. The tables and the
  chart come from `eda/likelihood_check.py`, which reads the saved check file.
- **Expected (written before the run):** overall close to the diagonal: each bin within about 3
  points of the stated mean, and a Brier skill of 20% to 50% over the base rate. Where it breaks:
  bench players (under 15 predicted minutes) and high points marks (30+, 35+, 40+). There, stated
  0-5% happens a bit more often and stated 90%+ a bit less, by a few points. Double-doubles: the
  rare end probably happens more often than stated.
- **Observed:** pts and reb are within 3 points of stated in all 12 fixed bins (largest gaps 2.9
  and 0.7 points). Ast reaches -2.6 and fg3m -2.5 (stated a bit high in the middle). Combined
  totals reach +2.2 (stated a bit low from 50% up). Brier skill over the walk fold's base rate: ast
  0.352, combined 0.392, events 0.280, fg3m 0.255, pts 0.360, reb 0.315; double-double 0.289,
  triple-double 0.143. Skill falls with the mark: pts 10+ 0.381, 40+ -0.007.
- **Against expectation:** (1) Bench players are not miscalibrated: every bin is within 2 points
  except one of 18 chances. (2) High points marks are over-stated in the upper tail, not too
  confident at the bottom. For 28+ minute players, stated 10-20% happens 10.3%, stated 20-30%
  happens 20.3%, and stated 30-40% happens 31.1%. The simulated points range is a little wide at
  the top, not narrow. (3) Extremes: stated 90%+ points is 94.9% observed against 94.5% stated (28+
  minutes). Fg3m 90-95% is over-stated by about 2 points (0.906 observed, 0.924 stated, 2,475
  chances). For 30+, 35+ and 40+ at 28+ minutes, the 5-10% bin happens 4.6% against 7.3% stated
  (3,951 chances). (4) Events: the rare end is fine (0-5%: 0.7% observed, 0.6% stated), but the
  30-80% range is under-stated by 2 to 7 points (only 207 and 173 chances in the 60-80% bins).
- **Decision:** no change to `simulate.py`. The narrow-range concern does not distort the
  likelihoods enough to act on. If a fix is wanted later, the smallest candidates are a spread
  change for ast and fg3m and one for the 28+ points tier; neither is made. Caveats: the lists were
  pruned on 2024-25; the base rate ignores player differences; the chances for one player-game are
  not independent of each other.

### F4. Scenarios: starts, sits and a named teammate out (`nbaprops.scenarios`)
- **Question:** does "if he starts" or "if he sits" match what happened when players did start or
  sit? Does a named teammate's absence move a teammate's points, and by how much?
- **Built:** a scenario sets the minutes input of the same simulation. "Starts" uses his own
  starts over the last 365 days (up to 20 games, at least 5 needed; the draws are capped at 48
  minutes); with fewer, a relation fitted by role between predicted and actual minutes. "Sits"
  uses the relation only (chosen on the 2024-25 rows; see Decision). For role scenarios the minutes-to-rate
  link is centred on the scenario's own mean minutes, so a role change is not read as a
  within-game surprise. Teammate out: the ahead lists plus the teammates-out group (58 features),
  restricted to the tip-off kept list; the availability group and the game market are not given,
  so the scenario carries no total of who is missing. Output: plain, a model base with nobody out,
  and the scenario with the named teammate out.
- **Expected (written before any run):** starts: plain under-forecasts minutes by several minutes
  (minutes miss about 7 to 9); the scenario cuts the minutes miss by a third or more (to about 5 to
  6); points miss down 15% to 25%; inside 10%-90% about 80% for minutes and points. Sits: the
  mirror image. Teammate out: average points effect a point or less, larger when the top scorer is
  out and for the three most affected teammates.
- **Observed (2024-25 validation; plain = ahead model with simB; miss = average |actual - middle|;
  in = share inside 10%-90%):**
  - Starts, 1,891 player-games (1,268 with own history under the new default, the rest from the
    relation). Minutes miss: plain 7.550, scenario 5.647 (new default; 5.706 under the old one),
    so down 25%. Minutes inside 10%-90%: 0.665 plain, 0.806 scenario. Points miss: plain 5.500,
    scenario 4.996 (new default), down 9%. Pts+reb+ast miss: plain 7.675, scenario 6.619 (old
    default).
  - Sits, 1,479 player-games. Minutes miss: plain 5.057, new default 5.261, relation only 4.737.
    Points miss: plain 4.259, new default 4.356, relation only 4.196. Minutes inside 10%-90%: 0.815
    plain, 0.837 new default.
  - Rule comparison, starts | sits. Minutes miss: new default 5.647 | 5.261; old default (any age,
    no cap) 5.706 | 5.412; relation only 5.697 | 4.737; plain 7.550 | 5.057. Points miss: new
    default 4.996 | 4.356; old default 4.926 | 4.398; relation only 5.032 | 4.196; plain 5.500 |
    4.259.
  - Link (old default): scenario versus predicted, points miss 4.926 against 4.946 for starts and
    4.398 against 4.436 for sits; inside 10%-90% 0.813 against 0.843 for starts, 0.826 against
    0.796 for sits. Neither dominates; the scenario link is kept.
  - Teammate out, 1,497 team-games with a regular starter out (15,812 teammate player-games;
    models fitted through 2024). Predicted change in points (scenario minus base, mean of draws):
    0.92 on average (minutes +1.65); 1.36 when the absent player was the team's top scorer by
    attempts, 0.77 otherwise; 1.55 for the three most affected teammates, 0.67 for the rest. Realised
    (actual minus plain model mean): +0.53 on these rows, against -0.64 on 12,453 control rows
    (team-games with no regular starter out), a net +1.17. Top scorer out net +1.86; not top scorer
    net +0.92; first game out net +1.54; later games net +0.90. Sorted into fifths of predicted
    change (0.15, 0.52, 0.80, 1.17, 1.99), the realised gap is 0.70, 1.10, 1.42, 1.51, 2.54. Row-level
    correlation 0.109. Accuracy on these rows (plain | base | scenario): points miss 4.629 | 4.844 |
    4.634; minutes miss 5.036 | 5.733 | 5.104.
  - Check of the pair features: rebuilt here from the history cut at the as-of day, they equal
    `features_wide` exactly (max absolute difference 0.0, 2,865 rows, three teams). Unnamed rows
    get the plain run's own draws, so they match the plain forecast exactly (tested).
- **Against expectation:** (1) Starts: the minutes miss fell 25% (to 5.647): inside the 5 to 6 level
  expected, but short of the third expected. Inside 10%-90% reached 0.81. Points fell only 9% to
  10%, not 15% to 25%. Points
  stay about 1.5 below results on starts (bias +1.5; part is mean against median). (2) Sits: the
  scenario made the minutes and points misses worse, although its bias was fixed (minutes bias
  -2.35 to +0.56). The bench games of a usual starter are a poor guide; relation only is the one
  rule better than plain on both. (3) Teammate out: the average effect (0.92) is about a point, as
  expected, and the realised net gap (+1.17) is a little above it. But the scenario does not beat
  the plain forecast row by row (points miss 4.634 against 4.629). The effect is a shift of the
  middle that is about right on average, not a better row-level prediction. The "nobody out" base
  is itself worse than plain (4.844), because the model is trained on rows where someone is
  usually out, so the shift is read against that base.
- **Decision:** starts uses his own history (last 365 days, 48-minute cap); sits uses the relation
  only. Both rules were chosen on the 2024-25 validation rows themselves, so the comparison is
  in-sample for the choice. The weekly sheet shows starts and sits (F6) but not the teammate-out
  scenario, which stays a command-line option until Steve decides how to publish it. Quote the
  teammate effect as the change against the base ("vs everyone playing") on average, and the
  change against plain for a published forecast.

### F5. Reasons for the forecast (`nbaprops.reasons --forecast-rows`, plan step 6)
- **Question:** can each forecast row carry its group contributions and top features, and how close
  is the explained prediction to the forecast?
- **Built:** the one-step boosted models (Poisson loss; the stat predicted in one fit, minutes among its
  inputs, on the union of the ahead lists; the one-step stat models are not tuned, since the ahead
  tuning has no one-step entries), fitted on games before the as-of day. Each forecast row is split against that player's previous 20 games in that set
  (interventional, or path-dependent where features are blank). Output: `forecast_reasons_groups`
  and `forecast_reasons_features` in the shape of the season tables, plus the forecast's mean and
  middle, and the gap between them. The minutes model follows the tuned settings if a tuned file is
  loaded. What is explained is not the forecast's number: the forecast is minutes x rate, the
  explained model is one step. The contributions add up to the explained prediction minus its
  baseline.
- **Expected (written before the run; 2025-01-06, ahead lists):** explained prediction close to the
  forecast mean: average signed gap within 0.2 points for pts, 0.1 for reb and ast, 0.05 for fg3m,
  0.5 for minutes. Average absolute gap about 5% to 10% of the forecast mean for pts, reb and ast,
  and 10% to 20% for fg3m. Nearly every row has a player baseline.
- **Observed (1,370 player-games):** average signed gap (explained minus forecast mean): pts +0.054,
  reb +0.022, ast -0.014, fg3m 0.000; average absolute gap: pts 0.394 (3.9% of the forecast mean),
  reb 0.174 (4.5%), ast 0.115 (4.7%), fg3m 0.069 (5.6%), minutes 0.000 (the same fit as the forecast
  minutes model, since no tuned file is loaded). Average absolute distance from the whole-number
  middle: minutes 0.75, pts 0.87, reb 0.40, ast 0.34, fg3m 0.30. Points rows: 59.4% interventional,
  40.6% path-dependent. Average absolute contribution to points, by group: form 0.870, role 0.244,
  opponent 0.227, game flow 0.136, rates 0.104, context 0.104, on floor 0.084, team 0.081, shots
  0.011. Worked example, Stephen Curry, points, Golden State against Miami, 2025-01-07 (local):
  explained 23.65, forecast mean 23.00, middle 22, baseline 23.45; game flow +0.72 (his team's
  garbage-time minutes), form -0.37, opponent -0.16, rates -0.14, role +0.08, context +0.05.
- **Against expectation:** yes, in the good direction. The gaps are smaller than guessed (3.9% to
  5.6% against 5% to 20%). The minutes gap is exactly zero, not the 0.5 guessed, because the two
  minutes models are the same fit when no tuned file exists. The path-dependent share (40.6% for
  points) is as high as in the season table (40.8%), not higher. The gap to the whole-number middle
  (0.3 to 0.9) is mostly rounding and the skew of the ranges, not a model difference.
- **Decision:** keep. Read each reason as "why the explained model moves". The weekly sheet prints
  the explained and baseline values so a reason such as "+0.39 pts" has a number to add to. If
  tuned settings are used, the minutes gap will no longer be zero, and the gap table printed on each
  run will show by how much.

### F6. The weekly sheet and its flags (`nbaprops.weeksheet`, plan step 7)
- **Question:** can one table per week carry the ranges, chances, reasons, scenarios and flags the
  week-ahead format needs?
- **Built:** one command runs F1 to F5 in process and writes `weeksheet.parquet` (one row per
  player and scheduled game), `weeksheet.html` (a self-contained page: sort, filter, show or hide
  column groups, and definitions of every column and flag) and `weeksheet_info.json`. Columns:
  player, team, opponent, home or away, game date, tip-off (Eastern), days ahead; for minutes, pts,
  reb, ast, fg3m, pts+reb and pts+reb+ast, the simB middle and 10%, 25%, 75%, 90% points beside the
  current method's; chances of 20+ and 30+ points, 10+ rebounds, 10+ assists, 3+ threes, a
  double-double and a triple-double; the three largest reasons for minutes, pts, reb, ast and fg3m;
  the two scenarios for rows whose role is in question; and the flags.
  - Flag (a), starter out, on the teammates of an absent regular: he started at least 7 of his
    team's last 10 games before the absence, missed the team's most recent 1 to 3 games in a row,
    and his latest game was for this team (a traded player is not out). A guess from history: the
    flag does not know tonight's inactive list. His own row carries `own_out` and `missed_last`
    instead (his forecast reads as "if he plays").
  - Flag (b), role change, on his own last 5 games against the 15 before them (at least 8 of the
    15): the share of games started differs by 0.4 or more, or his average minutes differ by 8.0 or
    more (raised from 5.0 after the first trial). Shown with direction and figures.
  - Flag (c), rest disadvantage: his team has fewer rest days than the opponent (rest days are days
    since the previous game, played or scheduled). A rest count of 1 is a back-to-back and is named.
  - Role in question: start share over his last 10 games played between 0.2 and 0.8 (at least 5
    games), or the role-change flag through its start-share arm. A start share of exactly 0 or 1
    is left out. Those rows get "if he starts" and "if he sits" (F4).
  - Fits: the five ahead models are fitted once (F2). Two refits could not be avoided: the one-step
    reasons models (F5) and the simulation parameters, which take seconds.
- **Expected (written before the first real run; 2025-01-06, 7 days):** about 1,370 rows; the
  starter-out flag on 10% to 25% of rows; role change on 3% to 10%; rest disadvantage on 15% to 30%
  (a back-to-back is one game in six); role in question on 15% to 30%. Whole command about 15 to 20
  minutes.
- **Observed (trial 2025-01-06, 7 days, 2,000 draws; first trial, then after review):** 1,370 rows,
  no duplicate player-game. Run time 9 min 33 s (first), 9 min 28 s (after review). Flags, first
  trial: starter out 630 rows (46.0%; 13 teams had one), role change 374 (27.3%), rest disadvantage
  319 (23.3%; team back-to-back 17.0% of rows), role in question 479 (35.0%). After review (role
  change threshold 8.0): role change 216 (15.8%), role in question 261 (19.1%, start-share arm only,
  shares of 0 or 1 left out), own row flagged 61 (4.5%; missed 1 game 30, 2 games 14, 3 games 17).
  Rows where the "if he starts" minutes middle is below "if he sits": 30 of 479 at first, 12 of 261
  after review (all players with a start share of 0.2 to 0.9 whose own starts were shorter games).
  Review checks (2026-12-03, independent recomputation from box scores before the as-of day): all
  three flags match with 0 mismatches; the forecast columns equal the forecast table exactly; the
  chances equal the likelihoods file; the reasons text equals the reasons tables; and a rerun
  repeats byte for byte, so the sheet depends on nothing from 2025-01-06 onward except the
  schedule.
- **Against expectation:** (1) Starter out is on 46% of rows, against 10% to 25%. The flag is a team
  fact, so every rotation player on a team with a starter out gets it; 13 of 30 teams qualified that
  Monday. It separates little. (2) Role change was 27.3% at first, against 3% to 10%: the 5-minute
  arm fired on ordinary noise for rotation players (an average of 5 games moves by 2 to 3 minutes by
  chance). Raising the threshold to 8.0 gives 15.8%, still above the guess. (3) Role in question was
  35% at first, against 15% to 30%, mostly because it counted the role-change flag; 19.1% after the
  review. (4) Rest disadvantage (23.3%) is inside the guess. Run time (9.5 minutes) is below the 15
  to 20 minutes guessed. (5) The reasons for points are led by form and role, as expected, but the
  single largest reason is often a role feature ("started his previous game") rather than form.
- **Caveats:** only the 2025-01-06 trial has the full sheet; the flags are not checked against what
  happened (for example, whether the guessed-out starters missed the next game). A pandas
  fragmented-frame warning prints on every run (harmless).
- **Decision:** keep the flags as team facts, labelled as guesses from history. The thresholds
  (8.0 minutes, 0.4 share) were not tuned and are Steve's call. The plist is committed but not
  installed (README, "Scheduling"); it stops on purpose until the test-season go-ahead and a nightly
  data refresh exist.

### F7. Test seasons, scored once (plan step 1)
- **Question:** how do the tip-off and ahead models score on every season after 2024-25, and does
  the simulation's combined range beat the current method on those seasons?
- **Plan (workplan step 1):** ask Steve first, and only after step 0 has finished. Then, once: both
  models; minutes x rate on the kept lists, with tuned settings where they exist; fitted through
  2024-25 and scored on every later season in the table; the simulation's combined ranges beside
  the current method. Report the average miss, the range coverage, and the closing-line comparison
  for the tip-off model. This replaces the old 1.3% figure, which was produced before the leak fixes.
  After this run the settings and lists are frozen for anything published.
- **Built (code only, not run):** `statmodel --ahead --tuned` and `simulate --test-seasons` (with
  `--ahead` for the ahead model). Both are off by default; the tip-off paths are unchanged.
- **Expected (written 2026-12-04, before the run; Steve gave the go-ahead that day):** test
  seasons are 2025-26 (whole) and 2026-27 through 2026-12-03 (the table was refreshed on
  2026-12-04). Average miss within about 2% of the 2024-25 validation figures for both models
  (tip-off about 4.33 minutes, 4.38 points, 1.83 rebounds, 1.29 assists, 0.87 threes; ahead 4.73,
  4.49, 1.87, 1.31, 0.88), a little worse rather than better, and worse again by a few percent
  on the 2026-27 part (early season, new rosters, about 7,000 rows). Tip-off model against the
  closing line: behind by more than the old 1.3% on points, about 2% to 4%, and 1% to 3% behind
  on rebounds, assists and threes. Share of results inside the 10%-90% range: 78% to 82%.
  Simulation B's combined totals within 1% to 2% of the current method on average miss, range
  share within 3 points of 80%. Known limits before the run: game total and spread are blank for
  games after 2026-11-13 (no game lines captured since), which touches the tip-off model only;
  the simulation's parameters come from the fixed-setting walk-forward files, while the test
  predictions use tuned settings.
- **Observed (run once, 2026-12-04; 35,798 test player-games, seasons 2025-26 and 2026-27
  through 2026-12-03; tuned settings, kept lists, fitted through 2024-25):**
  - Average miss, every player-game played, tip-off then ahead: minutes 4.312 / 4.707, points
    4.334 / 4.445, rebounds 1.807 / 1.841, assists 1.289 / 1.312, threes 0.869 / 0.880, pts+reb
    5.184 / 5.353, pts+reb+ast 5.619 / 5.829. (A player's 10-game average: 5.290, 4.692, 1.939,
    1.366, 0.901, 5.685, 6.223.)
  - Share of results inside the 10%-90% range, current method, tip-off: points 0.815, rebounds
    0.814, assists 0.799, threes 0.802, pts+reb 0.815, pts+reb+ast 0.815. Ahead: 0.817, 0.814,
    0.800, 0.802, 0.815, 0.817.
  - Against the closing line, on player-games that had one (20,071 to 23,104 by market; model's
    half-point estimate; positive = model misses by more). Tip-off: points +1.10% (4.897 against
    4.843), rebounds +0.75%, assists +1.06%, threes -0.18%, pts+reb +1.25%, pts+reb+ast +1.32%.
    Ahead: points +2.78%, rebounds +1.86%, assists +1.92%, threes +0.37%, pts+reb +3.34%,
    pts+reb+ast +3.89%.
  - Simulation B beside the current method (tip-off; average miss, share inside 10%-90%):
    pts+reb 5.146, 0.801 against 5.157, 0.817; pts+reb+ast 5.579, 0.809 against 5.596, 0.818.
    Ahead: pts+reb 5.313, 0.802 against 5.332, 0.818; pts+reb+ast 5.789, 0.808 against 5.814,
    0.820. Treating the stats as independent gives 0.740 for pts+reb+ast (too narrow), as on
    validation. Version A is level with B on miss and about 1 point narrower.
  - By season, tip-off pts+reb+ast miss (B): 5.600 in 2025-26, 5.495 in the 2026-27 part.
- **Against expectation:** the miss is not worse than on validation; it is the same or slightly
  better (points 4.334 against 4.379, minutes 4.312 against 4.330, assists level). The 2026-27
  part is better than 2025-26, not worse. The tip-off model is 1.1% behind the closing line on
  points, not the 2% to 4% expected: the old 1.3% figure, made with leaks in the code, was not
  flattering after all. On threes the tip-off model is level with the line or just ahead. The
  ranges are a little wide for points and rebounds (0.815 where 0.80 is meant); simulation B's
  are closer to 0.80 on the combined totals.
- **Decision:** these are the figures to quote: tip-off 1.1% behind the closing line on points
  and within 1.4% on every market; ahead 2.8% behind on points and within 3.9%. The settings
  and kept lists are frozen from here for anything published. A change to either means the
  test seasons have been used to choose it; say so if it ever happens. Limits of this run: game
  total and spread blank after 2026-11-13 (tip-off only); simulation parameters from the
  fixed-setting walk-forward files. Outputs: `statmodel_predictions[_ahead].parquet`,
  `simulated_test[_ahead].parquet` in `data/tidy_long`.

---

### F8. Injury list, redone teammates and the bump share (2026-12-05)

- **What.** `nbaprops.injuries` stores ESPN's injury list; `nbaprops.absent` marks the listed-out
  players as not playing and reruns their teammates through the teammate-out scenario; the
  reader page mockup adds `EFFECT_SHARE` x (scenario with the player out minus scenario with
  nobody out) to a teammate's published range. `eda/absence_share.py` tunes that share.
- **Expected (before the tuning run).** The share measured net of the full-strength offset
  would be 1.0 to 1.3, not 0.6; mean miss would hardly move with any share.
- **Observed.** 57,959 teammate rows in 2020-21 to 2023-24, each season predicted by a model
  fitted on earlier seasons. On full-strength team-games the plain forecast runs high: actual
  minus forecast is -0.51 to -0.78 points and -0.94 to -1.13 minutes by season. Net of that,
  the share for points is 1.24 (ratio of means) or 1.18 (least squares), steady by season
  (1.07 to 1.28), larger when the top scorer is out (1.34) and in his first game out (1.47).
  Against the forecast as published, with nobody lowered, it is 0.54 (ratio) or 0.73 (least
  squares); minutes 0.58 or 0.67. On 2024-25 a share of 0.6 takes the points bias on these
  rows from +0.54 to -0.02 and minutes from +0.76 to -0.23. Mean miss changes by under 1.5%.
  The weekly sheet's absence flag was also widened from 3 to 20 missed team games: regular
  starters who have missed 1, 2 to 3, 4 to 5, 6 to 8, 9 to 12 and 13 to 20 team games played
  the next one 52%, 27%, 19%, 11%, 6% and 4% of the time (9,551 cases, 2021-22 to 2024-25).
- **Decision.** Keep 0.6 for the page as built. Revisit if full-strength teams are lowered
  as well (then about 1.1 to 1.2), or if the share is made to depend on the kind of absence.
- **Two-part correction (same day, `eda/absence_adjust.py`, replaces the 0.6).** Fitted on
  every player-game of 2020-21 to 2023-24: actual minus forecast = c + k x effect, where the
  effect is 0 on a team with nobody out. Counting every absence, known ahead or not: points
  c -0.75, k 0.85; minutes -1.04, 0.67; on 2024-25 the error is 1.3% lower for points and 3.8%
  for minutes. But a forecast made ahead cannot know same-day scratches, so the version used
  counts only players who missed the previous game too: points c -0.354, k 0.654; minutes
  -0.450, 0.504; rebounds -0.063, 0.495; assists -0.062, 0.627; threes -0.038, 0.521
  (`nbaprops.absent.ADJUST`). On 2024-25 it takes the points bias on full-strength teams from
  -0.28 to +0.07 and with someone out from +0.24 to +0.02, and lowers the error by 0.3%
  (points) and 0.8% (minutes). Expected a proportional form to do as well as a flat one; the
  flat one is better. The shifts are mostly under half a point, so whole-number ranges on the
  reader page rarely move. Refit on the injury list itself once it has a season of history.

### F9. The returning-player rule, measured (2026-12-23, `eda/returning_player_rule.py`; measure only)

- **What.** `upcoming.rotation_table` gives a player a forecast row only if his latest game was for
  the team and he played 3 of its last 10 games (`ROTATION_GAMES`, `ROTATION_WINDOW`; rule A). A
  regular back from an absence gets none for his first games (plan: `docs/plan_autopilot.md`,
  item 2). Four rules on 2024-25 regular season only (season 2025, type 2; 2,462 team-games,
  26,331 played player-games), each read with games before the tip only: **B** = A or (latest game
  for this team and he played the team's last game); **C** = A or (latest game for this team and
  he played 1 of the last 3); **D** = A or (latest game for this team, 10+ starts for it this
  season, appeared in its last 20 games, and not listed Out or Doubtful on the NBA report known the
  day before); **Dn** = D without the injury test. The day-before cut for D is the latest report
  printed by 11:59 PM ET on the day before the game's Eastern date (`sameday.report_cut("eve")`,
  the cut of Part Q), from the report view `data/sameday/tidy_view` (it holds the late-evening
  files that the original archive in `data/tidy_long` lacks). A team with no usable report at that
  cut (none carrying the game, or not yet submitted: 449 of 2,462 team-games) has nobody ruled out.
  Forecast quality is the frozen ahead model's walk-forward predictions
  (`walkforward_ahead_tuned.parquet`, validation fold), no refit; ranges are `simulate` version A
  (fitted on the walk fold, 2,000 draws), as `gamesim` draws them. Intervals: bootstrap over game
  days, seed 42, 1,000 draws, 95%. Output: `data/returning_rule/` (`rule_counts.csv`,
  `rule_adds.csv`, `scores.csv`, `rows.parquet`, `summary.md`), figure
  `eda/figures/returning_rule_minutes_miss.html`.
- **Expected (written in the script's docstring before the run).** Rule A misses more than the
  plan's 3% (a sizing count said 8.6%); rows the candidates add miss minutes by more than ordinary
  rows (about 5.5 to 6.5 against about 4.7); their minutes forecasts run high; their ranges cover
  under 80% inside 10-90; first-game-back rows are the worst group.
- **Observed.** Rule counts (played = appeared in the game; "sat" = a row for a player who did not
  play):

  | rule | rows given | played | sat | played player-games still missed |
  |---|---|---|---|---|
  | A (now) | 33,004 | 24,102 | 8,902 (27.0%) | 2,229 (8.5%) |
  | B | 34,467 | 25,031 | 9,436 (27.4%) | 1,300 (4.9%) |
  | C | 35,502 | 25,333 | 10,169 (28.6%) | 998 (3.8%) |
  | D | 33,334 | 24,250 | 9,084 (27.3%) | 2,081 (7.9%) |
  | Dn | 33,831 | 24,251 | 9,580 (28.3%) | 2,080 (7.9%) |

  The 2,229 misses are 980 who did not play the team's previous game, 929 who did, and 320 whose
  latest game was for another team or whose first for this one (no candidate fixes those). The
  sizing count's 2,258 included All-Star sides as teams; `wide.prepare` drops them. Rows added
  beyond A (played / sat): B 1,463 (929 / 534), all of them players who played the previous game,
  by construction; C 2,498 (1,231 / 1,267), of which first-game-back 1,035 (302 / 733) and others
  1,463 (929 / 534); D 330 (148 / 182), first-game-back 242 (69 / 173) and others 88 (79 / 9); Dn
  827 (149 / 678), first-game-back 730 (70 / 660). D and Dn add the same players who played (148
  against 149); the injury test removes 497 rows, 496 of them players who sat. 8 played rows
  with 10+ starts for the team and not listed out lie outside the 20-game window, so a wider D
  would add 8 more.

  Mean miss in minutes and points (prediction minus outcome in brackets; inside 10-90 in
  per cent). A covers: 4.72 min (+0.05), 4.60 pts (-0.04); 81.4 and 78.5. A misses (2,229): 4.90
  (-0.12) and 3.40 (-0.05); 80.0 and 76.4; mean actual minutes 13.8 against 23.4 for A's rows,
  mean points 5.8 against 11.1. Against A's rows the minutes miss is +0.18 (-0.05 to +0.44) and
  the points miss -1.20 (-1.36 to -1.05); the points gap is mostly that these are lower-scoring
  players. The three parts of A's misses do not overlap: "first game back" is a player whose
  latest game was for this team and who did not play its previous game; a player whose latest
  game was for another team is his own group. Groups, minutes miss (bias, inside): first game
  back, A misses (980) 4.79 (-0.49, 80.0), +0.07 (-0.30 to +0.49) against A's rows; played
  previous game (929) = B adds 4.81 (+0.22, 81.1), +0.09 (-0.22 to +0.51); C adds (1,231) 4.83
  (+0.02, 80.7); C adds first-game-back (302) 4.89 (-0.59, 79.5), +0.17 (-0.53 to +1.02); not his
  latest team (320) 5.50 (+0.04, 76.9), +0.78 (+0.31 to +1.16), the only group clearly worse on
  minutes; first game back, all 3,693 rows including those A covers, 4.97 (-0.26, 80.9), +0.25
  (+0.07 to +0.48). D adds (148) 4.12 (+0.95, 88.5), -0.59 (-1.07 to -0.11); these are real
  starters (mean actual 23.1 minutes, forecast 24.1), so a small group the model covers well.
  Points inside 10-90: A misses 76.4, first game back 74.7 (-3.9 points of coverage against A's
  rows, -6.6 to -0.9), not his latest team 75.6, B adds 78.6, C adds 78.0, D adds 86.5 (n 148).
  Rebounds, assists and threes: misses smaller than A's rows in every group
  (these players take fewer), signed error within 0.1 except D's adds (+0.29 rebounds).
  Ranges for the added rows are not too narrow on minutes (80% to 81% inside) and slightly narrow
  on points (76% to 79%, as for A's own rows at 78.5%).

  Against the expectation: the added rows do **not** miss minutes by more than ordinary rows (4.8
  against 4.7, difference inside noise); minutes forecasts for first-game-back rows run **low**
  (-0.49 to -0.59), not high; ranges cover about 80% on minutes, not under; first game back is the
  worst group on points coverage (74.7%) but level with A's rows on minutes miss; the worst group
  on minutes is the players new to the team, whom no candidate adds. The rate of
  appearing matters more: a row added by C is a player who sat in 51% of cases (first-game-back
  additions 71%), by D 55%, by Dn 82%.
- **Decision (Steve, 2026-12-23): rule B in `upcoming`; D not days ahead.** He first chose B plus
  D, then asked whether D forecasts players nobody has said will play. It does: beyond A and B it
  adds 242 rows of which 173 sat (71%). So `upcoming.rotation_table` now gives a row to a player
  whose latest game was for this team and who played 3 of its last 10 games or played its last
  game, and nothing else. Run day by day on 2024-25 the changed function gives 34,490 rows:
  25,031 played, 9,459 sat (27.4%), and 1,300 played player-games without a row (4.9%, from
  8.5%); it agrees with this entry's B flags on every played row (the 23 extra sat rows are the
  day cut against the tip cut). A regular's first game back still has no row days ahead.
- **A positive test for D, game day only (2026-12-23, `eda/returning_player_report_test.py`;
  measure only).** The 730 returning regulars not covered by A or B (10+ starts this season, in
  the team's last 20 games; 70 played, 660 sat), by their state on the NBA report at three cuts.
  Expected (written first): under "cleared" (Probable, Available, or not on a submitted report)
  the share that sat falls from 71% to 30% to 50%, and most of the 69 are kept at six hours and
  the last report. Observed, rows / played / sat (share sat) / played with no row:

  | Cut | weak: not Out or Doubtful | cleared | cleared or Questionable |
  |---|---|---|---|
  | evening before | 242 / 69 / 173 (71%) / 1 | 43 / 25 / 18 (42%) / 45 | 96 / 55 / 41 (43%) / 15 |
  | 6 hours before tip | 184 / 69 / 115 (62%) / 1 | 57 / 35 / 22 (39%) / 35 | 107 / 64 / 43 (40%) / 6 |
  | last report | 98 / 70 / 28 (29%) / 0 | 93 / 66 / 27 (29%) / 4 | 98 / 70 / 28 (29%) / 0 |

  The share that sat is as expected under "cleared", but it keeps only 25 and 35 of the 70 at
  the first two cuts, not most: the returning regular is usually listed Questionable the evening
  before and at six hours (53 and 50 rows, 57% and 58% play), and adding Questionable keeps 55
  and 64 at the same share that sat. Most of the weak test's sat rows are teams with no report
  yet (146 rows at the evening cut, 90% sat) and players not on a submitted report (39 to 52
  rows, about half sit: healthy and not used). At the last report the three tests are the same
  (Available: 38 of 39 play). The ahead model's minutes miss on the rows that played is 4.2 to
  4.5 under every test (4.72 for ordinary rows; groups of 25 to 70). 8 more first games back
  were by players out for more than the team's last 20 games, outside the group. 
- **Built for the game-day forecast (Steve, 2026-12-23): "cleared or Questionable".**
  `upcoming.rotation_table` marks the returning regular (`returning`: latest game for this team,
  10+ starts for it this season, not in the rotation); `upcoming.build(with_returning=True)`
  gives him a flagged row, and only `gamedaylive prepare` asks for it. Each forecast keeps a
  flagged row only when the report of that moment clears him (`gamedaylive.cleared_returning`:
  his team has submitted and he is not listed Out or Doubtful) and drops the others before any
  feature is built; the output column `returning` marks the rows kept. The ahead forecast and
  the weekly sheet are unchanged. Dry run on the laptop for 2026-12-03 with the saved fits
  (inputs only, nothing scored): two returning regulars that day (Evan Mobley, Caleb Wilson);
  their flagged rows change no cell of the other 80 rows' 841 pre-game features; both were
  listed Out at 13:00 and 19:30 UTC, so no row was added and the forecast had the same 80
  rows. With the report altered so that Mobley reads Questionable (a made-up input, to run the
  path): 81 rows, his row 26 minutes (18 to 33) and 12.7 points, shown on the page built from
  it; every other row's point forecast is unchanged to the last digit, while ranges move by 1
  (one cell by 2) and chances by up to 0.03, which is the simulation's draw order shifting when
  the row count changes. **Read with care:** his teammates' forecasts do not come down when he
  returns (Cleveland's minutes add up to 282 with him against 257 without); the appearance
  model gives him no chance (blank); about 40% of such rows will be players who sit (29% at the
  last report); the measurement counted the six-hour report where the live job reads whatever
  report is latest. Not run on the Mini.
- **The numbers the choice was made on.** B recovers 929
  played player-games (misses 8.5% to 4.9%) at 534 extra rows of players who sat (63% appear), no
  first-game-back row; C recovers 1,231 (to 3.8%) at 1,267 extra sat rows, and 302 of the
  recovered are first games back at 733 sat rows; D recovers 148 at 182 sat rows and the injury
  test is what keeps it from Dn's 678. Whatever is chosen, the forecast for a returning player is
  as good as for anyone on minutes miss when he plays; what a reader needs is the chance he
  plays, which no
  forecast row carries (see `nbaprops.injhist`, Part O).
- **Read with care.** Predictions exist only for players who played, so the table scores the
  survivors; the cost of a rule's rows that sat is in the counts, not the miss. Walk-forward rows
  use features as of the game day, which equal `upcoming`'s rows only for a team's first
  scheduled game of the as-of day (`upcoming.compare_with_wide`). 2024-25 is the season the kept
  lists were chosen on; no later season was read. Adding players to the roster also changes
  `upcoming.build_rows`: the roster goes into `wide.build` as future players, so other players'
  teammate features could move; this was not measured. D's injury test is unavailable for 18% of
  team-games at that cut. The coverage CIs treat game days as the unit; groups of 148 rows are
  thin. "Inside 10-90" is `simulate.score_table`'s measure (a whole-number result lands at a
  random place in its stretch of the range), which reads 81.3% on minutes and 78.4% on points
  over all 26,331 rows. The rules here are cut at the tip; `upcoming` cuts at the as-of day,
  which gives rule A
  33,027 rows, 23 more (players who moved and whose new team tipped earlier the same evening;
  none of the 23 played for the old team).
- **What reads `upcoming.build` or `rotation_table`, and would shift if the rule changed** (from
  the code; in `src/`, `rotation_table` is called only inside `upcoming.build`):
  `weeksheet.build_sheet` (rows, flags; the absence flag's 1 to 20 missed games shares the
  20-game window) and through it `nbaprops.daily` (04:30, the public page's forecast);
  `gamedaylive prepare` (its own `upcoming.build` call, `_left` unused; the game-day fits and
  rows); `forecast.main`,
  `scenarios.main` and `absent.main` (each builds rows with `upcoming.build`; `absent`'s own
  expected rotation, `scenarios.scenario_rotation`, is separate, so a listed-out player now
  counted by `upcoming` but not by `absent` would differ), the weekly sheet's `upcoming_left_out`
  table (shrinks), `sitepage` and the question box (more rows on the page; the page's "no row"
  players), the in-game shadow run's `no_pregame` rows (`ingamelive`, `ingameforecast`,
  `ingameshadow`: a player with a daily forecast row is no longer `no_pregame`). Tests:
  `tests/test_upcoming.py` calls `rotation_table` directly and asserts who is in the rotation
  (a player with 2 of 10 is out), so it changes with the rule.
- **Run.** `uv run --group model python eda/returning_player_rule.py` (382 to 386 s, peak 0.9 GB,
  laptop; one model run, no refit; a rerun repeats to the last digit). Reviewed 2026-12-23: rule
  A recounted with `upcoming.rotation_table` itself day by day, B, C, D and the report cut
  recounted separately, every mean miss recomputed from rows; one fix (the first-game-back group
  had held the 320 players new to the team: 1,300 rows at 4.97, now 980 at 4.79).

## Part G: in-game model (2026-12-03)

The in-game track predicts the rest of a game from what has happened so far, at game
minutes 6, 12, 18, 24, 30, 36 and 42 (the checkpoints in `nbaprops.ingame`). Each model's
final total is stat so far plus rest of game, given as 19 quantiles (5% to 95%).

Shared setup for G1 to G4:
- **Pre-game prediction:** only from `data/tidy_long/walkforward_ahead.parquet`, the ahead
  model (no night-of-game inputs). Models that use it train on 2021-2024.
- **Splits:** train through 2024, validate on 2025. Seasons after 2025 are dropped in the
  read. Every checkpoint of one game stays in one split. Nothing from after a checkpoint is
  an input at that checkpoint.
- **No betting line** is an input to any model. The line appears only as the comparison.
- **Scored rows:** 2025, 192,605 rows = 27,515 player-games x 7 checkpoints.
- **Miss:** average absolute gap between the final total and the model's 50% quantile (the
  median of its range). This is the footing used to compare all four models. The
  `miss` column in `ingame_scores.parquet` uses each model's own middle (mean for the line
  and the trees, median for the network), so it is not comparable across models and is not
  quoted here.
- **Pinball:** average pinball loss over the 19 quantiles (lower is better).
- **Inside 80%:** share of finals inside the 10%-90% range. Counts use a randomised position
  inside each whole number (seed 42).
- **Expectations:** each was written in the module or script docstring before the first real
  run, and is quoted as written there.

### G1. Baselines: straight line and pre-game rule (`nbaprops.ingamemodel`, `linear` and `pregame`)
- **Question:** how well does a plain rule predict the rest of the game, before any tree or
  network? Is the D8-style straight line a fair reference?
- **Built:** two baselines, scored beside the models below. `linear` is the D8 straight line,
  fitted per checkpoint and target on non-calibration train games of 2019-2024 that have a
  usual game (the player's previous 10 games, 5 needed). A regulars-only run reproduces D8's
  points figures: 5.45, 4.64, 3.70, 2.65 against D8's 5.41, 4.60, 3.68, 2.63 (the log gives
  the four values without checkpoint labels). `pregame` is stat so far plus the pre-game
  prediction times the share of the game left, with a 48-minute game and overtime ignored.
  Nothing is fitted in the pre-game rule, only its range.
- **Pre-game prediction alone, 2025, ahead file:** average miss minutes 4.719 (against box
  minutes), points 4.533, rebounds 1.881, assists 1.318, threes 0.893.
- **Expected (`ingamemodel` docstring):** the D8-style line about 5% to 8% worse than the
  trees at 6 and 12 minutes and 1% to 3% worse at 24 and later; the pre-game rule worse than
  the line at every checkpoint after 6 minutes, since it ignores the pace of the night.
- **Observed (miss, median footing, line / pre-game rule):**
  - Points: 4.395 / 4.262 at 6; 4.005 / 3.923 at 12; 3.634 / 3.579 at 18; 3.165 / 3.161 at 24;
    2.844 / 2.832 at 30; 2.243 / 2.249 at 36; 1.357 / 1.360 at 42.
  - Minutes: 4.895 / 4.544 at 6; 2.930 / 2.946 at 36; 2.064 / 2.142 at 42.
  - Pinball, all checkpoints, line / pre-game rule: points 1.143 / 1.127; minutes 1.324 /
    1.310; rebounds 0.463 / 0.459; assists 0.309 / 0.304; threes 0.198 / 0.196.
  - Inside 80%, all checkpoints: points 0.789 (line) and 0.790 (rule).
  - The pre-game rule is better than the line at 6 to 18 minutes on every stat, and level
    from 24 on, except minutes where the line is 4% better at 24 and 2% better at 30 and 36
    (first-run figures on the mean footing).
- **Against expectation:** the rule was not worse than the line; the guess was wrong. The
  line was also further behind the trees than guessed at 6 and 12 minutes. On the first run's
  mean footing, trees beat the line on points by 4.0% at 6 minutes and 17.8% at 42.
- **Decision:** keep both as reference lines. The pre-game rule is the no-fit comparison for
  the trees and the network; the line is the D8 comparison. Neither is an input to the other
  models.

### G2. Boosted trees (`nbaprops.ingamemodel`)
- **Question:** using the pre-game prediction and what has happened so far (stat so far,
  minutes on the floor, fouls, margin, last stretch, checkpoint), how much better than the
  baselines are trees at each checkpoint, for minutes, points, rebounds, assists and threes?
- **Built:** one HistGradientBoosting model per target (poisson loss, as the repo's
  `boosted()`), all checkpoints pooled with the checkpoint as an input. Fitted on 2021-2024
  fit games; the number of trees is picked on the early-stopping games (grouped by game).
  Ranges come from residual quantiles on the calibration games, per checkpoint and per fifth
  of the predicted rest, so they never use 2025. No column named `rest_` or `final_` is an
  input. Maximum iterations were raised from 600 to 1500. Trees chosen: minutes 1482, points
  1099, rebounds 1297, assists 981, threes 609. Minutes sits just under the cap, so it may be
  slightly under-fitted. Permutation importance by feature group on 2025.
- **Expected (`ingamemodel` docstring):** points miss about 4.2 at 6 minutes, 3.7 at 12, 3.2
  at 18, 2.7 at 24, 2.1 at 30, 1.6 at 36 and 1.1 at 42; trees beat the line at every
  checkpoint, most at 6 and 12; the pre-game group leads early; floor time and margin lead
  for minutes late; fouls matter for minutes late; share inside 80% 78% to 82%.
- **Observed (miss, median footing):**
  - Points: 4.239 at 6; 3.878 at 12; 3.480 at 18; 3.067 at 24; 2.652 at 30; 2.075 at 36;
    1.199 at 42.
  - Minutes: 4.441 at 6; 4.042 at 12; 3.543 at 18; 3.087 at 24; 2.855 at 30; 2.452 at 36;
    1.202 at 42.
  - Pinball, all checkpoints: points 1.086; minutes 1.157; rebounds 0.443; assists 0.296;
    threes 0.193.
  - Inside 80%: 78.5% to 83.3% for the four stats, and 80.3% to 82.1% for minutes, across
    every checkpoint.
  - Importance (rise in miss when the group is shuffled, all checkpoints): minutes pre-game
    38.97%, floor time 38.69%, margin 8.50%; points pre-game 33.79%, floor time 8.47%.
    At 6 minutes the pre-game group leads every target (minutes 76.01%, points 59.91%). At 42
    floor time leads (minutes 79.88%, points 16.91%), then margin (minutes 39.39%, points
    9.41%). The fouls group is under 0.5% for every target and checkpoint.
- **Against expectation:** the direction held: trees beat the line at every checkpoint for
  every target. The size did not. Points misses are higher than the guess at every checkpoint
  from 12 minutes on. The gain over the line is smallest at 6 to 24 minutes and largest at 42,
  the opposite of the guess (on the first run's mean footing: 4.0%, 3.3%, 4.3%, 3.3%, 6.3%,
  7.4%, 17.8% at 6 to 42 for points). The fouls group moves nothing, so the foul-trouble
  guess is not borne out. Raising the tree cap moved the four stats' misses by 0.000 to 0.006.
- **Decision:**
  - Include as the in-game reference model, the one to write from, with its ranges.
  - Keep the fouls group under the start-wide rule. It is a candidate for pruning once the
    in-game model is pruned, which has not been run.
  - Revisit the minutes tree cap (1482 of 1500 trees).
  - Known limits: (1) on-floor and minutes come from reconstructed stints; ESPN does not log
    between-period changes, so who starts periods 2 to 4 is worked out from that period's
    plays, and rare gaps are filled from box minutes (0 to 4 period starts a season in
    2021-2025, 18 scored rows in 2025). A live use must take them from the live feed. (2) The
    pruned pre-game lists were chosen on 2025, so the pre-game inputs are slightly flattered
    on that season (the same holds for the rule). (3) Calibration games are a random 10% of
    the train games, not a later period, so the ranges allow for no drift between seasons.

### G3. Sequence network (`nbaprops.ingameseq`)
- **Question:** does reading the checkpoints of one player-game in order (a GRU over up to
  seven steps) beat the boosted trees, which see each checkpoint as a separate row?
- **Built:** Linear 96 with GELU, a unidirectional GRU of 128, a skip from the input
  embedding, Linear 128 with GELU, and one head of 5 targets x 19 quantiles. Quantiles are
  ordered by construction. Inputs are the same as the trees (`ingamemodel.FEATURES`),
  standardised with fit-row statistics and clipped at plus or minus 8. Training: 86,735 fit
  sequences, early stopping on 10,782 stop sequences (train games, never 2025). Best epoch 31
  of 37 (patience 6), 40 seconds on MPS. The calibration slice is not used. AdamW, learning
  rate 2e-3, batch 512, seed 42. A causality test passes: outputs at a step do not change when
  later steps change.
- **Expected (`ingameseq` docstring, before the first run):** trees and network within about
  1% of each other on the miss at every checkpoint and target, the network a little worse or
  level; both beat the line at every checkpoint; share inside 80% 78% to 82%, with a little
  more scatter than the trees; the path might help most at 12 to 30 minutes and for minutes;
  the trees' lead at 42 may not be matched. No claim that the network wins.
- **Observed (miss, median footing, trees / network):**
  - Points: 4.239 / 4.255 at 6; 3.878 / 3.885 at 12; 3.480 / 3.477 at 18; 3.067 / 3.066 at
    24; 2.652 / 2.650 at 30; 2.075 / 2.072 at 36; 1.199 / 1.209 at 42.
  - Minutes: 4.441 / 4.436 at 6; 2.452 / 2.427 at 36; 1.202 / 1.211 at 42.
  - Assists at 6 minutes: 1.194 / 1.214, the largest gap (network 1.7% worse).
  - Pinball, all checkpoints, trees / network: points 1.086 / 1.084; minutes 1.157 / 1.150;
    rebounds 0.443 / 0.442; assists 0.296 / 0.297; threes 0.193 / 0.191.
  - Inside 80% (randomised position): the network 0.79 to 0.86 across targets and checkpoints,
    the trees 0.77 to 0.83. The network is slightly wide on rebounds, assists and threes late.
  - The scores file's inclusive `cover80` and its `miss` are not comparable for the network
    (its median is used for counts, the trees' mean), and are not quoted.
- **Against expectation:** held. The network is level with the trees, within about 1% on both
  the median miss and the pinball loss, not worse by a clear margin; it is slightly better on
  rebounds, threes and minutes in the middle of the game. Both beat the line at every
  checkpoint. The one gap above 1.5% is assists at 6 minutes, from a single seed, and a second
  seed was not run.
- **Not tested:** whether the path helps. No model that sees only the last step was run, so
  "the network sees the path" is not shown by a saved result. A rough check of feeding each
  step alone (quoted in the review, not saved) made the network worse, which suggests it does
  use its history. The attention variant was not built.
- **Decision:** keep as a second in-game model, level with the trees and not a replacement.
  Do not claim that the path adds to the trees until the last-step ablation is run.

### G4. Scoring and splits (`eda/ingame_scores.py`, `ingamemodel.score_table`)
- **Question:** on the same rows and footing, how do the four models compare by checkpoint,
  target, blowout games and foul-trouble rows, and where do they miss?
- **Built:** rescoring from the saved predictions only, no refit. `score_table` adds
  `median_miss` and `cover80_random` to `ingame_scores.parquet`; the tables and the chart use
  those. Splits: blowout means absolute score margin of 20 or more at the checkpoint (0 rows
  at 6 minutes, 2.4% at 12, 23.5% at 42; 21,764 rows pooled). Foul trouble means personal
  fouls so far of 2 or more at 6 or 12 minutes, 3 or more at 18 or 24, 4 or more at 30 or 36
  and 5 or more at 42 (6,041 rows pooled, 1.6% to 5.2% of rows per checkpoint). Outputs:
  `data/tidy_long/ingame_split_scores.parquet` and `eda/figures/ingame_points_miss.html`
  (average miss of final points by game minute, one line per model).
- **Expected (`eda/ingame_scores.py` docstring, before the first run):** points miss falls with
  the checkpoint for every model, from about 4.3 at 6 minutes to about 1.2 at 42; network and
  trees within about 1%; pre-game rule and line 2% to 15% behind; share inside 80% of 79% to
  83%. Blowouts: minutes misses larger than other rows at 30 to 36, and final points misses
  smaller at 42 because less is left to happen. Foul trouble: few rows, minutes misses larger
  than other rows, and no expectation that the models differ from the line on those rows.
- **Observed (miss, median footing, line / pre-game rule / trees / network):**

  | Target | Checkpoint | Line | Pre-game rule | Trees | Network |
  |---|---|---|---|---|---|
  | Points | 6 | 4.395 | 4.262 | 4.239 | 4.255 |
  | Points | 18 | 3.634 | 3.579 | 3.480 | 3.477 |
  | Points | 30 | 2.844 | 2.832 | 2.652 | 2.650 |
  | Points | 42 | 1.357 | 1.360 | 1.199 | 1.209 |
  | Minutes | 6 | 4.895 | 4.544 | 4.441 | 4.436 |
  | Minutes | 18 | 4.053 | 3.970 | 3.543 | 3.530 |
  | Minutes | 30 | 3.396 | 3.385 | 2.855 | 2.833 |
  | Minutes | 42 | 2.064 | 2.142 | 1.202 | 1.211 |

  - Blowouts, minutes: the trees' miss is larger in blowout rows than in other rows at 6 to
    36 minutes (3.142 against 2.806 at 30; 2.682 against 2.387 at 36), and far smaller at 42
    (1.015 against 1.259). The line at 30 in blowouts is 4.337. The line's inside-80% in
    blowouts is 0.65 to 0.80 for minutes, and the trees and network keep 0.75 to 0.86.
  - Blowouts, points (trees, all checkpoints): 2.169 in blowouts and 3.040 in other rows.
  - Foul trouble, minutes: the network is better than the trees at 6 minutes (4.636 against
    4.776) and 12 (4.146 against 4.220), and worse at 42 (1.455 against 1.316, 496 rows).
    Foul trouble, points: the network 4.330 against the trees 4.405 at 6, and 3.994 against
    4.028 at 12.
  - Pinball and inside-80% by split are in `ingame_split_scores.parquet`.
- **Against expectation:**
  - Points misses sit close to the guess at 6 and 42 (4.239 and 1.199 for the trees against
    about 4.3 and 1.2), and the network-trees match held.
  - Wrong: blowouts did not simply raise minutes misses at 30 to 36 for the trees. Those
    rows miss more than the rest, but the trees still beat the line there by about 28% at 30
    and 36, and by 67% at 42 (1.015 against 3.091), because the starters are already out.
  - Foul trouble rows were not scored notably worse than the rest relative to the line; each
    cell rests on 437 to 1,438 rows, so the differences are noisy.
  - The earlier minutes coverage of 66% for trees at 42 was an artifact of scoring fitted
    stint minutes against whole-number box minutes, not a weakness of the ranges. On the
    quantity fitted, minutes coverage is 80% to 82%.
- **Decision:**
  - Compare models on `median_miss` and `cover80_random` only. The `miss` and `cover80`
    columns stay in the file, documented as not comparable.
  - The blowout and foul-trouble splits are for reading the results, not model inputs.
  - Do not use the line's range in blowout games; it is too narrow there.
  - Not done: a tip-off run of the in-game models (no `_tipoff` outputs exist); a last-step
    ablation of the network; a second network seed.

## Part H: possessions table and sequence model on it (2026-12-04)

Part H builds the possessions table (`nbaprops.possessions`, step 1 of
the possessions work plan, now removed) and checks it with a first look (`eda/22_possessions_first_look.py`,
step 2). Season labels are ESPN's (2019 = 2018-19, 2025 = 2024-25). The plays, stints, games and
box-score files also hold 2025-26 and 2026-27; those seasons are cut at load, before any other
computation, and nothing after 2024-25 is read into a result. Preseason, season_type 5 and game
401838140 are dropped as `nbaprops.ingame` says. Entries H3 to H6 (sequence input, network,
step trees, scoring and the path check) follow H2 in the same format.

### H1. Possessions table (`nbaprops.possessions`)
- **Question:** can every game be cut into possessions, in game order, from the plays and
  stints, so that a sequence model and a later Markov chain can read them? Do points,
  rebounds, assists and threes rebuilt from the possession events match the box score as well
  as the plays themselves do?
- **Built:** `data/tidy_long/possessions.parquet` (one row per possession) and
  `data/tidy_long/possession_events.parquet` (one row per counted player event; each counted
  play is in exactly one possession). Read 4,183,335 plays in 8,889 games (seasons up to 2025);
  built in 21 seconds; 27 seconds for the whole run with checks. Result: 1,761,606 possessions
  and 6,263,163 events. Plays with a side that had to be guessed: 9. Clocks clipped into their
  period: 0. Possessions over 60 seconds: 47 (feed gaps).
- **Rules for the special cases** (as written in the module docstring; the code matches them
  after the review fixes):
  - Offensive rebound and tip-in: the possession continues; `n_oreb` and `n_fga` count them. A
    defensive rebound ends it (`miss_def_rebound`).
  - Team rebound: counted like a player rebound with a null player; offensive or defensive by
    side against the offense.
  - Dead-ball rebound (after a missed non-final free throw, a missed technical, or a missed last
    keep-the-ball free throw): filed as an event, no flow change, not in `n_oreb`.
  - And-one: the made shot ends the possession (`made_two` or `made_three`); the same team's
    free throw within 10 seconds and the shooting foul are filed in it (`and_one` True). A
    missed and-one free throw rebounded by the shooter's team opens a new possession with start
    `offensive_rebound`; rebounded by the defense, the next possession keeps start `after_make`.
  - Free-throw trip: ends as `free_throws` on a made last free throw or a defensive rebound of a
    missed last one; an offensive rebound of that miss continues it.
  - Substitution between free throws: no flow effect; `start_stint` and `end_stint` differ and
    each event carries its own stint.
  - Technical foul: not counted as a foul; its free throw is filed in the open possession with no
    flow change; by the other team its point goes to `points_defense`. With no team in the feed
    it goes to the offense (wrong side in one game, 401469046).
  - Flagrant and clear-path free throws: the fouled team keeps the ball, made or missed. If the
    shooter's team is the offense the possession continues; otherwise it ends as `free_throws`
    and a new one opens for the shooter's team.
  - Away-from-play and transition take fouls: the single free throw, typed plain '1 of 1' in the
    feed, is recognised by the last foul row before it at the same clock (about 1,300). It
    follows the keep-the-ball rule, except straight after its own team's basket, where it is
    treated as an and-one.
  - Jump ball: the opening tip does nothing. A held ball marks the possession; if the other team
    acts next it ends as `other` and the next starts `jump_ball` (17 cases).
  - End-of-period heave: an ordinary shot; a miss with no rebound ends as `end_period`. No 'Heave
    Jump Shot' rows exist through 2024-25. Possessions with no action are dropped and their
    events merged into the previous one.
  - Late plays after the period-end row: filed in the last possession, no flow change.
  - Missing or out-of-order clock: the order from `plays.py` is trusted; seconds are clipped into
    their period (0 clipped). No possession ends before it starts, and none starts before the
    previous one ends.
  - Scoring play with a missing team: side from the player's stint side, else the current
    offense (9 plays).
  - Unrecorded: an acting team without the ball and no ending logged closes the open possession
    as `other` and starts a new one as `unrecorded`. If the open possession had no action yet, it
    is handed to the acting team and its start becomes `unrecorded`.
  - Start margin and lineups: `margin_start` is the offense's score minus the defense's just
    before the first action; the lineups are the stint at the first action.
- **Checks** (rebuilt after the review fixes):
  - (a) Points over possessions equal the final score: 99.72% of games; 0.15% off by 1 or 2
    points; 0.13% off by more.
  - (b) Player-games checked against the box score: 189,162. Possessions and raw plays give the
    same figures in every stat (possessions equal plays in 100.00%):
    - pts: exact 99.91%, miss 0.003
    - reb: exact 99.12%, miss 0.009
    - ast: exact 99.76%, miss 0.003
    - fg3m: exact 99.98%, miss 0.000
  - (c) Possessions minus FGA - OREB + TOV + 0.44 FTA, per team-game: mean -2.23, mean absolute
    2.41, within 2: 47.7%.
  - (c2) The same from the plays (team rebounds and turnovers in, dead-ball team rebounds out):
    mean +0.81, mean absolute 1.15, within 2: 83.8%.
  - (d) The two teams' counts differ by at most 2: 98.3% of games (mean gap 0.84; largest gap 5).
  - (e) By season (ESPN label): possessions per team per game, median length in seconds, points
    per possession:
    - 2019: 100.1, 14.0, 1.109
    - 2020: 100.4, 14.0, 1.113
    - 2021: 99.0, 14.0, 1.131
    - 2022: 98.0, 14.2, 1.126
    - 2023: 99.2, 14.0, 1.153
    - 2024: 98.3, 14.1, 1.157
    - 2025: 98.7, 14.0, 1.148
  - (f) Possessions with five players a side: 99.69%.
  - (g) Same team as the possession before: 0.89% of possessions (period_start 13,633;
    offensive_rebound 1,056; unrecorded 772; after_make 190; after_def_rebound 41;
    after_free_throws 19; after_turnover 19).
  - Endings: miss_def_rebound 34.1%, made_two 29.0%, turnover 14.1%, made_three 12.6%,
    free_throws 9.3%, end_period 0.9%, other 0.0%.
  - Starts: after_make 41.1%, after_def_rebound 35.3%, after_turnover 13.9%, after_free_throws
    7.5%, period_start 2.0%, unrecorded 0.1%, offensive_rebound 0.1%, jump_ball 0.0%.
  - Length: median 14 seconds, 99th percentile 33, 99.9th percentile 43; 0.58% have zero length.
    Start and end checks: no possession ends before it starts, and none starts before the
    previous one ends.
- **Expected (`possessions` module docstring, written before the first build):** about 95 to 105
  possessions per team per game in every season (the league's pace was 98 to 101 over these
  years); median possession length 13 to 16 seconds, counted from the end of the last possession,
  so dead time (timeouts, free-throw stoppages) is in it; points per possession 1.10 to 1.18 by
  season, rising over the seasons with the three-point era. Against the box-score estimate
  FGA - OREB + TOV + 0.44 x FTA the count should be within 2 on average (I expect a mean
  difference under 1 and a mean absolute difference near 1.5, since the 0.44 is itself an
  approximation). The two teams' counts in a game differ by at most 2 in 97% of games or more.
  Points over possessions equal the final score in 99% or more of games; the misses are the
  feed's, not the table's, because the feed's scoring plays disagree with the box score in about
  1% of games. Rebuilt from the possession events, each player's points, rebounds, assists and
  threes equal what nbaprops.plays.player_totals gets from the raw plays in every player-game (the
  table only re-files plays), and equal the box score in 98.5% to 99.5% of player-games, the same
  as the plays themselves. Five players a side in 99% or more of possessions (99.6% of stints are
  five a side).
- **Observed:** 8,889 games, 1,761,606 possessions (98.0 to 100.4 possessions per team per game), median
  length 14.0 to 14.2 seconds, points per possession 1.109 in 2019 rising to 1.157 in 2024 and
  1.148 in 2025. Points over possessions equal the final score in 99.72% of games. Exact box-score
  matches as in (b). Five a side in 99.69%. Endings and starts as listed above.
- **Against expectation:**
  - Met: (a) points over possessions (99.72% against 99% or more); (b) the box-score matches
    (99.12% to 99.98% exact, against 98.5% to 99.5% written); (d) the two teams within 2
    (98.3% against 97% or more); (e) the season ranges (98.0 to 100.4 possessions, 14.0 to 14.2
    seconds, 1.109 to 1.157 points per possession); (f) five a side (99.69% against 99% or more).
  - Missed: (c). The mean is -2.23 and the mean absolute 2.41, against a mean difference under 1
    and an absolute near 1.5, and the share within 2 is 47.7%. Cause, from the review: the
    estimate subtracts only the players' offensive rebounds, while about 3.3 live offensive
    rebounds per team-game are credited to the team (each keeps a possession going); the
    box-score file has player rows only, so team turnovers (about 0.7 a team-game) are missing
    from it. Adding team turnovers alone makes the gap worse (-2.90). With team rebounds and
    turnovers counted from the plays (c2), the figures are mean +0.81 and absolute 1.15. The
    table is not the cause; the estimate is the loose part.
  - The Expected paragraph reads as written before the build; that cannot be proven from the
    files, and it was not edited after the build.
- **Decision:**
  - Keep the table as the base for step 2 and for the sequence input (step 3).
  - The 11 All-Star and exhibition games are still in the table (season_type 2 in
    `games.parquet`: 401752955, 401752956, 401752957, 401623259, 401524696, 401410564,
    401306581, 401197813, 401197814, 401098037, 401098038). The first look leaves them out by
    team; the sequence input must do the same.
  - Game 401468786 (2022-23) has plays for three periods only; 24 other games have scoring plays
    that disagree with the final score (feed gaps). Step 3 targets should come from the box
    score, or these games should be dropped.
  - 1,407 unrecorded starts and 564 `other` endings remain (0.1% of possessions; feed-order
    glitches not fixable without re-sorting the feed). 47 possessions over 60 seconds are feed gaps.
  - For step 3, these columns describe the possession's own outcome or later and must not be
    inputs when predicting from before it: `ending`, `points`, `points_defense`, `end_seconds`,
    `length`, `first_action_seconds`, `n_oreb`, `n_fga`, `n_fta`, `and_one`, `shooter_id`,
    `assister_id`, `rebounder_id`, `turnover_id`, `fouled_id`, `n_events`, `end_stint`, and every
    `possession_events` row of that possession.
  - For step 3, `margin_start`, the two `score_start` columns, `offense_players`,
    `defense_players` and `start_stint` are as of the first action, not `start_seconds`:
    technical free-throw points before the first action are included (6,905 possessions), and
    dead-ball substitutions after `start_seconds` are included (4.1% of possessions). Predict
    at `start_seconds` with the previous possession's end state, or at the first action with
    these columns; pick one and test it.
  - About 1.3% of defensive-rebound events and 0.3% of offensive-rebound events fall after their
    possession's `end_seconds`. Running totals should be built from event `game_seconds`, not
    from possession membership.

### H2. First look at the table (`eda/22_possessions_first_look.py`)
- **Question:** does the table look like basketball? Three charts (points per possession by
  ending and season; possession length by margin, time left and period; a player's share of his
  team's shots while on the floor) and the substitution patterns.
- **Built:** the script reads the two parquet files (2018-19 to 2024-25) and leaves out the 11
  All-Star and exhibition games (teams with under 100 games in the table). Figures are from the
  final rerun: 1,759,408 possessions, 8,878 games. Each chart was recomputed independently from
  `possessions.parquet` in review and matched. Possession: one team's turn with the ball.
  Points: the offense's points in it, free throws included. Length: seconds from the end of the
  last possession to the end of this one. Margin: the offense's lead (+) or deficit (-) at its
  first action. Time left: seconds left in the period when the possession started (regulation
  only). Share: a player's shot attempts divided by his team's shot attempts in the possessions
  that started with him on the floor.
- **Chart 1, points per possession by ending and season.**
  - **Expected (script docstring, written before drawing):** made_three about 3.05 to 3.15 (and-one
    free throws add a little); made_two about 2.05 to 2.15; miss_def_rebound and turnover 0.00 to
    0.02 (only technical free throws add anything); free_throws 1.3 to 1.7; end_period under 0.1;
    other under 0.5. Within an ending the seasons agree to within 0.05. The overall rate is about
    1.11 in 2018-19 rising to about 1.15; the rise comes from the mix (the share of made_three
    rises from about 13% to about 16% of possessions, turnovers about 13% to 14% fall slightly),
    not from points within an ending.
  - **Observed (final rerun):** made_two 2.06 to 2.07; made_three 3.01 (98.8% of made-three
    possessions score exactly 3; and-ones 0.9%); miss_def_rebound 0.006 to 0.007; turnover 0.006 to
    0.007; free_throws 1.60 to 1.63; end_period 0.01 to 0.02; other 0.06 to 0.15. Overall by season
    1.108, 1.112, 1.130, 1.124, 1.152, 1.156, 1.147. made_three share 11.35%, 12.23%, 12.81%,
    12.68%, 12.42%, 12.99%, 13.62%. Turnover share 13.99%, 14.43%, 13.83%, 14.01%, 14.11%, 13.75%,
    14.44%. Reviewer check: 2024-25 overall 1.1469; points by ending never impossible (made_two
    never under 2, made_three never under 3; 99.4% of miss_def_rebound and turnover possessions
    score 0, the rest are technical free throws).
  - **Against expectation:** made_three points were 3.01, below the 3.05 to 3.15 written. The
    made_three share started lower and rose less than expected. The turnover share was flat, not
    falling. The rest was met.
- **Chart 2, possession length by margin, time left and period (median / mean seconds).**
  - **Expected (script docstring):** margin bands within 1.5 seconds across bands; leaders (+10 or
    more) slower than trailers by 0.5 to 1.5 seconds. By time left: the last minute the shortest
    (median 8 to 11 seconds, cut by the horn), 8 to 12 minutes left about 14 to 16 seconds; no band
    over 18 seconds. By period: periods 1 to 3 within 1 second of each other; period 4 shorter by
    0.5 to 2 seconds; overtime 0.5 to 2 seconds shorter than period 4 or equal.
  - **Observed (final rerun):**
    - Margin: -20 or worse 14.0 / 14.13; -19 to -10 14.0 / 14.33; -9 to -5 14.0 / 14.51; -4 to -1
      14.9 / 14.74; tied 15.0 / 14.95; 1 to 4 14.0 / 14.45; 5 to 9 14.0 / 14.54; 10 to 19 15.0 /
      14.82; 20 or more 14.0 / 14.51.
    - Time left in period: 0 to 1 min 11.0 / 11.96; 1 to 2 min 14.0 / 14.09; 2 to 4 min 15.0 /
      14.83; 4 to 8 min 15.0 / 14.78; 8 to 12 min 15.0 / 14.98.
    - Period: P1 14.0 / 14.30; P2 14.0 / 14.42; P3 14.0 / 14.60; P4 15.0 / 14.92; overtime 15.9 /
      15.32. No negative length; longest 102 seconds; margin -78 to +76.
    - Reviewer check: over 24 seconds, 8.6% of possessions; 41% of those have an offensive
      rebound. Over 24 seconds with no offensive rebound, free throw or foul: 3.9% of possessions,
      78% of them after a make (the clock runs before the inbound, and length counts from the
      previous possession's end), median 26 seconds, 99th percentile 33. After a defensive
      rebound with no offensive rebound, free throw or foul: 1.1% over 24 seconds, 0.06% over 28.
  - **Against expectation:** period 4 is 0.3 seconds longer than period 3, not shorter, and
    overtime is longer still. Length includes dead time (fouls, timeouts). The leader-trailer gap
    is at the low end: +10 to +19 averages 14.8 against 14.1 to 14.3 for trailers by 10 or more
    (+20 or more is 14.5). The last-minute median of 11.0 is at the edge of the 8 to 11 range.
    The margin bands and the 8 to 12 minute band were met.
- **Chart 3, share of team shots while on the floor, this game against his earlier games in the
  same season.**
  - **Method:** his shots over his team's shots in possessions that started with him in the
    offense's five. The earlier share uses only prior games of that season, needing 300 team shots
    seen; player-games with under 15 team shots on the floor are left out. 138,382 of 188,116
    player-games are used.
  - **Expected (script docstring):** five-player average 19% to 21%, since five players share one
    ball and shots of players who leave a possession midway are excluded; band means within 1
    point of the earlier share; 10th to 90th percentile about +/-6 points, what a game of 20 to 30
    shots gives by chance; slope of the mean on the earlier share 0.8 to 1.0; the five shares sum
    to 85% to 99% of the team's shots in a possession.
  - **Observed (final rerun):** mean share 19.0% (all rows), 19.5% (filtered); slope 0.948;
    correlation 0.655; mean absolute gap 4.8 points. The five on-floor players' shots are 99.9% of
    team shots; the count exceeds the team's in 4 of 1,390,088 possessions. Bands (earlier mean /
    game mean / p10 / p90 / n):
    - under 10%: 0.088 / 0.099 / 0.033 / 0.171 / 2,573
    - 10% to 14.9%: 0.130 / 0.134 / 0.061 / 0.211 / 29,392
    - 15% to 19.9%: 0.175 / 0.176 / 0.100 / 0.255 / 48,694
    - 20% to 24.9%: 0.223 / 0.222 / 0.143 / 0.303 / 33,600
    - 25% to 29.9%: 0.271 / 0.269 / 0.191 / 0.348 / 17,973
    - 30% or more: 0.319 / 0.313 / 0.232 / 0.394 / 6,150
    - Reviewer check: one player-game recomputed by hand from the two tables (game 401161167,
      8 of 51 = 15.7%); shot_attempt events 1,573,731 against the sum of n_fga 1,573,689.
  - **Against expectation:** the spread runs about -8 to +8 points, wider than the +/-6 written.
    The under-10% band is 1.1 points off its earlier mean. The sum is 99.9%, above the 85% to 99%
    written, because almost every shot is by a player in the five at the first action. The
    five-player average, band means within 1 point (except the under-10% band), and slope were met.
- **Substitution patterns.**
  - **Expected:** not recorded (the script docstring has no expectation for these).
  - **Observed (final rerun, 1,759,408 possessions):**
    - Stint changes inside a possession (either team): 95,139 of 1,759,408 = 5.4%. By period: P1
      4.31%, P2 6.47%, P3 5.30%, P4 5.58%, overtime 4.89%.
    - A team's possession (offense or defense) starts with a different five from that team's
      previous possession: 9.6% overall. By period: P1 7.39% (874,194 rows), P2 10.98% (884,772),
      P3 9.31% (873,850), P4 10.70% (847,418), overtime 10.43% (20,826). The first possession of a
      period against the last of the period before: 75.9% differ.
    - Runs of an identical five (353,641 runs): mean 9.95 possessions, median 8, 10th percentile 2,
      90th 22, 99th 35, max 100. 7.5% of runs last 1 possession; 40.4% last 10 or more; 12.9% last
      20 or more. 7.1% of possessions sit in runs of 1 to 4; 50.0% in runs of 15 or more. Distinct
      fives per team-game: mean 14.9, median 15, max 32.
    - Reviewer check: the 9.59% different-five rate and the 5.40% inside-possession rate were
      recomputed independently (before the exhibition filter).
  - **Against expectation:** not recorded (no expectation written).
- **Sanity:** five a side in 99.69%; 99.1 possessions per team-game; start <= first action <= end
  in 100% of possessions; offense and defense lists never overlap.
- **Decision:**
  - Keep the table as built. No rebuild for these charts. Use the figures with the exhibition
    games left out.
  - The 11 All-Star and exhibition games remain in `possessions.parquet` and
    `possession_events.parquet`. The script leaves them out; the sequence input must too.
    Four of them have an untimed fourth quarter with a 622 to 720 second first possession. The
    script drops them in `load()` by side with under 100 games in the table; that moved no figure
    by more than 0.02, and the slope from 0.946 to 0.948. The longest possession left is 102
    seconds; 32 last over 60 seconds (feed gaps).
  - 5,528 possessions (0.31%, 288 games) are not five a side: 2,624 and 2,627 have a four-man
    side, 225 a six-man side, 21 a three-man side. 5,510 are in 2018-19 and 2019-20 (3,410 and
    2,100); 2022-23 to 2024-25 have 18 in total. They come from stints, not the possession walk.
    Any player-slot input needs a mask.
  - `shot_attempt` events (1,573,731) exceed the sum of `n_fga` (1,573,689) by 42, and two shot
    events have no player id. Negligible; not chased.
  - The plan asked for "that player's season share" in chart 3. The script uses his earlier games
    in the same season only (300 team shots seen), the leak-free form; the chart subtitle says so.
    This entry records the same.
  - The first-look review found no impossible values and no table error. The expected-versus-observed
    misses above are recorded as found and are not reasons to change the table.

### H3. Sequence input (`nbaprops.possseq`)
- **Question:** can every player-game be turned into one step per possession of its game, in
  order, so that the inputs at a step use only that possession and what came before it, and the
  targets (what is left of the game after that step) add up exactly to the final line?
- **Built:** `data/tidy_long/possseq/<season>/` for 2019 to 2025: `X.npy` (47 inputs a step,
  float16), `Y.npy` (rest of game: minutes x 100, pts, reb, ast, fg3m, int16), `S.npy` (8 values
  a sequence), `index.parquet` and `meta.json`. Not in git; 3.6 GB on disk for the seven seasons.
  Seven seasons: 37,244,479 steps, 189,882 sequences, 8,878 games (the 11 All-Star and
  exhibition games left out, as in H2). 2025: 5,542,561 steps, 28,023 sequences (1,315 games),
  197.8 steps a game. Built in 5 to 6 seconds a season. Pre-game predictions come only from
  `walkforward_ahead.parquet`; 2019 and 2020 have none (`has_pregame` 0). Nothing after 2025 is
  read: `load_season` stops above 2025 and every read is cut by season first.
- **Expected (`possseq` module docstring, written 2026-12-04 before the full build):** table
  weight: 189,000 player-games over 2018-19 to 2024-25 (21.3 players a game) at about 198
  possessions a game is about 37 million steps; at 47 half-precision inputs plus 5 int16 targets
  that is 104 bytes a step, about 3.9 GB for X and Y together, about 560 MB for the largest
  season. Average steps per game 198 (99 possessions a team; 196 to 200 by season), so a
  sequence is about 28 times the checkpoint table's 7 steps. Build time under 10 minutes for all
  seasons on the laptop. Reconciliation against `ingame_predictions.parquet` (2025 player-games,
  the like-for-like step: last possession ended by the checkpoint, so one may be in progress and
  the table's so-far counts include plays of that possession up to the checkpoint clock): share
  of so-far values equal about 99% or more at 12, 24 and 36 minutes (a quarter ends a possession)
  and 88% to 97% at 6, 18, 30 and 42 for points, 93% to 98% for rebounds, 95% to 99% for assists,
  97% to 99.5% for threes; the average gap in points about 0.05 to 0.2 at the mid-quarter
  checkpoints and near 0 at quarter ends; floor minutes gap 0.05 to 0.15 at the mid-quarter
  checkpoints and under 0.02 at quarter ends. Margin equal in 90% or more. So far + rest = final
  (events and stints) exact for all four counts; against the box-score finals in the checkpoint
  file equal in about 99% (pts 99.9, reb 99.1, ast 99.8, fg3m 99.98, as H1 (b)); final minutes
  within 0.05 in 99%. Players with no possession ended by the checkpoint: none after minute 6 (a
  possession ends in every 6 minutes).
- **Observed (first full build, 2026-12-04; reconciliation re-derived in review):**
  - Steps: 37,244,479 built (the docstring's estimate of 37.25 million was a little high).
    104 bytes a step. A rebuild of 2025 gave byte-identical X, Y and
    S (md5 checked). Build about 5.7 seconds for 2025.
  - Reconciliation against the checkpoint file (2025, 27,515 player-games, all found, none
    without a step at any checkpoint): so-far points equal 99.94% to 100.00% at every checkpoint;
    rebounds 99.81% to 100.00%; assists and threes 100.00%; margin 98.71% to 100.00%. Floor
    minutes within 0.05 minutes: 61.9% to 63.6% at 6, 18, 30 and 42; 96.8% to 97.0% at 12, 24 and
    36. Average floor-minute gap 0.07 (about 4 seconds, averaged over players).
  - So far + rest = final, against the checkpoint file's finals: points 99.96%, rebounds 99.30%,
    assists 99.71%, threes 100.00%, minutes within 0.05 in 100%. The index's own finals (events
    and stints) against the file: points 99.96%, rebounds 99.30%, assists 99.71%, threes 100.00%,
    minutes within 0.05 in 100%.
  - Clock: the step read sits behind the checkpoint clock by 8.8 seconds on average at minute 18
    (median 7, largest 46) and 0.7 seconds at minute 36. Not adjusted.
  - Last step of a game: rest minutes average 0.055 (largest 0.4), the stint time after the last
    possession's step time; rest counts are 0.
  - Leak check (review): on real 2025 and 2019 games, cut after random steps with everything later
    removed, the inputs of steps up to the cut were bit-identical in 6,575 and 6,560 cuts (0
    differing). Four builders with a deliberate leak were caught in 83 to 100 of 100 cuts each.
    Tests: 10 pass in `tests/test_possseq.py`, including the real-game cut test added in review.
  - Precision: minutes are stored to 0.01 minute; X is float16, so floor minutes above 32 carry
    about 0.03 minute of resolution. The reconciliation's minutes tolerance is 0.05 for that
    reason.
- **Against expectation:**
  - Met: the table weight (about 37 million steps, 3.6 GB on disk against 3.9 GB estimated for X
    and Y), the steps a game (197.8), the build time (far under 10 minutes), the quarter-end
    figures, the margin and the rest figures.
  - Wrong: the counts at the mid-quarter checkpoints. Expected 88% to 97% for points and 93% to
    98% for rebounds; observed 99.9% or more. A player's events sit at the end of a possession,
    so the possession in progress at a checkpoint has almost none of them before the checkpoint
    clock. Only the minutes show the in-progress gap (62% within 0.05 minutes at the mid-quarter
    checkpoints).
  - So, like for like, the possession models have essentially the checkpoint models' information
    on counts and about 4 seconds less floor time on average. The clock gap that matters for
    timing is 8.8 seconds at minute 18. Not adjusted, as ordered.
- **Decision:**
  - Keep the 47 inputs as built and use all of them in the first network (start wide: none
    removed on evidence).
  - Lineup inputs (on-floor flags, floor minutes, stretches, time since the lineup last changed,
    `started`) rest on stints rebuilt after the game, as in the checkpoint models; 0.04% of
    2024-25 stints are guessed from box minutes. Like-for-like comparison is fair, but these are
    not live inputs.
  - `started` (the first possession's lineup) agrees with the box-score starter flag in 99.996%
    of 2025 rows; three team-games in seven seasons have four starters, kept.
  - `end_other` (0.03% of possessions) is decided by which team acts next; kept.
  - Sequences are read forwards only. The number of steps in a game and the sequence length are
    not inputs.
  - Scoring uses the checkpoint file's finals. The index's events-and-stints finals differ from
    the file's in 0.04% (pts), 0.70% (reb) and 0.29% (ast) of player-games; that miss is shared
    with the checkpoint models.
  - Five-a-side is handled by per-player flags, not by dropping the 0.31% of possessions that are
    not five a side.

### H4. Possession network (`nbaprops.possnet`)
- **Question:** does a network that reads every possession of the game in order, for one player,
  predict his rest of the game better than the checkpoint trees and network on the same
  27,515 player-games? If it does, is the gain the path (the sequence), the seed, or the form of
  the model?
- **Built:** one network per model, 60 inputs a step (the 47 sequence inputs and the 8 per-sequence
  values, standardised on the fit steps and clipped to +-8, plus five "left" forms of the pre-game
  prediction). Outputs 19 quantiles (5% to 95%) for each of five targets, pinball loss over every
  real step, targets divided by the fit standard deviation so the five weigh alike. Architecture:
  Linear(60, 96), GELU, a unidirectional GRU(96, 128), dropout 0.1, concatenated with an
  embedding, Linear(224, 128), GELU, head of 5 x 19. Quantiles are the lowest value plus softplus
  steps, so they are ordered by construction. Training: AdamW (lr 2e-3, weight decay 0.01),
  gradient-norm clip 1, 128 sequences a batch, early stopping on the stop games (patience 4), a
  30-minute cap that was never reached, MPS. Data: 86,735 fit and 10,782 stop sequences from
  2021 to 2024 (the seasons with a pre-game prediction), split by game with `ingamemodel.split_games`
  (seed 42, the same game set as the checkpoint network); 19.2 million steps on the device; no
  steps sampled.
  - **Models** (named as in `possession_predictions.parquet`): `gru_s42`, `gru_s43`, `gru_s44`
    (model A, GRU, seeds 42, 43, 44); `gru_ens` (the three seeds' quantiles averaged and re-sorted);
    `nohist` (model B, the same layers with the GRU replaced by a per-step feed-forward layer, so
    the history is hidden; seed 42 only); `gru_reset` (diagnostic, not trained: seed 42's weights
    with the hidden state reset to zero at every step). Model C (attention, causal mask) is coded
    and its mask tested, but it was not run: the rule was to run it only if one seed of A trained
    in 1,200 seconds or less, and `gru_s42` took 1,201.1 seconds.
  - **Training:** `gru_s42` best epoch 12 of 16, 1,201 s; `gru_s43` 19 of 23, 1,712 s; `gru_s44`
    21 of 25, 1,838 s; `nohist` 12 of 16, 139 s. All stopped early on the stop games.
  - **Predictions:** `data/tidy_long/possession_predictions.parquet` (2025 only; 412,725 rows =
    27,515 player-games x 15 read minutes, 3 to 45). Each read is at the last step with
    t_k <= minute x 60 that meets ingame's period rule. Every read found a step (no fallback).
    Final quantiles are so far plus the rest quantile, sorted, not below so far.
  - **Tests:** `tests/test_possnet.py` (17 pass): the causal property for all three kinds on small
    random tensors, padding that changes neither loss nor gradients, no bidirectional layer, and,
    on the saved weights of the real 2024-25 sequences, cutting a game after step k or replacing
    later steps with noise moved outputs at steps up to k by at most 2e-6.
- **Expected (`possnet` module docstring, written 2026-12-04 before the first real run):** model A
  (GRU, every possession) against the checkpoint trees, on the 27,515 player-games and the seven
  checkpoints: pinball loss 1% to 3% lower on minutes and points at 24, 30, 36 and 42 minutes,
  level (within 1%) at 6 and 12; rebounds, assists and threes within 2% of the trees at every
  checkpoint, level rather than ahead (small counts, little for the path to add). The possession
  models are read slightly behind the checkpoint clock, which costs them a little at mid-quarter
  checkpoints (6, 18, 30, 42), so the gain, if any, shows most at 24 and 36. Median miss moves with
  pinball, the share inside the 10%-90% range 78% to 84% (randomised position). Seed spread: the
  three seeds' pinball loss within 0.5% of each other in every cell; the average of the three
  quantiles (gru_ens) 0.3% to 1% better than the average single seed. History hidden (nohist):
  level with A within 1% at most checkpoints, because the current step already holds the running
  totals, floor time and stretch columns; if the path matters it shows as 1% to 2% worse on
  minutes in the second half; I expect level more than worse. gru_reset (diagnostic): worse than A
  by 2% to 10% everywhere after minute 12, since the network never saw a zero state in the middle
  of a game, and worse than nohist. Attention (C), if run: within 1% of A. One seed of A trains in
  10 to 25 minutes on MPS with early stopping before the cap. If the network only ties the trees,
  that is what is reported.
- **Observed (pinball loss of the final total, 27,515 player-games; all = the seven checkpoints
  together; ck_ens = the saved trees and saved checkpoint network averaged, added in review):**

  | Minutes, pinball | All | 6 | 24 | 30 | 36 | 42 |
  |---|---|---|---|---|---|---|
  | Boosted trees (checkpoint) | 1.157 | 1.666 | 1.158 | 1.067 | 0.911 | 0.453 |
  | Network (checkpoint) | 1.150 | 1.659 | 1.157 | 1.055 | 0.895 | 0.458 |
  | ck_ens | 1.145 | 1.657 | 1.149 | 1.049 | 0.890 | 0.448 |
  | gru_s42 | 1.158 | 1.671 | 1.169 | 1.053 | 0.895 | 0.467 |
  | gru_s43 | 1.155 | 1.668 | 1.161 | 1.057 | 0.900 | 0.464 |
  | gru_s44 | 1.170 | 1.679 | 1.174 | 1.068 | 0.915 | 0.483 |
  | gru (seed mean) | 1.161 | 1.672 | 1.168 | 1.059 | 0.904 | 0.471 |
  | gru_ens | 1.146 | 1.659 | 1.152 | 1.043 | 0.886 | 0.456 |
  | nohist (seed 42) | 1.169 | 1.672 | 1.170 | 1.069 | 0.925 | 0.487 |
  | gru_reset (diagnostic) | 2.212 | 1.827 | 2.468 | 2.773 | 2.543 | 1.500 |

  | Points, pinball | All | 6 | 24 | 36 | 42 |
  |---|---|---|---|---|---|
  | Boosted trees | 1.086 | 1.568 | 1.130 | 0.764 | 0.448 |
  | Network | 1.084 | 1.570 | 1.125 | 0.757 | 0.454 |
  | ck_ens | 1.082 | 1.564 | 1.124 | 0.757 | 0.450 |
  | gru_s42 | 1.086 | 1.568 | 1.133 | 0.756 | 0.447 |
  | gru_s43 | 1.090 | 1.578 | 1.134 | 0.759 | 0.447 |
  | gru_s44 | 1.084 | 1.566 | 1.127 | 0.757 | 0.450 |
  | gru (seed mean) | 1.086 | 1.570 | 1.131 | 0.757 | 0.448 |
  | gru_ens | 1.080 | 1.564 | 1.124 | 0.753 | 0.445 |
  | nohist (seed 42) | 1.088 | 1.567 | 1.131 | 0.767 | 0.452 |

  - Rebounds, assists and threes are in the same log. Rebounds and assists are level with the
    trees within about 0.5% at every checkpoint. Threes are ahead: the seed mean is 0.6% to 2.9%
    below the trees' pinball loss at every checkpoint, and every seed is below them.
  - Median miss on minutes (all checkpoints): boosted 3.089, network 3.081, ck_ens 3.065, gru
    3.108, gru_ens 3.071, nohist 3.131. Median miss on points (all): boosted 2.941, network 2.945,
    ck_ens 2.935, gru 2.944, gru_ens 2.928, nohist 2.957.
  - Share inside the 10%-90% range, minutes, all checkpoints: boosted .809, network .808, ck_ens
    .809, gru .798, gru_ens .804, nohist .801; gru_s44 .766 (0.74 to 0.78 at each checkpoint).
  - Gain against the saved trees, minutes, pinball, % (seed mean; gru_ens in brackets): +0.36
    (-0.46) at 6, +0.39 (-0.64) at 12, +0.30 (-0.75) at 18, +0.84 (-0.56) at 24, -0.69 (-2.27) at
    30, -0.76 (-2.68) at 36, +4.07 (+0.83) at 42. Against ck_ens, gru_ens: +0.13, +0.10, +0.15,
    +0.23, -0.61, -0.45, +1.96 at the same minutes. Points against ck_ens, gru_ens: -0.01, +0.16,
    +0.01, -0.01, -0.21, -0.57, -0.96.
  - Single seeds against the trees, minutes, %: gru_s42 +0.3, +0.3, +0.2, +0.9, -1.3, -1.7, +3.2;
    gru_s43 +0.1, -0.3, -0.2, +0.2, -0.9, -1.1, +2.5; gru_s44 +0.7, +1.1, +0.9, +1.4, +0.1, +0.5,
    +6.6.
  - Seed spread (largest minus smallest seed, pinball, % of the trees): minutes 0.65 at 6, 1.43
    at 12, 1.04, 1.18, 1.38, 2.19 at 36, 4.12 at 42; points 0.33 to 0.89.
  - No-history comparison, gru (seed mean) against nohist, minutes % at 6, 12, ..., 42: +0.05,
    +0.07, -0.58, -0.17, -0.87, -2.33, -3.35; points +0.19, +0.19, -0.01, -0.02, -0.30, -1.29,
    -0.91. Seed 42 against nohist (seed 42) on minutes at 30, 36, 42: -1.45, -3.22, -4.20.
  - Read handicap (review): at 6, 18, 30 and 42 the step read is 8.5 to 9.3 seconds behind the
    checkpoint clock, and 2.9% to 4.0% of player-games have a different on-floor flag at the step
    than in the checkpoint table (substitutions at dead balls just after a possession). At 42 on
    those rows the network's minutes loss is about 1.0 against 0.39 for the trees; on the other
    rows gru_ens is 3.1% ahead of the trees (0.440 against 0.455).
  - Training time per seed: 20 to 31 minutes (1,201 s to 1,838 s).
- **Against expectation:**
  - The gain over the trees is smaller than the 1% to 3% expected. On minutes the seed mean is
    0.3% to 0.8% behind the trees at 6 to 24, 0.7% and 0.8% ahead at 30 and 36, and 4.1% behind at
    42. The average of the three seeds' quantiles (gru_ens) is 2.3% and 2.7% ahead at 30 and 36.
    Against the averaged checkpoint models (ck_ens) that lead is about 0.5% at 30 and 36, so most
    of it is averaging, not the path. On points a single network does not beat the trees at 24 to
    42.
  - Level in the first quarter and level on rebounds and assists, as expected.
  - Threes were expected level; they are ahead at every checkpoint, the one clear gain.
  - Seed spread was larger than the 0.5% expected on minutes: up to 2.2% at 36 and 4.1% at 42.
    Points, rebounds, assists and threes stayed within about 1%.
  - Ensemble against single seeds: about 1% to 1.5% better on minutes, more than the 0.3% to 1%
    expected.
  - nohist was level on points, as expected, but worse late on minutes: 1.5% to 4.2% worse at 30
    to 42 (seed 42), not 1% to 2%. The path helps minutes in the second half.
  - gru_reset was far worse than the 2% to 10% expected: 9% to 221% worse on minutes.
  - Training took 20 to 31 minutes a seed, longer than the 10 to 25 expected.
  - Plainly: the network ties the trees on points, rebounds and assists and is ahead on threes.
    On minutes it is level with the trees in the first half and ahead on minutes in the second
    half only as an average of three seeds; one seed alone is not ahead.
- **Decision:**
  - Report model A as the possession network. Report the seed mean (`gru`) and the seed average
    (`gru_ens`) together, and say which comparison every number comes from (against the trees, or
    against the averaged checkpoint models, ck_ens).
  - `nohist` stays as the history-hidden test (one seed). Two more seeds would cost about 5
    minutes and are not run; open for Steve.
  - `gru_reset` is a diagnostic only, not a model.
  - Attention (C) is not run. It is 1 second over the rule; running it is Steve's call (2 to 4
    minutes by estimate, not timed).
  - No further tuning before the chain plan; the settings are kept as trained.

### H5. Step trees (`nbaprops.posstrees`)
- **Question:** how much of the network's gain is the finer steps and how much is the sequence?
  Boosted trees refitted on one step at a time, with no sequence, answer the first part.
- **Built:** the same method as `ingamemodel`'s boosted trees (HistGradientBoostingRegressor,
  poisson loss, trees counted on the stop games, 1,500-tree cap) for the rest of the game for each
  of the five targets. 61 features a row: the 47 step columns, the five pre-game predictions, home,
  started, the five "left" forms, absolute margin and floor share. No sequence input. Fit on a
  seeded sample of 10 distinct steps per fit sequence (seed 42): 867,350 fit rows, 107,820
  early-stopping rows, 106,180 calibration rows. Ranges as in `ingamemodel`: calibration misses
  per 3-minute time band and fifth of the middle. Trees picked: minutes 1,498 (at the cap), points
  1,252, rebounds 1,231, assists 1,257, threes 578. Output: 95 columns `steptrees__<target>__q05`
  to `__q95` added to `possession_predictions.parquet` (the file now 682 columns; the other columns
  byte-equal to before). A rerun gave identical quantiles. Log:
  `data/tidy_long/possnet/steptrees_log.json`.
- **Expected (`posstrees` module docstring, written 2026-12-04 before the fit):** about 867,000
  fit rows (86,735 fit sequences x 10), about 108,000 early-stopping and about 108,000
  calibration rows; the checkpoint trees fitted on roughly 0.5 to 0.6 million rows, so this is one
  and a half times as many, drawn from all game times instead of 7. Trees picked: 600 to 1500 for
  each target (the cap is 1500 and more rows push the count up). Fit time: 5 to 15 minutes a
  target, 25 to 75 minutes in all on the 12-core laptop. Scores, pinball loss of the final total on
  the 27,515 player-games at the seven checkpoints: level with the checkpoint trees (within 1%) on
  points, rebounds, assists and threes at every checkpoint; minutes within 2% of them, and a little
  better at 30 and 36 (0% to 1.5%) if finer steps matter. Against the GRU ensemble: behind it or
  level on minutes at 30 and 36 (0% to 2%), level on the other targets. Against nohist (the network
  with its history hidden, same inputs): level within 1.5%, since both read one step. If the trees
  at every possession already match the GRU, the path adds nothing and the gain of the GRU over
  the checkpoint trees (seen in step 4) is "finer steps"; if they sit with the checkpoint trees, it
  is the sequence. I expect them near the checkpoint trees. Share inside the 10%-90% range 78% to
  83% (randomised position).
- **Observed:**
  - Rows, trees and time as in Built. Fit time 58 to 64 seconds a target; about 5.5 minutes for the
    whole run. Every one of 412,725 validation reads found a step.
  - Against the checkpoint trees (boosted), pinball loss, % at 6, 12, ..., 42 minutes: minutes
    +0.25, +0.29, +0.66, +0.33, +0.17, +0.90, +5.17; points +0.13, +0.21, +0.35, +0.08, +0.09,
    +0.39, +0.87; rebounds +0.03 to +0.29 at 6 to 36 and +1.44 at 42; assists +0.03 to +0.24 and
    +1.01 at 42; threes -0.06 to +0.13 and +0.49 at 42.
  - Against nohist: level, within 0.7% on minutes to 36 and within 0.3% on points at every
    checkpoint; 2.3% ahead on minutes at 42 (0.476 against 0.487).
  - Against the seed mean of the network: level within 0.5% on minutes at 6 to 24; 0.9%, 1.7% and
    1.0% behind on minutes at 30, 36, 42.
  - Minute-42 handicap (review): on the 852 player-games with a different on-floor flag at the step
    (3.1%), the step trees' minutes loss is 1.016 against 0.394 for the checkpoint trees; on the
    other 26,663 rows it is 0.459 against 0.455 (0.9% behind, as at 36). Points at 42 go from 0.9%
    behind to 0.1%.
  - Inside 80% (the 10%-90% range): 0.77 to 0.83 for the four stats; 0.785 to 0.815 for minutes.
- **Against expectation:**
  - Time: far shorter than expected (about 5.5 minutes, not 25 to 75).
  - Trees picked: inside the 600 to 1,500 guess except threes (578); minutes sat at the cap, so
    more trees could help minutes. Not tested.
  - As expected: level with the checkpoint trees on the four stats (within 0.4% at 6 to 36).
  - Wrong: minutes at 42 are 5.2% behind the checkpoint trees (expected within 2%), and the other
    stats at 42 are 0.5% to 1.4% behind (expected within 1%). The guessed cause (the 3-minute
    bands and their fit pool) was tested in review and is not the main one: the cause is the read
    handicap above (substitutions in the gap between the step and the clock).
  - Level with nohist, as guessed, but 2.3% ahead on minutes at 42, which was not expected.
- **Decision:**
  - Keep the step trees as the single-step reference. Finer steps alone add nothing against the
    checkpoint trees; the network's gain comes from reading the sequence.
  - Minutes trees sit at the 1,500 cap and were not refitted with more trees. Open for Steve.
  - The 42-minute gap is the read handicap, stated in H6, not a property of the bands. A fix (one
    extra partial step at the checkpoint clock) needs a rebuild and a retrain; not done.

### H6. Scoring, splits and the path check (`eda/possession_scores.py`)
- **Question:** on the same rows and footing as G4, how do the possession models compare with the
  checkpoint models at the seven checkpoints; does the path help, and does it help in the
  situations where the checkpoint table was weakest (blowouts, foul trouble, players just back);
  and how do the models look across the game on a three-minute grid?
- **Built:** rescoring only, no fit. `data/tidy_long/possession_scores.parquet` (5,150 rows: model,
  split, minute, target, median miss, pinball, inside80; seed range for gru), and
  `eda/figures/possession_points_miss.html` (the chart). The same 27,515 player-games at each
  checkpoint as `ingame_predictions.parquet`, finals from that file, no fallback rows. Scores:
  median miss (miss of each model's 50% quantile, the like-for-like miss), pinball over 19
  quantiles, and inside80 (randomised position for counts, seed 42). Models: linear, pregame,
  boosted, network (saved checkpoint models); ck_ens (the saved trees and network averaged,
  added in review); steptrees; nohist; gru_reset; gru_s42, gru_s43, gru_s44; gru (the mean of the
  three seeds' scores); gru_ens (the three seeds' quantiles averaged). Splits: blowouts (absolute
  margin 20 or more at the checkpoint); foul trouble (the G4 rule); just back (on the floor at the
  read, current stretch 3 minutes or less, played earlier, rest before it 6 game minutes or more;
  this definition is the implementer's own, as no earlier one existed); floor flag differs (the
  step and the checkpoint table disagree on who is on the floor, added in review); time bands
  every 3 game minutes for the possession models only.
- **Expected (`possession_scores` module docstring, written 2026-12-04 before the first scoring
  run):** main table: gru (seed mean) against the checkpoint trees, pinball loss: points within 1%
  at every checkpoint (0.2% to 1.0% lower at 24 to 36 minutes), rebounds and assists within 0.7%,
  threes 0% to 1.5% lower, minutes 0.3% to 2% lower at 12 to 36 and level or 0.5% to 3% higher at
  42. The difference is larger than the seed range in a minority of the 35 target-checkpoint cells
  (about a quarter to a half), mostly minutes at 30 and 36 and points at 36. Inside 80%: 78% to 84%
  for every model; the trees and the GRU within 1.5 points of each other. Path check: gru (seed
  mean) against nohist, points within 1% and minutes level at 3 to 24 and 1% to 4% better at 30 to
  42; against steptrees, points level within 1%, minutes 0% to 3% better at 30 to 42. I expect
  steptrees to sit near the checkpoint trees (within 1%), so that finer steps alone add little.
  Splits: blowouts (no rows at 6, about 2% at 12, about a quarter at 42): the GRU's gain over the
  trees on minutes is larger there at 30 and 36 (2% to 5%) because the sit-down shows in the stretch
  columns of the last few possessions; foul trouble: 1% to 5% of rows, differences between models
  noisy and within 3%; just back: 2% to 6% of rows at the checkpoints, the GRU's gain over the trees
  on minutes 1% to 3%, not reliable on that many rows. Time bands: the possession models' miss falls
  smoothly from about 4.3 points at 3 minutes to under 1 at 45, with no jump at checkpoint minutes;
  gru and steptrees within 1.5% of each other at every band; the checkpoint models' lines (7 points)
  sit on the possession lines within 2% except pregame and linear, which are 2% to 30% above, the
  gap widest from minute 30 on. If the network only ties the trees, that is what is reported.
- **Observed (27,515 player-games at each of the seven checkpoints, 192,605 rows for "all"; 412,725
  rows for the 15-minute grid; figures from the run and the review's separate recomputation, which
  agrees to 8 decimals in all 440 main-table cells):**
  - Main table, gru (seed mean) against the checkpoint trees, pinball, % at 6, 12, ..., 42 minutes:
    points +0.17, +0.32, +0.11, +0.09, -0.31, -0.87, -0.11 (only 36 is beyond the seed range);
    rebounds -0.34 to +0.64; assists -0.50 to +0.68 (behind at 12, beyond the seed range); threes
    -0.60, -0.61, -1.05, -1.27, -1.63, -2.13, -2.87 (beyond the seed range at all seven, every
    seed below the trees); minutes +0.36, +0.39, +0.30, +0.84, -0.69, -0.76, +4.07. Nine of the 35
    cells are beyond the seed range: threes at all seven checkpoints, assists at 12 (behind) and
    points at 36 (ahead). None for minutes.
  - gru_ens against ck_ens (the two saved checkpoint models averaged, the fair yardstick for an
    average of three): minutes +0.13, +0.10, +0.15, +0.23, -0.61 (interval -1.03 to -0.24), -0.45
    (interval -0.85 to -0.05), +1.96 (+1.08 to +2.84); points -0.01, +0.16, +0.01, -0.01, -0.21,
    -0.57, -0.96; rebounds within 0.52; assists within 0.30; threes -0.39 to -2.61 (every interval
    excludes zero). ck_ens against the trees on minutes: -0.58, -0.73, -0.90, -0.78, -1.66, -2.24,
    -1.11.
  - Inside 80%: points 0.76 to 0.83 for every model except gru_reset; minutes for the seed mean
    0.783 to 0.804 across checkpoints (the three seeds 0.74 to 0.85; gru_s44 under-covers, 0.74 to
    0.78 at each checkpoint).
  - Path check, pinball % (negative = gru better), 6 to 42: gru against nohist, minutes +0.05,
    +0.07, -0.58, -0.17, -0.87, -2.33, -3.35; points +0.19, +0.19, -0.01, -0.02, -0.30, -1.29,
    -0.91. Seed 42 against nohist, minutes at 30, 36, 42: -1.45, -3.22, -4.20 (intervals exclude
    zero at 36 and 42). gru against steptrees, minutes +0.10, +0.10, -0.36, +0.51, -0.85, -1.65,
    -1.04; points +0.03, +0.11, -0.25, +0.01, -0.40, -1.26, -0.96. On rows where the on-floor flag
    agrees, gru against nohist on minutes at 30, 36, 42: -0.99, -2.34, -2.85.
  - Floor flag differs (step and checkpoint table disagree on who is on the floor): 3.3%, 0.3%,
    4.0%, 0.5%, 2.9%, 0.3%, 3.1% of player-games at 6 to 42. The minute-42 results above (minutes
    +4.1% for the seed mean, +5.2% for the step trees, and the +8%, +13% and +6% of the blowout,
    foul-trouble and just-back rows) come from these rows: on the other rows the seed mean is level
    with the trees at 42 (+0.1%) and gru_ens is 3.1% ahead.
  - Blowouts (|margin| 20 or more; 0 at 6, 2.4% at 12, then 5.9%, 10.4%, 14.8%, 22.0%, 23.5% at 18
    to 42): minutes, gru against the trees, +0.46 and +0.99 at 30 and 36 inside blowouts, against
    -0.91 and -1.30 outside; gru_ens -1.23 and -0.79 inside, -2.47 and -3.26 outside; at 42 gru
    +8.0 inside, +3.1 outside. Points within 1.3% inside.
  - Foul trouble (437 to 1,438 rows, 1.6% to 5.2%): minutes -0.9 to +2.8% at 6 to 36, +13.2% at 42
    (496 rows); points -2.8 to +1.1%. Noisy.
  - Just back (0.0% of rows at 6, 0.3% at 12 (85 rows), 13.6% at 18, 2.7%, 4.8%, 5.1%, 8.1% at 24
    to 42): minutes gru -2.5% at 30 (1,316 rows), +0.1 to +0.5% at 18, 24, 36, +6.4% at 42; gru_ens
    -4.0% at 30 and -2.3% at 36.
  - Time bands, points median miss of gru at 3, 6, ..., 45 minutes: 4.380, 4.249, 4.073, 3.896,
    3.700, 3.487, 3.258, 3.072, 2.874, 2.649, 2.379, 2.060, 1.660, 1.191, 0.732. Smooth, with no
    step at the checkpoint minutes. Against steptrees: points within 0.3% to 24 minutes, then 0.6%
    to 1.8% better; minutes within 1.0% to 24 (+0.5% at 24), then 0.6% to 1.9% better.
  - Checkpoint models on the points median-miss line, against gru: boosted within 0.7% at every
    checkpoint; pregame +0.3% at 6, +0.7% at 12, then +2.7%, +2.9%, +6.9%, +9.2%, +14.1% at 18 to
    42; linear +2.8% to +13.9%.
- **Against expectation:**
  - Held: points, rebounds and assists within 1%; the path helps minutes in the second half (nohist
    and steptrees); time bands smooth; inside80 for the four stats; steptrees within 1% of the
    checkpoint trees except at 42 (the handicap).
  - Wrong: the seed mean's minutes gain at 12 to 36 is small (0.7% and 0.8% at 30 and 36, and
    behind the trees by 0.3% to 0.8% at 6 to 24). The larger gain, 2.3% and 2.7% at 30 and 36,
    shows only in gru_ens; against ck_ens it is about 0.5%.
  - Wrong: threes were 0.6% to 2.9% better than the trees at every checkpoint, more than the
    guess.
  - Wrong: minutes at 42 are 4.1% behind (seed mean), the top end of "level or 0.5% to 3% higher".
    Traced to the handicap above, not to the bands.
  - Cells beyond the seed range: 9 of 35 (26%), at the low end of the guess; they were threes, not
    minutes and points as guessed.
  - Blowouts did not favour the network: its gain on minutes at 30 and 36 is smaller inside
    blowouts, not larger; its loss at 42 is bigger there.
  - Just back: 13.6% of rows at 18 and 8.1% at 42, against 2% to 6% guessed (the rule counts anyone
    back from a 6-minute rest, including the start of the second quarter and of the second half).
  - Gru and steptrees within 1.5% held only to 24 minutes; from 33 minutes on minutes they differ by
    1.6% to 1.9%.
  - Pregame and linear are 0.3% to 14% above the possession lines, below the 2% to 30% guessed.
  - Inside 80% for the seed mean on minutes: 0.78 to 0.80 at most checkpoints, 1.7 and 3 points
    under the trees at 30 and 36 (guessed 78% to 84%; within that range, but low).
- **Decision:**
  - Lead with the tie, in these words: one possession network ties the checkpoint trees on minutes,
    points, rebounds and assists, and is ahead on threes (0.6% to 2.9% for the seed mean against
    the trees). Averaging three seeds is ahead of the trees on minutes at 30 and 36 by 2.3% and
    2.7%, but the two saved checkpoint models averaged get 1.7% and 2.2% of that, leaving about
    0.5%.
  - Every number names its comparison: seed mean, gru_ens, or against boosted or ck_ens.
  - The path does matter for minutes in the second half: against nohist 0.9%, 2.3% and 3.4% at 30,
    36, 42 (seed mean), and against the single-step trees about 1% to 1.7%. It does nothing for
    points in the first half. The path is the sequence; finer steps alone are not the gain.
  - The read handicap is stated, not adjusted: the step is 8.5 to 9.3 seconds behind the clock at
    6, 18, 30 and 42 and 2.9% to 4.0% of player-games differ on the floor. Every minute-42 deficit
    in this table comes from those rows. A fix (one extra partial step at the checkpoint clock)
    needs a rebuild and a retrain; open for Steve.
  - Splits are for reading the results, not model inputs. No split shows a gain for the network of
    the size the plan guessed for players who just changed role.
  - Plainly: the possession network ties the checkpoint models on points, rebounds and assists. It
    is ahead on threes. On minutes it is ahead in the second half only as an average of seeds and
    against averaged models is about half a percent; one network alone does not beat the trees.
  - No pass/fail bar was set. The figures are recorded as found.

### H7. Second round: clock steps, attention, more seeds, higher tree cap (2026-12-05)

- **What changed.** `possseq` adds one step at each clock mark (game minutes 3 to 45) that
  holds the game at that clock; every possession model is refitted and read at the clock
  step, so the 9-second read handicap of H4 to H6 is gone by construction (the clock step
  equals the checkpoint table in 100% of 27,515 player-games on points, rebounds, assists,
  threes and margin, floor minutes within 0.05). Also: two more seeds of the history-hidden
  network, the attention model, and the step-tree cap raised from 1,500 to 4,000. First-round
  files are kept with a `_v1` suffix.
- **Expected (before the runs).** In the `possnet` and `possseq` docstrings: minutes at 42
  from 0.471 to about 0.445 to 0.455, small gains elsewhere, attention level or slightly ahead.
- **Observed.**
  pinball of the final total). Best epochs: gru 12, 10 and 9 (1,390, 1,455 and 1,144 s), nohist
  12, 19 and 26, attention 12 of 16 (796 s, inside its cap). Step trees with the 4,000 cap:
  minutes 2,577 trees (1,498 at the old cap), points 1,142, rebounds 1,235, assists 573, threes
  588. BEFORE AND AFTER, GRU seed mean: minutes at 42 from 0.471 to 0.455 (3.3% better; the
  checkpoint trees are 0.453, so level), minutes 0.3% to 1.0% better at every other mark, all
  marks 0.7%; points 0.2% better, rebounds 0.2%, assists 0.2%, threes 0.2% worse; one seed moves
  by up to 1% between rounds, so only the minute-42 change is clear of seed noise. Step trees:
  minutes 4.5% better at 42, 0.5% over all marks. AGAINST THE CHECKPOINT TREES, seed mean:
  minutes 1.2% ahead at 30 and 1.7% at 36 (all three seeds), level at 42 (+0.6%, seed range
  2.5%), 0.5% behind at 24; points 0.5% ahead at 30 and 0.8% at 36; threes 0.5% to 2.6% ahead at
  every mark (all seeds); rebounds and assists level. ATTENTION (one seed): 0.7% behind the same
  GRU seed on minutes over all marks (1.4% at 36), 0.2% behind on points, level with the
  checkpoint trees; no gain. PATH CHECK with three no-history seeds: the GRU is 0.4% ahead of
  their mean on minutes over all marks, 2.7% at 36 and 0.7% at 30, level elsewhere; 0.4% ahead
  on points. Against expectation: the minute-42 figure landed in the expected band and the
  handicap is gone; I expected the seed average 2% to 3.5% ahead of the trees on minutes at 30
  to 42 and it is 1.2%, 1.7% and level; attention was expected level or a little ahead and is a
  little behind; the higher tree cap was used (2,577) but bought under 0.5% outside minute 42.
- **Decision.** Keep the clock-step input as the standard one. The GRU stays the possession
  model; attention is recorded as tried, no gain. The sequence gain is real but small: minutes
  at 30 and 36 and threes throughout.


## Part I: Markov chain of possessions (2026-12-05 and 2026-12-06)

Part I follows `docs/workplan_markov.md`. Step 1 (`nbaprops.chain`, the league-average game
played one possession at a time from counted tables) is described in that module's docstring;
its figures are the starting point of I1. Train through 2023-24, validate on 2024-25; nothing
after 2024-25 is read into a result. Season labels are ESPN's (2025 = 2024-25).

### I1. Team strength and pace for a matchup (`nbaprops.chainteams`, plan step 2)

- **Hypothesis:** giving the chain each team's ending mix on offense and defense and its pace,
  from earlier games, shrunk toward the league, plus home court, makes its games spread like
  real ones (the step 1 total was 15% too narrow) and gives a usable forecast of total, margin
  and win chance. Three ways: (a) the team's own rates, (b) the on-floor rates of the players in
  the game weighted by walk-forward predicted minutes, (c) (a) shifted by the players'
  walk-forward per-36 scoring against the team's usual (absences).
- **Built:** see the `nbaprops.chainteams` docstring: last N games plus season to date (recent
  games twice), K pseudo-possessions toward the league of the 1,230 games before the date, N and
  K chosen on 2020-21 to 2023-24; offense and defense added on the log-odds scale with home court
  and the drift since the table seasons; pace multiplies possession length. Scored on the 1,231
  regular-season games of 2024-25, every game simulated before it was played.
- **Expected (written before the first run):** game total mean miss: league chain 15.9, (a)
  15.4, regression on the same team rates 15.2, closing total 14.6. Margin: 12.7, 11.0, 10.8,
  10.4. Team points: 10.2 and 9.5. Win chance: league chain 0.693 log loss and 0.250 Brier; (a)
  0.630 and 0.220; regression 0.625 and 0.218; moneyline 0.605 and 0.210. Chain ranges too
  narrow on the total and too wide on the margin, so its pinball 1% to 3% behind the regression.
  (b) within 1% of (a), a little worse; (c) about 0.5% better than (a) on margin and team points.
  `--check`: total sd from 16.8 to 18 to 19 (real 19.8), margin sd about 18 (real 15.9, further
  off), overtime about 2.4% or lower (real 4.9%), averages within 1%. The chain lands between the
  league chain and the regression, behind the lines everywhere.
- **Observed (2026-12-05, after review; 400 games per matchup, `python -m nbaprops.chain
  --check`, about 100 seconds; a rerun repeats exactly):** settings chosen on 2020-21 to
  2023-24: last N 20, K 3000 (endings) and 1000 (pace); players K 1000 and 100. Per possession
  the team rates are weak (ending log likelihood -1.48806 league, -1.48539 team, -1.48513
  players; pace error 0.00473, 0.00361, 0.00349). Home court: made threes +1.2%, made twos
  +0.6%, free throws +1.4%, misses -1.3% on the log scale, pace level. The regression yardstick
  was rebuilt after the first run: as first built (raw points on both teams' offsets plus five
  league-drift columns) it ran 4.5 points low on the 2024-25 total; the second design (points
  against the league's recent points per team, no drift columns) was chosen inside training (fit
  2020-21 to 2022-23, checked on 2023-24) and is the yardstick; both are reported. The closing
  line is the median over books in each game's last snapshot before tip-off. Every 2024-25 game
  has one, so all rows are the same 1,231 games.

  | Mean miss / pinball | League chain | Chain, team | Chain, players | Chain, team + per-36 | Regression | Closing line |
  |---|---|---|---|---|---|---|
  | Game total | 15.89 / 5.92 | 14.57 / 5.41 | 14.39 / 5.33 | 14.56 / 5.39 | 14.55 / 5.39 | 14.14 / 5.22 |
  | Margin | 12.66 / 4.69 | 11.15 / 4.23 | 11.16 / 4.22 | 11.19 / 4.26 | 11.13 / 4.17 | 10.54 / 3.97 |
  | Team points | 10.21 / 3.78 | 9.23 / 3.42 | 9.13 / 3.39 | 9.24 / 3.43 | 9.19 / 3.41 | 8.86 / 3.29 |
  | Win: log loss / Brier | 0.692 / 0.250 | 0.621 / 0.215 | 0.619 / 0.214 | 0.611 / 0.212 | 0.613 / 0.212 | 0.582 / 0.199 |

  The first-design regression: total 15.09 / 5.58, margin 11.16 / 4.18, win 0.615 / 0.213.
  Inside 10-90 (total, margin, team points): chain, team 76%, 88%, 83% (chain, players 76%, 89%,
  83%); regression 81%, 79%, 80%; lines 79%, 81%, 80%. `--check` (real / league chain / team /
  players / team + per-36): sd of the total 19.8 / 16.8 / 18.4 / 18.7 / 19.3; sd of the margin 15.9 / 17.0 / 18.1 / 18.2 / 19.2; margins of
  20 or more 21.0% / 25.1% / 28.5% / 28.7% / 31.4%; margin of 5 or less 25.8% / 24.5% / 23.0% /
  22.7% / 21.6%; overtime 4.9% / 2.4% / 2.2% / 2.2% / 2.0%; points per team within 0.3% of real;
  fourth-period points 27.5 real against 28.4.
- **Simulation noise:** the table is one seed (42). Over seeds 42 to 45 the scores move by
  0.02 to 0.04 (sd) on the total's mean miss, 0.02 to 0.05 on the margin's and 0.002 on log
  loss. Seed means: total 14.54 team, 14.40 players, 14.54 team + per-36; margin 11.15, 11.15,
  11.21; log loss 0.622, 0.619, 0.610. Differences under about 0.5% between chain versions are
  noise.
- **Against expectation:** the total is better than expected: the players chain is 1.1% ahead
  of the regression on mean miss and on pinball, and 1.8% and 2.2% behind the closing total; the
  team chain is level with the regression (I expected the chain behind it). The margin is where
  the chain loses: 5.8% to 6.2% behind the closing spread on mean miss, 6.2% to 7.2% on pinball,
  1.3% to 2.3% behind the regression on pinball; its ranges are too wide (88% inside 10-90) and
  its predicted margins too timid (sd across games 5.9 team and 6.2 players, against 7.2 for the
  regression on the same rates and 7.9 for the spread; the team + per-36 version 8.6). Win
  chance is 5.0% (team + per-36) to 6.7% (team) behind the moneyline on log loss, level with the
  regression at best. The players version is the best chain on the total and team points (about
  1% ahead of team, beyond the noise) and level with it on the margin, against my guess of a
  little worse. The per-36 shift improves win chance by 1.5% on log loss (beyond the noise) but
  not the mean total or margin, widens every spread and overstates the home side (margin bias
  +1.2). The margin spread moved further from the real one and overtime fell, as expected.
- **Who plays is taken as known (checked in review):** inputs (b) and (c) use the players who
  appeared in the game. With the players of the team's previous game in their place, (b) scores
  14.42 on the total, 11.15 on the margin and 0.622 on log loss, so (b) does not lean on it. (c)
  does: with last game's players it is worse than no shift at all (margin 11.80, log loss
  0.641), so its gain on win chance is the knowledge of who played this game. The number of
  players who appear also rises with the final margin (correlation 0.54), which no forecast can
  know.
- **Review fixes (2026-12-05):** the closing-line yardstick first took the median over every
  "close" snapshot a game was in. Those snapshots are slate-wide, so 825 of the 1,231 games had
  in-play prices mixed in (12% of rows after tip-off). It now uses the last snapshot before
  tip-off, as `nbaprops.wide` does: total 14.09 to 14.14, margin 10.51 to 10.54, log loss 0.580
  to 0.582. The pace shrinkage weight (mean expected length) now comes from seasons before
  2024-25 only; the chain numbers moved within the simulation noise.
- **For step 3:** around its own point forecast the chain's margin misses have sd 14.2 to 14.3
  (closing spread 13.6), but one simulated matchup spreads about 17. In the seasons to 2023-24
  a period's margin falls with the margin before it in every period (slope -0.06 in the second,
  -0.05 in the third, -0.10 in the fourth; the chain has 0.00), so the score effect is not only
  in the last few minutes.
- **Decision:** keep all three ways in `nbaprops.chainteams`; the players version is proposed as
  the chain's team input for the later steps (Steve to confirm). The too-wide margins and the
  missing overtime are the score effect, which is step 3 as planned. Absences: an ahead version
  would need predicted availability.

### I2. The score in the chain (`nbaprops.chainscore`, plan step 3)

- **Hypothesis:** letting the ending mix and the possession length depend on the margin (seen
  from the side with the ball) and the time left makes the chain play close endings and
  blowouts as real teams do: the trailing side fouls and hurries threes late, the leading side
  slows down, blowouts bring on the bench. That pulls simulated margins in (step 2: sd 18.2
  against a real 15.9) and sends more games to overtime (2.2% against 4.9%).
- **Built:** see the `nbaprops.chainscore` docstring: a counted table of 11 time cells (whole
  game, finer late in period 4 and at the end of the half) by 17 margin bands; per cell, log of
  observed over expected endings and lengths, where "expected" is the step 2 chain for the same
  possessions with each team's whole-season rates (main) or its pre-game players inputs
  (variant), shrunk with K and Kp pseudo-possessions chosen on 2023-24 from tables of 2020-21 to
  2022-23, then refit on 2020-21 to 2023-24. Added to the step 2 offsets on the log-odds scale.
  Scored on the 1,231 games of 2024-25 like I1, on top of the players and team chains.
- **Expected (written before the first run):** late in period 4 the side trailing by 1 to 3
  ends more possessions in threes and shorter ones; the side leading by 1 to 6 ends far more in
  free throws (about +1 on the log scale in the last 0:24) and its other possessions run longer;
  in blowouts the leader scores a little less and plays slower. Earlier periods: a few percent.
  The pre-game control gives weaker effects for leaders. `--check`, players + score: margin sd
  18.2 to about 16.5-17 (real 15.9); margins of 20 or more 28.7% to about 24-25% (21.0%); margin
  of 5 or less 22.7% to about 24.5% (25.8%); overtime 2.2% to about 3.5-4.5% (4.9%); total sd
  about unchanged at 18.5-19 (19.8); fourth-period points about unchanged, 28.0-28.6 (27.5);
  period margin slopes from about +0.02 to -0.03 to -0.06 (real -0.05 to -0.10). League chain +
  score: margin sd about 15.5, overtime about 4%. Scores: total and team points unchanged; margin
  mean miss within 0.1 of 11.16, margin pinball 1% to 2% better (inside 10-90 from 88% to about
  83%); predicted margins a little flatter (sd 6.2 to about 5.9); win log loss 0.619 to about
  0.614; within one matchup the simulated margin spread from about 17 to about 15 (real misses
  14.2). Still about 5% behind the closing spread and the moneyline.
- **Added after the first run: net inputs.** On top of the step 2 inputs, the score table
  flattened the point margins (sd across games 6.2 to 5.1) and worsened the margin mean miss.
  The step 2 rates come from real games, where a good team spends time ahead and easing off,
  so they already carry part of the score effect, and the chain applied it again. "Net
  inputs" rebuilds the step 2 team and players inputs with the score taken out (each
  possession's ending counted as 1 over the table's factor on it, clipped to 0.2-5; length
  divided by the table's length factor), with the step 2 settings, no re-tuning. Both are
  reported. The K grid was widened down to 1 after K landed on its smallest value in the
  first run.
- **Observed (2026-12-05; seed 42, 400 games per matchup, 936,309 possessions in the fit,
  about 5 minutes for `python -m nbaprops.chain --check`; a rerun repeats exactly):** K 10
  (endings), Kp 1 (lengths); the 2023-24 log likelihood is flat from K 1 to 30 and gains 0.0058
  a possession over no table. The table, last 0:24 of period 4: the side ahead by 1 to 8 ends
  +1.2 more in free throws (log scale) and -2.9 to -4.1 in made threes (it runs the clock);
  ahead by 9 or more, more turnovers (+0.8 to +1.4); behind by 20 or more, made threes +0.5 and
  free throws -1.0. The trailing side's made twos come quicker late (length -0.2 to -0.7), the
  leader's slower from 3:00 to 0:24 (+0.2). Earlier in the game a few percent; leaders 13 or
  more ahead -0.03 to -0.16 on made twos. The pre-game control gives almost the same table.

  | Mean miss / pinball | Step 2 players | Players + score | Players + score, net inputs | Team + score, net inputs | Players + score, pre-game control | Regression | Closing line |
  |---|---|---|---|---|---|---|---|
  | Game total | 14.39 / 5.33 | 14.33 / 5.34 | 14.34 / 5.34 | 14.52 / 5.40 | 14.37 / 5.35 | 14.55 / 5.39 | 14.14 / 5.22 |
  | Margin | 11.16 / 4.22 | 11.25 / 4.20 | 11.13 / 4.16 | 11.19 / 4.19 | 11.28 / 4.21 | 11.13 / 4.17 | 10.54 / 3.97 |
  | Team points | 9.13 / 3.39 | 9.16 / 3.40 | 9.14 / 3.39 | 9.20 / 3.42 | 9.18 / 3.41 | 9.19 / 3.41 | 8.86 / 3.29 |
  | Win: log loss / Brier | 0.619 / 0.215 | 0.619 / 0.214 | 0.615 / 0.213 | 0.620 / 0.215 | 0.623 / 0.216 | 0.613 / 0.212 | 0.582 / 0.199 |

  Team + score (not net): 14.53 / 5.40, 11.27 / 4.22, 9.26 / 3.43, 0.623. League chain + score:
  15.89 / 5.91, 12.66 / 4.71, 10.21 / 3.79, 0.693. Inside 10-90 (total, margin, team points),
  net inputs: 77%, 82%, 80% (step 2 players 76%, 89%, 83%; lines 79%, 81%, 80%). Predicted
  margin sd across games: step 2 players 6.20, players + score 5.06, net inputs 5.85,
  regression 7.18, closing spread 7.87. Within one matchup the simulated margin sd is 14.3-14.4
  for every score chain (step 2: 17.2) against real misses of 14.2-14.4; total 17.0 against
  17.9. Total bias +0.76 (net inputs) against +0.27 in step 2.

  `--check` (real / step 2 players / players + score / net inputs / league chain + score): sd
  of the margin 15.9 / 18.2 / 15.2 / 15.5 / 14.2; margins of 20 or more 21.0% / 28.7% / 18.9% /
  19.9% / 16.0%; margin of 5 or less 25.8% / 22.7% / 27.7% / 27.0% / 29.7%; overtime 4.9% / 2.2%
  / 3.5% / 3.4% / 3.8%; sd of the total 19.8 / 18.7 / 18.9 / 18.8 / 16.9. Points per team by
  period: real 28.5, 28.3, 28.9, 27.5; net inputs 29.1, 28.7, 28.6, 27.5. Points per team
  113.7 against 114.3 (step 2 114.0); possessions 99.1 against 100.2. Period margin slopes
  (periods 2, 3, 4): real -0.056, -0.013, -0.061; step 2 +0.025, +0.028, +0.026; net inputs
  -0.024, -0.023, -0.082.
- **Simulation noise:** seeds 42 to 45 (score chains): sd 0.01 to 0.03 on mean miss, 0.003 to
  0.009 on pinball, 0.001 to 0.003 on log loss. Seed means, players + score with net inputs:
  total 14.39 / 5.34, margin 11.11 / 4.16, team points 9.14, win log loss 0.612; players + score
  14.38, 11.24 / 4.20, 9.19, 0.618; step 2 players (from its review) 14.40, 11.15, 0.619.
- **Review (2026-12-05):** a rerun repeats byte for byte; no leak found (the table is counted on
  2020-21 to 2023-24 only, and a 2024-25 game's net inputs are sums over earlier games). Net
  inputs were added after the first look at 2024-25, so they were checked on a season that is
  not 2024-25: table from 2020-21 to 2022-23, the 1,232 games of 2023-24 played before each was
  played (seeds 42 and 43, means).

  | 2023-24 check | Step 2 players | Players + score | Players + score, net inputs |
  |---|---|---|---|
  | Margin, mean miss / pinball | 11.17 / 4.22 | 11.27 / 4.22 | 11.13 / 4.17 |
  | Total, mean miss / pinball | 15.01 / 5.58 | 15.06 / 5.59 | 15.00 / 5.57 |
  | Win, log loss | 0.623 | 0.624 | 0.618 |
  | Predicted margin sd across games | 5.57 | 4.55 | 5.23 |

  The same order as on 2024-25, so the gain of net inputs is not a fit to the held season. Two
  things the entry did not say: the spread of team points went from 13.1 (step 2 players) to
  12.2 (net inputs) against a real 12.7, now a little narrow like the margin; and the total
  bias rises with possessions per team (99.95 to 100.19, real 99.07).
- **Against expectation:** the score pulls margins in further than expected (sd 15.2 to 15.5
  against an expected 16.5 to 17; real 15.9). Margins of 20 or more (19% to 20%) are now below
  the real 21.0%, and margins of 5 or less (27% to 28%) above the real 25.8%. Within one
  matchup the simulated margin spread (14.3 to 14.4) now equals the real misses. Overtime rose
  only to 3.4% to 3.5% (real 4.9%). The end-of-period ending stays at its table rate, so a
  leader running out the clock shows only as fewer threes. Fourth-period points are exactly
  right (27.5), but periods 1 and 2 are now 0.6 and 0.5 too high. The period 1 cells learned a
  training-season period effect that 2024-25 lacks, and the total bias rose from +0.3 to +0.8.
  On the step 2 inputs the score made the margin forecast worse (mean miss 11.16 to 11.24,
  seed means) and flattened point margins (6.2 to 5.1), because those inputs already carry
  part of the score effect. With net inputs it is the best chain on margin and win chance:
  margin 11.11 / 4.16, level with the regression (11.13 / 4.17); log loss 0.612, level with
  the regression (0.613), 1.1% ahead of step 2; total and team points unchanged. **Where it
  loses:** to the closing lines everywhere. Net inputs, seed 42: margin 5.6% behind the
  closing spread on mean miss and 4.7% on pinball; win log loss 5.7% behind the moneyline
  (seed mean 5.2%); total 1.4% and 2.2% behind; team points 3.2% and 3.0%. The pre-game control
  gives almost the same table, so leaked team strength was small. The total's spread is
  untouched (18.8 against 19.8), as expected: no shared game factor.
- **Decision:** carry players + score with net inputs forward as the chain for steps 4 to 6.
  Left for later: the end-of-period ending by score (running out the clock), a shared
  game-level scoring factor for the total, and the period 1 level. The counted table was not
  too thin (the 2023-24 likelihood is flat from K 1 to 30), so the small multinomial model the
  plan offered as a fallback was not built.

### I3. Players: who gets the stat (`nbaprops.chainplayers`, plan step 4)

- **Hypothesis:** given the five on the floor for each side and how the possession ended,
  each player's earlier share of his team's events while on the floor (catalog H2: a shot share
  carries over, slope 0.948) is enough to hand out the chain's points, rebounds, assists and
  threes. With the real lineups (stints as played) laid on the simulated clock, this is scored
  without a substitution rule.
- **Built:** see the `nbaprops.chainplayers` docstring. The team chain is players + score with
  net inputs (I2); its games play exactly as in step 3, and the player draws use their own
  generator. Per possession: the shooter of a made two or three by made-two or made-three
  shares (he gets the points, an and-one included); assisted or not by his earlier assisted
  rate, the assister from the other four by assist shares; the fouled player of a free-throw
  ending by free-throw shares; a turnover to a player with the league chance a turnover has
  one; the number of player offensive rebounds drawn from the real counts for the ending
  (training seasons), tilted by the two teams' earlier offensive-rebound rates, each to an
  offense player by offensive-rebound shares; the number of player defensive rebounds from the
  real counts for the ending and points, each to a defender by rebound shares. Team rebounds
  and team turnovers go to nobody. Shares: last N games plus season to date, shrunk toward one
  in five (one in four for assists) with K events; N and one K per kind chosen on 2020-21 to
  2023-24 by the log likelihood of the real credited player among the five. A simulated
  possession takes the real stint on the floor at the same period and seconds; a simulated
  overtime the real game did not have takes the real last five minutes of period 4.
- **Yardsticks, same rows:** the ahead model (walk-forward prediction; ranges from
  `nbaprops.simulate`, statmodel and version A); the ahead model's per-36 rate times the real
  minutes (ranges from a negative binomial fitted on the walk rows), the like-for-like
  yardstick, since the chain with real lineups knows the minutes; and the same credit draws on
  the real 2024-25 possessions (real endings, points, lineups and rebound counts), which shows
  how much of the miss is who gets the stat and how much is the team chain.
- **Expected (written before the first run):** yardsticks on the 26,331 walk-forward rows of
  the 1,231 games (computed before writing this): ahead model mean miss pts 4.50, reb 1.88,
  ast 1.31, fg3m 0.884; per-36 x real minutes 3.67, 1.59, 1.19, 0.806. Shares: N 20 to 40, K
  10 to 50 events per kind, a large likelihood gain over equal shares for shots, assists and
  defensive rebounds, smaller for free throws and turnovers. Chain with real lineups: pts 3.80,
  reb 1.63, ast 1.22, fg3m 0.82, about 3% behind per-36 x real minutes and about 15% ahead of
  the ahead model. Its ranges a little narrow (no hot or cold night for a player's share):
  inside 10-90 about 72% to 76% on points, pinball 2% to 5% behind per-36 x real minutes.
  Credit on real possessions: pts 3.0, reb 1.40, ast 1.05, fg3m 0.70. The chain's minutes miss
  the real ones by about 1 minute (clock mapping, overtime mismatches). Means per player-game:
  points within 1% of real, rebounds and assists within 3%. In games with a final margin of 20
  or more the chain is further behind per-36 x real minutes than elsewhere.
- **Observed (2026-12-05; seed 42, 400 games per matchup, `python -m nbaprops.chain --check`,
  about 7.5 minutes and 6.8 GB at its peak; the step 3 games repeat exactly with the player
  draws):** settings chosen on 2020-21 to 2023-24: N 40; K 10 events for made twos, made
  threes, free throws drawn, assists and offensive rebounds, 30 for turnovers and defensive
  rebounds; assisted rate K 10. Log likelihood per credited event against equal shares
  (-1.609): made twos -1.514, made threes -1.446, free throws -1.469, turnovers -1.544,
  offensive rebounds -1.396, defensive rebounds -1.544; assists -1.261 against -1.387 among
  four. 26,330 of 26,331 rows have a stint; 6,245 are in games with a final margin of 20 or
  more.

  | Mean miss / pinball | pts | reb | ast | fg3m |
  |---|---|---|---|---|
  | Chain, real lineups | 3.688 / 1.365 | 1.577 / 0.583 | 1.164 / 0.431 | 0.764 / 0.282 |
  | Credit on real possessions | 3.407 / 1.261 | 1.418 / 0.525 | 1.112 / 0.412 | 0.672 / 0.247 |
  | Ahead per-36 x real minutes | 3.668 / 1.361 | 1.587 / 0.578 | 1.192 / 0.426 | 0.806 / 0.279 |
  | Ahead model (statmodel range) | 4.497 / 1.649 | 1.877 / 0.684 | 1.312 / 0.469 | 0.884 / 0.305 |
  | Ahead model, version A range | 4.497 / 1.656 | 1.877 / 0.683 | 1.312 / 0.468 | 0.884 / 0.305 |

  Final margin 20 or more: chain points 3.529 / 1.303 against 3.499 / 1.305 for per-36 x real
  minutes (under 20: 3.738 / 1.384 against 3.720 / 1.379); reb 1.479 against 1.493, ast 1.099
  against 1.140, fg3m 0.725 against 0.774. Inside 10-90 (pts, reb, ast, fg3m): chain 85%, 87%,
  90%, 93%; per-36 x real minutes 79%, 88%, 92%, 94%; ahead model 86%, 89%, 91%, 94%. Chain
  minutes against real minutes: mean miss 0.41, bias -0.05 (ahead model 4.73).
  `--check`, players (real / chain / credit on real possessions): points per player-game 10.64
  / 10.69 / 10.63; rebounds 4.13 / 4.23 / 4.13; assists 2.48 / 2.49 / 2.49; threes 1.27 / 1.27
  / 1.27; turnovers 1.26 / 1.31 / 1.28; sd of points 8.80 / 8.11 / 8.25, rebounds 3.47 / 3.36 /
  3.31, assists 2.62 / 2.36 / 2.39; 30 or more points 3.8% / 2.6% / 2.8%; 10 or more assists
  2.4% / 1.3% / 1.4%; double-doubles 8.5% / 7.2% / 7.0%. A second run repeats byte for byte.
- **Against expectation (rewritten in review):** the chain is 1% to 2% behind per-36 x real
  minutes on every stat once both are scored on the same kind of point, close to the 3%
  expected. The table above compares the chain's simulated median with the yardstick's mean,
  and a median beats a mean on absolute miss for skewed counts, so it flatters the chain (0.5%
  behind on points, 0.6%, 2.3% and 5.2% ahead on rebounds, assists and threes). Like for like:

  | Chain / per-36 x real minutes | pts | reb | ast | fg3m |
  |---|---|---|---|---|
  | Mean miss, mean point | 3.742 / 3.668 | 1.614 / 1.587 | 1.212 / 1.192 | 0.819 / 0.806 |
  | Mean miss, median point | 3.688 / 3.655 | 1.577 / 1.559 | 1.164 / 1.149 | 0.764 / 0.759 |
  | Root mean square miss | 5.002 / 4.935 | 2.145 / 2.124 | 1.667 / 1.647 | 1.162 / 1.148 |
  | Pinball | 1.365 / 1.361 | 0.583 / 0.578 | 0.431 / 0.426 | 0.282 / 0.279 |

  That is 1.6% to 2.0% behind on the mean point, 0.7% to 1.3% on the median point, 1.0% to
  1.4% on root mean square miss and 0.3% to 1.2% on pinball. Against the ahead model, median
  against median, the chain is 17.3%, 14.8%, 8.1% and 7.2% ahead (mean against mean 16.8%,
  14.0%, 7.6%, 7.4%; expected about 15%), all from knowing the minutes. Its middle ranges are
  not narrow (85% inside 10-90 on points; expected 72% to 76%), but its tails are short:
  30-point games 2.6% against 3.8%, 10-assist games 1.3% against 2.4%. A player's share has no
  hot or cold night. Credit on real possessions is worse than expected (points 3.41, expected
  3.0), so even with the real team endings, who gets them is most of the chain's miss (3.41 of
  3.69 on points). Minutes are closer than expected (0.41 against about 1). Blowouts are not
  worse, against expectation: on the mean point the chain is 2.1% behind per-36 x real minutes
  on points in games with a final margin of 20 or more and 2.0% elsewhere (median point 0.6%
  and 1.0%). Rebounds run 2.5% high (the chain plays 1% more possessions, I2). **Where it
  loses:** to per-36 x real minutes on every stat and every measure scored like for like, by
  0.3% to 2.0%, and in the tails of every stat.
- **Review (2026-12-05):** a rerun of the builder's code repeated its files byte for byte. One
  scoring problem, fixed: mean miss set the chain's median beside the yardsticks' mean
  predictions. Every method is now also scored on its mean, on its median (the 50% quantile of
  its range) and on root mean square miss (three new columns in `chain_player_scores.csv`,
  printed by `--check`); no other number changed and two runs after the fix gave identical
  files. The box score read is now cut to the held games. No leak found: with every count of a
  held game and all later games wiped, that game's shares and offensive-rebound factors do not
  move (three games checked). Seed noise is small: over seeds 42 to 44 the chain's mean miss
  moves by 0.002 or less and its pinball by 0.001 or less, so the gaps above are not noise. The
  negative binomial ranges of per-36 x real minutes are narrow on points (79% inside 10-90),
  so a better-fitted range would beat the chain's pinball by a little more than shown.
- **Decision:** keep the share credit as built for steps 5 and 6. With real minutes the chain
  is 1% to 2% behind the boosted per-36 rates, so in step 6 its single-stat result will hang on
  the minutes the substitution rule gives (the ahead model misses minutes by 4.73). Left for
  later: a player-level game factor (a hot or cold night) for the short tails, which matters for
  the joint outcomes and double-doubles of step 6.

### I4. Substitutions: who is on the floor (`nbaprops.chainsubs`, plan step 5)

- **Hypothesis:** a simple rule can put five players a side on the floor through a simulated
  game well enough that the chain's minutes per player-game are as good as the ahead model's
  predicted minutes, with honest ranges: each player's usual on-floor pattern by game minute
  from his earlier games, scaled to his walk-forward predicted minutes, normalised so the team
  has five on the floor, moves only at the counted dead-ball rate, and a blowout override late
  in period 4. Plan finding 2: the hard part of a chain is minutes late in a game.
- **Built:** see the `nbaprops.chainsubs` docstring. Two rosters: the players who appeared in
  the game (the walk-forward rows, as steps 2 to 4 used; it knows who played) and the players
  from the team's earlier games (the honest pre-game roster; it does not know about late
  scratches or returns). Settings chosen on training seasons only.
- **Yardsticks, same rows (the walk-forward rows of the 1,231 games of 2024-25):** the ahead
  model's predicted minutes (ranges from `nbaprops.simulate` version A; the statmodel rows have
  no minutes range and B's equal A's) and the same predictions scaled so each team's appearing
  players sum to 240 minutes (ranges scaled alike; this knows who appeared, like the chain on
  that roster).
- **Expected (written before the first run):** yardsticks computed before writing this, on the
  26,331 rows: ahead model mean miss 4.73 minutes on its mean point, 4.70 on version A's median,
  pinball 1.766, 83.8% inside 10-90; scaled to 240 minutes, mean miss 4.51 (it gains 4.8% from
  knowing who appeared). Profile settings N 20 to 40 games, K 3 to 10 pseudo-games. Tracking
  strength about 1 per minute behind, game factor sd 0.15 to 0.3. Chain on the appeared roster:
  mean miss 4.45 to 4.55 on the median point (level with or a little ahead of the 240 scaling,
  about 4% ahead of the ahead model), pinball about 1.70, inside 10-90 78% to 84%. Chain on the
  earlier-games roster: 3% to 7% behind the ahead model (mean miss 4.9 to 5.1, bias about -0.5
  to -1 minute: players who will not play take minutes from those who do). In games with a
  final margin of 20 or more the chain does a little better against the ahead model than
  elsewhere (the override plays starters less in simulated blowouts), but only a little, since
  which game becomes a blowout is not known before it. `--check`: a team's five changes in
  9% to 10% of possessions (real 9.6%), runs of one five about 10 possessions, the first
  possession of a period has a new five in 60% to 80% (real 75.9%); sd of minutes per
  player-game about 10.5 to 11 (real 11.0); 36 or more minutes about 12% (real 12.3%); the
  five players with the most predicted minutes play fewer minutes in simulated blowouts, as
  real ones do. The team games are step 3's exactly (the rule draws from its own generator).
- **Design changes after a look at 2024-25 (disclosed):** the first version had four parts:
  swaps forced at the counted rate, a fresh five at every period break, Gumbel scale 1, and an
  earlier-games roster of the last five games with everyone available. It was run on 2024-25
  with 40 games per matchup and one setting. On the appeared roster: mean miss 4.66, pinball
  1.786, 65% inside 10-90. On the earlier-games roster: 5.37 and 2.120. Players predicted 28
  minutes or more ran 1.3 minutes low. That roster had 14.4 players a side against 10.7 who
  appear, and missed 1,049 rows of players back from an absence. Development looks on the same
  data (the rule's seconds against its own targets) led to: swaps only where the bench key is
  ahead by more than delta, alpha and tau, period-break swaps, the season-to-date roster and
  the counted appearance chances. The final settings were chosen on 2023-24 only.
- **Observed (2026-12-05; seed 42, 400 games per matchup, `python -m nbaprops.chain --check`,
  41 minutes and 7.1 GB at its peak, about 25 minutes of it the 54-setting grid; the team games
  repeat step 3 exactly; the step 1 to 4 files are unchanged):**
  - Pattern N 5, K 10 (squared error 0.1419 against 0.1872 for a flat pattern; N 5 is the
    shortest window offered).
  - Rule, chosen on 2023-24: alpha 3, delta 2, tau 0.5, sigma 0.2. Delta, tau and sigma sit at
    the low edge of their grids, but the surface is flat: pinball 1.987 to 2.120 over the 54
    settings.
  - 18.3 players a side on the earlier-games roster; 423 rows are off it (real mean 13.5
    minutes).

  | Minutes, all 26,331 rows | Mean miss (median point) | Mean miss (mean point) | RMS | Pinball | Inside 10-90 | Bias |
  |---|---|---|---|---|---|---|
  | Chain, appeared roster | 4.524 | 4.526 | 5.880 | 1.748 | 64% | -0.19 |
  | Chain, earlier-games roster | 4.994 | 5.040 | 6.684 | 1.946 | 69% | -0.09 |
  | Chain, appeared, no override | 4.490 | 4.476 | 5.889 | 1.747 | 65% | -0.15 |
  | Ahead model (version A median) | 4.702 | 4.733 | 6.216 | 1.766 | 84% | +0.04 |
  | Ahead model scaled to 240 | 4.505 | 4.507 | 5.884 | 1.683 | 82% | -0.13 |

  | Mean miss (median point) / pinball | Final margin 20+ (6,246 rows) | Under 20 | Predicted 28+ | Under 28 |
  |---|---|---|---|---|
  | Chain, appeared roster | 4.216 / 1.638 | 4.620 / 1.782 | 4.030 / 1.506 | 4.781 / 1.874 |
  | Chain, appeared, no override | 4.391 / 1.716 | 4.521 / 1.757 | 3.918 / 1.486 | 4.788 / 1.883 |
  | Chain, earlier-games roster | 4.902 / 1.912 | 5.022 / 1.956 | 4.218 / 1.603 | 5.397 / 2.124 |
  | Ahead model | 4.826 / 1.787 | 4.664 / 1.759 | 3.959 / 1.501 | 5.089 / 1.903 |
  | Ahead model scaled to 240 | 4.392 / 1.627 | 4.540 / 1.700 | 3.956 / 1.494 | 4.791 / 1.781 |

  `--check`, real / appeared / earlier games / appeared without the override:

  | Measure | Real | Appeared | Earlier games | No override |
  |---|---|---|---|---|
  | Minutes per player-game | 22.57 | 22.52 | 22.80 | 22.52 |
  | sd of minutes | 10.85 | 9.85 | 10.49 | 10.45 |
  | 36 or more minutes | 11.7% | 8.5% | 10.8% | 10.9% |
  | 40 or more minutes | 2.7% | 2.5% | 4.0% | 3.7% |
  | Under 10 minutes | 15.3% | 12.7% | 13.2% | 14.1% |
  | Top five, games decided by 20 or more | 27.7 | 27.8 | 28.0 | 30.7 |
  | Top five, other games | 31.4 | 30.7 | 30.8 | 30.9 |
  | New five, share of team possessions | 8.5% | 13.7% | 13.4% | 13.6% |
  | Run of one five (possessions) | 9.9 | 6.9 | 7.1 | 7.0 |
  | New five at a period start | 80% | 65% | 65% | 64% |
- **Against expectation:**
  - **Point forecast as expected, but no better than the 240 scaling.** On the appeared roster
    the point is 4.52: 3.8% ahead of the ahead model median against median, 4.4% mean against
    mean, 5.4% on root mean square. It is 0.4% behind the 240 scaling on mean miss and level
    on root mean square, so the gain is knowing who appeared, not the rule.
  - **Ranges much too narrow.** 64% inside 10-90 (expected 78% to 84%), 56% for players
    predicted under 28 minutes. Pinball 1.748 is only 1.0% ahead of the ahead model and 3.9%
    behind the 240 scaling. The grid chose the smallest game factor, so the missing spread is
    not the kind a factor on the target gives.
  - **The honest earlier-games roster is clearly behind.** 6.2% behind the ahead model on mean
    miss (median against median; 6.5% mean against mean; expected 3% to 7%), 7.5% on root mean
    square, 10.2% on pinball. Bias is near zero (-0.09; expected -0.5 to -1), so the appearance
    chances work on average. It is 1.6% behind in games decided by 20 or more and 7.7% behind
    in the rest.
  - **The override is right about blowouts but costs overall.** The top five play 27.8 minutes
    in simulated blowouts (real 27.7; 30.7 without it), and it wins in games decided by 20 or
    more. It costs more in the other games and plays the top players 0.76 minutes low. Without
    it the chain is 0.8% better on mean miss and level on pinball.
  - **The blowout edge is real but not the rule's.** In blowouts the chain is 12.6% ahead of
    the ahead model against 0.9% elsewhere, more than expected. The 240 scaling is also 9.0%
    ahead there, because the ahead model runs 1.1 minutes high in blowouts.
  - **Lineups churn too much.** 13.7% of team possessions start with a new five (real 8.5%);
    runs last 6.9 possessions (real 9.9); 65% of period starts have a new five (real 80%).
    Tracking the targets needs alpha 3; at alpha 1 the top players run short.
  - **Minutes spread too narrow:** sd 9.85 against 10.85; 36 or more minutes 8.5% against
    11.7%.
  - **Where it loses:** to the 240 scaling on every measure but root mean square; to the ahead
    model on the honest roster on every measure; on range width; on churn.
- **Review (2026-12-05):** three fixes, then the whole `--check` rerun twice with identical
  files and logs.
  - **Override rank.** The override ranked a player by his roster slot, but its table is
    counted by rank among the players who appeared. On the earlier-games roster (18 a side,
    about 11 available) that gave the wrong row. It now ranks among the players available in
    the simulated game. The appeared roster is unchanged to the last digit and the chosen
    settings did not change. The earlier-games roster moved from mean miss 4.992, root mean
    square 6.737 and pinball 1.957 to 4.994, 6.684 and 1.946; in games decided by 20 or more
    from 5.088 to 4.902; its top five in simulated blowouts from 29.4 minutes to 28.0 (real
    27.7).
  - **`--check` weights.** The earlier-games column weighted a row by how often its player was
    available, so likely players counted more (minutes 23.94, 36 or more 13.6%). Every row now
    weighs the same (22.80 and 10.8%).
  - **Period breaks.** New fives at period starts were counted over every period end, the last
    of the game included. They are now counted where the game goes on (66% became 65%; runs
    6.8 became 6.9).
  - **No leak found.** A game's rosters, patterns and appearance chances are the same with
    every later stint and walk-forward row removed (first, middle and last date of 2024-25).
    Nothing after 2024-25 is read and no betting line is used. The scores were recomputed
    from the row file and the yardsticks from their source files; all match.
  - **Seed noise (seed 43, same settings):** mean miss moves by 0.005 or less and pinball by
    0.001, so the gaps in the tables are not noise.
  - **Still open:** the earlier-games run's team strength is still built from the players who
    appeared (step 2); the game factor (sigma) makes the point worse as it widens the ranges,
    which is why the grid picks the smallest; the fitted hazard model was not built.
- **Decision:** carry the rule into step 6 as built, with the override. It costs 0.8% on
  minutes, but it is what makes star minutes fall in blowouts, and step 6's joint outcomes
  (a player's points with the game total) depend on that. Score step 6 on both rosters: the
  earlier-games roster is the pre-game one, and the appeared roster knows who played. The
  fitted hazard model the plan offers for a poor simple rule was not built. On its point
  measures the simple rule is level with the yardstick that knows the same roster; its faults
  are the narrow ranges and the churn. Those are what a fitted hazard model (with time on and
  off the floor) would be for, if step 6 shows lineups matter.

### I5. The whole chain, scored where it should earn its place (`nbaprops.chainwhole`, plan step 6)

- **Hypothesis:** steps 2 to 5 played together, pre-game, lose to the ahead model on single
  stats (the plan expects it) but earn their place on what only a played-out game gives:
  outcomes that move together (two teammates, a player with the game total) and chances of
  rare joint lines (double-doubles, triple-doubles); and from a point in the game they give
  the rest of it.
- **Built:** see the `nbaprops.chainwhole` docstring. One simulated game: the step 3 team chain
  (players + score, net inputs), the step 5 rule for who is on the floor, the step 4 credit
  drawn from the five the rule has on. Three pre-game runs: the earlier-games roster with
  team inputs built from the players available in each simulated game (the lead, honest
  pre-game chain; nothing knows who appeared), the same roster with the step 3 team inputs
  (its minutes repeat step 5), and the appeared roster (knows who played). From a point in
  the game: the real state after minutes 12, 24 and 36 (all period breaks), appeared roster.
  Settings of steps 4 and 5 reused; nothing re-tuned.
- **Yardsticks, same rows (26,331 walk-forward rows of the 1,231 games of 2024-25):** the ahead
  model with the ranges of `nbaprops.simulate` (statmodel, versions A and B), for single stats
  and for points+rebounds and points+rebounds+assists; `nbaprops.likelihoods` (version B) for
  double-doubles, triple-doubles and its ladder of marks; independence (the chain's own
  marginals, and version A's ranges drawn independently) for the joint outcomes; in-game, the
  saved pre-game rule, straight line, checkpoint trees, checkpoint network, the two averaged,
  step trees and the possession GRU (one seed and the seeds averaged), on the 25,722 rows the
  in-game files share with the walk rows.
- **Expected (written before the first run):** yardsticks computed before writing this: ahead
  model mean miss on its mean / version A median, pts 4.497 / 4.471, reb 1.877 / 1.849, ast
  1.312 / 1.265, fg3m 0.884 / 0.825, pts+reb 5.425 / 5.396, pts+reb+ast 5.895 / 5.864; pinball
  (A) 1.656, 0.683, 0.468, 0.305, 2.003, 2.179; inside 10-90 (A) 84%, 88%, 91%, 94%, 83%, 83%.
  Double-double: likelihoods 8.13% mean chance against a real 8.53%, log loss 0.1908, Brier
  0.0555; triple-double 0.46% against 0.57%, 0.0217, 0.00484. In-game pinball of the final
  total (pre-game rule / checkpoint trees / gru_ens): points 1.452 / 1.435 / 1.431 at 12,
  1.164 / 1.133 / 1.126 at 24, 0.822 / 0.767 / 0.757 at 36; minutes 1.591 / 1.515 / 1.506,
  1.296 / 1.162 / 1.153, 1.087 / 0.916 / 0.890.
  - Lead chain: single stats 4% to 7% behind the ahead model median against median (pts about
    4.70, reb 1.95, ast 1.33, fg3m 0.86), combined totals the same (pts+reb 5.70, pts+reb+ast
    6.15), pinball 5% to 9% behind, inside 10-90 a little low on points (78% to 82%).
  - Step 3 team inputs on the same roster within 0.3% of the lead on single stats; appeared
    roster level with the ahead model to 1.5% ahead on points.
  - Teammates (top five by predicted minutes): the chain's mean correlation of two teammates'
    points -0.02 to +0.03, the real one in the same range, rising with the chain's across bins
    but less steeply; the pair's points together within 0.3% of the chain without correlation
    on pinball and 4% to 7% behind version A drawn independently; both clearing their mark:
    the joint chance within 0.5% of the product on log loss.
  - Player with game total: the chain's mean correlation +0.15 to +0.25, the real one the same;
    the joint chance 0.5% to 2% better than the product on log loss.
  - Double-double: the chain's mean chance 6.5% to 7.5%, Brier 0.057 to 0.060, log loss 0.195
    to 0.21, behind the likelihoods; triple-double 0.2% to 0.35%, log loss 0.023 to 0.027,
    behind.
  - In-game: points between the pre-game rule and the trees (1.46 to 1.49 at 12, 1.16 to 1.19
    at 24, 0.79 to 0.82 at 36); minutes ahead of the pre-game rule, behind the trees (1.55 to
    1.60, 1.20 to 1.26, 0.96 to 1.04).
  - `--check`: player means within 2% of real; sd of points 8.0 to 8.5 (real 8.8); 30-point
    games 2.5% to 3.0% (3.8%); double-doubles 6.5% to 7.5% (8.5%); the lead run's games a
    little wider than step 3's: margin sd 15.5 to 16.0, total sd about 19.
- **Design change after a look at 2024-25 (disclosed):** the first in-game version set each
  player's target minutes so far from his pattern, so the rule made up minutes he had missed.
  A 20-games-per-matchup development run on 2024-25 gave a minutes median miss of 4.50 at
  minute 24, worse than the pre-game rule (3.45). The target so far is now the minutes so far
  (no catch-up). Nothing else changed and no setting was chosen on 2024-25.
- **Observed (2026-12-05, seed 42, 400 games per matchup; full `--check` 58 minutes, 8.9 GB
  peak, step 6 about 17 minutes):** the step 1 to 5 files are byte for byte unchanged; a rerun
  repeats every step 6 file exactly. With the step 3 team inputs on the earlier-games roster the
  minutes equal step 5's (max difference 0.0). The appeared roster's honest team inputs with
  everyone available differ from step 3's by at most 0.021 (35 players who appeared with no
  possession take their earlier rates here, the league's in step 3). The lead run's team inputs
  move little with who is available (sd 0.007 within a matchup).
  - Pre-game, mean miss of the median point (lead / step 3 inputs / appeared / ahead model /
    version A): pts 4.633 / 4.640 / 4.484 / 4.458 / 4.471; reb 1.902 / 1.902 / 1.841 / 1.852 /
    1.849; ast 1.324 / 1.326 / 1.295 / 1.267 / 1.265; fg3m 0.840 / 0.839 / 0.829 / 0.823 /
    0.825; pts+reb 5.613 / 5.611 / 5.382 / 5.409 / 5.396; pts+reb+ast 6.158 / 6.155 / 5.870 /
    5.882 / 5.864. Pinball (lead / appeared / A): pts 1.729 / 1.660 / 1.656, reb 0.712 / 0.685 /
    0.683, ast 0.493 / 0.478 / 0.468, fg3m 0.312 / 0.306 / 0.305, pts+reb 2.111 / 2.007 / 2.003,
    pts+reb+ast 2.322 / 2.196 / 2.179. Inside 10-90 (lead / appeared / A): pts 79% / 79% / 84%,
    reb 83% / 84% / 88%, ast 88% / 89% / 91%, fg3m 92% / 92% / 94%, pts+reb 73% / 74% / 83%,
    pts+reb+ast 71% / 71% / 83%. Mean point (lead / appeared / ahead): pts 4.710 / 4.539 /
    4.497. Minutes: lead 4.992, with the step 3 inputs 4.994 (step 5's exactly), appeared
    4.524 (version A 4.702).
  - Teammates (24,620 top-five pairs; 24,524 on the lead roster, where both must be available
    in 20 or more simulated games): chain correlation of points against the real one of the
    standardised misses, lead 0.000 against -0.030 (chain bins -0.104 to +0.105, real -0.042 to
    -0.007, no slope); appeared -0.084 against -0.067; ahead model misses -0.015. The pair's
    points together, pinball: lead joint 2.949, the same games with one player's shifted (no
    correlation) 2.949, version A drawn independently 2.871; appeared 2.803 / 2.800. Both clear
    their mark (real 23.4%), log loss: lead joint 0.5580, product of its single chances on the
    same games 0.5561, version A product 0.5478; appeared joint 0.5390, product 0.5339. Joint
    minus product against the real covariance of the two events around the chain's single
    chances: lead -0.0003 against -0.0056, appeared -0.0114 against -0.0103.
  - Player with the game total (12,310 rows; 12,302 on the lead roster): lead +0.165 against a real +0.177 (bins +0.078 to
    +0.253 against +0.122 to +0.250); appeared +0.174 against +0.179. He clears his mark and the
    game its median total (real 26.2%), log loss: lead joint 0.5879 against product 0.5927;
    appeared 0.5761 against 0.5816.
  - Double-double (lead / likelihoods): mean chance 7.21% / 8.13% (real 8.53%), log loss 0.1992
    / 0.1908, Brier 0.0568 / 0.0555. Triple-double 0.22% / 0.46% (real 0.57%), log loss 0.0240 /
    0.0217. Ladder Brier (lead / appeared / likelihoods): pts 0.0680 / 0.0659 / 0.0660, reb
    0.0832 / 0.0810 / 0.0807, ast 0.0497 / 0.0489 / 0.0478, fg3m 0.0972 / 0.0955 / 0.0951,
    pts+reb 0.0729 / 0.0706 / 0.0709, pts+reb+ast 0.0656 / 0.0636 / 0.0634.
  - In-game (25,722 rows), pinball of the final at 12 / 24 / 36. The chain's quantiles are
    nearly whole numbers, which pinball favours on small counts, so the table also scores every
    model with its quantiles rounded (`pinball, quantiles rounded`). Points: chain 1.451 / 1.161
    / 0.794; pre-game rule (rounded) 1.449 / 1.161 / 0.815; trees (rounded) 1.432 / 1.129 /
    0.761; gru_ens (rounded) 1.428 / 1.122 / 0.752. Minutes: chain 1.569 / 1.290 / 1.078,
    inside 10-90 61% / 58% / 51%; pre-game 1.591 / 1.296 / 1.087; trees 1.515 / 1.162 / 0.916;
    gru_ens 1.506 / 1.153 / 0.890. Threes: chain 0.259 / 0.198 / 0.118, gru_ens rounded 0.258 /
    0.196 / 0.116. Rebounds and assists: chain 0.590 / 0.466 / 0.318 and 0.407 / 0.314 / 0.198,
    trees rounded 0.586 / 0.455 / 0.306 and 0.399 / 0.305 / 0.192.
  - `--check` (real / lead / appeared): points per player-game 10.64 / 10.84 / 10.69, minutes
    22.57 / 22.80 / 22.52; sd of points 8.80 / 8.08 / 7.82; 30-point games 3.8% / 2.8% / 2.4%;
    10-assist games 2.4% / 1.4% / 1.2%; double-doubles 8.5% / 7.2% / 6.5%; triple-doubles 0.6% /
    0.2% / 0.2%. Lead games: margin sd 15.51 (real 15.87), total sd 18.79 (19.83), overtime 3.4%
    (4.9%).
- **Against expectation:**
  - Single stats lose, as expected, by a little less: lead 3.6% (pts), 2.9% (reb), 4.7% (ast),
    1.8% (fg3m) behind version A median against median; combined totals 4.0% and 5.0%; pinball
    2.3% to 6.6% behind. Ranges too narrow on points (79%) and much too narrow on the combined
    totals (73%, 71% against 83%): the short tails of steps 4 and 5 stack.
  - Honest team inputs change nothing measurable (within 0.2%), smaller than expected.
  - The appeared roster is not ahead of the ahead model (expected up to 1.5% ahead on points):
    0.3% behind on points, 2.4% on assists, level on rebounds and the combined totals. Knowing
    who played is worth about 4% on minutes, and the credit gives back 1% to 2% (step 4).
  - Teammates: the chain adds nothing. On the honest roster it puts no correlation between two
    teammates' points where the real misses have -0.030, and its pair-by-pair spread is not
    seen in reality. Its joint range for the pair is level on pinball with the same games with
    the correlation removed (2.949 both), and its joint chance 0.3% worse on log loss than the
    product of its own single chances (expected: within 0.3% and 0.5%). Version A drawn
    independently is 2.6% ahead of both on the pair's pinball. On the appeared roster the
    chain's correlation (-0.084) is near the real one measured around the chain's own forecasts
    (-0.067), but that measure includes the chain's own share errors, which push two teammates
    opposite ways; around the ahead model's forecasts the real one is -0.015. Its joint chance
    there is 1.0% worse than the product: the product of its single chances already runs low
    (21.8% on average against a real 23.3%), so lowering the joint further costs.
  - The player with the game total is where the chain earns something, as expected: correlation
    +0.165 against +0.177, rising with the real one across bins, and the joint chance 0.8%
    better than the product on log loss (1.0% on the appeared roster). The joint chance is
    0.025 above the product on average, against a real covariance of the two events of 0.027
    (appeared 0.026 against 0.026), so the gain is the right size and not a by-product of
    single chances that run low. The ahead model's own misses give the same real correlation
    (+0.174).
  - Double-doubles and triple-doubles understated, as expected: log loss 4.4% and 10.6% behind
    the likelihoods. On the ladder of marks the lead chain is 2.2% to 4.0% behind on Brier on
    every series; the appeared chain is level on points and the combined totals.
  - In-game points: level with the pre-game rule at 12 and 24 (at half-time the chain does not
    beat the pre-game rule) and 2.6% ahead at 36; 1.3%, 2.8% and 4.3% behind the trees. Minutes
    only just ahead of the pre-game rule (1.4%, 0.5%, 0.8%), far behind the trees (3.6%, 11.0%,
    17.7%) and gru_ens (up to 21%), ranges far too narrow (51% to 61% inside 10-90).
    Substitution is still the weak part (plan finding 2). Threes looked ahead of every model
    before rounding; rounded, gru_ens is level at 12 and ahead at 24 and 36.
  - `--check` as expected except the lead run's games: its team inputs barely vary, so its
    margin and total spreads are step 3's, not wider.
- **Review (2026-12-06):** a rerun of the untouched code reproduced every `chain_*` file byte
  for byte. Three scoring fixes, all in the teammate and game-total tables (`chainjoint`):
  the product of single chances and the game-total chance are now counted on the same
  simulated games as the joint chance (both players available), the pair's no-correlation
  control shifts one player's games within those same games, and each joint event reports
  joint minus product beside the real covariance of the two events. Before the fixes the
  lead chain looked 0.9% (pair's pinball) and 1.0% (joint chance) worse than independence;
  most of that was the two sides being counted on different games. Nothing else changed: the
  single-stat, combined-total, likelihood, in-game and `--check` numbers are the builder's.
  Leak check: a 2024-25 game's rosters, patterns, shares, assisted rates and team rates are
  identical with every later game removed (first, middle and last date). Seed 43 moves the
  pre-game misses by 0.008 or less, pinball by 0.002 or less and the in-game pinball by 0.001;
  the game-total joint chance is 0.9% (lead) and 1.0% (appeared) better than the product on
  seed 43, though its log loss itself moves by 0.004 with the seed (the mark is the chain's
  median total). Still one seed in the tables. In-game runs know who appeared, as noted.
- **Where the chain loses:** every single stat and combined total pre-game (1.8% to 6.6%);
  ranges too narrow; two teammates together (no better than independence and behind version A
  drawn independently); double-doubles and
  triple-doubles; in-game against the trees and the possession network on every target, by
  far on minutes. **Where it earns something:** the player with the game total, and in-game
  points at minute 36 against the pre-game rule.
- **Decision:** keep the whole chain as the joint-outcome tool for a player with the game total
  (and, later, game markets); do not use it for single stats, teammate pairs, double-doubles or
  in-game predictions, where the ahead model, `nbaprops.likelihoods` and the in-game models
  stay. Next work for the chain is where it loses most: the substitution rule (in-game minutes,
  narrow minute ranges) and the credit's short tails. Outputs: `chain_whole_scores.csv`,
  `chain_whole_joint.csv`, `chain_whole_chances.csv`, `chain_whole_ingame.csv`,
  `chain_check_whole.csv`, `chain_whole_rows.parquet`.

### I6. A fitted hazard model for substitutions (`nbaprops.chainhazard`, the plan's fallback)

- **Hypothesis:** the simple rule of I4 is poor where it matters for the chain: minute ranges
  too narrow (64% inside 10-90 on the appeared roster, 69% on the earlier-games roster, 56% for
  players predicted under 28 minutes), lineups that change about 60% too often (a new five in
  13.7% of team possessions against 8.5%), and in-game minutes far behind the checkpoint trees
  (I5). A substitution model fitted on real moves, with time on and off the floor, should give
  real churn and honest ranges, because real deviations from a player's usual minutes persist
  through a game, where the simple rule pulls every player back to his target.
- **Built:** see the `nbaprops.chainhazard` docstring. At each dead ball and period break (lineups
  at `start_stint`): a team-level logistic chance that the five changes (time cell or the period
  entered, the ending just played and who had the ball, blowout, the five's stretches, minutes
  ahead of or behind the pattern, the gap between the best bench pattern and the worst on the
  floor); the number changed from a counted table (break, blowout); who comes off and who comes on
  from two player-level logistic models fitted where the team changed (pattern share now,
  minutes in the current stretch on or off, not on yet, minutes behind the pattern, predicted
  minutes left, rank, rank by time cell, break and blowout crossings), drawn without replacement
  in proportion to the odds; a starting-five model. Five a side at all times. Fouls are not in
  it: the chain does not draw who commits a foul. Plain numpy (Newton with step halving, L2
  penalty 1). Fitted on the real possessions of 2020-21 to 2023-24 on the appeared roster; no
  setting chosen (step 5's pattern settings are reused). Plugs in where `SubRule` does, with the
  same availability draws, so both rules play the same games. Run with
  `python -m nbaprops.chain --hazard-only [--seed 43]`.
- **Yardsticks, same rows (the 26,331 walk-forward rows of the 1,231 games of 2024-25):** the
  simple rule (rerun beside it), the ahead model (version A ranges) and the 240 scaling, as in
  I4; for the whole chain the I5 numbers of the simple rule and the same yardsticks as I5.
- **Development look (2023-24 only, before the expectation; parts fitted on 2020-21 to 2022-23,
  50 games per matchup):** the first fit diverged (plain Newton on the rare period-break columns;
  the team model then never changed a five at a break); step halving fixed it. Nothing else
  changed after the look. Held-out log loss on 2023-24, model / constant: team 0.258 / 0.313, off
  0.514 / 0.604, on 0.472 / 0.568, start 0.217 / 0.691. Minutes on 2023-24, simple / hazard:
  earlier-games roster mean miss 5.080 / 5.256, pinball 1.987 / 1.995, inside 10-90 63% / 80%;
  appeared 4.618 / 4.697, 1.795 / 1.761, 60% / 81%; a new five in 13.3% / 9.1% of team
  possessions (real 8.3%), runs 7.2 / 9.8 (10.1), at breaks 64% / 84% (77%).
- **Expected (written 2026-12-06 before any 2024-25 run):**
  - Minutes, earlier-games roster (the lead): mean miss of the median 5.10 to 5.20 (2% to 4%
    behind the simple rule's 4.994, 8% to 11% behind the ahead model's 4.702); pinball 1.92 to
    1.97 (level with the simple rule's 1.946 within 1%, about 9% to 11% behind the ahead model's
    1.766); inside 10-90 78% to 82% (simple 69%, ahead model 84%), 76% to 80% for players
    predicted under 28 minutes; bias +0.3 to +0.5.
  - Appeared roster: mean miss 4.57 to 4.62 (1% to 2% behind the simple rule's 4.524 and the 240
    scaling's 4.505); pinball 1.71 to 1.73 (1% to 2% ahead of the simple rule's 1.748 and of the
    ahead model, 2% to 3% behind the 240 scaling's 1.683); inside 10-90 79% to 83%.
  - `--check`: a new five in 8.5% to 9.5% of team possessions (real 8.5%), runs 9.5 to 10.5
    possessions (9.9), a new five at 80% to 86% of period breaks (80%), sd of minutes 11.0 to
    11.6 (10.85), top five in simulated blowouts 27.5 to 29 minutes (27.7).
  - Whole chain, lead run: single stats 0.3% to 1% worse than with the simple rule on the median
    point (pts 4.65 to 4.68 against 4.633), pinball level to 1% better; points inside 10-90 81%
    to 83% (79%), combined totals 76% to 79% (73%, 71%) with pinball 1% to 2% better. Player with
    the game total: correlation +0.16 to +0.18 (simple +0.165, real +0.177), joint minus product
    +0.022 to +0.028 (real +0.027), joint chance still about 0.8% better than the product.
    Teammates: correlation of points -0.01 to -0.03 (simple 0.000, real -0.030).
  - In-game minutes pinball at 12 / 24 / 36: 1.52 to 1.56 / 1.22 to 1.27 / 0.98 to 1.05 (simple
    1.569 / 1.290 / 1.078, trees 1.515 / 1.162 / 0.916), inside 10-90 70% to 80% (simple 61% /
    58% / 51%); still behind the trees after minute 12. In-game points about as with the simple
    rule. Seed 43 moves the minutes measures by 0.01 or less.
- **Observed (2026-12-06; seed 42, 400 games per matchup; `--hazard-only` 53 minutes, 13.7 GB
  peak; every existing `chain_*` file byte for byte unchanged; the simple rule rerun beside it
  repeats its I4 numbers exactly; both rules play the same games):** the fit on 2020-21 to
  2023-24 has 1,876,740 team decision points (9.47% with a change); log loss per row, model /
  constant: team 0.259 / 0.313, off 0.509 / 0.600, on 0.477 / 0.568, start 0.228 / 0.691.

  | Minutes, all 26,331 rows | Mean miss (median) | Mean miss (mean) | RMS | Pinball | Inside 10-90 | Bias |
  |---|---|---|---|---|---|---|
  | Simple rule, earlier-games roster | 4.994 | 5.040 | 6.684 | 1.946 | 69% | -0.09 |
  | Hazard rule, earlier-games roster | 5.162 | 5.155 | 6.840 | 1.966 | 85% | +0.32 |
  | Simple rule, appeared roster | 4.524 | 4.526 | 5.880 | 1.748 | 64% | -0.19 |
  | Hazard rule, appeared roster | 4.606 | 4.591 | 6.000 | 1.733 | 85% | -0.04 |
  | Ahead model (version A) | 4.702 | 4.733 | 6.216 | 1.766 | 84% | +0.04 |
  | Ahead model scaled to 240 | 4.505 | 4.507 | 5.884 | 1.683 | 82% | -0.13 |

  - Predicted under 28 minutes, inside 10-90: hazard 83% / 84% (earlier / appeared), simple 60%
    / 56%. Final margin 20 or more, mean miss of the median: hazard 5.223 / 4.509, simple 4.902 /
    4.216; under 20: 5.143 / 4.636 against 5.022 / 4.620. Predicted 28 or more, appeared: hazard
    3.993 (bias -0.07), simple 4.030 (-0.76).

  | `--check` | Real | Simple, earlier | Hazard, earlier | Simple, appeared | Hazard, appeared |
  |---|---|---|---|---|---|
  | sd of minutes | 10.85 | 10.49 | 11.63 | 9.85 | 11.25 |
  | 36 or more minutes | 11.7% | 10.8% | 12.9% | 8.5% | 11.1% |
  | Under 10 minutes | 15.3% | 13.2% | 16.9% | 12.7% | 16.6% |
  | Top five, games decided by 20 or more | 27.7 | 28.0 | 29.0 | 27.8 | 28.9 |
  | Top five, other games | 31.4 | 30.8 | 30.8 | 30.7 | 30.8 |
  | New five, share of team possessions | 8.5% | 13.4% | 9.1% | 13.7% | 9.0% |
  | Run of one five (possessions) | 9.9 | 7.1 | 9.8 | 6.9 | 9.9 |
  | Run of one five, real counted as the rules count (Review) | 10.4 | 7.1 | 9.8 | 6.9 | 9.9 |
  | New five at a period break | 80% | 65% | 83% | 65% | 83% |

  - Whole chain, lead run, hazard against simple (I5), mean miss of the median / pinball / inside
    10-90: pts 4.636 / 1.725 / 82% (4.633 / 1.729 / 79%), reb 1.912 / 0.714 / 86% (1.902 / 0.712
    / 83%), ast 1.321 / 0.491 / 90% (1.324 / 0.493 / 88%), fg3m 0.843 / 0.312 / 92% (0.840 / 0.312
    / 92%), pts+reb 5.649 / 2.108 / 81% (5.613 / 2.111 / 73%), pts+reb+ast 6.195 / 2.314 / 80%
    (6.158 / 2.322 / 71%). Appeared roster pts 4.475 / 1.650 / 83% (4.484 / 1.660 / 79%).
  - Teammates (lead): correlation -0.027 against a real -0.028 measured around the chain's own
    forecasts (simple 0.000 against -0.030; around the ahead model's forecasts the real one is
    -0.015); pair's pinball 2.930, shifted control 2.930, version A drawn independently 2.871; both clear:
    joint 0.5570 against product 0.5545. Player with the game total: +0.166 against +0.177, joint
    0.5882 against product 0.5921 (0.7% better), joint minus product +0.0252 against a real
    +0.0268. Double-double 7.91% (simple 7.21%, real 8.53%), log loss 0.1978 (simple 0.1992,
    likelihoods 0.1908).
  - In-game pinball at 12 / 24 / 36: minutes 1.572 / 1.309 / 0.999 (simple 1.569 / 1.290 / 1.078,
    trees 1.515 / 1.162 / 0.916), inside 10-90 84% at each (simple 61% / 58% / 51%); points
    1.451 / 1.162 / 0.779 (simple 1.451 / 1.161 / 0.794, trees rounded 1.432 / 1.129 / 0.761).
  - Seed 43 (same fit): minutes misses within 0.003 and pinball within 0.0012; whole chain within
    0.006 and 0.002; in-game minutes pinball within 0.0008; game-total joint 0.8% better than the
    product.
- **Against expectation:**
  - Point loss as expected: earlier roster 3.4% behind the simple rule and 9.8% behind the ahead
    model; appeared 1.8% behind the simple rule, 2.2% behind the 240 scaling, 2.0% ahead of the
    ahead model. Pinball as expected on the earlier roster (1.0% worse), a little short on the
    appeared one (0.9% better, expected 1% to 2%).
  - Ranges wider than expected: 85% inside 10-90 on both rosters (expected 78% to 83%), a little
    wider than the ahead model's 84%. Coverage is bought with a worse point, so pinball barely
    moves.
  - Churn as expected (9.1% against 8.5%, breaks 83% against 80%; runs 9.8 against 10.4 once
    the real run is counted as the rules count theirs, see Review, not 9.8 against 9.9).
  - Blowouts are the worst split: 6.5% and 7.0% behind the simple rule in games decided by 20 or
    more (2.4% and 0.3% elsewhere). Its top five play 29.0 minutes in simulated blowouts (real
    27.7): the fitted blowout terms pull stars less than the override does. sd of minutes 11.63,
    above the expected 11.0 to 11.6.
  - Whole chain: single stats move by 0.6% or less, as expected, but the wider combined-total
    ranges (80% to 81% against 71% to 73%) give only 0.1% and 0.3% on pinball (expected 1% to 2%).
  - Teammates: the correlation is no longer zero, but its size is not shown to be right (-0.027
    against -0.028 around the chain's own forecasts, which carry the chain's own share errors,
    and -0.015 around the ahead model's); the pair's pinball still equals the shifted control and
    the joint chance is still 0.45% behind the product, so I5's teammate result stands. The game-total gain is unchanged. Double-doubles move toward real.
  - In-game minutes: level with the simple rule at 12 (expected 1.52 to 1.56), 1.5% worse at 24
    (expected 1.22 to 1.27), 7.3% better at 36 (in range), still 3.8% to 12.7% behind the trees.
    It is not seed noise; the Review gives the likely cause, and the in-game point (median miss)
    is worse than the simple rule's at all three checkpoints.
- **Where it loses:** the minutes point forecast on both rosters, blowouts, pinball on the
  earlier-games roster, in-game minutes at minute 24, and every in-game target against the trees.
  **Where it wins:** churn, range coverage (every split), the top players' minutes on the appeared
  roster, double-doubles, in-game minutes pinball at 36 (from the ranges, not the point).
- **Decision:** keep both rules. Steve's decision (2026-12-06): pre-game, the hazard rule is the
  one to use (`chain_hazard_whole_*`); in-game, the simple rule (`chain_whole_ingame.csv`). The
  code is unchanged: `--check` still writes the simple rule's files and every earlier output. The
  hazard rule (`--hazard-only`) is the one to use where ranges and lineups matter more
  than the point: combined-total ranges and late in-game minutes. Not done: a version that keeps
  its churn and ranges without the point loss (the two changes the Review names: the true
  minutes behind the pattern at an in-game start, and a team term for how many of the top five
  are on the floor in a blowout; then a stronger pull to the predicted minutes), fouls (not in
  the chain). No design change followed a look at 2024-25. Outputs: `chain_hazard_scores.csv`,
  `chain_hazard_check.csv`, `chain_hazard_fit.csv`, `chain_hazard_rows.parquet`,
  `chain_hazard_whole_{scores,joint,chances,ingame,check}.csv`, `chain_hazard_whole_rows.parquet`
  (seed 43: `_s43` and `chain_hazard_whole_s43_*`).
- **Review (2026-12-06):** a rerun of the untouched code at seed 42 (`--hazard-only`, 52 minutes,
  13.7 GB) reproduced all ten `chain_hazard_*` seed-42 files byte for byte and left every other
  `chain_*` file unchanged. The default path with the new `chainwhole` options unused
  (`--check --reuse-step5`) was also rerun: the step 3 and step 6 files came out byte for byte
  the same. The minutes table and the splits recomputed from `chain_hazard_rows.parquet` match. No leak found: the fit reads the possessions, stints and
  walk-forward rows of 2020-21 to 2023-24 only (patterns from earlier games, walk-forward
  predicted minutes), no line, nothing after 2024-25; in a simulated game the rule uses only the
  simulated state (score, seconds, stretches, who is available), never the real margin or who
  appeared; the in-game start reads stints that began before the checkpoint. The held-out log
  loss on 2023-24 was refitted independently and matches (0.258 / 0.514 / 0.472). A new test
  plays one game through the fitting code and through the rule and finds the same state after
  every possession and the same model columns, so before the game the rule sees what the fit
  saw. Findings, with one fix to the scoring and no change to the model:
  - **Run length was not counted like for like (fixed here; the same holds in I4 and I5).** The
    real run of one five (9.9) counts each team's first five of a game as the start of a run; the
    rules' counters do not. Counted the rules' way the real run is 10.4 possessions, so the hazard
    rule's 9.8 to 9.9 is about 5% short (in line with its 9.1% of possessions against 8.5%), not
    level, and the simple rule's 6.9 to 7.1 is a third short. `chain_hazard_check.csv` has a new
    row with the real run counted the rules' way; every other row and file is unchanged (the
    step 5 half was rerun for seeds 42 and 43: scores, fit and rows byte for byte the same).
  - **Teammates: the wording overstated.** The real -0.028 is measured around the chain's own
    forecasts and carries the chain's own share errors (the I5 review's point); around the ahead
    model's forecasts the real correlation is -0.015, about half the chain's -0.027. The scored
    results (pair pinball equal to the shifted control, joint chance 0.44% behind the product)
    say the correlation adds nothing. Text corrected above.
  - **Blowouts.** About half of the 6.5% and 7.0% gap in games decided by 20 or more is the
    point used: mean against mean the hazard rule is 3.3% and 3.2% behind there (its ranges are
    wide and skewed, and the median is the wrong point for a blowout nobody knew was coming). The
    rest is the top five: in real blowouts the hazard median is 3.1 / 2.3 minutes high for them
    (earlier / appeared) against the simple rule's 2.4 / 1.4, and in the other games 0.5 / 0.4
    low against 1.2 / 1.0 low. So the simple rule wins blowouts by running its top players low
    everywhere. Inside simulated blowouts the hazard rule's top five do play too much (29.0
    against 27.7), and the cause is in the team part: it has no term for who is on the floor in
    a blowout. On 2023-24 (parts fitted on the three seasons before), at period-4 dead balls with
    a margin of 20 to 24 and four or five of the top five on the floor it gives a change 6.9% of
    the time where the real rate is 12.5% (25 or more: 6.6% against 11.3%), and with at most one
    of them on it gives 6.4% against a real 4.6%. Not changed: a new term is a design change
    after the 2024-25 run.
  - **In-game.** The pinball figures hide a worse point. Median miss of final minutes at 12 / 24
    / 36: hazard 4.200 / 3.529 / 2.730, simple 4.046 / 3.291 / 2.718, the pre-game rule 4.236 /
    3.449 / 2.940, trees 4.036 / 3.096 / 2.467. So the hazard rule is 3.8% and 7.3% behind the
    simple rule's point at 12 and 24 (behind the pre-game rule at 24) and level at 36; its
    pinball holds up only through its ranges. Likely cause, a mismatch between fit and use:
    `chainwhole.start_rule` sets the pattern seconds so far equal to the seconds so far (I5's
    choice for the simple rule), so minutes behind the pattern start at zero, but the fit saw the
    true figure and uses it: a player behind his pattern is less likely to come on (-0.076 per
    minute; he stays behind), while predicted minutes not yet played pull the other way
    (+0.017). With the reset only the second is left, so a player who has played more than usual
    by the checkpoint is pulled back toward his pre-game minutes instead of carrying on. On
    2023-24 real moves the reset costs the who-comes-on part 0.4%, 1.1% and 1.1% of log loss after
    minutes 12, 24 and 36 and 6% at the half-time break itself. Not shown to be the whole cause
    (no in-game run was made with the true figure). Not changed: the reset was the stated design
    before the run; using the true pattern seconds at the start is the first thing to try.
  - Seed 43: the hazard rule's minutes misses move by 0.0032 or less (the simple rule's by
    0.0055), the check table by 0.013 or less.
  - Smaller points: the earlier-games loss is 3.4% median against median and 2.3% mean against
    mean (5.155 against 5.040); `--hazard-only` chooses the step 4 share settings again on the
    training seasons (the same values), it does not read them from a file.

## Part J: joint outcomes without the chain (2026-12-06)

Part J tries two cheap ways to get outcomes that move together before a game while keeping the
ahead model's forecast for every player (`nbaprops.gamesim`). The chain of Part I rebuilds each
stat line from possessions and lost on single stats; it earned its place on one joint outcome, a
player's points with the game total (I5, I6). Fitted on the walk fold (2020-21 to 2023-24),
drawn and scored on 2024-25; nothing after 2024-25 is read. The rows have only the players who
appeared, as in versions A and B, so both versions know who played; the chain's lead run did
not (its appeared-roster run did, and both are shown).

### J1. G, game-linked draws (`nbaprops.gamesim`, version G)

- **Hypothesis:** the dependence between players and with the game can be added to version B
  without touching any player's range: draw all players of a game, and the two teams' points,
  together through a Gaussian copula over their normal scores, with correlations read from the
  walk fold's misses. It should match the chain on the player with the game total, get two
  teammates right (where the chain added nothing), and keep A and B's single stats.
- **Built:** see the `nbaprops.gamesim` docstring. Normal scores of every walk row's real
  minutes and stats under version A's ranges (stats given the real minutes, as B's copula), and
  of every team's real points under a team forecast of its own. Per game one correlation matrix
  over both teams' points and five scores per player: the teams' correlation, a player's score
  with his team's and the opponents' points by channel and predicted-minutes tier, two players'
  scores by teammates or opponents, channel pair and tier pair (15 x 15 tables), B's copula
  within a player. Made positive definite where needed. Drawn as x = x0 + (L - L0) eps, so with
  no links G is B exactly (same seed; tested) and with links each score keeps its law.
  - **Team forecast (no line):** the team sum of the ahead model's player forecasts is not
    usable (walk fold: team points miss 13.4 to 14.0 against 10.0 for a constant, game total 21
    to 22; summed predicted minutes have sd 25 around 240 because every player who appeared has
    a row). A team's points are drawn from a blend fitted on the walk fold: 10.07 + 0.592 x
    chainteams' plain regression (out of season on the walk fold; for 2024-25 exactly the
    chainteams yardstick) + 0.321 x the players' predicted points per 240 predicted minutes;
    range from the walk fold's residuals. A game total is the sum of its two teams' draws.
  - A faster engine for the counts (`draw_given`): simulate.draw with its random numbers handed
    in, counts read from a cdf table; equal to simulate.draw draw for draw (tested), 12 times
    faster.
- **Yardsticks, same rows (the 26,331 walk-forward rows of the 1,231 games of I4 to I6, the
  chain's top five and pairs):** versions A and B drawn here on the tuned predictions with the
  same blocks, the stored `nbaprops.simulate` A and B (untuned file, as I5), the chain (hazard
  rule, Steve's pre-game choice, and simple rule; earlier-games and appeared rosters),
  `nbaprops.likelihoods` (version B) for double-doubles and triple-doubles, chainteams'
  regression (14.55), the chain players version (14.39) and the closing total (14.14, yardstick
  only) for the game total.
- **Development look (2023-24 only, fitted on 2020-21 to 2022-23, 1,000 draws, before the
  expectation):** a first G with separate factors per channel (team-points loading, game and
  team factors, a teammate term for each of minutes and the four stats on its own) put +0.007
  between two teammates' points against a real -0.017: it left out the links between one
  player's minutes and a teammate's points rate (-0.05 on the walk fold). Replaced by the whole
  game matrix above (disclosed design change; nothing chosen on 2024-25). The final G on
  2023-24: teammates' points -0.018 against -0.017, player's points with the game total +0.167
  against +0.176, joint minus product +0.027 against a real covariance +0.027, but the joint
  chance 0.07% worse than the product on log loss (the single chances are off in level: product
  22.9%, real 24.1%, joint 25.6%). Team sums of players' points are too wide under independence
  (A 88% inside 10-90), not too narrow; G 87%. One game (2023-24) had no team forecast (league
  mean used); none expected in 2024-25.
- **Expected (written 2026-12-06 before any 2024-25 run):**
  - Single stats and combined totals equal B's within Monte Carlo noise (pinball within 0.2%,
    inside 10-90 within half a point); A and B drawn here on the tuned file within 1% of the
    stored ones (points mean miss of the median 4.45 to 4.48, pinball 1.65 to 1.66).
  - Teammates' points: simulated -0.015 to -0.025 against a real (around A's ranges) -0.015 to
    -0.025; the pair's pinball within 0.1% of the shifted control and 0% to 0.2% ahead of A
    drawn independently; both clear their mark: joint within 0.2% of the product.
  - Player with the game total: +0.15 to +0.18 against a real +0.17 to +0.18; joint minus
    product +0.024 to +0.030 against a real +0.025 to +0.029; joint log loss within 0.3% of the
    product (not the chain's 0.7% to 0.8% gain over its own product) but below the chain's own
    0.588 in absolute terms, 0.575 to 0.585, because A's single chances are better.
  - Opponents' points +0.01 to +0.03; teammates' minutes +0.18 to +0.22 and opponents' +0.14 to
    +0.18 against real +0.24 to +0.26 and +0.19 to +0.21 (understated by about a fifth).
  - Double-doubles and triple-doubles as B: log loss within 0.5% of the likelihoods.
  - Team forecast: game total mean miss 14.3 to 14.6, pinball 5.30 to 5.40, inside 10-90 78% to
    82%; team points 9.1 to 9.3; margin 11.0 to 11.3.
  - Each team's sum of its players' points: A and B 86% to 89% inside 10-90 (too wide); G about
    one point narrower and 0.3% to 0.6% better on pinball; mean miss 13 to 14 for every version,
    far behind the team forecast (about 9.2).
  - Seed 43: pinball within 0.002, correlations within 0.005, joint log loss within 0.002.
  - Cost: about 5 minutes per seed for all six versions at 2,000 draws, 6 to 9 GB at the peak.
- **Observed (2026-12-06; 2024-25, 26,331 rows of 1,231 games, 2,000 draws, seed 42 with seed
  43 beside; `python -m nbaprops.gamesim` 289 s and 288 s, 7.8 GB peak resident; 45 of 1,231
  game matrices made positive definite, largest entry change 0.021).** Outputs
  `data/tidy_long/gamesim_*` and `gamesim_s43_*`. Chain numbers are from the stored
  `chain_hazard_whole_*` (hazard rule) and `chain_whole_*` (simple rule) runs, earlier-games
  roster ("lead") and appeared roster as named; the walk-forward file, and so A, B, G and R,
  has rows only for players who appeared.
  - Single stats, pinball (mean miss of the median in brackets):

    | Series | A | B | G | R total band | stored A | chain hazard, lead | chain hazard, appeared |
    |---|---|---|---|---|---|---|---|
    | Minutes | 1.763 (4.695) | 1.763 (4.695) | 1.763 (4.696) | 1.756 (4.677) | 1.766 (4.702) | 1.967 (5.165) | 1.733 (4.606) |
    | Points | 1.655 (4.470) | 1.655 (4.470) | 1.654 (4.468) | 1.649 (4.455) | 1.656 (4.471) | 1.725 (4.636) | 1.650 (4.475) |
    | Rebounds | 0.683 (1.848) | 0.683 (1.848) | 0.683 (1.848) | 0.683 (1.848) | 0.683 (1.849) | 0.714 (1.912) | 0.685 (1.848) |
    | Assists | 0.468 (1.264) | 0.468 (1.265) | 0.468 (1.265) | 0.468 (1.265) | 0.468 (1.265) | 0.491 (1.321) | 0.475 (1.286) |
    | Threes | 0.305 (0.824) | 0.305 (0.824) | 0.305 (0.824) | 0.305 (0.824) | 0.305 (0.825) | 0.312 (0.843) | 0.306 (0.826) |
    | Pts+reb+ast | 2.177 (5.860) | 2.177 (5.862) | 2.177 (5.860) | 2.171 (5.855) | 2.179 (5.864) | 2.314 (6.195) | 2.174 (5.878) |

    Inside 10-90: A, B and G within 0.1 point of each other on single stats (B and G 83.4% on
    pts+reb+ast against A's 82.5%, B's copula); R 84.5% on points against 83.9%.
  - Player's points with the game total (12,310 top-five rows): simulated correlation G +0.166,
    real +0.179 around G's ranges (+0.187 around the ahead model's points). Clears his mark and
    the game its median total: G's joint minus product +0.027 against a real covariance +0.028;
    log loss joint 0.5948 against product 0.5999 (0.85% better; seed 43 0.5966 against 0.6017).
    The chain: hazard lead 0.5882 against 0.5921 (0.7%), hazard appeared 0.5760 against 0.5807
    (0.8%), simple lead 0.5879 against 0.5927 (0.8%). Absolute log losses are not comparable
    with the chain's: the player's mark is the same (the ahead forecast, floor plus a half) but
    the game's mark is each version's own median total (real rate 28.0% here, 26.0% to 26.2% in
    the chain runs). Review, below, has the same events for A, B, G and R.
  - Two teammates (24,620 top-five pairs): real correlation of points around A's ranges -0.010
    (-0.015 around the ahead model's points); G -0.019. Pair-sum pinball: A drawn independently
    2.8630, G 2.8598 (0.11% better), G's shifted control 2.8610; chain hazard appeared 2.7922
    (shifted 2.7913), hazard lead 2.9305. Both clear their mark: G joint 0.5466 against product
    0.5463, joint minus product -0.0034 against a real -0.0019; the chain appeared 0.5354 against
    0.5316.
  - Other pairs (top five), G against real: opponents' points +0.023 against +0.021; teammates'
    minutes +0.191 against +0.212; opponents' minutes +0.156 against +0.152; player's points
    with his team's +0.209 against +0.232, with the opponents' +0.057 against +0.050.
  - Team forecast (no line): team points mean miss 9.10 (pinball 3.37, 80% inside 10-90), game
    total 14.40 (5.32, 81%), margin 10.99 (4.12, 79%), win log loss 0.601. Yardsticks: chain
    players 14.39 total and 11.16 margin, chainteams regression 14.55 and 11.13, closing total
    14.14 and spread 10.54 (yardsticks only, never inputs).
  - Team sum of the players' points against the team's actual points: A and B mean miss 14.13,
    pinball 5.346, 87.1% inside 10-90; G 14.17, 5.321 (0.5% better), 85.7%.
  - Double-doubles (log loss): likelihoods 0.1908, A 0.1907, B 0.1905, G 0.1904; chain hazard
    lead 0.1978, appeared 0.1911. Triple-doubles: likelihoods 0.0217, A 0.0219, B and G 0.0217
    to 0.0218; chain 0.0237 to 0.0240.
  - Seed 43: pinball within 0.0008 (A, B and G), correlations within 0.001, joint log loss
    shifts by 0.0018 for every version alike (gain over the product unchanged), game total 14.41.
- **Against expectation:**
  - G beats its own product on the joint chance by 0.85%, about the chain's gain (expected
    within 0.3%). The dependence is right in size on both seasons; the gain differs because the
    single chances are too low on 2024-25 (he clears his mark 45.7% against a real 48.6%, the
    game its median 50.0% against 52.0%; product 22.9% against 25.2% for the product of the
    real rates; joint 25.6% against a real 28.0%), so adding the positive dependence moves the
    joint toward the truth, where on 2023-24 it overshot. About two thirds of the gain is the
    level of the single chances, not the dependence (Review: 0.27% with the single chances
    levelled).
  - The real teammate dependence around A's ranges is -0.010, not -0.015 to -0.025; G
    overstates it by about 0.009 (it was fitted on scores around A's ranges, so the walk fold
    had -0.017 and 2024-25 is weaker). Teammates' minutes are 0.21 in 2024-25, not 0.25; G is a
    tenth under, not a fifth; opponents' minutes are right.
  - The chain's appeared-roster run is not behind A on every single stat: level on points,
    rebounds and the combined totals, 1.7% ahead on minutes pinball (it shares 240 minutes among
    the players who appeared, which A cannot). The expectation's 2% to 7% holds for the lead run
    only.
  - The game total's pinball 5.32 and team points 9.10 are at the good end; the margin 10.99 is
    better than expected (11.0 to 11.3) and better than the chain and regression.
- **Where G loses:** to R on single stats (0.3% to 0.4% on points and minutes), on the pair sum
  and team sums (R calibrates; G keeps A's ranges by design); to the chain's appeared-roster run
  on minutes, on the top-five pair sum (2.79 against 2.86) and on both-teammates-clear log loss
  in absolute terms (0.535 against 0.547; the chain's single chances for the pair are better
  levelled, 22.8% against A's 20.9% and a real 23.3%). It adds nothing for two teammates.
- **Decision:** keep G as the joint layer on top of version B: it leaves every player's range
  as B's (so it agrees with `likelihoods` and the weekly sheet), matches the size of the chain's
  dependence on a player with the game total at a fraction of the cost (5 minutes against 53;
  log loss on the same events as the chain is not measured yet, see Review), and gets the margin
  and opponents right. Not wired into `likelihoods` or the weekly sheet yet; that is Steve's call.
  Open: the team forecast and the team sums of the players' forecasts disagree (14.2 against
  9.1 mean miss), and the copula is linear (no blowout-minutes tail).

- **Review (2026-12-06):** a rerun of the untouched code at seed 42 (285 s) repeated all eight
  `gamesim_*` files byte for byte; after the one addition below, seeds 42 and 43 and the
  development look (1,000 draws) repeated every existing file again. No code defect and no leak:
  - **Fold discipline.** The minutes grid, spreads, copula, normal scores, the blend and its
    residual quantiles, every link cell, R's pool and its band cut points come from 2020-21 to
    2023-24 rows only; no line is read; nothing after 2024-25 is read. The regression inside the
    team forecast is out of season on the walk fold (each walk season fitted on the other
    three), so its walk residuals are not too narrow. The blend's three coefficients are
    in-sample there: residual sd 11.56 against 11.59 with each season left out (0.2%; 2024-25
    11.41). The rows, the top five and the ahead forecasts equal the chain's (26,331 rows,
    12,310 top-five rows, predictions identical).
  - **Who appeared.** The players' term of the team forecast uses the rows of players who
    appeared, so the forecast knows absences (tip-off knowledge, as the closing line has; not a
    day ahead). That is its edge over the regression: the same fit without the term gives a game
    total of 14.58 and a margin of 11.16. It does not come from deep-bench rows (with each team's
    eight highest predicted minutes only: 14.47 and 10.94). But the list of who appeared is not
    innocent: the number of rows in a game has correlation +0.63 with the size of the final
    margin (benches empty in blowouts). Every "appeared" number here and in Part I has that.
  - **Marginals.** With no links G is B draw for draw (test). With links each of the five
    scores stays standard normal and a player's own block stays B's, except in the 45 games
    whose matrix was repaired: there an entry of a player's own block moves by 0.005 at most
    (his minutes with his own stats 0.002) and the two teams' pair by 0.010; the mean of points
    in those rows moves by -0.005 (seed noise 0.04). "Equal to B" is within 0.04% on pinball
    (threes), not 0.03%; text corrected.
  - **The gain over the product is mostly level.** At the median marks the single chances ran
    low in 2024-25 (table above, corrected). A constant at the event's real rate scores 0.5931;
    G's joint 0.5948, its product 0.5999. With the single chances moved to their real rates (one
    constant each on the logit scale; a diagnostic fitted on 2024-25) the product scores 0.5948
    and the joint 0.5932: the dependence is worth 0.27%, not 0.85%. Recalibrated on the same
    rows with two numbers, joint and product score the same (0.5930, 0.5928): at a median mark
    the dependence adds about +0.027 to every row and says nothing about which rows.
  - **The same events for every version (added: `chainjoint.fixed_mark_events`, files
    `gamesim[_s43|_dev]_fixed.csv`).** A player's points over 9.5, 14.5, 19.5, 24.5 and 29.5 with
    the game total over 215.5, 225.5 and 235.5, top-five rows, 15 events pooled (184,650
    row-events; marks set before the table was run). Log loss, joint / product:

    | Season | A | G | R none | R total band | R margin band |
    |---|---|---|---|---|---|
    | 2024-25 (real rate 21.2%) | 0.3879 / 0.3878 | 0.3860 / 0.3877 | 0.3859 / 0.3878 | 0.3864 / 0.3885 | 0.3863 / 0.3881 |
    | 2024-25, seed 43 | 0.3884 / 0.3882 | 0.3865 / 0.3883 | 0.3859 / 0.3879 | 0.3865 / 0.3886 | 0.3864 / 0.3882 |
    | 2023-24, development look (22.0%) | 0.3948 / 0.3946 | 0.3958 / 0.3947 | 0.3964 / 0.3951 | 0.3961 / 0.3949 | 0.3971 / 0.3955 |

    In 2024-25 G's joint is 0.45% better than its product and R's 0.46% to 0.55%; G and R are
    level with each other (0.3860, 0.3859 to 0.3864). In 2023-24 G's joint is 0.28% WORSE than
    its product and R's 0.30% to 0.42% worse. The dependence is the same size in both seasons; what changed is the
    level of the single chances (2024-25: product 18.9%, joint 20.3%, real 21.2%; 2023-24:
    product 22.3%, joint 23.7%, real 22.0%). So the sign of the log-loss gain follows the level
    of the single chances, which moves more from season to season than the dependence adds.
  - **Against the chain.** The chain's draws were not kept, so it cannot be scored on these
    events without a 53-minute rerun (the function takes the chain's draws and mask as they
    are). What can be said now: the size of the dependence matches (correlation +0.166 against a
    real +0.179 for G, +0.166 against +0.177 and +0.172 against +0.182 for the chain; joint minus
    product +0.027 against +0.028 for G, +0.025 against +0.027 and +0.025 against +0.026 for the
    chain). On its own median-mark event each run can be set against a constant at that event's
    real rate: G is 0.0017 behind the constant, the chain's appeared run 0.0027, its lead run
    0.0132. That is a rough reading (different events), not a same-event score.
  - **Minutes do not add up, and that is the chain's appeared-roster edge.** The sum of a team's
    predicted minutes is 242 on average with sd 25 (real 241, sd 6). The sum of a team's drawn
    minutes has sd 20 across draws in A, 26 in G and 24 in R: the positive link G fits between
    teammates' minutes (+0.19) is mostly every forecast of a team being too high together when
    more players appear, and it widens the team's minutes. Scaling a team's predicted minutes to
    240 (a measurement, not a method) cuts the ahead point's mean miss on minutes from 4.733 to
    4.507 in 2024-25 (walk fold 4.845 to 4.601) and on points from 4.497 to 4.399 (4.482 to
    4.397); the chain's appeared run has 4.591 and 4.528, mean against mean. So the chain's
    wins on minutes and on the pair sum are the sharing of 240 minutes among players known to
    have appeared, as stated above. G or R could have it by fitting the minutes grid and the
    scores around predictions scaled to 240 per team (the links between starters' and bench
    minutes would then come out negative), or by scaling each draw's team minutes to 240 before
    the counts are drawn. Either changes every player's range, so it is a new version beside B,
    not a fix; not built. It needs the list of who plays, and the appeared list carries the
    blowout (above), so its gain a day ahead is unknown.
  - Smaller points: seed 43 moves pinball by 0.0008 or less for A, B and G (0.0010 for R none on
    pts+reb+ast), not 0.0006. Base-only install: `tests/test_gamesim.py` skips at its first line
    when scikit-learn cannot be imported (checked with the model packages blocked).

### J2. R, resampled real misses (`nbaprops.gamesim`, version R)

- **Hypothesis:** with no shape assumed, drawing whole past games' vectors of misses and
  applying them to today's forecasts gives the dependence between players and with the game as
  well as G, and the "similar game" rule makes it a little better.
- **Built:** see the `nbaprops.gamesim` docstring. For each 2024-25 game and draw, one walk-fold
  game is drawn with replacement; its two teams' points scores go to today's team forecast and
  each player's five scores to the player of today's team with the same rank by predicted
  minutes (home to home). A player ranked beyond the past team's size (or 20) has no
  counterpart and is drawn as in B; past players beyond today's roster are unused. Within a
  player the real joint scores replace B's copula. Rules for the past game: none; the same third
  of predicted game total; the same third of predicted |margin| (thirds of the pool).
- **Yardsticks:** as J1, and G.
- **Development look (as J1):** R's correlations within 0.01 of G's (teammates' points -0.010
  to -0.021 against a real -0.018; with the game total +0.184 to +0.186 against +0.176); joint
  minus product +0.028 against +0.027, joint 0.4% to 0.6% worse than the product; single stats
  0.3% better than A on points and minutes pinball (the past scores carry the walk fold's
  calibration: points scores average -0.07); team sums of players' points 83% to 84% inside
  10-90 and 3% to 5% better on pinball than A. The lead rule, chosen here: the total band (best
  on the pair's pinball, 2.8475 against 2.8505 for none, and on the team sums, 4.925 against
  4.996).
- **Expected (written 2026-12-06 before any 2024-25 run):**
  - Total band: single stats 0% to 0.5% better than A on pinball; teammates' points -0.015 to
    -0.025; player with the game total +0.17 to +0.20 (a little above the real one); joint minus
    product +0.026 to +0.030; joint 0.2% to 0.6% worse than the product; the pair's pinball the
    best of all versions by 0.2% to 0.4%; team sums 82% to 85% inside 10-90, 3% to 5% better on
    pinball than A (mostly calibration, not dependence). None and margin band within 0.3% of
    the total band on every measure.
  - Against the chain (G and R alike): ahead on every single stat and combined total (2% to 7%,
    as A is), on teammates and on double-doubles; on the player with the game total the
    dependence is as right as the chain's but neither beats its own product as the chain does.
- **Observed (as J1; seed 42, seed 43 in brackets where it moves):**

  | Measure | R none | R total band | R margin band | G | A |
  |---|---|---|---|---|---|
  | Points pinball | 1.6489 | 1.6489 | 1.6498 | 1.6543 | 1.6547 |
  | Minutes pinball | 1.7568 | 1.7560 | 1.7577 | 1.7634 | 1.7634 |
  | Pts+reb+ast pinball | 2.1707 | 2.1712 | 2.1725 | 2.1769 | 2.1766 |
  | Teammates' points, simulated (real around its ranges) | -0.012 (-0.009) | -0.016 (-0.008) | -0.010 (-0.010) | -0.019 (-0.010) | 0 (-0.010) |
  | Pair-sum pinball (shifted control) | 2.8559 (2.8557) | 2.8579 (2.8570) | 2.8588 (2.8582) | 2.8598 (2.8610) | 2.8630 |
  | Player with game total, simulated (real) | +0.183 (+0.180) | +0.183 (+0.183) | +0.185 (+0.180) | +0.166 (+0.179) | 0 |
  | Joint log loss against product | 0.5918 / 0.5950 | 0.5942 / 0.5976 | 0.5941 / 0.5972 | 0.5948 / 0.5999 | 0.6001 / 0.6000 |
  | Joint minus product (real) | +0.028 (+0.028) | +0.028 (+0.028) | +0.028 (+0.028) | +0.027 (+0.028) | 0 (+0.028) |
  | Both teammates clear, log loss joint / product | 0.5447 / 0.5447 | 0.5453 / 0.5451 | 0.5451 / 0.5451 | 0.5466 / 0.5463 | 0.5463 / 0.5462 |
  | Team sum of players' points: pinball, inside 10-90 | 5.211, 82.5% | 5.205, 81.5% | 5.230, 82.4% | 5.321, 85.7% | 5.346, 87.1% |
  | Teammates' minutes (real 0.212) | +0.242 | +0.242 | +0.245 | +0.191 | 0 |
  | Opponents' points (real 0.021) | +0.036 | +0.033 | +0.037 | +0.023 | 0 |
  | Double-doubles, log loss (likelihoods 0.1908) | 0.1907 | 0.1906 | 0.1904 | 0.1904 | 0.1907 |

  The team forecast's own scores move by 0.03 or less under R (its team draws come from the
  past game's team scores). Seed 43 moves every R figure by 0.001 or less except the joint log
  losses (0.002, alike for joint and product).
- **Against expectation:** R beats its product on the joint chance by 0.5% to 0.6% (expected
  0.2% to 0.6% worse; as for G, the 2024-25 single chances are too low, and R's dependence is
  right). The pair sum's best rule is none (2.8559), not the total band chosen on 2023-24; the
  three rules are within 0.1% of each other, as expected, so the lead rule stays. Team sums 2.2%
  to 2.6% better than A on pinball (expected 3% to 5%), the total band at 81.5% inside 10-90.
  R overstates teammates' minutes (0.24 against 0.21) and opponents' points (0.035 against 0.021).
- **Where R loses:** to G on keeping the ranges fixed (its single stats change, so its chances
  do not match `likelihoods` or the weekly sheet exactly, even if a little better), on
  teammates' minutes and opponents' points, and on the gain over its product (0.55% against
  0.85%); to the chain's appeared-roster run on minutes (1.756 against 1.733) and the pair sum.
  Its gains over A on single stats come from the walk fold's calibration (points scores
  average -0.07), not from the dependence; the shifted control shows the same pair-sum gain.
- **Decision:** keep R (total band, chosen on 2023-24 and not changed) beside G as a check that
  assumes no shape. Its calibration gain says A's ranges could take a small walk-fold level
  correction; that belongs to `nbaprops.simulate`, not here, and is left for Steve.
- **Review (2026-12-06):** as J1 (reruns repeat byte for byte). The pool holds walk-fold games
  only, so a 2024-25 game cannot draw itself or a later game; the band cut points are the
  pool's. The total band was the best rule on 2023-24 on the two measures named (pair pinball
  2.8475 against 2.8505 and 2.8522; team sums 4.925 against 4.996 and 5.005, from
  `gamesim_dev_*`), and the code runs all three rules and changes nothing on 2024-25. Matching by
  rank of predicted minutes, home to home, is sound as far as it goes (each score is a miss
  against the player's own range), but it ignores how many players the past team used and the
  tier of the counterpart. On the fixed marks (J1, Review) R is level with G in 2024-25 (0.3859
  to 0.3864 against 0.3860) and, like G, worse than its own product on 2023-24 (0.30% to 0.42%).
  R's joint chance at the median marks carries no information by row (recalibration slope
  about 0 for the total band), and its team minutes are as incoherent as G's (sd 24 across draws
  against a real 6). The gain over the product at the median marks is 0.27% to 0.30% with the
  single chances levelled, as G's.

## Part K: in-game joint outcomes from the possession model (2026-12-06)

Part K builds rest-of-game outcomes that move together, all given the state at a checkpoint
(game minutes 6 to 42): a player's final points with the game's final total, two teammates, and
one player's combined totals (`nbaprops.possjoint`; method in its docstring). The players'
ranges are possnet's GRU (Part H) or the checkpoint trees (Part G), read and never changed.
Nothing sees a line. Nothing is live: lineups are rebuilt after the game, as in Parts G and H.
Two folds: **main** is fitted on 2020-21 to 2023-24 and scored on 2024-25, on the 27,515
player-games of 1,315 games of `eda/possession_scores.py`. **dev** is fitted on 2020-21 to
2022-23 and scored on 2023-24 (27,489 player-games, 1,313 games). Its GRU is refitted on those
seasons under a new name (`possjoint_work/gru_dev_s42` and `_s43`, 1,537 s and 1,494 s on MPS,
best epochs 19 and 21). Its trees are refitted the same way; that recipe is deterministic, and
the main refit matches the saved boosted columns to 3.6e-6. Every correlation, learned net and
recalibration is fitted on the **joint fold**: the stop and calib games of the training seasons
(main 21,005 player-games in 1,013 games, dev 15,506 in 748). No marginal model was fitted on
those games. Nothing after 2024-25 is read.

- **Development look (joint fold only, nothing held drawn; `run --fit-only`, before the
  expectation):**
  - **Link correlations.** Main fold, normal scores, averaged over tiers:
    - player's points with his own team's points: +0.15 to +0.17 at every checkpoint (bench
      +0.07 to +0.11, starters +0.21 to +0.26);
    - with the opponents' points: +0.04 to +0.05;
    - two teammates' points: -0.02;
    - teammates' minutes: +0.03 to +0.08; opponents' minutes: +0.06 to +0.07;
    - team with team: +0.20 to +0.27;
    - a player's minutes with his points: +0.55 at minute 6, falling to +0.34 at 42.
  - **Learned nets.** They improve on the link's stop loss for three relations: player with team
    (-0.0043 to -0.0063 per pair), within a player (-0.050 to -0.056) and teammates
    (-0.0034 to -0.0054). Team with team gains -0.036 to -0.039 on main and nothing on dev.
  - **Design change (disclosed, from this look only).** Clipping the eigenvalues of the learned
    game matrices changed them in 82% to 99% of games, by up to 0.25 an entry. The learned
    teammate and player-with-team entries are extreme (teammates -0.68 to +0.87), and the link's
    cross entries can't hold them. So the learned matrix is now the link plus lam x (learned -
    link), with the largest lam in [0, 1] that keeps it positive definite. lam averages 0.63 to
    0.94 by checkpoint on the main joint fold, and the shrinking is most often needed late.
    Tiers (bench / rotation / starters) were added to the link as in gamesim G before any look.

### K1. Team rest-of-game forecast

- **Hypothesis:** given the score, possessions and the pre-game team forecast, boosted trees
  forecast each team's rest-of-game points better than scaling the points so far or taking the
  pre-game forecast's share of the time left. The two teams' rest-of-game misses correlate
  positively (pace), which widens the range of the game total and narrows the margin's.
- **Built:** see the `nbaprops.possjoint` docstring (team trees on 19 features; ranges from
  calib misses per checkpoint and fifth of the middle; yardsticks with ranges built the same
  way; total and margin drawn with the team-team link).
- **Expected (written 2026-12-06 before any scoring run):**
  - **Team points, mean miss of the median:** trees about 8.5 to 9.5 at minute 12, 6.5 to 7.5 at
    24 and 4.5 to 5.5 at 36.
    - Pre-game share: 1% to 4% behind the trees at minutes 6 to 18, 3% to 8% behind late (it
      ignores the score and the clock in a blowout).
    - Scaled so far: 15% to 40% behind at minute 6, closing to 3% to 10% behind at 42.
    - Pregame minus so far: behind both late.
  - **Inside 10-90:** 78% to 82% for every model with calib ranges.
  - **Game total:** mean miss about 1.4 to 1.5 times the team figure (10 to 11.5 at minute 24).
    The link takes the game total's inside 10-90 from about 74% to 76% under independence to
    78% to 81%, and the margin's from about 84% to 86% to 79% to 82%. Pinball of the total 1%
    to 3% better with the link, of the margin 1% to 3% better.
  - **dev (2023-24):** within 5% of main on every figure.
- **Observed (2026-12-06; `possjoint team`, 93 s for both folds; `possjoint_{main,dev}_team.csv`).**
  Team points, mean miss of the median (pinball in brackets), main 2024-25 / dev 2023-24:

  | Minute | Trees | Pre-game share | Scaled so far | Pregame minus so far |
  |---|---|---|---|---|
  | 6 | 8.92 (3.304) / 8.88 (3.285) | 8.93 (3.313) / 8.86 (3.276) | 25.56 (7.497) / 25.11 (7.334) | 9.20 / 9.36 |
  | 12 | 8.33 (3.096) / 8.14 (3.019) | 8.31 (3.100) / 8.16 (3.012) | 16.86 (4.848) / 16.35 (6.087) | 9.20 / 9.36 |
  | 18 | 7.81 (2.913) / 7.60 (2.822) | 7.86 (2.920) / 7.61 (2.821) | 12.84 / 12.59 | 9.20 / 9.36 |
  | 24 | 7.11 (2.623) / 6.91 (2.561) | 7.12 (2.646) / 6.97 (2.567) | 9.98 / 9.96 | 9.20 / 9.36 |
  | 30 | 6.19 (2.316) / 6.06 (2.248) | 6.24 (2.330) / 6.08 (2.257) | 7.98 / 7.76 | 9.20 / 9.36 |
  | 36 | 5.04 (1.892) / 5.00 (1.863) | 5.11 (1.904) / 5.09 (1.882) | 5.89 / 5.94 | 9.18 / 9.35 |
  | 42 | 3.90 (1.479) / 3.87 (1.454) | 3.93 (1.481) / 3.93 (1.484) | 4.21 / 4.23 | 8.72 / 9.00 |

  - Pregame minus so far is the pre-game forecast of the final, so its miss is the same at every
    checkpoint (it ignores the game); it is there as the floor.
  - Inside 10-90 for team points: trees 78.1% to 80.8% (main), 81.2% to 83.1% (dev).
  - Game total (trees, link): mean miss 14.06, 13.07, 12.18, 10.92, 9.60, 7.81, 6.37 at 6 to 42
    (main), 13.88 to 6.06 (dev); the link moves the pinball 0.2% to 0.6% better on main (dev
    0.0% to 0.3%) and inside 10-90 from 71% to 76% to 77% to 81% (main) and 73% to 78% to 80%
    to 84% (dev).
  - Margin (trees, link): mean miss 10.82 to 4.69 (main), 10.78 to 4.71 (dev); pinball 0.3% to
    0.7% better with the link, and inside 10-90 goes from 82% to 86% (too wide) to 77% to 81%
    (main; dev 85% to 87% to 78% to 81%). Corrected in review: the first version of this line
    said it FELL from 70% to 76% to 64% to 71%, which was a scoring error (see Review).
  - Team-team link (normal scores): +0.20 to +0.27 main, +0.20 to +0.30 dev.
  - **Chosen model: the trees**, for reading the score and the clock; but see below, it barely
    beats the pre-game share.
- **Against expectation:**
  - The pre-game share is level with the trees, not 1% to 8% behind. Its pinball is within
    0.3% at minutes 6 to 18 (ahead on dev at 6 to 18), and the trees lead only 0.1% to 2.0% late
    (36, 42). On the game total the pre-game share is slightly AHEAD of the trees at every
    checkpoint on pinball (main 5.159 against 5.220 at minute 6, 4.048 against 4.062 at 24). The
    score so far adds almost nothing to the pre-game rate for the rest of the game. The trees
    win on the margin, by 1% to 3% on pinball.
  - The margin (corrected in review): as expected. Drawn independently its range is too wide
    (82% to 86% inside 10-90, expected 84% to 86%); with the link it is 77% to 81% (expected
    79% to 82%). One positive correlation gets the total and the margin right together. The
    first version of this bullet said the margin's range was too narrow and that a Gaussian
    link could not fit both; that came from the scoring error described under Review.
  - Scaled so far is far behind early, as expected, and within 8% at 42.

- **Review (2026-12-06, a second agent; reruns of the untouched code first).**
  - **Scoring error fixed: the margin's share inside 10-90.** `ingamemodel.cover80_random`
    places a result of 0 or less at a random spot below its own cdf value, which is right for
    a count and wrong for a margin (every home loss or tie was misplaced). The margin is now
    scored by `possjoint.cover80_signed` (the same randomised position, no floor at 0), in the
    K1 table and in each run's `_teamdraw.csv`. Trees, independent / link: main 82.4% to 86.2%
    / 77.0% to 80.6%, dev 84.5% to 86.9% / 77.9% to 81.2% (all checkpoints pooled in the six
    runs: 84% to 85% / 78% to 79%). So the link fixes the total's range and the margin's
    together, as the expectation said. Nothing else in `possjoint_{main,dev}_team.csv` moved
    (every other column and row compared equal).
  - **"The score so far adds little" holds, and the trees are not the best reader of it.** A
    plain least-squares line per checkpoint (pre-game forecasts times time left, each team's
    points so far less its pre-game pace, margin and its size, possessions, home; fitted on fit
    and stop games, nothing tuned) has a mean miss of 8.90, 8.28, 7.77, 7.09, 6.18, 5.03, 3.89
    on main (trees 8.92, 8.33, 7.81, 7.11, 6.19, 5.05, 3.91 on the same footing) and 8.81,
    8.06, 7.56, 6.88, 6.02, 4.99, 3.87 on dev (trees 8.88 to 3.87). It is 0.1% to 1.0% ahead
    of the trees at every checkpoint in both seasons and 0.4% to 2.0% ahead of the pre-game
    share. The trees are slightly under-built for 5,000 games, but no reader of the score beats
    the pre-game share by more than about 2%. Not built into the module (a design change).
  - **Leak check.** The pre-game team forecast uses the walk-forward rows of the players who
    appeared in the game (per 240 predicted minutes), as in Part J: who appears is not fully
    known at a checkpoint. Its blend (three coefficients) is fitted on all games of the
    training seasons, including the stop and calib games; the regression inside it is out of
    season. chainteams' three settings (catalog I1) were chosen with 2023-24 in view, so the dev
    fold is not perfectly blind to them. All three are small against an 8.9-point miss. Points
    and possessions so far are cut at the checkpoint clock with ingame's period rule, the same
    clock as the players' so far (the GRU's so far equals the checkpoint table's to 0.01
    minutes and exactly on the counts).
  - `prepare` rebuilt in memory for main with the final code: rows, the GRU's quantiles and so
    far, the trees and all four team models' quantiles equal the saved `prep_main.pkl` exactly
    (largest difference 0.0). The `team` stage reran to the same numbers apart from the fix.

### K2. Link baseline (Gaussian copula with fixed correlations per checkpoint)

- **Hypothesis:** the dependence among a game's rest-of-game outcomes is mostly a player's
  points with his own team's points, his minutes with his own stats, and the two teams'
  points. Fixed correlations per checkpoint and tier get the joint events and combined totals
  right without touching any single range.
- **Built:** see the docstring. With links at zero it reproduces the independent draws number
  for number (tested).
- **Expected (written 2026-12-06 before any scoring run):**
  - **Single stats from the draws:** pinball within 0.3% of the source's quantiles (Monte Carlo
    and interpolation only) and the same for every method.
  - **Correlations of rest-of-game misses (top-five players, value scale), simulated against
    real, all checkpoints:**
    - player's points with the game total: simulated +0.10 to +0.14, real +0.11 to +0.16;
    - with his own team's points: simulated +0.14 to +0.18, real +0.15 to +0.20;
    - with the opponents': +0.03 to +0.05 against +0.03 to +0.06;
    - teammates' points: -0.03 to -0.01 against -0.04 to -0.01;
    - minutes with own team's points: simulated about +0.03, real +0.02 to +0.08.
    - The link sits within 0.03 of the real figure at every checkpoint. The real correlations
      move with the checkpoint by 0.05 at most.
  - **Fixed marks, player and game total (final values):**
    - joint minus product +0.002 to +0.006 against a real covariance about +0.004 to +0.010
      (the link understates it a little, as in smoke tests);
    - log loss of the link 0.1% to 0.5% better than the product, raw and recalibrated;
    - the recalibration moves log loss by less than 1% for every method (the GRU's ranges are
      already close).
  - **Two teammates both over:** the link within 0.1% of the product on log loss, because the
    correlation is small. This is where the link should not beat the product.
  - **Combined totals:**
    - inside 10-90 under independence 72% to 76% (too narrow, as minutes drive all three
      stats); with the link 77% to 81%;
    - pinball 0.5% to 1.5% better for points + rebounds and 0.8% to 2% better for points +
      rebounds + assists;
    - the gain is largest early (minute 6 to 18) and smallest at 42.
  - **Trees as source:** the same pattern within 0.02 on the correlations; single pinball as
    Part G/H (trees level with the GRU on points, slightly behind on minutes at 30 to 36).
  - **dev:** the same signs, gains within half to twice main's.
  - **Seed 43:** pinball within 0.003, correlations within 0.01, joint log loss within 0.1%.
- **Observed (2026-12-06; 2,000 draws; six runs `possjoint run`, 523 to 545 s each, 3,308 s in
  all; outputs `data/tidy_long/possjoint_{fold}_{source}_s{seed}_{fixed,corr,comb,single,
  teamdraw,links}.csv` and `_notes.json`).** main = 2024-25 (27,515 player-games, 1,315
  games), dev = 2023-24 (27,489, 1,313). Link matrices made positive definite: 80 to 196 of
  about 9,200 game-checkpoints, largest entry change 0.022.
  - **Single stats unchanged:** pinball from the draws within 0.07% of the source's quantiles
    for every method (main GRU points 1.0843 quantiles, 1.0847 independent, 1.0848 link and
    learned; minutes 1.1498, 1.1503, 1.1504, 1.1504).
  - **Correlations of rest-of-game misses, top-five players, GRU seed 42, link simulated /
    real:**

    | Minute | Game total, main | Own team, main | Opponents, main | Teammates, main | Game total, dev | Own team, dev | Teammates, dev |
    |---|---|---|---|---|---|---|---|
    | 6 | .156 / .177 | .195 / .228 | .052 / .048 | -.027 / -.005 | .149 / .164 | .185 / .214 | -.029 / -.022 |
    | 12 | .159 / .183 | .196 / .230 | .055 / .057 | -.032 / -.016 | .159 / .169 | .196 / .221 | -.029 / -.031 |
    | 18 | .168 / .192 | .210 / .236 | .052 / .062 | -.033 / -.024 | .162 / .185 | .203 / .241 | -.034 / -.029 |
    | 24 | .177 / .189 | .222 / .233 | .052 / .061 | -.027 / -.028 | .176 / .172 | .221 / .226 | -.027 / -.017 |
    | 30 | .170 / .192 | .204 / .216 | .063 / .083 | -.022 / -.014 | .171 / .178 | .201 / .216 | -.023 / -.015 |
    | 36 | .157 / .180 | .181 / .194 | .068 / .089 | -.019 / .016 | .176 / .167 | .198 / .192 | -.011 / .028 |
    | 42 | .167 / .199 | .192 / .211 | .073 / .108 | -.015 / .017 | .187 / .195 | .213 / .223 | -.012 / -.001 |

    All checkpoints pooled, link: game total .165 / .185 main and .169 / .176 dev; own team .200
    / .216 and .202 / .218; teammates' points -.025 / -.003 and -.024 / -.009; teammates'
    minutes .236 / .246 and .263 / .303; opponents' minutes .179 / .210 and .185 / .269. Trees
    as the source: the same simulated figures; the real ones in this column come out lower
    (game total .115 main, .120 dev; own team .132 and .147), but that is a handful of extreme
    rows, not the dependence: with misses clipped at 4 sds they are .198, .188, .236 and .233,
    as the GRU's (corrected in review, see Review).
  - **Fixed marks, player's points with the game total, log loss (all checkpoints):**

    | Run | Product | Link | Learned | Product, recal. | Link, recal. | Learned, recal. |
    |---|---|---|---|---|---|---|
    | main gru s42 | 0.2849 | 0.2834 | 0.2833 | 0.2840 | 0.2831 | 0.2829 |
    | main gru s43 | 0.2843 | 0.2827 | 0.2827 | 0.2831 | 0.2823 | 0.2823 |
    | main trees s42 | 0.2836 | 0.2822 | 0.2821 | 0.2834 | 0.2823 | 0.2822 |
    | dev gru s42 | 0.2781 | 0.2779 | 0.2779 | 0.2773 | 0.2775 | 0.2775 |
    | dev gru s43 | 0.2777 | 0.2772 | 0.2771 | 0.2769 | 0.2771 | 0.2771 |
    | dev trees s42 | 0.2778 | 0.2777 | 0.2778 | 0.2773 | 0.2775 | 0.2775 |

    By checkpoint (main GRU s42, product / link, raw): 0.3705 / 0.3685 at 6, 0.3522 / 0.3504
    at 12, 0.2984 / 0.2967 at 24, 0.2162 / 0.2155 at 36, 0.1613 / 0.1607 at 42; dev 0.3675 /
    0.3680 at 6, 0.3435 / 0.3438 at 12, 0.2908 / 0.2903 at 24, 0.2111 / 0.2105 at 36.
    Joint minus product, link against real covariance (main GRU s42): +0.0098 / +0.0119 at 6,
    +0.0067 / +0.0076 at 24, +0.0016 / +0.0029 at 42; dev +0.0099 / +0.0113, +0.0066 / +0.0072,
    +0.0019 / +0.0027. The link has the right sign and size, about 10% to 40% short, most
    short late.
  - **Two teammates both over:** product 0.2432, link 0.2433, learned 0.2432 (main GRU s42);
    recalibrated 0.2420, 0.2427, 0.2428. Dev 0.2450 for all three raw; recalibrated 0.2444,
    0.2448, 0.2448. Joint minus product -0.0013 to -0.0001 (link) against a real -0.0008 to
    +0.0005: the link makes the pair too negative early.
  - **Combined totals (all checkpoints), independent / link / learned:** points + rebounds
    pinball 1.3181 / 1.3128 / 1.3126 (main GRU s42), inside 10-90 74.0% / 78.0% / 78.0%; points
    + rebounds + assists 1.4338 / 1.4241 / 1.4238, 71.2% / 76.8% / 76.8%. Dev: 1.3121 / 1.3067 /
    1.3066 (74.2% / 78.2% / 78.0%) and 1.4287 / 1.4192 / 1.4190 (71.4% / 76.7% / 76.6%). Trees as
    source: the same gains (0.5% and 0.8%). The gain is about even across checkpoints (0.4% at
    6 to 0.3% at 42 for points + rebounds).
  - **Seed 43** moves pinball by 0.002 or less, correlations by 0.01 or less (link), joint log
    loss by 0.0008 or less, alike for every method.
- **Against expectation:**
  - On 2024-25 the link beats the product of single chances on the player-and-total events by
    0.53% raw and 0.31% recalibrated, as expected. On 2023-24 it does NOT: 0.07% better raw, and
    0.07% WORSE than the recalibrated product. **The link does not beat the product** on dev
    once the single chances are recalibrated, and only by 0.1% at minute 6 to 12 raw.
  - On two teammates both over, the link does not beat the product in either season. It is
    0.0% to 0.04% worse raw and 0.2% to 0.3% worse recalibrated, because it puts too negative a
    link between teammates early (simulated -0.027 to -0.033 at minutes 6 to 18 against a real
    -0.005 to -0.024).
  - The link understates the player-and-total covariance by about 10% to 40% (expected about
    half) and the correlations by about 0.02 (main).
  - Combined totals as expected: the link is 0.4% better for points + rebounds and 0.7% better
    for points + rebounds + assists, but even with it they sit at 77% to 78% inside 10-90, not
    80%: the within-player link still leaves them a little narrow. The gain does not fade late
    as expected.
  - (Corrected in review.) The trees' real correlations with the team looked lower than the
    GRU's (0.12 against 0.18). The cause is found: a few rows with a range close to a point
    and a miss of 200 sds or more. With misses clipped the trees and the GRU agree (0.19 to
    0.20 with the game total), and the link is 0.02 to 0.03 below both.

- **Review (2026-12-06, a second agent).** All six runs were rerun: `_fixed`, `_comb`,
  `_single` and `_links` repeated byte for byte, `_corr` in every old column, `_teamdraw` in
  everything but the margin's share inside (K1 Review), the notes apart from seconds. New
  files per run: `_fixed_open.csv` and `_state.csv`; new columns in `_corr.csv`.
  - **Folds.** The split is possnet's (5,113 training games, every part equal). The GRU never
    fitted on stop or calib games; it stopped early on the stop games (one choice of epoch) and
    took nothing from calib. The trees count their trees on stop and take their RANGES from the
    calib games, which are half of the joint fold, so there the trees' normal scores are
    calibrated in sample; the same holds for the team trees under both sources. It does not
    show: the normal scores' spread and their correlation with the team's are the same on stop,
    calib and the held season (top-five points with own team, main GRU: 0.19 to 0.23 stop, 0.20
    to 0.25 calib, 0.20 to 0.23 held; trees 0.20 to 0.24, 0.21 to 0.25, 0.20 to 0.23). The
    recalibration for the trees source is likewise fitted half on rows its ranges were fitted
    on, so it understates how far the trees' single chances are off on a new season.
    Nothing from the held season enters a fit; no line anywhere; nothing after 2024-25 is used
    (chainteams.load reads the whole games file and drops later seasons at once).
  - **Normal scores are not standard normal.** Their sd is 1.15 to 1.3: 19 quantiles carry no
    tail, so a result beyond one spacing past the 5% or 95% point is clipped to +-3.72 (2% to
    3% of rows). The link standardises them, so its correlations lean on those tail rows.
  - **Decided row-events.** 13% of player-and-total row-events are already decided at the
    checkpoint (points so far over the mark 12.5%, score so far over the total's mark 1%; 0.3%
    at minute 6, 34% at 42) and 25% of the teammate ones. There the product and the joint are
    the same number, so they dilute the comparison without tilting it. On the open ones
    (`_fixed_open.csv`), product / link / learned, raw; then recalibrated:

    | Run | Product | Link | Learned | Product, recal. | Link, recal. | Learned, recal. |
    |---|---|---|---|---|---|---|
    | main gru s42 | 0.2773 | 0.2756 | 0.2755 | 0.2761 | 0.2751 | 0.2750 |
    | main gru s43 | 0.2766 | 0.2747 | 0.2748 | 0.2752 | 0.2741 | 0.2742 |
    | main trees s42 | 0.2758 | 0.2742 | 0.2742 | 0.2755 | 0.2742 | 0.2741 |
    | dev gru s42 | 0.2718 | 0.2716 | 0.2716 | 0.2709 | 0.2711 | 0.2711 |
    | dev gru s43 | 0.2713 | 0.2708 | 0.2708 | 0.2705 | 0.2707 | 0.2707 |
    | dev trees s42 | 0.2714 | 0.2714 | 0.2714 | 0.2708 | 0.2711 | 0.2711 |

    The conclusions stand, a little sharper: in 2024-25 the link is 0.6% to 0.7% better than
    the product raw and 0.4% to 0.5% recalibrated; in 2023-24 0.0% to 0.2% better raw and 0.07%
    to 0.1% worse recalibrated. Two teammates, open events: the link is level or 0.1% worse in
    every run (main gru s42 0.2286 / 0.2288 / 0.2287).
  - **Reading a joint chance off 2,000 draws** costs about 0.00016 of log loss, the product
    0.00013: a handicap of 0.00003 (0.01%) for the joint, too small to matter here.
  - **The trees' "lower real correlation" was an artefact (corrected above).** The real
    correlation in `_corr.csv` is a plain correlation of misses in standard deviations of each
    row's draws. A few rows whose range is almost a point (a starter not expected back) with a
    result far outside it have misses of 200 sds and more under the trees (GRU: up to 50), and
    they decide the pooled figure. With misses clipped at 4 sds (new column), link simulated /
    real, all checkpoints: game total .165 / .194 main GRU, .170 / .198 main trees, .169 / .187
    and .175 / .188 dev; own team .200 / .231, .207 / .236, .202 / .232, .211 / .233;
    teammates' points -.025 / -.013, -.023 / -.008, -.024 / -.019, -.022 / -.014. The two
    sources agree, the link runs 0.01 to 0.03 below the real figure for both (not above it for
    the trees), and its teammate link is 0.01 too negative, not 0.02.

### K3. Learned joint (state-dependent copula, option i)

- **Hypothesis:** the strength of the links depends on the state, which should show where
  fixed links do not. A close game with the starters on the floor ties a star's points to his
  team's more than a blowout with him on the bench does. Bench players' minutes move together
  in garbage time. A player's minutes tie to his points more early than late.
- **Built:** see the docstring: Fisher z = atanh(link) + RhoNet(state) for player with team,
  within a player, teammates on the same channel, and team with team. The last layer starts at
  zero (so it starts as the link exactly, tested), and the matrix is shrunk toward the link
  where it is not positive definite (Development look, above).
- **Why this option:** the marginals stay untouched by construction. The link is its special
  case, so any gain is the state-dependence alone. It costs minutes, not a GRU retrain. Option
  (ii), a joint head on the GRU, and option (iii), a residual net on draws, both need the
  sequence model refitted and would change the marginals.
- **Expected (written 2026-12-06 before any scoring run):**
  - **Single stats:** as the link (unchanged marginals).
  - **Correlations:** pooled correlations within 0.01 of the link. The learned run splits the
    rows into fifths by the simulated correlation. The real correlation of the highest fifth
    should exceed the lowest fifth's by 0.05 to 0.15 for the player with his own team's points
    and with the game total. The simulated spread should be larger than the real one, because
    noise in the net is not all signal.
  - **Fixed marks:** log loss within 0.1% of the link, raw and recalibrated, and plausibly 0.0%
    to 0.1% worse. This is where the learned joint is likely not to beat the link: the shrink
    toward the link removes part of what it learned, the stop-loss gains are 0.002 to 0.007 per
    pair, and the events are pooled over the state.
  - **Combined totals:** pinball within 0.1% of the link, up to 0.3% better for points +
    rebounds + assists late. The within-player net gains the most stop loss.
  - **Seed 43:** correlations within 0.01; fixed-mark log loss within 0.1%.
  - **Cost:** about 10 to 15 minutes per run at 2,000 draws, six runs (main and dev; GRU seeds
    42 and 43; trees seed 42). Under 2 hours of compute with the dev GRU refits.
- **Observed (2026-12-06, same runs as K2).**
  - **Learned nets, stop loss per pair on the joint fold, link -> learned (main GRU s42):**
    - player with team: -0.0043 -> -0.0063;
    - within a player: -0.0497 -> -0.0561;
    - teammates: -0.0034 -> -0.0054;
    - team with team: -0.0360 -> -0.0394.
  - **Shrink toward the link.** Learned game matrices shrunk toward the link (positive
    definiteness) in 6,862 of 9,205 game-checkpoints. Mean lam: 0.77 main GRU s42, 0.75 s43,
    0.60 trees; dev 0.70, 0.73, 0.53. Some matrices go all the way back to the link (lam 0).
  - **The state-dependence is real and the learned joint finds it.** Rows are split into
    fifths by the learned simulated correlation; lowest fifth / highest fifth, simulated and
    real (main GRU s42):
    - player's points with the game total: .086 / .264 simulated against .115 / .287 real;
    - with his own team's points: .112 / .321 against .112 / .354;
    - minutes with own team's points: -.061 / .288 against -.145 / .319;
    - teammates' points: -.066 / .044 against -.049 / .047;
    - teammates' minutes: -.062 / .508 against .025 / .447.
    - Dev GRU s42 and the seed-43 and trees runs show the same: real spreads of 0.16 to 0.26
      on the player-with-team pairs, matched within about 0.05.
  - **Pooled correlations, learned against link (main GRU s42):** game total .178 against .165
    (real .185); own team .214 against .200 (real .216); teammates' points -.013 against -.025
    (real -.003). Closer to the real figure in all three. Seed 43 does not repeat it: .161,
    .196, -.018, against the link's .167, .203, -.025.
  - **Fixed marks:** see the K2 table. The learned joint equals the link to within 0.0002 of log
    loss in every run, raw and recalibrated: 0.04% to 0.07% better on main GRU s42, level on
    s43 and dev, 0.04% worse on dev trees raw. Joint minus product: learned +0.0074 against link
    +0.0067 and real +0.0076 at minute 24 (main s42); dev s43 +0.0121 at 6 against real +0.0111.
  - **Two teammates:** level with the link (0.2432 against 0.2433); still not better than the
    product.
  - **Combined totals:** pinball 0.01% to 0.03% better than the link in every run, the same
    inside 10-90.
- **Against expectation:**
  - The spread by state is stronger than expected (real 0.17 to 0.24 between the lowest and
    highest fifth, against an expected 0.05 to 0.15), and the learned joint tracks it with
    about the right size.
  - It brings almost nothing to the pooled scores. Fixed-mark log loss is within 0.07% of the
    link, as expected. The events are pooled over states, the shrink removes a quarter to half
    of what was learned, and the product's single chances dominate the log loss.
- **Where the learned joint loses:** it does not beat the link on any pooled score by more than
  0.07%, and is level or 0.04% worse on dev. It does not beat the product on two teammates. It
  needs shrinking in three quarters of game-checkpoints, because the per-relation nets do not
  give a coherent matrix (teammates -0.68 to +0.87 on the joint fold). Its pooled correlations
  move by up to 0.017 between seeds.
- **Where the link loses:** to the product on two teammates (both seasons) and to the
  recalibrated product on player-and-total in 2023-24. (Corrected in review: the first version
  also listed the margin's range and "overstating the trees' links with the team"; both were
  scoring artefacts, see Review.)
- **Decision:** keep the link as the in-game joint (it costs nothing in the marginals, and
  gains 0.3% to 0.5% on the player-and-total events in 2024-25 and 0.4% to 0.7% on combined
  totals in both seasons). Keep the learned joint as the study of how dependence moves with the
  state: the fifths tables are the finding, the pooled scores are not.
  - The next step for the joint would be a coherent learned structure (for example a factor
    model per team whose loadings depend on the state, which is positive definite by
    construction). (A heavier-tailed link for the margin was listed here; the margin's range is
    right with the link, see the K1 Review.)
  - Nothing is live: lineups are rebuilt after the game.
- **Not done:**
  - option (ii) and option (iii);
  - learned nets for opponents' and cross-channel teammate entries (they stay the link's);
  - a second seed of the trees source (deterministic marginals; only the draws and nets would
    change).
- **Review (2026-12-06, a second agent).**
  - **The state-dependence claim holds out of sample, and it is the nets' own.** The fifths in
    the Observed list sort rows by the learned simulated correlation, which also moves with
    what the link already has (tier, checkpoint, and small counts, which lower a correlation on
    the value scale). `_state.csv` separates the two. Rows sorted by the LINK's simulated
    correlation alone: real .15 to .28 lowest to highest fifth (own team, main GRU s42, link
    simulated .13 to .25). Rows sorted by learned MINUS link, where the link is nearly flat
    (.20 to .22): real .095 to .348 against learned .139 to .310 (misses clipped at 4 sds:
    .116 to .347). The same in every run: main s43 .121 to .341, dev s42 .080 to .370, dev s43
    .085 to .373; trees .140 to .350 main and .124 to .337 dev (clipped; unclipped .04 at the
    low end, the artefact of the K2 Review). The fifths are formed from predictions only. The
    nets read the state at the checkpoint (time left, margin, floor time, the ranges
    themselves); on_floor is from lineups rebuilt after the game, as everywhere in Parts G to K.
    The learned spread is about two thirds of the real one, so the shrink costs some of it.
  - **Why the scores do not move.** The learned joint chance differs from the link's by 0.002
    on average on the player-and-total events; the link's differs from the product's by 0.006,
    and that is worth 0.5% of log loss. A correction a third the size is worth about a ninth of
    that, since the gain in log loss goes with the square of the change in the chance: about
    0.05%, which is what is seen. In the fifth of rows where the nets raise the link most the
    learned joint is 0.2% better than the link (0.3697 against 0.3705, main GRU s42, open
    events); in the fifth where they lower it most it is 0.2% worse (0.1748 against 0.1744).
    So it is the event that is insensitive, more than the shrink.
  - Tests added: the shrink keeps a unit diagonal and a valid matrix; the open-events table;
    the clipped correlation.

## Part L: a Bayesian box-score model fitted by MCMC (2026-12-06)

Part L is the MCMC experiment from Steve's list: player per-36 rates fitted jointly, so that
players with few games borrow from players like them and every rate has its own uncertainty
(`nbaprops.boxbayes`; method in its docstring). It is shaped by Parts I to K: the ahead model
(the walk-forward file `walkforward_ahead_tuned.parquet`) is the best single-stat forecast, so it
is the CENTRE of this model, not something to rebuild; the Bayesian part models what the ahead
model lacks: the structure of a team (minutes add to 240, players split the team's points,
rebounds, assists and threes) and the uncertainty of each player's rate. Nothing sees a betting
line. Two folds: **main** is fitted on 2020-21 to 2023-24 and scored on 2024-25 (the 26,331 rows
of the 1,231 games of catalog I4 to I6 and J1); **dev** is fitted on 2020-21 to 2022-23 and scored
on 2023-24, and every development look is on dev. Nothing after 2024-25 is read.

Two rosters, and every number names its roster:
- **earlier-games roster** (the lead): chainsubs' roster of the team's players from its last five
  games and its earlier games this season, each available in a draw with the counted chance for
  which of the last five games he appeared in and his latest earlier predicted minutes. Who
  plays is drawn, not known. This is the only roster usable before a game.
- **appeared roster:** the players who appeared (the walk-forward rows). It knows who played,
  and the number who appear correlates +0.63 with the size of the final margin (J1 Review), so
  it knows something about blowouts. Its scores are not a pre-game result (L2, Review).

### L1. The model and its fit

- **Hypothesis:** centred on the ahead model, a top-down model (team minutes fixed at 240, each
  team's points, rebounds, assists and threes forecast without a line and split among the
  players by shares) with partially pooled player effects fitted by MCMC beats the plain
  yardstick of scaling each team's predicted minutes to 240, most for players with few games,
  and makes the team sums coherent.
- **Built:** `nbaprops.boxbayes` (method in its docstring). In short:
  - It is centred on the ahead model: its predicted minutes and per-36 rates are inputs.
  - Team minutes are fixed at 240 (overtime ignored).
  - Team totals are forecast without a line: points by gamesim's blend; rebounds, assists and
    threes by least squares on the players' expected totals and chainteams' regression. Each has
    an empirical residual range, and a Gaussian copula ties a game's eight totals.
  - The totals are split by Dirichlet-multinomial shares, weighted by drawn minutes x rate x
    effect. The concentration (one per stat) is fitted by NUTS: points 70, rebounds 581,
    assists 283, threes 234 on the main fit (its log has a Normal(4, 2) prior kept between 0
    and 10; see Review).
  - Player effects, partially pooled, on the log scale of each rate and on minutes: an
    experience x tier cell (12), a role mean (big, playmaker, shooter), a lasting player effect
    and a player-season effect.
  - The fit is NUTS (numpyro, `bayes` group), 4 chains x (1,500 warmup + 1,500 draws), target
    acceptance 0.95, seed 42. It runs on sums per (player, season, cell), about 5,500 sums per
    stat on the main fit: row-level NUTS did not finish 600 iterations of one stat in 15
    minutes.
  - ADVI (AutoNormal, 10,000 steps) runs beside it.
  - A held-season game uses the fit's posterior plus that player's earlier games of the season
    only (a grid update). The spreads, cell effects and concentrations are held at their
    posterior means, so a forecast carries the uncertainty of the player's own effect but not
    of those: it is not a full posterior predictive.
- **Observed (fit):**
  - Main (2020-21 to 2023-24, 108,492 player-games, 886 players), NUTS:
    | Stat | Largest R-hat | Smallest ESS | Divergences | Seconds |
    |---|---|---|---|---|
    | Minutes | 1.0031 | 656 | 0 | 22 |
    | Points | 1.0054 | 416 | 0 | 48 |
    | Rebounds | 1.0066 | 358 | 3 | 45 |
    | Assists | 1.0058 | 389 | 2 | 48 |
    | Threes | 1.0093 | 688 | 0 | 59 |
  - The whole fit, with the share fits and ADVI, took 10 minutes. Dev (2020-21 to 2022-23):
    R-hat at most 1.0088, ESS at least 367, divergences 0 to 2, 6 minutes.
  - Spreads, main, NUTS:
    - lasting player effect (tau_u): points 0.022, rebounds 0.018, assists 0.016, threes 0.033,
      minutes 0.45;
    - season effect (tau_v): points 0.015, rebounds 0.019, assists 0.052, threes 0.019, minutes
      0.27;
    - cell spread: points 0.029, threes 0.033, rebounds 0.006.
  - Role means sit 3% to 11% below 0 for points and threes. This is against "rate x real
    minutes x simulate's link", which runs high in the fit seasons; the forecasts' means move
    about 2% (dev points: S 10.89, P 10.68 on the appeared roster).
  - ADVI's spreads were smaller, as expected:
    - points tau_u 0.019 against 0.022 on main, 0.004 against 0.021 on dev;
    - assists tau_u 0.002 against 0.016;
    - minutes tau_v 0.03 against 0.27;
    - each player's drawn effect 10% to 25% narrower.
  - A second MCMC seed (43, dev fit only; saved as `boxbayes_dev_fitseed43_*`, not used by any
    run):
    - The effects agree: every spread within 0.001 (minutes tau_v 0.214 against 0.224), and
      the players' effect means correlate 0.9998 (largest gap 0.02).
    - Diagnostics are a little worse: largest R-hat 1.0104 (points) and 1.0118 (threes), the
      latter with smallest ESS 300.
    - The share concentration for rebounds did NOT agree in the builder's run: 4 x 10^13
      at seed 43 against 576 at seed 42, in 36 minutes. This was a broken chain, not a weak
      parameter (Review below); with the bounded prior seed 43 gives 572.
  - Against expectation: as expected on convergence, except that the smallest ESS fell under
    400 for rebounds and assists on main (358, 389). The player effects are at the low end of
    the 2% to 4% expected for points; assists' season effect (5%) is larger than their lasting
    one.
- **Expected for the fit (written 2026-12-06 after the first timing fits on dev, before any
  scoring run):** R-hat under 1.01 and effective sample sizes over 400 for every parameter with
  4 chains of 1,500 draws, a few divergences at most; player effects small (spread of a player's
  rate around the ahead model's about 2% to 4% on the log scale for points, larger for assists
  and threes), because the ahead model already reads each player's history; ADVI's spreads
  smaller than NUTS's (mean-field ADVI understates posterior spread).
- **Review (2026-12-06, a second agent).**
  - Refit both folds at seed 42 with the code as it now stands. Every effect model repeated
    exactly: the same hyperparameters and player effects to the last digit, and the same
    R-hat, ESS and divergences as the table above. The draws themselves are not saved, so
    R-hat and ESS could not be recomputed from files; the refit is the check.
  - The rebounds concentration. The builder read seed 43's 4 x 10^13 as "weakly identified".
    It is not: at seed 42 the posterior is 576 with sd 45 and R-hat 1.004. At seed 43 one
    chain of four left for huge values and stayed (R-hat 190, 2,189 seconds). Out there the
    likelihood is a difference of log-gamma values that loses its digits in float64, so the
    chain sees noise and cannot return.
    - Fix: the prior on the log concentration is still Normal(4, 2) but kept between 0 and 10
      (concentration 1 to 22,026). The bounds sit far outside the posterior and were chosen
      with no look at 2024-25.
    - Expected before the rerun: rebounds at seed 43 near 576, inside one posterior sd; the
      seed-42 values within one sd of before; BB's scores within 0.1%.
    - Observed: dev rebounds 575.7 at seed 42 and 572.4 at seed 43 (29 seconds, R-hat 1.003);
      main 581.2 (was 579.8). Points, assists and threes moved by 0.2% or less. As expected.
      `boxbayes_dev_fitseed43_*` was regenerated.
  - The summed likelihood. Checked on the dev fit rows against the row-by-row likelihood,
    sum by sum, under a wide prior: the summed version gives the same effect for rebounds
    (correlation 0.9997 or more) and nearly the same for points (0.96 to 0.99, mean gap
    +0.003 or less, spread 0% to 2% wider). No bias; the moment matching and the exposure
    (expected count given real minutes) are right.
  - Priors are as stated in the docstring.
  - Leak checks (L2, Review) found one soft leak in the availability chance, fixed.

### L2. Scores

- **Expected (written 2026-12-06 before any scoring run, dev or main; to be refined after the
  dev look, see below):**
  - Appeared roster, against the 240 yardstick (S): P (S plus player effects) within 0.3% on
    every single stat (the effects are small). BB 0.3% to 1% better on points (the team points
    forecast is far better than the sum of the players' forecasts, 9.1 against 14.1 mean miss,
    and the shares carry some of that to each player), level within 0.5% on rebounds, assists
    and threes. Ranges: inside 10-90 between 80% and 86%.
  - Earlier-games roster: most of the 240 gain goes. S and BB within 2% of A on minutes and
    points (either side), far ahead of the chain's earlier-games run.
  - Team coherence: A's team sums of players' points miss by about 14.1; S about 10; BB about 9.1
    to 9.4 (its team points ARE the team forecast). Team minutes: A's sum varies with sd about 20
    across draws; S and BB exactly 240.
  - Few games (fewer than 10 career games): BB and P 1% to 3% better than S on points, rebounds
    and assists (the rookies' rates run 4% below the ahead model's in the fit seasons; the cell
    effects carry that), with wider ranges.
  - MCMC against ADVI: level on every score within 0.2%.
- **Dev look (2023-24, fitted on 2020-21 to 2022-23; the development fold).** Mean miss of the
  median, points: appeared roster A 4.392, S 4.336, P 4.343, BB 4.321, BB fast 4.319; earlier-games
  roster A 4.395, S 4.407, P 4.410, BB 4.401, BB fast 4.402. Pinball on points: appeared A 1.633,
  S 1.608, BB 1.596; earlier A 1.633, S 1.644, BB 1.633. Minutes: appeared A 4.734, S and BB
  4.51 (4.8% better: the roster knows who played); earlier A 4.733, S 4.821, BB 4.812 (1.7%
  worse). Team points from the players' sums: appeared A 13.8, S 10.0, BB 9.45; earlier A 11.3,
  S 9.8, BB 9.50, with BB's inside 10-90 at 81% against S's 94% to 95%. Fewer than 10 career
  games (605 rows): appeared BB 0.7% better than S on points and 1.8% on rebounds; earlier
  level. ADVI level with NUTS on every score (within 0.2%), though its share concentration for
  rebounds, assists and threes was 30% to 45% lower at 2,000 steps (raised to 10,000 steps:
  rebounds 560 against NUTS's 576).
- **Design changes made after the dev look (none after any look at 2024-25):** (1) the
  appearance chance on the earlier-games roster is counted by which of the last five games he
  appeared in AND his predicted minutes (4 bands), not by the first alone: with the first alone
  the expected available predicted minutes summed to 236 a team against 242.5 for those who
  appeared, so scaling to 240 pushed minutes up (bias +0.75 minutes on dev's first 300 games;
  +0.44 after the change, against A's +0.12). (2) The ADVI share fit was lengthened to 10,000
  steps. (3) Two bugs fixed: the negative binomial log likelihood of the in-season grid lacked
  the log(y!) term (it cancels within a player's grid, so no score moved), and the All-Star game
  (no held rows) is left out of the team scores.
- **Expected for 2024-25 (written 2026-12-06 after the dev look, before any main run):**
  - Appeared roster: S about 1% better than A on points and 4% to 5% on minutes; BB 0.2% to 0.6%
    better than S on points (pinball 0.5% to 1%), level within 0.5% on rebounds, assists and
    threes; P level with S within 0.3%.
  - Earlier-games roster (the lead): A, S and BB within 0.5% of each other on points, rebounds,
    assists and threes; minutes S and BB 1% to 2.5% worse than A (scaling a drawn roster to 240
    adds noise); inside 10-90 on points 85% to 87% for BB.
  - Team points from players' sums: BB 9.3 to 9.7 on both rosters, S 9.8 to 10.3, A 11 to 14;
    BB's 10-90 range of team points covers about 80% (narrower than S's, which covers 94%).
  - Fewer than 10 career games: BB 0% to 2% better than S on the appeared roster, level on the
    earlier-games roster.
  - NUTS against ADVI: level within 0.2%; MCMC buys nothing measurable in the scores here.
- **Observed, 2024-25 (fitted on 2020-21 to 2023-24; 26,331 rows; 2,000 draws, seed 42;
  `boxbayes_main_*`; numbers after the review's two fixes, see Review).** Mean miss of the
  median, and pinball over 19 quantiles in brackets; version A here equals gamesim's A draw for
  draw on the appeared roster (4.470 on points in both files).

  Earlier-games roster (the lead, and the only one usable before a game):

  | Series | A | S (240) | P | BB | BB fast | Chain, hazard rule |
  |---|---|---|---|---|---|---|
  | Minutes | 4.697 (1.764) | 4.825 (1.818) | 4.820 | 4.820 (1.818) | 4.822 | 5.165 (1.966) |
  | Points | 4.467 (1.655) | 4.488 (1.665) | 4.505 | 4.470 (1.655) | 4.470 | 4.636 (1.725) |
  | Rebounds | 1.848 (0.683) | 1.857 (0.687) | 1.856 | 1.856 (0.686) | 1.855 | 1.912 |
  | Assists | 1.265 (0.468) | 1.263 (0.469) | 1.266 | 1.268 (0.469) | 1.269 | 1.321 |
  | Threes | 0.825 (0.305) | 0.825 (0.305) | 0.824 | 0.827 (0.305) | 0.825 | 0.843 |
  | Pts+reb | 5.393 (2.003) | 5.431 (2.019) | 5.437 | 5.415 (2.009) | 5.415 | 5.649 |
  | Pts+reb+ast | 5.861 (2.178) | 5.909 (2.198) | 5.918 | 5.894 (2.189) | 5.894 | 6.195 |

  Appeared roster (knows who played; not a pre-game result):

  | Series | A | S (240) | P | BB | BB fast | Chain, hazard rule | gamesim R none |
  |---|---|---|---|---|---|---|---|
  | Minutes | 4.695 (1.763) | 4.477 (1.675) | 4.479 | 4.479 (1.675) | 4.481 | 4.606 | 4.677 |
  | Points | 4.470 (1.655) | 4.390 (1.622) | 4.401 | 4.359 (1.608) | 4.357 | 4.475 | 4.458 |
  | Rebounds | 1.848 (0.683) | 1.820 (0.673) | 1.819 | 1.813 (0.671) | 1.815 | 1.848 | 1.842 |
  | Assists | 1.264 (0.468) | 1.250 (0.462) | 1.250 | 1.247 (0.461) | 1.247 | 1.286 | 1.263 |
  | Threes | 0.824 (0.305) | 0.818 (0.302) | 0.816 | 0.817 (0.302) | 0.818 | 0.826 | 0.823 |
  | Pts+reb | 5.395 (2.002) | 5.270 (1.953) | 5.277 | 5.242 (1.941) | 5.243 | 5.394 | 5.378 |
  | Pts+reb+ast | 5.860 (2.177) | 5.709 (2.117) | 5.716 | 5.681 (2.104) | 5.684 | 5.878 | 5.849 |

  - Inside 10-90 on points: A 83.9%, S 84.3% to 84.7%, BB 85.4% to 85.6% (both rosters); on the
    combined totals BB 83.9% to 84.0% against A's 82.4% to 82.6%.
  - Team coherence (sums of the players' draws; 1,231 games):

    | Measure | Earlier-games: A | Earlier-games: S | Earlier-games: BB | Appeared: A | Appeared: S | Appeared: BB |
    |---|---|---|---|---|---|---|
    | Team points, mean miss | 11.44 | 9.65 | 9.18 | 14.13 | 9.96 | 9.10 |
    | Team points, inside 10-90 | 98% | 96% | 81% | 87% | 94% | 82% |
    | Team minutes, mean miss | 11.7 | 1.97 | 1.97 | 19.8 | 1.97 | 1.97 |
    | Game total, mean miss | 17.7 | 15.3 | 14.5 | 22.3 | 15.5 | 14.4 |
    | Margin, mean miss | 14.2 | 11.8 | 11.1 | 17.9 | 12.5 | 11.0 |
    | Margin, inside 10-90 (signed) | 99% | 98% | 81% | 91% | 96% | 80% |
    | Margin, win log loss | 0.684 | 0.637 | 0.609 | 0.723 | 0.629 | 0.602 |

    - Team minutes miss by 1.97 only because the real minutes include overtime.
    - BB's team points are the team forecast itself (gamesim's blend, which misses the game
      total by 14.40 in J1), dealt out to the players. So 9.1 to 9.2 is the blend's score, not
      something the player model earned; what BB adds is that the players now sum to it.
  - Career games before the game. Points, mean miss of the median, S against BB:

    | Games | Rows | Earlier-games: S | Earlier-games: BB | Appeared: S | Appeared: BB |
    |---|---|---|---|---|---|
    | Fewer than 10 | 621 | 2.575 | 2.543 (-1.3%) | 2.531 | 2.435 (-3.8%) |
    | 10 to 30 | 1,580 | 3.406 | 3.393 | 3.330 | 3.284 (-1.4%) |
    | More than 30 | 24,130 | 4.609 | 4.590 | 4.507 | 4.479 |

    - A, fewer than 10 games: 2.536 (earlier-games) and 2.543 (appeared).
    - P, fewer than 10 games: 2.597 earlier-games, 2.517 appeared. The rookies' cell effects
      buy little; the shares do the work.
    - Rebounds, fewer than 10 games: BB 1.9% better than S on the earlier-games roster, level
      on the appeared roster.
    - How sure (paired bootstrap, the 109 players resampled 4,000 times, seed 42; by game
      gives the same): earlier-games roster, BB against S -1.3% (95% interval -3.3% to +0.6%)
      and against A +0.3% (-2.0% to +2.5%); appeared roster, against S -3.8% (-6.0% to
      -1.7%). On dev (605 rows, 110 players): earlier-games +0.4% (-1.2% to +1.9%), appeared
      -0.8% (-2.9% to +1.0%). So on the usable roster there is no measurable few-games gain
      in either season, and the appeared-roster gain shows in 2024-25 only.
  - What-if: teammates of a top-three regular (in four or more of the last five games) who did
    not appear. 514 team-games, 5,438 rows.
    - Appeared roster: points miss A 4.866, S 4.683, BB 4.643; the bias falls from -1.14 (A) to
      -0.33 (S) and -0.15 (BB). Minutes: bias -1.94 to -0.18.
    - Earlier-games roster: A 4.863, S 4.912, BB 4.907, bias -1.14 to -1.32. The roster gives
      the regular his usual chance to play, so it cannot know he is out.
    - Read this as "if we were told before the game that he is out". The appeared roster is
      told by the box score, and most of the correction (-1.14 to -0.33) is plain rescaling
      to 240 (S); the shares add the last 0.18. No pre-game version has been scored: that
      needs the injury list fed into the availability chance.
  - Joint outcomes, as a short check (top-five rows; misses clipped at 4 sd):
    - A player's points with the game total: real 0.169 (earlier-games) and 0.173 (appeared).
      BB simulates 0.164 and 0.179, A 0.202 and 0.246, S 0.256 and 0.235.
    - Two teammates' points: real -0.010 and -0.068. BB simulates -0.021 and -0.091, A 0.000,
      S +0.082 (wrong sign, earlier-games) and -0.013.
    - Fixed marks (player 9.5 to 29.5 with game total 215.5 to 235.5; 184,650 row-events,
      the same for every version and for gamesim's file), pooled log loss:
      - BB's joint chance 0.3866 (earlier-games) and 0.3799 (appeared), against the product of
        its single chances 0.3878 and 0.3812 (0.3% better);
      - A's joint 0.4061 and 0.4373 (its game total is the players' sum, a poor forecast);
      - S's joint 0.3945 and 0.3880;
      - gamesim's G on the same events 0.3860 (appeared roster), so BB on the usable roster
        is level with G (0.2% behind).
      - On dev (2023-24) the joint is worse than the product: BB 0.3966 against 0.3949
        (earlier-games) and 0.3917 against 0.3906 (appeared); gamesim's G there is 0.3958.
        As in J1, the joint beats the product only in the season where the single chances
        ran low. The dependence is the right size; it is not a reliable log-loss gain.
  - Seed 43 (`boxbayes_main_s43_*`): every single-stat mean miss within 0.32% of seed 42, every
    pinball within 0.11%, team points within 0.02.
  - Dev (2023-24, `boxbayes_dev_*`, after the review's fixes). Points, mean miss of the median:
    appeared A 4.392, S 4.336, P 4.343, BB 4.318; earlier-games A 4.393, S 4.409, P 4.413, BB
    4.400. Minutes: appeared A 4.734, S 4.510, BB 4.507; earlier-games A 4.734, S 4.835, BB
    4.821 (1.8% behind A). Team points from the players' sums: earlier-games A 11.14, S 9.66,
    BB 9.35 (81% inside 10-90); appeared A 13.68, S 9.86, BB 9.29. Margin win log loss: BB
    0.613 and 0.606, against A's 0.667 and 0.698. So 2023-24 tells the same story as 2024-25
    on single stats and team sums, and not on the few-games rows or the joint log loss.
- **Review (2026-12-06, a second agent).**
  - Leaks.
    - In-season update: every outcome of the held season at or after one tip-off was
      replaced with noise and the fold rebuilt; the draws of the games at that tip-off did
      not change for any version on either roster, and later games did change. A test now
      does the same on synthetic rows, with a game at the same moment.
    - Fitted pieces (team regressions, residual ranges, the copula, availability table,
      simulate's settings, role scale, minute spreads) use the fit seasons only. The
      walk-forward forecast of a fit-season row comes from a model fitted on earlier seasons.
      The ahead model's kept lists were chosen on 2024-25 (walkforward's own caveat), which
      is the same for every version here.
    - Nothing after 2024-25 is used. The career-games count read the whole box-score file
      and counted only earlier games; it now drops later seasons on load.
    - One soft leak, fixed. The availability chance was banded by the roster's predicted
      minutes, which is this game's prediction where the player has a row, and a row exists
      only if he appeared. Players who appeared got a chance of 0.798 on average against
      0.792 when banded by their latest earlier prediction. It now uses the latest earlier
      prediction for everyone, in the fit-season count and in the draw.
  - Like for like. Every version is scored on the same 26,331 rows; medians against medians
    in the tables; the margin uses the signed rule; the fixed marks are the same 184,650
    events as gamesim's. A on the appeared roster equals gamesim's A to every digit.
  - S is a fair yardstick. Scaling each team's predicted minutes to 240 by plain arithmetic
    gives 4.507 minutes and 4.399 points on these rows (4.733 and 4.497 unscaled), scored as
    a point forecast. S's mean of draws scores 4.506 and 4.414; its median 4.477 and 4.390.
    So the minutes match, and the 4.477 and 4.390 in the tables are medians, which always
    score a little lower on mean miss. S's mean is 0.3% behind the arithmetic on points for
    the same reason A's is (4.517 against 4.497): the draws pass through the minutes link.
  - The appeared roster's gain is knowing who played.
    - S on the appeared roster beats A by 1.8% on points and 4.6% on minutes; S on the drawn
      roster is 0.5% and 2.7% behind A. The whole of the rescaling gain is the roster.
    - By how many of the team appeared (minutes, BB against A, appeared roster): 9 or fewer
      7.2% better, 10 or 11 0.9% better, 12 or more 7.7% better. The gain sits where the
      count is unusual, and the count is known only after the game (short benches, blowouts).
    - On top of rescaling, the shares add 0.7% on points on the appeared roster (interval
      0.5% to 0.9%) and 0.4% on the earlier-games roster (0.2% to 0.6%; dev 0.2%).
    - Against A on the earlier-games roster, BB is level on points (+0.06%, interval -0.2% to
      +0.4%) and 2.6% behind on minutes (2.2% to 3.1%).
  - What changed in the numbers. Expected before the rerun: appeared-roster A, S and P
    exactly as before, BB within 0.1%; earlier-games roster within 0.2%. Observed: A, S and P
    on the appeared roster are identical to the builder's files value for value; BB moved
    0.14% or less; the earlier-games roster moved 0.25% or less (points BB 4.473 to 4.470,
    A 4.464 to 4.467, minutes BB 4.816 to 4.820). The few-games gain on the earlier-games
    roster fell from 2.7% to 1.3%, which shows how loose that number is.
  - Repeats. `run --fold main` twice at seed 42: every output file identical.
  - A limit found: a player's scaled minutes are capped at 60, so when five or six are
    available a draw can give a player more than 48 minutes (1.1% of player-draws on the
    earlier-games roster, 0.6% on the appeared roster) and a team less than 240 (0.5% and
    0.2% of team-draws are more than 5 minutes off). Not changed.
  - Not verified: R-hat and ESS from saved draws (none are saved; the refit repeated them).
- **Against expectation (2024-25):**
  - Appeared roster: BB beat S by 0.7% on points (pinball 0.8%), slightly more than the
    expected 0.2% to 0.6%. S beat A by 1.8% on points (about 1% expected) and 4.6% on minutes
    (as expected). Rebounds 0.4%, assists 0.3%, threes level (as expected).
  - P was 0.2% to 0.3% behind S on points, not level: the player effects cost a little.
  - Earlier-games roster: A, S and BB within 0.5% on every stat (expected 0.5%). Minutes 2.6%
    behind A, just past the expected 1% to 2.5%.
  - Team points 9.1 to 9.2, a little better than the expected 9.3 to 9.7. S 9.7 to 10.0 and A
    11.5 to 14.1, as expected.
  - Fewer than 10 career games: on the appeared roster BB is 3.8% better than S, more than
    the expected 0% to 2%; on the earlier-games roster 1.3%, inside its own noise (expected
    level). Neither shows on dev (see the bootstrap above).
  - NUTS and ADVI level within 0.2% on every pooled score, as expected (largest gap 0.35% on a
    1,580-row split).
- **Where it loses:**
  - Minutes on the earlier-games roster, 2.6% behind A. Scaling a drawn roster to 240 moves
    minutes with the draw of who is available, and adds noise where A's own range is already
    right. This is the loss that matters, since the earlier-games roster is the honest one.
  - Rebounds and assists on the earlier-games roster, 0.2% to 0.4% behind A.
  - Threes' range: 93.4% to 93.5% inside 10-90, against A's 94%. Every version is too wide
    there.
  - Overtime, absences known in advance (the earlier-games roster gives an injured regular his
    usual chance) and re-learning the spreads within a season are not modelled.
  - Within a player, the stats' shares are drawn independently given the team totals.
- **What MCMC bought:**
  - In the scores, nothing over ADVI: the effects are small, and both posteriors put them near 0.
  - The effects themselves (P against S) bought nothing either, or a little worse on points.
  - What it gives is honest spreads: ADVI's lasting-effect spread for points on dev was a
    fifth of NUTS's, with checkable convergence (R-hat, ESS, divergences). The share
    concentration fitted by NUTS is also well determined (ADVI within 5% after 10,000 steps).
  - The gain over plain rescaling comes from the top-down structure: team totals forecast as
    teams, and shares that add up.
- **Decision:**
  - Keep `boxbayes` as the team-coherent version beside A and gamesim's G, and use its team
    sums, margin and the joint of a player with his team where coherence matters. Its
    single-stat ranges are level with A on the honest roster (and behind on minutes), so A
    stays the single-stat forecast. Nothing here is a pre-game gain over A on a single stat:
    every such gain is on the appeared roster.
  - Before it goes into `likelihoods` or the weekly sheet: fix minutes on the earlier-games
    roster (scale only the drawn excess or deficit, or give the team minutes a range), and
    feed the injury list into the availability chance.
  - The MCMC layer can be swapped for ADVI for speed with no loss in the scores; keep NUTS for
    the spreads and diagnostics.

---

## Part M: our chance against the sportsbook's fair chance (2026-12-10)

Step 2 work: tie the stat model to the market. `nbaprops.pricecompare` reads our chance of an
over off the simulation at each posted prop line and sets it beside the sportsbook's fair
chance on the same line. The model never sees the line; the line is only where the chance is
read. Method, rules and file names are in the module docstring.

Terms used in Part M:
- **Fair chance:** the book's over chance with the vig taken out. Lead method: proportional,
  io / (io + iu), where io and iu are the chances implied by the over and under prices.
  Beside it: the power method (io^k with io^k + iu^k = 1).
- **Vig:** io + iu - 1, the book's margin on one line.
- **Our chance:** share of the simulation's 2,000 draws (version B unless named) above the
  line, as `likelihoods` computes it. Over means strictly more than the line.
- **Ahead model** (`walkforward_ahead.parquet`, the file `likelihoods --check` uses) and
  **tip-off model** (`walkforward.parquet`). Simulation fitted on the walk fold, 2020-21 to
  2023-24, as `likelihoods --check` does.
- **Timing:** `open`, `morning` (11:00 ET), `close` (about an hour before tip). The open is one
  snapshot per game: the first 15-minute point, inside the 30 hours before tip, at which any US
  book had a points line up. It is not each book's first price. A book that posted later has no
  open row, and where lines were up more than 30 hours out the snapshot sits at the 30-hour cap.
  Pairings: the ahead model with the open is labelled "fair" (the nearest clean one); the tip-off
  model has no clean pairing (M2). "Book later" means the book's snapshot came after the
  information the model had; "model later" the reverse.
- **Headline row:** one per player-game, market and timing: the consensus (median fair chance
  across books) at the modal line. Per-book rows are kept beside it.
- **d:** our chance minus the book's fair chance, in points of chance (1 point = 0.01).
- **Rows:** 2024-25 main lines only (alternates in their own table). Players who did not play
  have no outcome and are dropped from both sides. Whole-number lines: pushes are dropped from
  both sides, and both chances are "over given no push".
- **Blind return of the same sides:** what the same mix of overs and unders returns with no
  model, from the mean return of every over and every under on the same rows.

Expected (written 2026-12-10, before the first scoring run; the same text is in the module
docstring):
- **M1.** Vig at the main line about 6.8% at the close (A2), the same or a little more at the
  open (7% to 8%). Proportional and power differ by under 1 point of chance on average; their
  log losses are within 0.0005. Book log loss about 0.687 at the close, about 0.689 at the open;
  50/50 is 0.6931.
- **M2.** Our chances are worse than the book's at every timing, for both models: log loss
  0.695 to 0.705, at or above 50/50. The tip-off model is closer to the book than the ahead
  model. The ahead model's gap is smallest at the open and largest at the close. Our chances
  are calibrated against the outcome (within 2 points per middle bin). Blend weight on ours
  0.05 to 0.25; the blend beats the book by 0.0005 or less at the open and not at the close.
  Version A level with B.
- **M3.** d has a mean within 2 points of 0 and an sd of 8 to 12 points, widest for bench
  players. Where |d| >= 10 the outcome sits between the two chances, about a third of the way
  toward ours. The under lean does not show in our chances (within 1 point by market). Our
  half-point estimate misses by 2% to 4% more than the closing line (ahead), 1% to 2%
  (tip-off). Shift t: mean within 0.5 points, mean size 1.5 to 2.5 points on points; sigma
  about 2 to 3 points on points. Flat stakes on our side return about -4% to -8%.

Run: `uv run --group model python -m nbaprops.pricecompare --tidy-dir data/tidy_long`
(2026-12-10; 2,000 draws, seed 42; about 7 minutes, 10.7 GB peak; a fresh rerun gave byte-identical
files). Our survival tables equal `likelihood_check_validation.parquet` at all 1,328,455 ladder
chances (largest gap 3e-08), so our chance is exactly `likelihoods`' chance. Every number below is
in a `data/tidy_long/pricecompare_*` file, on 2024-25 unless named.

### M1. The book's fair chance and the vig

- **Rows** (`pricecompare_funnel.csv`, both seasons together, 2023-08-01 to 2025-06-30): 3,306,603
  main-market rows read. Dropped: 567 with a snapshot or last update at or after the start
  (in-play), 248,309 DFS rows, 147,500 with a price missing, 45,968 not matched to an ESPN
  player (every one is a player who was not in the box score, or whose game was not found, so
  these are voids too), 33,370
  players in the box score who did not play (void), 587,425 ladder rungs that are not the book's
  main line, 71 player-games with no walk-forward row. Left: 2,243,392 book-lines, of which 1,042,739 in
  2024-25. No main line left is a whole number in 2024-25, so no push occurs and the push rule never
  applies there.
- **Headline rows, 2024-25:** 243,081 (open 55,395; morning 83,371; close 104,315), from 18,493
  player-games.
- **Voids** (`pricecompare_voids.csv`, 2024-25, player-game-markets with a priced main line). At
  the open 5.5% have no outcome (3.3% not in the box score, 2.0% in it without playing, 0.2% no
  game found); at the morning 5.7%; at the close 2.2%. Their mean fair chance is like the played
  rows' (open: 0.4976 and 0.4948 against 0.4959), so the dropped lines were not priced as
  lopsided. What they would have scored cannot be known. The drop is the same for the book and
  for us.
- **Timing** (`pricecompare_timing.csv`). The open is a median 22.6 hours before tip (5% at 17.8
  hours, 95% at 30.1); 40.6% of open rows are 24 hours or more ahead and 94.2% are 18 or more. The
  open is thin: 1.72 books per headline row against 4.36 at the close. 20.1% of open rows sit at
  the 30-hour cap, so for those the price is a day-ahead price, not the first one. The open
  book-lines (100,453; `pricecompare_books.csv`) are Caesars 28.7%, FanDuel 18.5%, BetMGM 16.8%,
  DraftKings 13.2%, Bovada 8.5%, BetOnline 6.8%, BetRivers 4.9%, Fanatics 2.6%: no single book,
  and 15% offshore. The morning is a median 9.1 hours ahead, the close 1.07 hours. On 583 open
  rows (1.05%) the previous game of the player's team (204 rows) or of the opponent (426) had not
  ended at the snapshot, while the walk-forward features include both games. Games the night
  before usually end before the open: with a back-to-back on either side the open is a median 19
  hours before tip, against 24.4 otherwise (a review script, not an output file).
- **Vig** (`pricecompare_vig.csv`, book-lines): mean 7.02% at the open, 6.88% at the morning, 6.80%
  at the close, as A2 found.
- **Proportional against power:** the fair chances differ by 0.36 to 0.37 points of chance on
  average (95th percentile about 1.1 points), most for threes (0.74 to 0.77 points). Headline log
  loss: open 0.687943 against 0.687930, close 0.686449 against 0.686376. The method does not matter
  here.
- **Book log loss** (headline): 0.68794 at the open, 0.68707 at the morning, 0.68645 at the close.
  The close is better than the open by 0.2%, a little less than A3's 1% on the line's miss.

### M2. Our chance against the book's

- **Hypothesis:** our chance, read at the posted line, is close to the book's but worse, because
  the line already sits near the middle of the outcome.
- **Log loss, all markets, headline rows** (`pricecompare_scores.csv`; the pairing in brackets).
  Lower is better.

  | Chance | open | morning | close |
  |---|---|---|---|
  | Book fair chance (proportional) | 0.68794 | 0.68707 | 0.68645 |
  | Book fair chance (power) | 0.68793 | 0.68705 | 0.68638 |
  | 50/50 | 0.69315 | 0.69315 | 0.69315 |
  | Ours, ahead model, B | 0.69084 (fair) | 0.69327 (book later) | 0.69941 (book later) |
  | Ours, ahead model, A | 0.69103 (fair) | 0.69346 (book later) | 0.69967 (book later) |
  | Ours, tip-off model, B | 0.68587 (model later) | 0.68666 (model later) | 0.68920 (nearest, model later) |
  | Ours, tip-off model, A | 0.68601 (model later) | 0.68679 (model later) | 0.68936 (nearest, model later) |
  | Blend, ahead model | 0.68550 (fair) | 0.68592 (book later) | 0.68618 (book later) |
  | Blend, tip-off model | 0.68320 (model later) | 0.68334 (model later) | 0.68413 (nearest, model later) |

- **The tip-off pairing is not clean**, for two reasons. (1) Its availability and teammates-out
  groups hold tonight's starting five and who was out, both read from the box score after the
  game. That is later than any pre-game snapshot: lineups come out about 30 minutes before tip,
  after the close snapshot (1.07 hours), and a late scratch is in the box score too. (2) Its
  game-market group is the game's closing spread and total, taken at the same hour as the close
  snapshot. That is market information, though never a prop line; the kept lists use
  `team_spread`, `abs_spread`, `team_implied` and `implied_vs_avg`. So at every timing the tip-off
  model knows something the book did not, and its pairing at the close is labelled "nearest, model
  later", not "fair". Split by whether the player's start status differs from his previous game (a
  diagnostic, read from `features_wide`): at the close, on the 7,226 rows where it changed, the
  tip-off model scores 0.67138 against the book's 0.68684 (the ahead model 0.75307); on the 97,089
  rows where it did not, 0.69053 against 0.68642. At the open the tip-off model is ahead of the
  book on both kinds of row (changed, 1,781 rows: 0.66069 against 0.68542; same, 53,614 rows:
  0.68670 against 0.68803), so its edge there is not only the starting lineup; who is out and the
  game line are in it as well.
- **The fair pairing, ahead model at the open:** ours 0.69084 against the book's 0.68794, 0.00289
  worse (clustered se 0.00113), but better than 50/50. By market (`pricecompare_scores.csv`) ours
  is better than the open book on assists (0.68231 against 0.68672) and level on threes (0.67479
  against 0.67517); worse on points and the combined totals. Leaving out the 583 rows where a
  previous game had not ended changes nothing (ours 0.690913 against 0.687932 on 54,812 rows).
- **Ahead model at the close (book later):** 0.69941 against 0.68645, 0.01296 worse (se 0.00107),
  worse than 50/50.
- **Blend** (`pricecompare_blend.csv`; weight fitted on 2023-24 headline rows, the dev fold, from
  walk-forward predictions of models fitted on earlier seasons and simulation parameters fitted
  on 2020-21 to 2022-23; applied unchanged to 2024-25). Blend minus book, log loss, clustered se:

  | Model | Timing | Pairing | Weight on ours | Dev rows | 2024-25 rows | Blend minus book |
  |---|---|---|---|---|---|---|
  | ahead | open | fair | 0.38 | 47,723 | 55,395 | -0.00244 (0.00042) |
  | ahead | morning | book later | 0.35 | 61,574 | 83,371 | -0.00114 (0.00033) |
  | ahead | close | book later | 0.25 | 96,688 | 104,315 | -0.00027 (0.00024) |
  | tipoff | open | model later | 0.50 | 47,723 | 55,395 | -0.00474 (0.00056) |
  | tipoff | morning | model later | 0.50 | 61,574 | 83,371 | -0.00372 (0.00045) |
  | tipoff | close | nearest, model later | 0.38 | 96,688 | 104,315 | -0.00232 (0.00031) |

  In the fair pairing the blend beats the open book by 0.35% of its log loss (0.68550 against
  0.68794). At the close the ahead blend is level with the book (one se). On close rows where the
  start status did not change the tip-off blend is 0.68496 against 0.68642. Limits on the open
  result: it is one season; the kept feature lists were chosen on that season (see Review); and
  the open is a thin day-ahead price from 1.72 books. It says our forecast holds information the
  first prices do not, which the later prices then take in (0.00244, 0.00114, 0.00027 from open to
  close).
- **Our chance at the book's line** (`pricecompare_calibration.csv`, all markets). The book's fair
  chance sits near the diagonal (close: stated 30-40% happens 36.8%, 60-70% happens 65.0%). Ours,
  read at the book's line, is further from 50% than the outcome: ahead model at the close, stated
  30-40% (mean 0.361, 16,903 rows) happens 44.0% and stated 60-70% (mean 0.637, 9,964 rows) happens
  55.6%; at the open 41.8% and 57.7%. The tip-off model at the close: 41.7% and 57.2%.
- **This does not mean the ranges are wrong** (`pricecompare_fixed_marks.csv`). On marks chosen
  without a line (`likelihoods`' ladder, F3), for the same player-games and markets, the ahead
  model's stated 30-40% happens 34.6% (open rows) and 34.8% (close rows), and its stated 60-70%
  happens 66.4% and 65.7%. The line is not a neutral mark. The book puts it near the middle of
  what it expects, so a row where our chance at the line is 36% is a row where we and the book
  disagree, and the outcome falls between the two. Any forecast that lacks some of the book's
  information shows this at the book's line, however good its ranges. The size of the pull is the
  blend weight: 0.25 to 0.38 on ours, the rest on the book.
- **One level difference is real on fixed marks too.** For players with a line, our points
  chances run low (close rows, stated 40-50% happens 47.5%, 60-70% happens 68.2%) and our threes
  chances run high (stated 40-50% happens 43.0%, 60-70% happens 63.4%). This is the lean in M3.
- **Version A** is a little behind B everywhere (open 0.69103 against 0.69084); equal on points by
  design.
- **Alternate lines** (`pricecompare_alt.csv`, both prices posted): 207,653 close rows (BetMGM,
  DraftKings, FanDuel; 3,605 at the open, FanDuel only). Book 0.6046 at the close, ahead model
  0.6146, tip-off 0.6087. These lines are far from 50%, so the log losses are lower and not
  comparable with the main-line table.
- **Against expectation:** M1 as expected (vig 6.80% to 7.02%, methods level, book 0.6865 to
  0.6879). M2 partly wrong: (1) in the fair pairing the ahead model is better than 50/50 (0.69084)
  and only 0.4% behind the open book; it is behind 50/50 only at the morning and close. (2) The
  tip-off model is ahead of the book at the open and morning, from lineup timing. (3) The blend
  weight on ours is 0.25 to 0.50, not 0.05 to 0.25, and the fair-pairing blend beats the open book
  by 0.00244, five times the expected 0.0005. (4) Read at the book's line our chances are too far from 50%
  by 6 to 8 points in the 30-40% and 60-70% bins. The expectation was badly put: the ranges are
  calibrated on fixed marks (within 2 points), and the gap at the line is the book's information,
  not a fault in the ranges.
  As expected: ahead model worst at the close and best at the open; A level with B.

### M3. Where we disagree with the book

- **d = ours (B) - book fair chance** (`pricecompare_disagree.csv`, headline rows). Ahead model at
  the open: mean -1.38 points, sd 8.30, 10th to 90th percentile -11.8 to +8.6, mean size 6.51.
  At the close: mean -1.87, sd 9.00. By market at the open: points -2.30, pts+reb -2.43,
  pts+reb+ast -2.18, rebounds -1.84, assists +0.34, threes +0.47. By predicted minutes at the
  open: 28 and over -0.91 (40,871 rows), 15 to 28 -2.55 (14,103), under 15 -7.91 (421; at the
  close -11.54 on 2,112 rows). By book at the close (`pricecompare_books.csv`): -1.75 (BetMGM) to
  -2.32 (Fanatics); every book's own fair chance beats ours.
- **Large disagreements** (`pricecompare_gaps.csv`). Ahead model at the open, |d| >= 10 points:
  11,789 rows; the book is closer (log loss 0.6888 against ours 0.7019). Where ours is above, the
  share over (0.5316) sits 0.29 of the way from the book's mean chance (0.4912) to ours (0.6304);
  where ours is below, 0.43 of the way. At the close (|d| >= 10) the share moves only 0.12 to 0.19 of the way
  toward ours. At |d| >= 20 (1,364 open rows) the book is still closer. The tip-off model's large
  disagreements are closer to the outcome than the book at the open (0.54 to 0.62 of the way) and
  not at the close (0.33 to 0.48).
- **Under lean** (`pricecompare_lean.csv`, share over minus mean chance). The book: -0.57 points
  at the open, -1.01 at the close (player-games), -1.61 and -1.07 on book-lines (A2's unit).
  Ours runs the other way: the ahead model understates overs by 0.81 points at the open and 0.86 at
  the close. By market at the close: points +2.36, pts+reb +2.25, pts+reb+ast +1.72, rebounds
  +0.45, assists -0.40, threes -1.43. So the book's under lean does not show in ours; ours has its
  own lean, too low on points and the combined totals and too high on threes.
- **Points scale** (`pricecompare_points.csv`, half-point headline rows, model B). Mean miss of the
  line against our half-point estimate, and t (the points our range must move to match the book's
  chance; positive = the book expects more):

  | Model, timing | Points line / ours (gap) | Log loss gap | mean t, mean size of t | sigma |
  |---|---|---|---|---|
  | ahead, open (fair) | 5.3390 / 5.3871 (+0.90%) | +0.0041 | +0.47, 1.20 | 0.72 |
  | ahead, close (book later) | 4.9666 / 5.0981 (+2.65%) | +0.0155 | +0.58, 1.24 | 1.25 |
  | tip-off, close (nearest, model later) | 4.9666 / 5.0136 (+0.95%) | +0.0053 | +0.56, 1.10 | 0.73 |

  sigma: the sd, in points, of random errors in the book's line that would raise its log loss to
  ours. At the close the ahead model's points chances are as good as the book's line would be with
  random errors of sd 1.25 points; pts+reb+ast 2.06, threes 0.15. Where ours is better than the book
  (ahead at the open on assists and threes) sigma is 0. On points the book expects 0.5 to 0.6 points
  more than our range, the lean above.
- **Returns** (secondary; `pricecompare_returns.csv` and `pricecompare_returns_split.csv`; a flat
  1-unit stake at each book's own posted price and line, with d against that book's own fair
  chance; the vig is 6.8% to 7.0%). Every over loses 9.64% at the open and 8.44% at the close;
  every under 3.54% and 4.40%. Our side, ahead model, |d| >= 10: +4.23% at the open (21,851
  book-lines, 32% of them overs; se 1.46% clustered by game, 1.32% by date) and -0.86% (se 0.90%,
  113,902) at the close. What the open figure is and is not:
  - It is all from the under side: unders +6.97% (14,901), overs -1.66% (6,950). The same mix of
    sides staked blind returns -5.48%, so the model's part is about 9.7 points.
  - It is not one book (each of the eight is positive, +2.8% to +5.3%), not one market (assists
    +11.0%, threes +5.4%, pts+reb+ast +3.8%, rebounds +3.6%, points +2.7%, pts+reb -0.6%), and
    not a timing leak (+4.04% where neither team played the night before, 18,455 bets).
  - By month it is positive in seven of nine; October (-1.3%) and April (-0.3%) are not.
  - The same rule on 2023-24 returns +6.51% (se 1.52% by game, 1.60% by date; 31,944 bets), so
    the sign repeats in a second season.
  - It is not evidence of money to be made. These are the first posted prices in a historical
    feed, 1.72 books a row, at whatever size those books took; the bets are 21,851 book-lines on
    214 dates, and book-lines in one game move together; and the kept lists were chosen on
    2024-25 (Review).
  It is consistent with the blend result: the first prices leave out some of what the box scores
  say, and by the close that is gone (-0.86%).
- **Against expectation:** d's sd (8.3 to 9.0 points) is inside 8 to 12, and its mean (-1.4 to -1.9) is
  within 2 points of 0, as expected, but it is -2.2 to -3.2 on points and the combined totals. Widest for bench
  players, as expected. Toward ours: 0.29 to 0.43 at the open, near the third expected; at the close
  less (0.12 to 0.19 at |d| >= 10). The under lean is not in ours, as expected, but ours has a lean of its own
  (points +2.4 at the close), not within 1 point. The ahead model's points miss is 2.65% behind the
  line at the close, inside 2% to 4%, and 0.90% at the open; the tip-off model 0.95%, inside 1% to
  2%. mean t 0.47 to 0.58 (expected within 0.5), mean size 1.10 to 1.24 (below 1.5 to 2.5); sigma
  0.72 to 1.25 on points (below 2 to 3). Returns are not -4% to -8%: at the open they are positive
  in both seasons; at the close -0.86%.

### M, Review and decision

- **Leaks checked.** Prop rows are read only for commence times before 2025-07-01, inside the
  parquet read; walk-forward rows only for seasons through 2025. Snapshots at or after the start
  or the ESPN tip are dropped. The main line and the modal line are chosen from prices and book
  counts, never the outcome. Voids are dropped from both sides; outcome-based row choice is limited
  to that. Simulation parameters: the walk fold (2024-25 rows) or 2020-21 to 2022-23 (2023-24 rows).
  The blend weight is fitted on 2023-24 only. Our actual totals equal the prop table's `actual` on
  every row.
- **Known optimism:** the kept feature lists were chosen by scoring on 2024-25 (catalog E5), and
  the models scored here are the ones those lists were chosen for. So every 2024-25 score of ours
  in Part M, the blend gain and the open return included, is on the season the lists were picked
  on. 2023-24 is not a clean second season either: it was training data when the lists were
  picked. A clean check needs the test seasons, which this module does not read. The tip-off
  model reads the box score's absences and the game's closing line. A previous game of either
  team had not ended at the open snapshot on 1.05% of open rows.
- **Review (2026-12-10, second pass, by a reviewer who did not build it).** Checked: the open
  snapshot's definition in `backfill.find_open`; what the ahead model holds for a walk-forward
  row; the snapshot against the previous games of the player, his team and the opponent; the
  dropped rows by status; prices, vig removal (both methods, plus and minus prices), the push
  rule, the main and modal line, the DFS and in-play drops; that every table scores all chances
  on the same rows; the blend fit; the returns, recomputed from `pricecompare_rows.parquet` with
  separate code; calibration against `likelihood_check_validation.parquet`. Rescored from the
  builder's saved draws (the draw code is unchanged; two runs gave identical files). Every number
  the builder reported was reproduced, and the older output files are unchanged.
  - **Fixed in the code.** `prev_game_open` counted only the player's team. The opponent's
    previous game feeds the opponent features too: 583 open rows, not 204. Scores without them
    are unchanged. Added `both_rested`, the voids file, the fixed-marks file, the split of the
    open return, a standard error clustered by date, the blind return of the same sides, and the
    2023-24 rows of the returns file.
  - **Corrected in the text.** (1) The open is the game's first snapshot with any points line
    inside 30 hours, not each book's first price; 20.1% of open rows sit at the 30-hour cap.
    (2) The tip-off model's pairing is unclean because of box-score absences and the game's
    closing line as well as the starting five; its lead at the open is not "mostly" the lineup.
    (3) "Not matched to an ESPN player" rows are players absent from the box score: voids, not
    name misses. (4) "Miscalibrated at the line" is now stated as what it is: on fixed marks the
    ranges are calibrated, and at the book's line the outcome is pulled toward the book.
    (5) The open return is softened as written in M3.
  - **No leak found** in the ahead/open pairing. The ahead model's inputs are older than the
    open snapshot on 98.95% of open rows, and the results are the same without the rest. The
    model does know the player played (a row exists only then); the book's line is void if he
    does not, so both are conditional on it.
  - **Row selection.** Dropping players who did not play is the only outcome-dependent choice.
    Void lines were priced like played ones. The book's under lean at the open is there for
    players who had not missed a team game (-0.5 points of chance, 52,038 rows) and larger for
    players back from one or more missed games (-1.1 on 3,215 rows); the open return is the same
    without the returning players (+4.0%). These three figures are from a review script, not an
    output file. Whether players listed questionable who then played were priced low cannot be
    checked: the injury-report history starts in December 2026.
  - **Not verified.** A fresh run without the saved draws was not repeated in the review. The
    wide feature build was not re-audited feature by feature (the E1 audit stands). Whether an
    open price could have been bet, and at what size, is not in the data.
- **Decision:** the ahead model at the open is the nearest clean comparison: on its own 0.4%
  behind the open book on log loss, ahead on assists, level on threes; blended, 0.35% ahead of the
  open book, on the season its feature lists were chosen on. At the close the book wins and a
  blend adds nothing. Our ranges need no calibration layer: they are calibrated on fixed marks.
  When our chance is set beside a posted line in content, say that the line carries information
  and that the outcome tends to fall between the two chances, nearer the book. One thing in our
  own forecasts to fix: for players with a line, points and the combined totals run about 2 points
  of chance low and threes about 1.5 high. Not fitted here. The blend and the return table are
  step 2 results, not betting advice.

---

### M4. The books' chance beside ours on the public page (2026-12-15, step 2)

Steve's decision (2026-12-15): the page shows, per player and stat with a line, the books' chance
of going over beside our model's chance of the same thing, with a fixed note.

- **Books' chance** (`sitelines.fair_over`): at the most common main line (`line_mode`), each
  book's two prices as chances scaled to add to 1 (the proportional method of M1), averaged over
  the books at that line. `fair_books` is the count.
- **Our chance**: both forecast jobs (`daily`, `gamedaylive`) now store `curve_<key>` columns, the
  chance of k or more for every k (`weeksheet.CURVE_TOP`), from the same draws as the page's
  other chances. The page reads the chance of more than the line from it (`sitepage`). It is not
  shifted (as the page's other chances are not), and it is left out where the row's range was
  moved for a teammate who is out, since the chances are not redone for that.
- **Expected before the run**: the books' chance near 45% to 55% (the main line is the most
  evenly priced one), ours wider, about 25% to 75%, a little under 50% on points (M3: for
  players with a line our points chances run about 2 points low).
- **Observed, books' side** (stored lines of 2026-12-14, 269 rows, 11 games): points 5th to
  95th percentile 47.1% to 52.3% (130 rows, 4.9 books at the line); points+rebounds and
  points+rebounds+assists the same; rebounds, assists and threes wider, 36% to 63% (one book a
  row, and a half-point is a bigger step on a small count).
- **Observed, our side**: the curve gives exactly the stored chances (20 or more points equals
  more than 19.5, on every row of a game-day forecast for 2026-12-03, and in the tests). The
  paired spread of our chance at real lines was NOT observed: the laptop has no forecast and
  lines for the same day (its tables stop at 2026-12-03, its line copy has a gap from
  2026-12-02 to 2026-12-11). Read it from the Mini's first day with both.
- **Observed, paired** (the live page's data file, 2026-12-15, lines read 20:30 UTC; 2 games,
  both on the game-day forecast's six-hour fit from the 3:15 PM ET report; a description, not a
  score): our chance of going over, lowest / median / highest: points 39% / 47% / 64% (24
  players), rebounds 40% / 48% / 64% (22), assists 36% / 53% / 65% (22), threes 33% / 51% / 68%
  (22). Absolute difference from the books' chance: median 3 to 5 points of chance, largest 10 to
  15. Narrower than the 25% to 75% expected, and the points median is under 50% as expected.
  One evening and two games: too few to say the expectation was wrong.
- **The fixed note** (the page's `CHANCE_NOTE`, shown wherever the column has a number): the
  model never sees the line; the line carries late news, lineups and where the money has gone;
  when the two differ by a lot it is more often our miss (M2: stated 60% to 70% at the book's
  line happens 55.6% at the close); not a pick.
- **Cost**: the game-day forecast on the laptop 12.9 s and 6.68 GB with the curves (13 to 17 s
  and 6.6 to 6.8 GB before). No new pull, no Odds API credit.
- **Decision**: include, as a comparison with the note. Not a model input, not scored here.

## Part N: a learned game simulator (2026-12-10; fitted and scored on the laptop)

`nbaprops.gamenet` is a network that plays a whole game one possession at a time: the game the
Markov chain of Part I plays, with the chain's counted tables replaced by learned conditionals.
**Everything ran on the laptop**: data preparation, the fits (CPU), the draws (the laptop's GPU)
and the scorer. The Databricks GPU job (`deploy/databricks/gamenet/`) was built and never run:
the workspace's GPU service is not enabled. Nothing sees a betting line. Method and rules are in
the module docstring. Reviewed twice on 2026-12-10: before any real fit (N, Review: the loss, the
sampler's masks, the fit's speed and the compute estimate) and after the first real run (N3,
Review: what the in-game runs knew, where the points go, the runs on dev and a second seed). N1
and N2 are as written before the real runs; the real scores are in N3.

Folds as boxbayes (Part L): **main** fits 2020-21 to 2023-24 and scores 2024-25 (the 26,331 rows
of the 1,231 games of I4 to I6, J1 and L2); **dev** fits 2020-21 to 2022-23 and scores 2023-24.
Ten percent of fit-season games (by game, seed 42) are "stop" games for early stopping. Nothing
after 2024-25 is read. Rosters as Part L: the **earlier-games roster** is the lead (who plays is
drawn); the **appeared roster** knows who played; the **strict roster** is the lead with every
forecast from before the game. In-game there are two: one that knows who appears later and one
that knows only the game so far (N3, Review).

### N1. Design and data

- **Hypothesis:** learned conditionals given each player's pre-game forecast fix the chain's
  weak parts (the credit's 1% to 2% loss, narrow ranges, substitution churn) while keeping what
  the chain earns (a player's points with the game total), because one network sees the whole
  state: score, clock, both fives, every player's minutes and stats so far and his forecast.
- **Built** (`nbaprops.gamenet`):
  - **Step:** one possession of the possessions table (Part H). Before each possession each team
    may change players (how many, 0 to 5; who comes off; who comes on, from the available bench).
    Then the ending (the chain's six; an end of period takes the rest of the clock, so it cannot
    be drawn with more than 72 seconds left), its points (0 to 4), its length (22 bins, uniform
    inside a bin, never past the clock), the offensive rebounds (0 to 3), and pointers over the five on
    the floor (plus a "team" entry) for the scorer, the assister, each offensive rebounder and
    the defensive rebounder. The next possession goes to the other side; the period rule and
    overtime as in the chain.
  - **Five a side at every step by construction**, so a team's minutes are exactly 5 x the
    game's length: 240 in regulation, 25 more per overtime. Stats are credited only to the five
    on the floor (tests).
  - **Players described by features known before tip-off,** never per-player ids. The ahead
    model's walk-forward forecast (predicted minutes, per-36 rates and counts for the four
    stats; a player without a row for this game takes his latest earlier row, else a
    no-forecast flag). His rank and top-five flag on the roster (recomputed in each simulated
    game among the players available in it, which is how the fit saw them). His usual on-floor
    pattern
    (chainsubs' history: last 20 games plus season to date, strictly before the date, 3
    pseudo-games of the league shape), in eight 6-minute blocks, and his number of earlier
    games. Team inputs: each side's points per possession for and against and possessions per
    game over its earlier games of the season, shrunk to the earlier seasons' league.
  - **Network** (436,310 parameters). A player MLP gives each rostered player a 64-vector from
    his descriptors and his state so far. A team is the masked mean of those vectors over its
    five, and over its available bench. It is a mean, and the count is not an input, so roster
    size is not read. A GRU cell (128) carries the game's history. The heads are small MLPs, and
    the pointers score each player's vector against the step's context.
  - **Training:** teacher forcing on real games. The loss is the sum of every head's negative
    log-likelihood, per possession, and each term is the log chance of what the sampler would
    draw. A set of players changed is the exact chance of the set (every order it can be drawn
    in, at most 120). A possession that ran to the end of the clock is the chance that its
    length reaches the clock. A real target the sampler cannot draw is left out and counted (55
    of 943,238 fit and stop possessions on main). AdamW (lr 2e-3, weight decay 0.01), gradient
    clip 1, batch 32 games (64 in the GPU job). Early stopping on the stop games, which are fit-
    season games (patience 3, at most 30 epochs). A checkpoint every epoch; a rerun resumes, and
    a fit that has stopped early is not trained further. bf16 autocast on CUDA.
  - **One `step` function** gives both the log-likelihoods (real actions) and the draws, so the
    two cannot drift apart. The fit calls it once for all the possessions of a batch: with real
    actions the state before each step is a running sum of the data, and only the GRU needs a
    loop over the steps. The sampler calls it once a step. A test holds the two to the same loss
    and gradients.
  - **Sampling:** batched roll-outs on the device, 400 games per matchup. Pre-game runs start
    from the tip on both rosters. In-game runs start after minutes 12, 24 and 36 on the appeared
    roster: the real possessions of the periods played go through the same step with real
    actions, then the network plays on. Seed 42. One torch generator per chunk, so the draws
    from one saved model repeat exactly on the same device and chunk size (tested on the CPU,
    checked on MPS). A refit does not repeat bit for bit (Review).
- **Departures from the recommended design, and why:**
  - Substitutions are offered before every possession, not only at dead balls. The data records
    lineups at each possession's first action, so that is the finest step there is. The network
    sees the ending just played and learns that a change after a live-ball rebound is rare.
  - Team strength comes from season-to-date points per possession and pace, not chainteams'
    rate offsets. This keeps the module free of the chain's machinery. It is the likeliest
    reason for the game total to come out a little behind the chain (expectation below).
  - The credit gives all of a possession's points to one scorer, the player with the most. Two
    players scored in 3,047 possessions (0.26%).
  - A GRU cell with masked-mean pooling, not a transformer. Sampling is step by step anyway, so
    a recurrent state is the cheap way to carry history, and one cell serves both paths.
  - Scoring runs on the laptop, not the GPU. It reads the repo's tables and the saved
    yardsticks, and it takes seconds.
  - No fouls. The chain has none either, but foul trouble drives real substitutions.
  - Earlier-games availability is drawn per simulated game from chainsubs' counted chance (as
    the chain), not boxbayes' refined chance.
- **Data** (`prepare`, 17 s main, 14 s dev, about 4.7 GB peak):

  | | main | dev |
  |---|---|---|
  | Games fit / stop / held | 4,293 / 477 / 1,231 | 3,185 / 354 / 1,231 |
  | Possessions (steps) | 1,187,157 | 943,238 |
  | Held rows (walk-forward) | 26,331 | 26,427 |
  | Held rows off the earlier-games roster | 423 | 414 |
  | Players a side, appeared / earlier-games roster (mean) | 10.6 / 18.3 | 10.6 / 18.6 |
  | Slots a side, largest (appeared / earlier) | 16 / 29 | 16 / 33 |
  | Folder to upload (`data/tidy_long/gamenet/<fold>/`, with the strict roster) | 72.6 MB | 60.3 MB |

  - The earlier-games roster lists 18.3 players a side because it holds everyone from the
    team's earlier games this season; each is available with his counted chance.
  - 18 side-possessions (main) were not five a side; each takes the five of the nearest step.
  - Six roster members are on the floor in the stints but have no walk-forward row; they are
    flagged no_forecast.
  - **Credit check** (main; dev within 0.1 point): the step credits rebuild each player's real
    totals from the events.

    | | Player-games equal | Share of the real total credited |
    |---|---|---|
    | Points | 94.1% | 99.8% |
    | Rebounds | 97.4% | 99.4% |
    | Assists | 99.6% | 99.9% |
    | Threes | 99.9% | 99.9% |

    Points are the loosest. Against the real box score of the 26,331 held rows: equal in
    94.5% of player-games, mean absolute gap 0.07 points, 1.1% off by more than 1 and 0.3% off
    by more than 2, at most 4; the credited total is 0.2% low (players with 20 or more points
    0.07 low on average). Two players scored in 589 of the 243,919 held possessions, and 62% of
    those second scorers had free throws only. Rebounds: 96.7% equal, mean gap 0.03. The scores
    compare the draws with the real box score, so this gap counts as model error. The team's
    points from the steps are 0.12 a game below the real score (points by the defence are left
    out).
- **Real churn** on the 1,231 held games, by the sampler's counters: a new five in 8.6% of
  team possessions (not period starts), runs of one five of 10.3 possessions, and a new five at
  81% of period starts. The chain's real figures are 8.5% and 10.4.
- **Leaks:**
  - Normalisation, the allowed (ending, points) pairs, the defensive-rebound rule, the league
    shape and the availability table are all counted on fit (or fit-season) games only.
  - The descriptors and team inputs of a game are unchanged when that game and every later
    game are removed or altered. This is tested on synthetic tables.
  - The walk-forward forecast is the ahead model's out-of-sample prediction for the season.
- **Inherited and named:**
  - On the earlier-games roster, a player who appeared takes this game's walk-forward forecast;
    one who did not takes his latest earlier one. This is chainsubs.earlier_roster's rule, used
    by the chain and boxbayes. A row exists only for players who appeared, so a fresh forecast
    marks a player who played. Measured on the 45,040 members of the 2024-25 earlier-games
    rosters: 57.6% have a fresh row; for them the fresh forecast and the latest earlier one
    (median 2 days old) differ by 1.65 minutes and 0.92 points on average, and the fresh one is
    the better forecast (minutes miss 4.72 against 5.02). The players who did not appear have
    forecasts a median 8 days old (a tenth over 68 days). The network has no input for a
    forecast's age and is fitted on fresh forecasts only, so it cannot read who played from
    this. The **strict roster** (same members and slots, every forecast from before the game)
    is sampled beside it to bound the effect; it also pays for older forecasts, so it is an
    upper bound, not the size of a leak.
  - Training uses the appeared rosters of the fit games, so the network never sees a listed
    player who does not play. In sampling, "available" therefore means "appears": each listed
    player is in a simulated game with his counted chance (10.6 a side on average, against
    10.5 who really appeared; the chance is well calibrated by tenth: 0.11 against 0.11, 0.65
    against 0.64, 0.92 against 0.91), and the rest are left out of that game.
  - Lineups are the stints rebuilt after the game, so nothing here is live.

### N2. Smoke run and compute estimate

- **Expected (before the first smoke run):** about 15 to 25 s for one epoch on 300 games on the
  CPU. The per-possession NLL falls from about 14.7 (untrained) to 11 to 13. Untrained or
  one-epoch games are too short. The scorer runs end to end on 20 games.
- **First smoke run** (the builder's, before the review; its files are kept as
  `*_smoke300_builder_before_review`): one epoch on 300 games in 15.1 s, train NLL 11.65, stop
  NLL 9.11 by the old loss; game totals 45 to 50 points short.
- **Expected (before the review's smoke run):** with the faster loss, about 3 s an epoch. Stop
  NLL 7 to 8 after 15 epochs (the exact set term makes it lower than the old loss at the same
  weights). Team points 100 to 118 against a real 113, possessions 190 to 215 against a real
  199, a new five in 5% to 15% of team possessions. If points stayed 45 short with the
  possession count right, that would be a bug, not undertraining.
- **Review's smoke run** (laptop CPU, M2 Max; `fit --max-games 300 --epochs 15`, then `sample
  --max-games 40 --sims 40 --model-tag _smoke300`, then `score`; files in
  `data/tidy_long/gamenet/main/*_smoke300`):
  - Fit: 15 epochs of 10 batches of 32 games, 0.27 s a batch, 44 s in all. Stop NLL 8.92 after
    one epoch, 7.93 after 15 and still falling.
  - Sample: 6 to 8 s per run of 1,600 simulated games, all six runs (the 40 games are spread
    over the season; the first games of a season have thin earlier-games rosters).
  - The game moves toward the real one with training, so the short games were undertraining:

    | 40 held games | Real | One epoch (builder) | 15 epochs |
    |---|---|---|---|
    | Team points | 113.1 | about 90 | 104.6 |
    | Possessions a game | 198.8 | | 187.1 |
    | A new five, share of team possessions | 8.8% | | 8.5% |
    | Run of one five (possessions) | 10.1 | | 10.3 |
    | A new five at a period start | 79% | | 81% |

    The 15-epoch net still loses time two ways: it draws an end of period with 38 seconds left
    on average (real: 8), and its possessions are 1 second too long (15.4 against 14.3). Both
    are fit quality on 300 games. Before the review an end of period could be drawn at any
    clock; it is now masked above 72 seconds.
  - Score: every table was written (three pre-game runs, three in-game). The scores are of a
    toy fit on 40 games and are not reported.
  - Box score: team minutes equal 5 x the game's length in every simulated game; the players'
    points sum to 99.9% of the team's (the rest is the "team" entry) and never exceed it.
- **Timings measured on the laptop** (speed does not depend on the weights):
  - Training, seconds per batch (forward and backward over whole games):

    | Batch | CPU, after review | CPU, step by step (before) | MPS, after review |
    |---|---|---|---|
    | 32 games | 0.27 | 1.57 to 1.96 | |
    | 64 games | 0.47 | 1.97 | 0.38 |
    | 128 games | about 1.0 | 2.74 | |

    Before the review the loss ran the whole network once per step: about 246 Python steps of
    a few hundred small operations each (profiled: 0.92 s forward and 0.82 s backward for 32
    games, almost none of it arithmetic). Now the heads run once over every possession of the
    batch and only a GRU cell loops. Peak memory 4.2 GB at batch 64, 7.2 GB at 128 (CPU,
    resident, with the data).
  - Sampling, per simulated game per loop step (the loop runs until the longest game in the
    chunk ends). Unchanged by the review, and measured again on MPS with 16,000 games on the
    device: 2.8 us (appeared), 4.2 us (earlier-games), 3.2 us (in-game from minute 24, where
    the loop also replays the played part).

    | Sims on the device | Roster | CPU | MPS |
    |---|---|---|---|
    | 16,000 | appeared | 7.8 us | 2.9 us |
    | 16,000 | earlier-games | 10.5 us | 4.3 us |
    | 40,000 | appeared | | 3.1 us |
    | 40,000 | earlier-games | | 4.3 us |

    A 40,000-game chunk on the 29-slot earlier-games roster peaks at 4.6 GB resident on the CPU,
    so 100 games x 400 sims per chunk fits an A10's 24 GB.
- **Size of the work:**
  - Main fit: 4,293 games, 68 batches of 64 per epoch, about 850,000 possessions per epoch.
  - Dev fit: 3,185 games, 50 batches.
  - Sampling one seed on main: 6 runs (three pre-game rosters, three in-game starts) x 1,231
    games x 400 = 2.95 million simulated games, about 250 to 270 loop steps each.
- **Laptop estimate (from the measurements above):**
  - Main fit: 68 batches x 0.47 s is about 35 s an epoch with the stop games. 10 to 30 epochs
    is 6 to 18 minutes on the CPU; 15 epochs, 9 minutes.
  - One seed's draws on MPS: appeared pre-game 6 minutes, earlier-games and strict 9 minutes
    each, three in-game runs 7 minutes each: about 45 minutes.
  - Main one seed about 55 minutes; dev (fit and three pre-game runs) about 30; a second seed
    55. **All three: about 2.3 hours of laptop compute.**
- **A10 GPU-hour estimate.** An ESTIMATE, not a measurement: nothing has run on a GPU. The
  assumptions:
  - A CUDA batch of 64 takes 0.1 to 0.5 s (the CPU takes 0.47; what is left is one large pass
    and about 250 small GRU-cell calls). 10 to 30 epochs. So the fit is 1 to 17 minutes.
  - Sampling on the A10 is 1 to 2 times faster than the M2 Max GPU: 22 to 45 minutes a seed on
    main, 12 to 23 on dev.
  - Job start-up (environment install) 5 to 15 minutes per job. Unverified.

  | Job | Fit | Sample | Total (with start-up) |
  |---|---|---|---|
  | Main fit + sample, seed 42 | 1 to 17 min (central 4) | 22 to 45 min (33) | 0.5 to 1.3 h (central 0.8) |
  | Dev fit + pre-game sample | 1 to 12 min (3) | 12 to 23 min (17) | 0.3 to 0.85 h (0.5) |
  | Second seed (main, 43) | as main | as main | 0.5 to 1.3 h (0.8) |
  | All three | | | **1.3 to 3.4 A10-hours, central about 2.1** |

  - The fit's wall-clock cap (150 minutes, checked after each epoch) and the job timeout (240
    minutes) bound any one job at 4 hours.
  - **Cost:** the A10's serverless DBU rate is not known here. Read it from the first run's
    billing (`system.billing.usage`, as the tuning job's README describes) before the full runs.
    Cost = A10-hours x DBU per hour x $ per DBU.
- **What it means:**
  - The builder's estimate (1.8 to 8 A10-hours, central 3.7, and about 3 hours on the laptop)
    rested on the slow loss. With the fit at minutes, sampling is nearly all of the work, and
    the laptop's GPU does one seed in about 45 minutes.
  - The GPU job buys no speed worth paying for. Its value is not tying up the laptop for two
    hours. Steve decides.
  - Not built, and the next things to try if sampling cost matters: refilling finished slots
    (finished games idle for about 25% of loop steps), skipping the heads on the replayed part
    of an in-game run, and bf16 sampling.

### N3. Scores

**Expected** (written 2026-12-10, before any real fit; seed 42, 400 games per matchup, on the
same rows as the chain, gamesim and boxbayes). Yardsticks on the 26,331 main rows, mean miss of
the median, then pinball:

| | Points | Rebounds | Assists | Threes | Minutes |
|---|---|---|---|---|---|
| Version A | 4.471, 1.655 | 1.849 | 1.265 | 0.825 | 4.702, 1.766 |
| Chain, simple rule, earlier-games | 4.633 | 1.902 | 1.324 | 0.840 | 4.992 |
| Chain, hazard rule, earlier-games | 4.636 | 1.912 | 1.321 | 0.843 | 5.165 |
| Boxbayes BB, earlier-games | 4.470, 1.655 | 1.856 | 1.268 | 0.827 | 4.820, 1.818 |
| Chain, simple rule, appeared | 4.484 | | | | 4.524 |
| Boxbayes BB, appeared | 4.359 | | | | 4.479 |

- **Single stats, earlier-games roster (the lead):**
  - Between the chain and the ahead model, nearer the ahead model: points 4.52 to 4.65 (1% to
    4% behind A, 0% to 2.5% ahead of the chain); rebounds 1.87 to 1.92; assists 1.28 to 1.33;
    threes 0.83 to 0.85; pinball in the same order.
  - Why: the pointers see each player's forecast directly, so the share of the stat should beat
    the chain's counted shares. But a stat line is still the sum of about 200 drawn choices, and
    a small bias in any head compounds; the ahead model is fitted to the stat itself.
  - Behind boxbayes BB on every stat (1% to 4%): BB keeps the ahead model's forecast as its
    centre, and this network does not.
- **Strict roster (earlier forecasts only), beside the lead:** 0.5% to 3% behind the
  earlier-games roster on points (4.55 to 4.75) and 1% to 5% behind on minutes, because its
  forecasts are older (the forecast itself is 6% worse on minutes for the players who appeared),
  not because a leak was closed. A gap much larger than that would mean the lead reads
  something from the fresh rows.
- **Minutes, earlier-games roster:** 4.75 to 5.00, 1% to 6% behind A. Ahead of the hazard rule
  (5.165), level with or ahead of the simple rule (4.992), level with or behind BB (4.820). Drawn
  availability costs here as it does for BB.
- **Ranges:** points 79% to 84% inside 10-90 (the chain 79%, A 84%); combined totals 75% to 81%
  (the chain 71% to 73%); minutes 78% to 86% (the simple rule 69%, the hazard rule 85%). The
  GRU and the learned heads give game-to-game spread the chain's tables do not.
- **Appeared roster:** level with A to 2% ahead on points (4.38 to 4.50); minutes 4.45 to 4.65.
  This roster knows who played.
- **Game total and margin** (the closing line is a yardstick only):
  - Game total mean miss 14.3 to 14.8. The chain had 14.34, gamesim 14.40, the closing total
    14.14. The simpler team inputs may put it a little behind the chain.
  - Margin within 5% of the chain's mean miss, its sd 15.0 to 16.5 (real 15.9), inside 10-90 by
    the signed rule 76% to 82%.
  - Overtime 3.5% to 5.5% (real 4.9%; the chain 3.4%). The network sees score and clock, so
    late, close play is in its reach even without fouls.
- **Player's points with the game total:**
  - Correlation +0.15 to +0.20 against a real +0.177 (the chain +0.165, G +0.166).
  - On the fixed marks, the joint chance 0.2% to 0.6% better than the product of its own single
    chances on log loss, as the chain and G. The single chances' level moves this by season
    (J1 Review), so dev may show the opposite sign.
- **Two teammates:** correlation -0.03 to +0.01 against a real -0.030. No gain over the
  product, as for the chain and G.
- **Double-doubles:**
  - 7% to 8.5% against a real 8.5% (the chain 7.2%).
  - Log loss 1% to 4% behind `likelihoods`; the triple-double still understated.
- **Substitution realism:** a new five in 7.5% to 9.5% of team possessions (real 8.6%), runs of
  9 to 12 possessions (real 10.3), a new five at 70% to 90% of period starts (real 81%).
  Possessions a game 198 to 203 (the table has 197.8; the sampler plays about two short
  end-of-period possessions more), and no game cut at the 420-step guard. This is
  the part where the network should beat the simple rule (13.4%, 7.1) clearly and match the
  hazard rule (9.1%, 9.8).
- **In-game** (appeared roster; pinball of the final total against the checkpoint trees and
  gru_ens):
  - Minutes 2% to 8% behind the trees at 12, 24 and 36 (the chain was 4% to 18% behind).
  - Points within 0% to 3% of the trees at 12, and 1% to 5% behind at 36.
  - Behind gru_ens on every target. The possession GRU is fitted to the rest of the game
    itself; this network rebuilds it.
- **Dev (2023-24):** the same order of methods, with the scores within the season-to-season
  spread the other parts show.
- **What would change the plan:**
  - If the earlier-games single stats come out no better than the chain's, the learned credit
    has bought nothing, and the network is worth keeping only for churn and joint outcomes.
  - If they come out level with A, it is a candidate for joint markets in `likelihoods`.

**Expected before the second review's runs** (written 2026-12-10 after the first real run, main
seed 42, and before each of these was run):

- **In-game on the roster known at the checkpoint** (`fair`, seed 42; the run above handed the
  simulator everyone who appears later): the edge over the checkpoint trees shrinks. Minutes
  pinball level with the trees to 4% ahead at 12 (it was 7.5% ahead), within 2% either side at
  24 and 36. Points within 1.5% either side at every checkpoint. On the rows of players who had
  not yet played at the checkpoint the fair version is clearly worse than the one that knows
  they will play; on the rows of players who had played, the two differ by under 2%.
- **Dev fold (2023-24), seed 42:** the same order as main. Earlier-games roster points 1% to 3%
  behind boxbayes BB's dev figure, minutes 2% to 6% behind it; game total 2 to 5 points low on
  average (the stop games of the fit seasons are 3.6 low); overtime 1.5% to 3% of games against
  a real 4% to 6%; a new five in 8% to 9.5% of team possessions. Fixed marks: the joint chance
  worse than the product of its own single chances by 0.1% to 0.5%, the sign every earlier
  method showed in 2023-24.
- **Main, seed 43:** the fit stops between epoch 12 and 25 with a stop NLL within 0.01 of seed
  42's. Single stats within 0.6% of seed 42 (earlier-games points 4.51 to 4.57, minutes 4.97 to
  5.03); game total mean miss within 0.2; in-game pinball within 1% at every checkpoint. The
  average length of a possession is free to drift by about 1% between fits (teacher-forced, seed
  42's length head is 0.15 s short on its own fit games), so the game total's level may move by
  2 to 3 points between seeds.

- **Main, seed 43, lead roster redrawn with the corrected length draw** (written after seed
  43's scores and before this run; `--length-draw fit`, kept apart under the tag `_fitdraw`).
  Seed 43 plays 8 possessions a game short with the even draw, and on its stop games the
  corrected draw is the nearer one (total 1.0 high against 6.8 low). Expected on 2024-25: game
  total mean miss 14.8 to 15.1 with the median 1 to 2.5 points high (it was 15.72 and 6.4 low);
  points and minutes within 0.5% of the even draw's 4.529 and 5.018; overtime still about 2%.

**Observed** (2026-12-10). Three runs were made on the laptop, one at a time: main seed 42, dev
seed 42 and main seed 43. Each fit ran on the CPU (batch 64) and each set of draws on the
laptop's GPU, 400 games per matchup. The Databricks GPU job was never run: the workspace's GPU
service is not enabled, so the laptop did the whole plan. Every number here was recomputed or
re-derived in the second review (N3, Review, below). What to keep in mind:

- **The lead is the earlier-games roster**: who plays is drawn, not known. The appeared roster
  knows who played. The strict roster is the lead with every forecast from before the game.
- **The ahead model's kept lists were chosen on 2024-25** (walkforward's own caveat), and its
  forecasts describe the players here. The main fold is therefore not a clean test of anything
  built on them; the dev fold has the same forecasts one season earlier.
- **Lineups are rebuilt after the game**, so no in-game number here is live.
- Nothing sees a betting line. The closing line is a yardstick only.
- Numbers are main seed 42 unless a table says otherwise. The mean miss is of the median.

**Fits.** Main seed 42: 19 epochs of 68 batches, 32 s each, 10 minutes; best stop NLL 7.710
(epoch 16). Draws: nine runs, 70 minutes (pre-game 8.6, 8.6 and 6.2; in-game 6.4 to 6.6 on the
appeared roster and 8.9 to 9.1 on the roster known at the checkpoint). Scoring: 20 s.

**Single stats, pre-game, 26,331 rows** (mean miss, then pinball where given):

| | Points | Rebounds | Assists | Threes | Pts+reb+ast | Minutes |
|---|---|---|---|---|---|---|
| **gamenet, earlier-games roster (lead)** | **4.540, 1.690** | 1.876 | 1.310 | 0.836 | 6.041 | **5.000, 1.901** |
| gamenet, strict (earlier forecasts only) | 4.612, 1.716 | 1.896 | 1.325 | 0.844 | 6.147 | 5.186, 1.967 |
| gamenet, appeared roster (knows who played) | 4.328, 1.600 | 1.798 | 1.275 | 0.819 | 5.639 | 4.223, 1.586 |
| Ahead model, version A | 4.471, 1.656 | 1.849 | 1.265 | 0.825 | 5.864 | 4.702, 1.766 |
| Boxbayes BB, earlier-games | 4.470, 1.655 | 1.856 | 1.268 | 0.827 | 5.894 | 4.820, 1.818 |
| Chain, simple rule, earlier-games | 4.633, 1.729 | 1.902 | 1.324 | 0.840 | 6.158 | 4.992, 1.945 |
| Chain, hazard rule, earlier-games | 4.636, 1.725 | 1.912 | 1.321 | 0.843 | 6.195 | 5.165, 1.967 |
| Boxbayes BB, appeared | 4.359 | | | | | 4.479 |
| Chain, simple rule, appeared | 4.484 | | | | | 4.524 |

Against the expectation:

- **Lead, single stats: as expected.** Points 4.540 (expected 4.52 to 4.65): 1.5% behind version
  A and 2.0% ahead of the chain. Rebounds 1.876, assists 1.310, threes 0.836, all inside their
  ranges. Behind boxbayes BB on every stat (points 1.6%), as expected. The learned credit does
  buy something over the chain's counted shares, and it does not reach the ahead model.
- **Lead, minutes: at the poor end.** 5.000 (expected 4.75 to 5.00): 6.3% behind A, level with
  the chain's simple rule (4.992) and 3.7% behind BB. Drawn availability costs most in
  blowouts (5.12 where the final margin is 20 or more, against 4.03 on the appeared roster).
- **Strict roster: as expected.** Points 1.6% behind the lead, minutes 3.7% (expected 0.5% to
  3% and 1% to 5%). The forecast itself is 2.2% worse on points and 6.3% worse on minutes when
  it is the latest earlier one, so the network loses less than the forecast does. Nothing here
  says the lead reads who played from the fresh rows.
- **Appeared roster: better than expected.** Points 4.328 (expected 4.38 to 4.50) and minutes
  4.223 (4.45 to 4.65), ahead of BB and the chain on the same roster. It knows who played.
- **Ranges: a little wider than expected.** Inside 10-90: points 84.7% (expected 79% to 84%),
  combined totals 82.4% and 82.7% (75% to 81%), minutes 83.1% (78% to 86%). The chain's
  combined totals were 71% to 73% and its minutes 69%.
- **Level.** The "bias" column of the scores is the median's, and a median is below the mean
  for a skewed count: -0.71 points here, -0.94 for version A's median on the same rows. The
  mean of the draws is level on points (+0.04 per player-game), rebounds (+0.05) and minutes
  (+0.18), low on assists (-0.10) and high on threes (+0.07).
- **Tails.** Twenty points or more in 16.2% of player-games against a real 16.0%, thirty or
  more in 3.8% against 3.8% (the chain: 2.6%). Assists are too tight: sd 2.33 against 2.62, ten
  or more in 1.2% against 2.4%. Threes are too many (1.34 a player-game against 1.27).

**Game level, 1,231 games** (the closing line is a yardstick only):

| | Game total, mean miss | Bias | Margin, mean miss | Margin inside 10-90 | Team points |
|---|---|---|---|---|---|
| gamenet, earlier-games roster | 14.94 | -2.74 | 11.39 | 79.5% | 9.48 |
| the same, with the stop games' level (x1.0164) | 14.74 | +0.95 | | | 9.46 |
| gamenet, strict | 15.26 | -2.71 | 11.78 | 77.4% | 9.72 |
| gamenet, appeared roster | 14.79 | -2.31 | 10.15 | 85.8% | 9.14 |
| Closing line | 14.14 | | 10.54 | | |

- **Game total: worse than expected** (14.3 to 14.8). The chain had 14.34 and gamesim 14.40.
  The simulated game is 2.7 points short. Where the points go is in the review below; the level
  factor is counted on the stop games of the fit seasons (real 224.8 against a simulated 221.1)
  and is shown beside the raw row, not instead of it.
- **Margin: as expected.** 11.39, 8.1% behind the closing spread (the chain: 5.6%). The sd of
  the simulated margin over all games is 15.5 against a real 15.9. The appeared roster's 10.15
  is ahead of the closing spread because it knows who played (blowouts empty the bench).
- **Overtime: not as expected.** 1.8% of simulated games against a real 4.9% (expected 3.5% to
  5.5%; the chain 3.4%).

**Joint outcomes (lead):**

- **A player's points with the game total: as expected.** Correlation +0.163 against a real
  +0.174 (the chain +0.165, G +0.166).
- **Fixed marks (the same events for every method, pooled):**

  | | Joint, log loss | Product of its own single chances | Joint against product |
  |---|---|---|---|
  | gamenet, earlier-games roster | 0.3983 | 0.4014 | 0.77% better |
  | gamenet, appeared roster | 0.3867 | 0.3901 | 0.87% better |
  | gamesim G | 0.3860 | 0.3877 | 0.45% better |
  | Boxbayes BB, earlier-games roster | 0.3866 | 0.3878 | 0.30% better |

  The joint beats its own product by more than expected (0.2% to 0.6%), but part of that is
  level: its single chances run low (mean joint chance 0.190, product 0.177, real rate 0.212).
  In absolute terms the lead is 3.2% behind G and BB on the same events, because its points
  ranges and its game total are both worse than theirs.
- **Two teammates: no gain, as expected.** Correlation -0.032 against a real -0.015; joint log
  loss 0.5527 against 0.5525 for the product; the pair's points together 7.785 against 7.790
  with one player's games shifted, and 7.702 for version A drawn independently.
- **Double-doubles: as expected.** 7.4% of player-games against a real 8.5%; log loss 0.1983
  against 0.1908 for `likelihoods` (3.9% behind). Triple-doubles 0.25% against 0.57%. On the
  ladder it is 2.8% to 7.0% behind `likelihoods` on log loss (points 0.2194 against 0.2135,
  assists 0.1704 against 0.1593).

**Substitutions: as expected, and the part that works best.**

| | Real 2024-25 | gamenet (lead) | Chain, simple rule | Chain, hazard rule |
|---|---|---|---|---|
| A new five, share of team possessions (not period starts) | 8.6% | 8.6% | 13.4% | 9.1% |
| Run of one five (possessions) | 10.3 | 10.3 | 7.1 | 9.8 |
| A new five at a period start | 81% | 82% | | 83% |
| Minutes inside 10-90 (earlier-games roster) | | 83% | 69% | 85% |
| Minutes mean miss (earlier-games roster) | | 5.000 | 4.992 | 5.165 |

- Team minutes are 5 x the game's length in every simulated game (240, and 25 per overtime), by
  construction and checked on the draws. No game reached the 420-step guard.
- Minutes by rank of predicted minutes among the players who appeared (mean of the draws
  against real): on the lead roster the five highest are 0.28 low (30.29 against 30.57), ranks
  6 to 8 level (+0.13) and rank 9 and deeper 1.09 high (11.39 against 10.30) in the simulated
  games they are in. On the appeared roster all three are within 0.2.
- Possessions a game: 195.3 against the table's 198.1 (expected 198 to 203). See the review.

**In-game, 25,722 rows a checkpoint** (pinball of the final figure; the full table, what each
side knows and the split by whether the player had played are in N3, Review):

| | Minute | gamenet, knows who appears later | gamenet, roster known at the checkpoint | Checkpoint trees | Possession GRU, three seeds |
|---|---|---|---|---|---|
| Minutes | 12 | 1.402 | 1.496 | 1.515 | 1.506 |
| | 24 | 1.102 | 1.173 | 1.162 | 1.153 |
| | 36 | 0.853 | 0.894 | 0.916 | 0.890 |
| Points | 12 | 1.397 | 1.421 | 1.435 | 1.431 |
| | 24 | 1.103 | 1.123 | 1.133 | 1.126 |
| | 36 | 0.736 | 0.750 | 0.767 | 0.758 |

- **The first expectation was wrong, for a reason that is not skill.** It said minutes 2% to 8%
  behind the trees and behind the possession GRU on every target. The appeared-roster run came
  out 5% to 7.5% ahead of the trees on minutes and ahead of both on every target. That run
  knows who appears later in the game; the trees and the GRU do not.
- **On the roster known at the checkpoint, about as the second expectation said.** Minutes
  1.3% ahead of the trees at 12 (expected level to 4% ahead), 1.0% behind at 24 and 2.4% ahead
  at 36 (expected within 2% either side). Points 1.0%, 0.9% and 2.3% ahead (expected within
  1.5%). Against the possession GRU: minutes 0.7% ahead, 1.7% behind and 0.5% behind; points
  0.3% to 1.0% ahead.
- **Not as expected:** on the rows of players who had played by the checkpoint the two versions
  were expected to be within 2%. On minutes they are 5.5% apart: the later roster tells the
  simulator about the rest of the game for everyone.
- **Ranges:** by the closed rule the in-game "inside 10-90" reads 85% to 96%. That is the rule
  on whole-number quantiles, not wide ranges (N3, Review): by randomised position points are
  79% to 80% inside and minutes 80% to 83%.

**Dev fold (2023-24), seed 42** (26,427 rows, 1,231 games; fitted on 2020-21 to 2022-23, 28
epochs, best stop NLL 7.679; pre-game runs only, 26 minutes of draws). Against the expectation
written before the run:

| | Points | Rebounds | Assists | Threes | Pts+reb+ast | Minutes |
|---|---|---|---|---|---|---|
| **gamenet, earlier-games roster (lead)** | **4.463, 1.664** | 1.825 | 1.298 | 0.796 | 5.937 | **4.948, 1.879** |
| gamenet, strict | 4.527, 1.684 | 1.846 | 1.316 | 0.801 | 6.052 | 5.147, 1.948 |
| gamenet, appeared roster | 4.282, 1.581 | 1.764 | 1.268 | 0.782 | 5.614 | 4.274, 1.603 |
| Version A (2023-24) | 4.393, 1.633 | 1.800 | 1.264 | 0.784 | 5.827 | 4.734, 1.775 |
| Boxbayes BB, earlier-games | 4.400, 1.633 | 1.807 | 1.266 | 0.784 | 5.842 | 4.820, 1.814 |
| Boxbayes BB, appeared | 4.318 | 1.778 | 1.251 | 0.778 | 5.689 | 4.507 |

- **Single stats: the same order as main, as expected.** Lead points 1.4% behind BB and 1.6%
  behind A (expected 1% to 3%); minutes 2.7% behind BB and 4.5% behind A (expected 2% to 6%).
  Strict 1.4% behind the lead on points and 4.0% on minutes. The appeared roster is again
  ahead of BB on the same roster (points 0.8%, minutes 5.2%).
- **Game total: not as expected, and the opposite sign from main.** Mean miss 15.68 with the
  median 3.3 points **high** (expected 2 to 5 low; main is 2.7 low). Closing total 14.24;
  gamesim's team forecast on the same season 14.93 and 1.8 high. Simulated possessions are 1.0
  a game short of real (196.2 against 197.3), as in main, but points per possession are 2.5%
  high (1.186 against 1.157; made threes 26.6 a game against 25.5, free-throw trips 19.1
  against 17.7, misses 62.8 against 65.8). Two things push the same way: the ahead model's
  forecasts ran high in 2023-24 (the sum of a team's player forecasts is 2.9 points high in
  gamesim's table), and this fit plays 1.9% more points per possession than real on its own
  fit games when it runs free. The stop games did not show it (224.5 simulated against 224.8,
  factor 1.001), so the level factor changes nothing here. The level of the game total is not
  something this simulator holds from season to season.
- **Margin:** 11.46 against the closing spread's 10.52 (8.9% behind; main 8.1%). Its range is
  too narrow in dev: 74.7% inside 10-90, sd across draws 12.8 against 14.5 in main.
- **Overtime: as expected, still short.** 2.1% of simulated games against a real 4.8%.
- **Substitutions: as expected, a little busier than real.** A new five in 9.0% of team
  possessions against a real 8.4%, runs of 9.8 possessions against 10.6, a new five at 82% of
  period starts against 77%.
- **Tails.** Points per player-game 11.07 against 10.64 and thirty or more in 4.8% against
  4.2%: the high level shows in the tails too. Assists ten or more 1.6% against 2.5%;
  double-doubles 7.9% against 8.5%.
- **Fixed marks: the sign flips, as expected, and by a little more.** Pooled over 184,560
  events the joint chance is 0.67% **worse** than the product of its own single chances (0.4114
  against 0.4086; expected 0.1% to 0.5% worse). G is 0.28% worse and BB 0.41% worse on the same
  season. The single chances ran high (mean joint chance 0.256 against a real rate of 0.220),
  and adding a positive link to chances that are already too high costs. In absolute terms the
  lead is 3.9% behind G (0.3958) and 3.7% behind BB (0.3966).
- **The story is the same as main** for the single stats, the roster order, the substitutions
  and the short overtime. It is different for the level of the game total (high, not low) and
  with it the sign of the joint gain. No in-game runs were made on dev (`--starts 0`).

**Main, seed 43, beside seed 42** (the same folds, rosters and draws per game; the fit ran 27
epochs, 15 minutes, best stop NLL 7.695 at epoch 24; seed 42: 19 epochs, 7.710):

| | Seed 42 | Seed 43 |
|---|---|---|
| Lead: points / rebounds / assists / threes | 4.540 / 1.876 / 1.310 / 0.836 | 4.529 / 1.878 / 1.300 / 0.836 |
| Lead: pts+reb+ast / minutes | 6.041 / 5.000 | 6.024 / 5.018 |
| Strict: points / minutes | 4.612 / 5.186 | 4.588 / 5.206 |
| Appeared: points / minutes | 4.328 / 4.223 | 4.321 / 4.210 |
| Game total, mean miss (median's bias) | 14.94 (-2.7) | 15.72 (-6.4) |
| Game total with the stop games' level | 14.74 (x1.016) | 14.82 (x1.031) |
| Margin, mean miss / inside 10-90 | 11.39 / 79.5% | 11.31 / 75.1% |
| Possessions a game (real 198.1) | 195.3 | 189.9 |
| Overtime, share of games (real 4.9%) | 1.8% | 1.7% |
| A new five, share of team possessions (real 8.6%) | 8.6% | 8.9% |
| Run of one five (real 10.3) | 10.3 | 9.9 |
| Player's points with the game total, correlation (real +0.174) | +0.163 | +0.180 |
| Fixed marks: joint, log loss / against its own product | 0.3983 / 0.77% better | 0.4048 / 1.65% better |
| In-game, fair roster, minutes pinball at 12 / 24 / 36 | 1.496 / 1.173 / 0.894 | 1.497 / 1.177 / 0.895 |
| In-game, fair roster, points pinball at 12 / 24 / 36 | 1.421 / 1.123 / 0.750 | 1.421 / 1.123 / 0.748 |
| In-game, knows who appears later, minutes at 12 / 24 / 36 | 1.402 / 1.102 / 0.853 | 1.394 / 1.094 / 0.846 |

- **Players: as expected, the two seeds agree.** Single stats within 0.4% of each other on the
  lead roster except assists (0.8%; expected within 0.6%). The fit ran longer than expected
  (best epoch 24, stop NLL 0.015 better; expected within 0.01).
- **In-game: as expected, the same story.** Every in-game pinball is within 0.9% of seed 42's,
  and the fair roster's within 0.7%. Fair against the trees on minutes: -1.2%, +1.3%, -2.3%
  (seed 42: -1.3%, +1.0%, -2.4%); against the possession GRU -0.6%, +2.1%, +0.6%.
- **Game total: not as expected.** The mean miss differs by 0.78 (expected within 0.2) and the
  level by 3.7 points (expected 2 to 3). Seed 43's possessions average 15.19 s in play against
  a real 14.55 (seed 42: 14.78), so its games are 8 possessions short. Its length head is not
  short as seed 42's is, so nothing cancels the even draw's extra half second.
- **The level factor from the stop games does its job here.** It brings seed 43's game total
  from 15.72 to 14.82 and seed 42's from 14.94 to 14.74: the two seeds agree once each is
  levelled on its own stop games (fit seasons only).
- **Seed 43's lead roster redrawn with the corrected length draw** (`--length-draw fit`,
  outputs under the tag `_fitdraw`; the expectation is above): as expected. Game total mean
  miss 14.82 with the median 1.5 high (expected 14.8 to 15.1 and 1 to 2.5 high), points 4.531
  and minutes 5.021 (4.529 and 5.018 with the even draw), overtime 1.7%. On its stop games the
  corrected draw is 1.0 high against the even draw's 6.8 low.
- **What the redraw says about the joint gain.** With the level about right, seed 43's joint
  chance on the fixed marks is 0.35% **worse** than the product of its own single chances
  (0.3960 against 0.3946; mean chance 0.229 against a real 0.212). With the level 6 points low
  it was 1.65% better. So this simulator's gain over its own product is the level of its game
  total, in both directions, and is no evidence of a better dependence. In absolute log loss it
  stays behind G (0.3860) and BB (0.3866) on the same events in every version.

Commands (laptop, one at a time): `fit --fold main --seed 42 --batch 64 --device cpu`, `level
--fold main --seed 42 --device mps`, `fair --fold main` (once), `sample --fold main --seed 42
--device mps` and `score --fold main --seed 42`, each as `uv run --group model --group torch
python -m nbaprops.gamenet ...`. The dev fold is sampled with `--starts 0`.

### N3, Review (2026-12-10)

A second independent review, of the first real results. Main seed 42 existed (fit, 400 draws a
game, scored); the review recomputed its scores from the saved draws, built the in-game version
that knows only the game so far, traced the game total's missing points, and then made the dev
and seed 43 runs with the reviewed code. Nothing was refitted or tuned on 2024-25. Findings,
most important first.

- **Is the in-game edge real? Mostly not.** The first run's in-game draws were on the appeared
  roster: the simulator was handed everyone who appears at any point in the game. At minute 12
  that list holds 1.7 players a side who have not played yet (they are the garbage-time and
  late-rotation players, so their names say a blowout or an injury is coming), and it leaves out
  every listed player who never plays. The checkpoint trees and the possession GRU know only
  the game so far.
  - *What each side knows.*

    | | Checkpoint trees, possession GRU | gamenet, "knows who appears later" | gamenet, roster known at the checkpoint |
    |---|---|---|---|
    | The game so far (score, each row's own stats and minutes) | yes | yes, and both fives and every player's line | the same |
    | Who has played so far | the row's own minutes | yes | yes |
    | Who will appear later | no | **yes, all of them** | no: each listed player not yet seen is in a simulated game with a counted chance |
    | Listed players who never play | not used | **left out** | listed, with their chance |
    | Fouls | yes (trees) | no | no |
    | That a seen player cannot return (six fouls, ejection, injury) | no (fouls only) | no | no |

  - *The fair roster* (`python -m nbaprops.gamenet fair`, then `sample --rosters fair`). At
    minute m the roster is the players who have been on the floor in the periods played, plus
    every other member of the earlier-games roster. A not-yet-seen player is described by his
    latest earlier forecast (never this game's row, which exists only if he appears) and is in a
    simulated game with the chance that a listed player with no minutes by minute m still
    appears. That chance is a counted table on the fit seasons only: his pre-game counted chance
    (5 bands) x his earlier predicted minutes (4) x the size of the margin at the checkpoint
    (3), shrunk toward the rate without the margin. On the fit seasons 17.0%, 11.5% and 10.1% of
    such players appear later (minutes 12, 24, 36); the table gives the held season's players
    17.3%, 11.8% and 10.8% and 17.5%, 12.1% and 10.8% of them do. 211, 164 and 153 players of the
    season appear later without being on the earlier-games roster; they are not listed and
    score 0 for the rest of the game.
  - *The rows are the same for every model, and they are selected on the final box score.* The
    in-game tables hold a row for every player with box-score minutes in the game, at every
    checkpoint: 15% of the rows at minute 12 (9% at 24, 8% at 36) are of players who had not
    played yet. The trees and the GRU were fitted on rows chosen the same way, so each of them
    reads such a row as "given that he plays". The fair roster's version of that is to read a
    not-yet-seen player on the simulated games he is in, as the pre-game lead does. The split
    below shows the two kinds of rows apart; the rows of players who had played carry no such
    choice for anyone.
  - *The scored final is the real figure at the checkpoint plus the simulated rest.* Checked in
    the code and by recomputing the scores from the saved draws (the same pinball to four
    digits). The minutes target is the in-game models' own: stint minutes so far plus stint
    minutes after.
  - *Result, 25,722 rows a checkpoint, seed 42.* Pinball of the final figure, lower is better;
    the percentages are the fair roster against each yardstick (minus is ahead):

    | | Minute | Knows who appears later | **Roster known at the checkpoint** | Checkpoint trees | Possession GRU, three seeds | Fair against trees | Fair against GRU |
    |---|---|---|---|---|---|---|---|
    | Minutes | 12 | 1.402 | **1.496** | 1.515 | 1.506 | -1.3% | -0.7% |
    | | 24 | 1.102 | **1.173** | 1.162 | 1.153 | +1.0% | +1.7% |
    | | 36 | 0.853 | **0.894** | 0.916 | 0.890 | -2.4% | +0.5% |
    | Points | 12 | 1.397 | **1.421** | 1.435 | 1.431 | -1.0% | -0.7% |
    | | 24 | 1.103 | **1.123** | 1.133 | 1.126 | -0.9% | -0.3% |
    | | 36 | 0.736 | **0.750** | 0.767 | 0.758 | -2.3% | -1.0% |
    | Rebounds | 12 | 0.573 | **0.581** | 0.592 | 0.588 | -1.8% | -1.2% |
    | | 24 | 0.447 | **0.453** | 0.460 | 0.458 | -1.6% | -1.1% |
    | | 36 | 0.298 | **0.302** | 0.311 | 0.309 | -2.7% | -2.1% |
    | Assists | 12 | 0.401 | **0.405** | 0.405 | 0.405 | -0.1% | -0.1% |
    | | 24 | 0.305 | **0.309** | 0.311 | 0.311 | -0.9% | -0.8% |
    | | 36 | 0.190 | **0.192** | 0.197 | 0.196 | -2.7% | -2.2% |
    | Threes | 12 | 0.255 | **0.258** | 0.266 | 0.264 | -3.2% | -2.3% |
    | | 24 | 0.194 | **0.196** | 0.204 | 0.201 | -3.6% | -2.3% |
    | | 36 | 0.114 | **0.116** | 0.121 | 0.119 | -4.5% | -2.5% |

  - *Minutes: the edge was the roster.* Knowing who appears later the simulator was 7.5%, 5.2%
    and 6.9% ahead of the trees on minutes. On the roster known at the checkpoint it is 1.3%
    ahead, 1.0% behind and 2.4% ahead, and against the possession GRU 0.7% ahead, 1.7% behind
    and 0.5% behind. About five of the seven points were the roster. Mean miss of the median
    says the same: 3.985, 3.138 and 2.428 minutes against the trees' 4.036, 3.096 and 2.467 and
    the GRU's 4.028, 3.087 and 2.408.
  - *The later roster helps the players already seen too.* On the rows of players who had
    played by the checkpoint, the version that knows is still 5.8% to 7.7% ahead of the trees on
    minutes and the fair one 0.2% to 3.4%. A list with the deep bench on it says the game will be
    one-sided; a list without a regular says his minutes go to the others. The expectation
    written before the run (the two within 2% on these rows) was wrong for minutes; on points
    they are 1.4% to 1.7% apart.
  - *Rows of players not yet seen* (3,854, 2,434 and 2,139): the fair roster is behind the trees
    on minutes by 5%, 16% and 13% and on points by 2% to 4%. The trees and the GRU were fitted
    on rows that exist only for players who do appear, and score them knowing it; the
    simulator's "he appears in this simulated game" is a weaker version of the same condition.
  - *Counts: a small edge that is partly the whole-number quantiles.* As scored, the fair
    roster is 1% to 2.3% ahead of the trees on points, 1.6% to 2.7% on rebounds and 3.2% to 4.5%
    on threes. With every model's quantiles rounded to whole numbers (the like-for-like
    comparison for counts) it is 0.6% to 1.4% ahead of the trees on points, 0.4% to 1.1% on
    rebounds and 0.7% to 1.1% on threes, 1.1% to 1.4% behind on assists at 12 and 24, and within
    0.6% of the possession GRU on points, rebounds and threes (1.3% to 1.7% behind it on
    assists at 12 and 24).
  - *Verdict.* The first run's "ahead on every target at every checkpoint" does not survive.
    Given only what is known at the checkpoint, the simulator is level with the possession GRU
    (inside about 2% either way, target by target) and about 1% ahead of the checkpoint trees
    on points, rebounds and threes. That is still a real result for a model that was not
    fitted to the rest of the game: the Markov chain was 4% to 18% behind the trees on minutes.
    Neither number is live: lineups are rebuilt after the game.
- **Why the in-game ranges looked too wide (85% to 96% inside 10-90): mostly the rule, not the
  ranges.** Nothing double counts spread: the simulated rest is the final state minus the state
  after the real possessions, and the real figure at the checkpoint is added once.
  - *Counts.* The scorer calls a value inside when it is on or between the two quantiles. The
    simulator draws box scores, so its quantiles are whole numbers, and a closed interval of
    whole numbers holds much more than 80% of a small count (the rest of the game at minute 36
    is 0 or 1 assist for most players). The trees' quantiles are fractions, so the same rule
    gives them about 80%. By a randomised position among the draws (the rule already used for
    the margin), points are 80.0%, 79.5% and 79.7% inside at minutes 12, 24 and 36 for the
    version that knows who appears and 79.3%, 78.7% and 79.1% on the fair roster; the trees by
    the same rule are 78.7%, 78.8% and 80.4%. The count ranges are right.
  - *Minutes.* The target has a point mass at "no more minutes" (0.9%, 3.8% and 14.1% of rows at
    12, 24 and 36), the simulator's 10% quantile sits exactly on it, and the closed rule counts
    all of those rows inside. By randomised position the fair roster's minutes are 83.1%, 81.8%
    and 80.2% inside (the version that knows who appears: 85.1%, 84.1%, 81.7%; the trees 80.9%,
    81.2%, 81.0%). So the minutes ranges are 1 to 5 points too wide early in the game and right
    by minute 36.
  - *Pinball.* Whole-number quantiles also flatter pinball on small counts (chainjoint's own
    note). The in-game table therefore gives pinball twice, as scored and with every model's
    quantiles rounded to whole numbers; the second is the like-for-like one for rebounds,
    assists and threes.
  - The pre-game "inside 10-90" uses the same closed rule, as the chain's, gamesim's and
    boxbayes' tables do, so it compares like with like between simulators and reads a few points
    high against the ahead model's fractional quantiles on the small counts.
- **A player who cannot return is not handled with future knowledge, and not handled at all.**
  Both in-game rosters keep every player seen so far available. At minute 36 two rows have six
  fouls and the simulator gives them 5.2 more minutes. Rows of players who had played, were off
  the floor at the checkpoint and never came back: 133, 870 and 2,629 at minutes 12, 24 and 36;
  the fair roster gives them 14.7, 7.0 and 3.5 more minutes on average, the trees' median 13.5,
  6.1 and 2.8. The trees have the foul count and whether he is on the floor; the network has
  neither as such (it has how long he has been off).
- **Where the missing points go.** The "-0.7 points per player" is not missing points. It is the
  bias of the median, and a median sits below the mean for a skewed count: version A's median is
  0.94 below the real figure on the same rows. The mean of the draws is level (earlier-games
  roster +0.04 points per player-game, appeared roster -0.11). The game total is short: 2.5
  points on the mean on the earlier-games roster (2.7 on the median), 2.1 on the appeared
  roster. Per game, both teams, seed 42, appeared roster so that the roster is not in the way
  (20 games per matchup):

  | Per game, both teams | Real 2024-25 | Simulated |
  |---|---|---|
  | Points, box score | 227.61 | 225.58 |
  | Points in the steps (no points by the defence) | 227.40 | 225.58 |
  | Possessions in regulation | 197.1 | 194.9 |
  | Points per possession in regulation | 1.148 | 1.155 |
  | Points in regulation | 226.25 | 225.09 |
  | Games with overtime | 4.9% | 2.1% |
  | Points in overtime, per game | 1.15 | 0.49 |
  | Seconds per possession | 14.55 | 14.78 |
  | Seconds of regulation inside a possession | 2,868 | 2,880 |
  | Possessions that start in the last 24 s of a period | 5.1 | 7.0 |
  | Points on those | 4.6 | 6.0 |
  | Made twos / made threes | 56.0 / 27.0 | 53.8 / 28.2 |
  | Misses with a defensive rebound / turnovers / free throws | 66.1 / 28.5 / 17.8 | 67.1 / 26.3 / 17.3 |
  | Points credited to the "team" entry | 0.30 | 0.28 |

  The 2.03 points split as: 2.25 fewer possessions (-2.58), more points per possession
  (+1.42), fewer overtimes (-0.66), points by the defence left out (-0.21). The one-scorer
  credit moves no points between teams and costs players 0.2% of theirs (N1).
- **Why the possessions are short: three errors in how the sampler spends the clock, which
  partly cancel.**
  1. *An even draw inside a length bin.* The data's lengths are whole seconds in 93% of
     possessions. A possession in the bin 14 to 16 is 14 or 15 seconds long, 14.5 on average;
     the sampler drew evenly from 14 to 16, 15.0 on average. Over all bins that is 0.47 s too
     long (15.12 against 14.65 for possessions not cut by the clock, fit games).
  2. *The network's own lengths are short.* Teacher-forced on its own fit games, the length
     head's mean is 14.72 s against a real 14.88 (possessions with more than 80 s left); on the
     held season 14.63 against 14.86. Playing on its own it is about 0.2 s short. This is fit
     quality, and it differs by seed.
  3. *The clock the table does not have.* The real possessions cover 2,868 of regulation's
     2,880 seconds (gaps between possessions, and the seconds left after a period's last shot).
     The sampler plays all 2,880, and plays 1.9 more possessions in the last 24 seconds of
     periods than the real game has (7.0 against 5.1). Those score 1.5 points, and they break
     ties: overtime is 2.1% of simulated games against a real 4.9%. The fit never sees the
     unplayed seconds, so it has not learned that a period usually just ends there.
- **The corrected length draw, and why the default is still the even one.** `--length-draw fit`
  draws a possession's place inside its bin as the fit games fall in it (counted on fit games
  only; the loss is on bins, so no refit is needed). It removes error 1 alone. What that leaves
  depends on the fit, because error 2 differs by seed:

  | Appeared roster, 40 games per matchup | Real | Even draw (default) | Draw as the fit games |
  |---|---|---|---|
  | Seed 42, stop games (477, fit seasons): game total | 224.8 | 221.1 (-3.6) | 228.9 (+4.2) |
  | Seed 42, stop games: mean miss of the median total | | 14.61 | 15.07 |
  | Seed 42, 2024-25 (1,231): game total | 227.6 | 225.4 (-2.2) | 233.4 (+5.8) |
  | Seed 43, stop games: game total | 224.8 | 217.9 (-6.8) | 225.8 (+1.0) |
  | Seed 43, stop games: mean miss of the median total | | 15.93 | 14.98 |
  | Seed 43, 2024-25: game total | 227.6 | 221.4 (-6.2) | 229.4 (+1.8) |

  The stop games (fit seasons, not trained on) pick the even draw for seed 42 and the
  corrected draw for seed 43, and 2024-25 agrees with each without having decided either. The
  review chose the default on seed 42's stop games before seed 43 was fitted, so every score in
  N3 uses the even draw, the main seed 42 draws are the ones first made, and nothing was
  resampled except seed 43's lead roster (above, kept apart). The honest reading: the sampler's
  clock is wrong in three ways, the length head's own level moves by about 0.4 s a possession
  between fits, and which draw looks right is luck of the fit. Per fit, the stop games can pick
  the draw or set the level factor; either brings the game total to about 14.7 to 14.8. The
  real fix is the unplayed seconds in the step data (so the network learns that a period ends),
  whole-second lengths, and a refit. Not done.
- **Recomputed from the saved draws.** Every pre-game single-stat row (three rosters, seven
  series, both seeds and the dev fold) and every game row was recomputed by a separate script
  from the `.npz` draws and the rows table and matches the score files exactly. The in-game
  pinball was recomputed the same way to four digits.
- **Defects found and what was done.**
  1. *The in-game runs knew who appears later* (`gamenet.py`, `sample`: the in-game starts used
     only `roster_appeared`). Fixed by adding the roster known at the checkpoint
     (`prepare_fair`, `seen_by`, `late_table`; `python -m nbaprops.gamenet fair`), drawing on it
     (`sample`, runs `fair_m12/24/36`) and scoring both versions under plain labels with the
     split by whether the player had played (`score`; `chainjoint.ingame_scores` takes a mask).
  2. *The even draw inside a length bin is 0.47 s long* (`GameNet.step`). A corrected draw was
     added (`length_within_bins`, `--length-draw fit`) and is off by default, for the reason
     above. Not a fix; a named choice, and the wrong one for seed 43.
  3. *The game total has a level error that differs by fit.* `python -m nbaprops.gamenet level`
     counts real against simulated totals on the stop games of the fit seasons and `score`
     reports the levelled total beside the raw one. It helps a little in main seed 42 (14.94 to
     14.74), a lot in main seed 43 (15.72 to 14.82) and not at all in dev.
  4. *The score table's "bias" is the median's.* Not changed (every other part reports the
     same column); the mean bias is given in the text here.
  5. *"Inside 10-90" on whole-number quantiles reads high.* Not changed in the pre-game tables
     (the other simulators are scored the same way); the in-game table adds pinball with every
     model's quantiles rounded, and the coverage by randomised position is given above.
- **Not a defect, checked:** team minutes are 5 x the game's length in every draw; no simulated
  game reached the step guard; the in-game start equals the real state at the checkpoint (test);
  the fair roster's chances use fit seasons only and match the held season's rate; the strict
  roster never reads a row of the game being simulated; nothing after 2024-25 is read.
- **Could not be verified.**
  - Whether the in-game result holds on another season: the in-game runs exist for 2024-25
    only (the dev fold has no fair rosters; `prepare_fair` is written for the main fold).
  - Whether a refit with the unplayed seconds in the steps fixes the clock and the overtime
    rate. It was not run.
  - Anything live. The checkpoint state comes from lineups rebuilt after the game.
  - The Databricks job. It was never run, so its timings and outputs are untested.
- **Decision.** Keep `gamenet` as an experiment, not as a forecast. Pre-game it is behind the
  ahead model and boxbayes on every single stat and on joint events in absolute terms; its
  substitutions are the best of the three simulators and its ranges are honest. In-game, on
  what is known at the checkpoint, it is level with the possession GRU. The ahead model,
  `likelihoods`, gamesim G and the in-game models stay where they are.

### N, Review (2026-12-10)

An independent review of the laptop phase before any real compute. Everything was rerun; no real
fit was made. Findings, most important first.

- **Defects fixed:**
  - *A loss that could blow up.* 12 real possessions on main credit the assist to the scorer,
    whom the assister pointer masks; the term for a masked target is about 1e9. The 300-game
    smoke fit happened to hold none. A real fit would have had about 9 in its fit games and any
    in the stop games would have broken early stopping. Every pointer and count term now leaves
    out a target outside its mask and counts it (55 on main: 51 fit, 4 stop, most of them the
    rare points values the builder had already found).
  - *The set term was a lower bound.* The chance of a set of players was scored as its single
    most likely draw order. That is a valid lower bound on the set's chance, loose by up to
    log 120 = 4.8 for a starting five, and fitting a bound instead of the chance pushes the
    scores of the chosen players apart. It is now the exact chance (all orders, at most 120).
    NLL figures before and after the review are not comparable.
  - *An end of period at any clock.* The sampler could end a period with any time left, which
    is how the one-epoch net lost 45 to 50 points a game. That ending is now masked with more
    than 72 seconds left (the longest possession), in the loss and in the sampler alike. No real
    possession is outside the mask (the latest real one starts with 55.7 seconds left).
  - *Length at the end of the clock.* A possession that ran to the end of the clock on another
    ending was scored by its length's bin; the sampler produces it whenever the drawn length
    reaches the clock. The term is now that chance.
  - *Rank on the earlier-games roster.* The stored rank is a player's place among all 18 listed
    players; the fit saw ranks among the 10.6 who played. Players who appeared had a stored rank
    of 7.1 on average against 4.9 in the fit's data, a quarter of them 11 or deeper, and only
    3.7 of the five flagged "top five" played. Rank and the flag are now recomputed in each
    simulated game among the available players. On 60 held games the toy model's minutes miss
    did not move (5.02 against 5.00), so this is for consistency with the fit, not a measured
    gain.
  - *A rerun of a finished fit trained one more epoch* (the loop restarted after an early
    stop). It no longer does. A checkpoint from another fit or from the old loss is refused.
  - *Writes to the volume.* `torch.save` and numpy's zip writer make random writes, which a
    Unity Catalog volume path does not take. Checkpoints, models and draw files are now written
    locally and copied in one pass. Not yet tried on a volume.
  - *The smoke sample took the season's first games,* where a third of the scored rows are not
    yet on the earlier-games roster. It now spreads its games over the season.
  - *README:* `databricks fs mkdir` before the copy loop; the strict roster file; the cost.
- **Speed.** The builder's claim that the fit was bound by per-step overhead was right
  (profiled). The cure was not a GPU: the loss now runs every possession of a batch through the
  heads at once and is 4 to 6 times faster on the CPU (0.47 s against 1.97 s for 64 games),
  with the same loss to 7 digits and the same gradients to 3e-6 on 32 real games, and a test
  that holds it to the step-by-step loss. The main fit is about 10 minutes on the laptop's CPU.
  The compute estimate in N2 is rewritten; the builder's 1.8 to 8 A10-hours and "3 hours on the
  laptop" are replaced by 1.3 to 3.4 and 2.3.
- **Leak checks.**
  - Team inputs, the on-floor pattern and the count of earlier games read strictly earlier
    dates (same-day games are not read); stop games are fit-season games; the normalisation, the
    masks, the league shape and the availability table are counted on fit seasons. Confirmed by
    reading the code and by the tests.
  - The forecast's freshness on the earlier-games roster is measured in N1. The network cannot
    read it. The strict roster was added to bound it, and its expectation is in N3.
  - In-game starts: after the forced part the state's stats equal the saved checkpoint table
    for 96.6% to 99.2% of rows on points (the credit rule again) and minutes are within 0.06 to
    0.14 on average (the table has small gaps between possessions). The scored final is the
    checkpoint table's real figure plus the simulated rest, so those gaps reach only the
    network's inputs. Steps after the checkpoint are not read.
- **What stands.** Five a side and team minutes by construction; stats only on the floor; the
  box score adds up; the period and overtime rules (a level game after period 4 plays 5-minute
  periods, at most four); the scoring goes through chainjoint's functions on the chain's rows,
  against the real box score; draws from one model repeat exactly (CPU and MPS); prepare's five
  data files are byte-identical when rebuilt with the reviewed code, so the uploaded folder is
  still good (add `roster_strict.parquet`).
- **What does not.**
  - "A run repeats exactly" is true of the draws, not of the fit: three CPU fits of the same
    300 games ended with stop NLL 7.933266 to 7.933268 and weights up to 0.003 apart (threaded
    sums). A resumed fit equals an uninterrupted one in the small test and to that noise at
    full size.
  - "The GPU's value is sampling": the laptop's own GPU samples a seed in 45 minutes.
- **Left as it is, and named:**
  - The one-scorer credit (N1): 5.5% of player-games off, by 0.07 points on average.
  - The real table leaves a median 1.3 seconds unplayed after a period's last shot in 58% of
    periods. The sampler fills it with a short end-of-period possession, about two more
    possessions a game than the table has.
  - Training on rosters that know who appeared (N1).
- **Not verified:** anything on CUDA or on a Databricks volume (bf16 was run under CPU autocast
  only: the same loss to 4 digits); the dev fold beyond `prepare`; the real scores.

## Part O: the NBA injury report and the chance a player appears (2026-12-11)

`nbaprops.injhist` (new `pdf` dependency group) and a new option on `nbaprops.boxbayes run`.
The pre-game simulations draw who plays from the earlier-games roster with a counted chance
(which of the team's last five games he appeared in; boxbayes also bands it by predicted
minutes). Our stored ESPN injury list starts 2026-12-05, so it has no history. The NBA's
official injury report PDFs are archived (2020-21 on): 3,164 were pulled for 2020-21 to
2024-25 (about 3,200 requests, one a second; nothing after 2025-06-30), parsed (two layouts;
every file's parsed counts equal the counts in its own text) and matched to our players (100%
in four seasons, 99.9% of rows in 2024-25).

### O1. The chance of appearing

- **Hypothesis.** The report the day before a game sharpens the chance that a roster player
  appears, well beyond the last-five pattern.
- **Expected (written 2026-12-10 before the run).** Log loss on the 2024-25 roster rows from
  0.404 to 0.30 to 0.34 with the day-ahead report; history-only trees about a third of that
  gain. Out appears under 3%, Doubtful under 15%, Questionable 50% to 65%, Probable 85% to 92%.
  Teams not yet submitted at 5 PM ET 10% to 25% of rows. Near tip clearly better.
- **Method.** Every earlier-games roster row of 2020-21 to 2024-25 (217,597). Report cut for
  the lead version: 5:30 PM ET the day before the game (a file stamped 05PM is printed 5:30).
  Secondary: 11:59 PM ET the day before (added after the dev look). Near tip (not ahead): the
  latest report at least 30 minutes before that game's own tip. Two models fitted on the
  training seasons: (a) counted, report state x the current chance in tenths; (b) boosted
  trees on history (last-five pattern, games missed in a row, days since last game, back to
  back, last box-score line, latest earlier predicted minutes) with and without the report.
  Dev fold fits to 2022-23 and looks at 2023-24; main fits to 2023-24 and scores 2024-25.
- **Observed (2024-25, 45,040 rows, 57.6% appear; log loss, base rate 0.681).** Current
  (boxbayes) 0.3935; pattern only (chainsubs, gamenet) 0.4043; counted 0.3579; trees, history
  only 0.3646; trees with the day-ahead report 0.3224; evening before 0.2962 (counted 0.3333);
  near tip 0.2041 (counted 0.2453). Dev: 0.3718, 0.3843, 0.3442, 0.3461, 0.3119, 0.2914, 0.2125.
  Day-ahead state against what happened: Out 1.15% appear (3,396 rows), Doubtful 4.1%,
  Questionable 46.0%, Probable 85.0%, Available 88.5%, not listed 69.2%, team not yet
  submitted 58.3%. Out for injury 0 of 2,158.
- **Against expectation.** 53.8% of rows are on teams not yet submitted at 5:30 PM ET (the
  deadline is 5 PM local): 100% for a team on the second night of a back-to-back (18.4% of
  rows), 80% to 90% for tips at 9 PM ET or later. At 11:59 PM ET it is 23.5%, nearly all
  back-to-backs. Questionable is 46%, not 50% to 65%. History alone gives about two fifths of
  the gain. Counted (a) is outside the expected range.
- **Review (2026-12-11).** Refit repeats exactly; every log loss recomputed; no report is used
  after its cut in any version (checked on all rows); nine rows checked against the raw PDFs.
  Note: the roster's history runs through the team's previous game, which on a back-to-back is
  played after the 5:30 PM cut; the current chance has the same property, so the comparison is
  like for like, but "day ahead" there means the morning of the game. "Not listed" also covers
  a team absent from a report that carries its game date. Tree settings are untuned.
- **Decision.** Keep. For automation: one read at 5 PM ET is not enough; the late evening
  before and game-day morning (back-to-backs, early tips) are the reads that matter.
  `injhist_game_stamps.parquet` has every report time before each game's tip.

### O2. The sharper chance in the Bayesian box-score model

- **Hypothesis.** Drawing who plays from the sharper chance moves minutes and points to the
  teammates of an absent player and closes part of the gap to the appeared roster.
- **Expected (written 2026-12-11 before the run).** Version BB, 2024-25, points mean miss from
  4.470 toward 4.359 by a quarter of the gap day-ahead (4.44), a third evening before (4.43),
  most near tip (4.38); minutes 4.820 to 4.75, 4.72, 4.50; the gain where a 20+ minute teammate
  is expected out; ranges unchanged.
- **Method.** `boxbayes run --avail-file ... --avail-col ... --tag ...` replaces the roster's
  chance; no refit. `--avail-col current` reproduces the default exactly. `boxbayes injavail`
  writes the tables (`boxbayes_injavail_{fold}*.csv`).
- **Observed (BB, mean miss of the median, 26,331 rows; default, history trees, day-ahead,
  evening before, near tip, appeared).** Points 4.470, 4.475, 4.457, 4.444, 4.416, 4.359.
  Minutes 4.820, 4.844, 4.817, 4.808, 4.810, 4.479. Points + rebounds + assists 5.894, 5.905,
  5.871, 5.851, 5.799, 5.681. Ranges unchanged (points 85.3% to 85.6% inside 10-90). Team
  points from the players' sums 9.18 to 9.11. Dev (2023-24): points 4.400, 4.409, 4.410, 4.406,
  4.386 (appeared 4.319); minutes 4.821, 4.842, 4.840, 4.851, 4.831: no day-ahead gain.
- **Against expectation.** The gap closes by 12% day-ahead, 23% evening before and 49% near
  tip on points in 2024-25, nothing on dev, and minutes do not move. Where the report turns a
  20+ minute player out who had a counted chance of 0.5 or more (2,008 teammates' rows), points
  mean miss goes 4.830 to 4.690 and the teammates' bias from +1.25 to -0.33 (minutes +2.55 to
  -0.58): the gain is there but it overshoots. Scaling the drawn players to 240 hands the
  missing minutes to the regulars in proportion (28+ minute players get worse: 4.180 to 4.344
  day-ahead, 4.735 near tip), and players new to the roster sit outside the 240. That
  explanation is a diagnosis, not tested by a fix.
- **Review (2026-12-11).** Table reproduced from the files; default outputs unchanged (36
  hashes); tests and lint pass.
- **Decision.** The chance is much better; the box-score model's use of it is the limit. Not
  adopted as a forecast change. Open: how minutes are handed out when a regular is out (a
  learned share in place of proportional scaling), then the same chance in gamenet and the
  chain, and the live ESPN list mapped to these states.

## Part P: off-market prop lines (2026-12-11, step 2)

- **Expected (written 2026-12-11 before the run).** Half-point gaps 15% to 30% of book-rows, full-point 3% to 8% at the
  open and half that at the close; about half the gap offset by price; the translated consensus
  0.002 to 0.006 ahead of the off book at a full point; 60% to 80% of gaps closed by the close,
  mostly by the off book; consensus side at the off price 0% to +4% at the open; the best line
  differs for a fifth to a third of props. Most of this was wrong: see below.
- **Observed, review and decision.**

`nbaprops.offmarket` (step 2; reads pricecompare's per-book rows and the ahead model's chances;
no new pulls). A book-row is off-market when its main line differs from the modal line among at
least three books. Definitions and the one blend weight per timing were set on 2023-24; 2024-25
is the season the kept lists were chosen on. Off almost always means a full point: books' main
lines sit on x.5, so half-point gaps do not occur. On 2024-25 a book is a full point off in
10.1% of book-rows at the open and 12.6% at the close (2023-24: 4.6% and 8.6%), 1.5 points or
more in 0.2% to 0.5%. The off book covers 70% to 77% of a full-point gap with its price, so its
real opinion is 0.3 to 0.4 points from the consensus. At the off line, its own fair chance and
the consensus translated to that line are level on log loss (difference 0.0002 to 0.0008, inside
one to two standard errors); only at 1.5+ points is the consensus ahead (0.0136 at the close, se
0.0046, 2,224 rows). 72% to 75% of full-point gaps at the open are gone by the close, and the
consensus moves to the off book (30%) almost as often as the book moves to it (38%). A blend of
our chance with the translated consensus beats the off book by 0.0050 at the open (se 0.0025;
2023-24 0.0062) and is level at the close. Secondary: a flat stake on the consensus side at the
off book's price loses 3.0% at the open (se 1.6%) and 3.6% at the close; the reverse side loses
9% to 10%. The best posted line differs from the modal line for 16% to 23% of props; taking it
is worth mostly its price (about -3% against -6.4% at the modal line's median price, valued with
the translated consensus), the line itself 0.4 to 0.6 points. The open keeps only 16% of props
under the three-book rule, and a stale line cannot be told from a fresh one in this data.
Reviewed 2026-12-11: rerun repeats exactly; shares, log losses and the consensus-side return
recomputed from the row table. Decision: an off-market line is not an edge by itself; a
best-line column is a price-shopping aid, not a model result.

## Part Q: the tip-off model on game-day inputs (2026-12-13, draft)

- **Expected (written 2026-12-13 before the run).** Share of the gap between the ahead model and
  the tip-off model recovered on 2024-25: report the evening before 15% to 30% on points and 20%
  to 35% on minutes; 6+ hours before tip 30% to 45% and 35% to 50%; last report before tip 50% to
  65% and 55% to 70% (revised to 35% to 50% on minutes once the check showed the starter flag is
  a late feature); the morning line adds 5 points of recovery or less; the ahead model with the
  absence correction 5% to 10%; ranges a little narrow. Points landed inside these. Minutes did
  not: see below.
- **Observed, review and decision.**

`nbaprops.sameday` (step 1 of `docs/handover_sameday.md`; no refit beyond the frozen tip-off
fit, kept lists and tuned settings as they are; one fit per stat model, then the 86 late
features of the 2024-25 rows are swapped). The late groups are rebuilt through `wide`'s own
builders from stand-ins: who is out from the NBA's archived injury report (Out and Doubtful are
out) at three cuts, the game market from the game-day morning snapshot (about 10:55 AM ET) or
left blank. Cuts: "eve" is the last report printed the day before (on disk these are printed
5:30 PM to 9:30 PM ET; median 22.5 hours before tip), "six" the last report printed 6+ hours
before tip (580 more 2024-25 PDFs were pulled for it on 2026-12-13, `injhist pull --six-season
2025`, kept in `data/injury_reports_nba_six` and parsed into `data/sameday/tidy_view`), "last"
the last report 30+ minutes before tip (near tip, not a morning input). A team that has not
submitted at the cut (24% of team-games at eve, 11% at six, none at last) falls back to "not
dressed for the team's previous game is out".

What the handover missed: the availability group holds `starting`, tonight's starter flag from
the box score, the top feature of the tip-off minutes model (permutation importance 32.8 of the
group's 35.2; teammates out 5.4, game market 0.33), and `team_five_same_as_last`. Neither comes
from an injury report. Stand-in: he started his team's last game that he played in and is not
listed out (agrees with the real flag on 91% of rows; the five-same flag on 66% to 84%). Every
variant was also run with the true five for those two features, as a bound.

Rows: the 26,331 regular-season player-games of 2024-25 (the archive has no play-in or playoff
reports), the same for every variant and yardstick. 2024-25 is the season the kept lists were
chosen on; the test seasons were not read into a score. Mean miss, tip-off model unless said:

| inputs | minutes | points | rebounds | assists | threes | P+R | P+R+A |
|---|---|---|---|---|---|---|---|
| Ahead model | 4.733 | 4.497 | 1.877 | 1.312 | 0.884 | 5.425 | 5.895 |
| Ahead model + absence correction (the page today) | 4.711 | 4.477 | 1.878 | 1.312 | 0.880 | 5.405 | 5.871 |
| Report the evening before, no market | 4.769 | 4.469 | 1.867 | 1.304 | 0.877 | 5.398 | 5.867 |
| Report 6+ hours before tip, no market | 4.706 | 4.455 | 1.859 | 1.299 | 0.876 | 5.369 | 5.831 |
| Report 6+ hours before tip, morning line | 4.708 | 4.453 | 1.859 | 1.300 | 0.875 | 5.369 | 5.832 |
| Last report before tip, no market | 4.588 | 4.433 | 1.853 | 1.298 | 0.877 | 5.332 | 5.780 |
| Bound: evening report, true five | 4.471 | 4.409 | 1.836 | 1.293 | 0.871 | 5.290 | 5.734 |
| Bound: 6-hour report, true five | 4.423 | 4.397 | 1.830 | 1.288 | 0.871 | 5.267 | 5.705 |
| Bound: last report, true five | 4.326 | 4.383 | 1.828 | 1.288 | 0.872 | 5.241 | 5.667 |
| Tip-off model, after-the-fact inputs | 4.313 | 4.379 | 1.832 | 1.293 | 0.873 | 5.238 | 5.664 |

Share of the gap recovered (ahead minus tip-off: 0.118 points, 0.421 minutes; 95% interval by
bootstrap over the 164 game dates): points, evening 24% (12 to 35), six hours 35% (25 to 45),
last 54% (45 to 63); minutes, evening -9% (-18 to 0), six hours 7% (-3 to 15), last 35% (26 to
42). The absence correction alone: 16% and 5%. With the true five: points 75%, 84%, 96%; minutes
62%, 74%, 97%. The morning line moves mean miss by 0.007 points or less and 0.004 minutes or
less at every cut. Share inside 10-90 (the score table's measure): tip-off 81.7% minutes and
78.5% points, ahead 81.2% and 78.6%, six-hour variant 78.1% and 77.4%, last 79.2% and 78.1%;
the ranges were fitted on after-the-fact inputs and are a little narrow on stand-ins.

Read with care. The evening and six-hour variants forecast low (points -0.26 to -0.45, minutes
-0.46 to -0.62 on average; tip-off -0.03 and +0.14): with absences missed, the model spreads
minutes over players who do not appear, and mean miss on a skewed count favours a lower point.
On squared error the six-hour variant recovers 7% of the points gap, not 35%, and is behind the
ahead model on minutes; the last report recovers 48% and 32%. The six-hour variant's gain sits
on the 21% of rows where no rotation player was out (points -0.102 against the ahead model,
minutes -0.190); where one was out it is -0.025 points and level on minutes, and on fallback
team-games it is level with or behind the ahead model. The report misses many absences: at six
hours 1,938 of 4,540 rotation absences are still listed as playing (952 at the last report),
688 of the never-listed being traded, waived or away players who stay "expected" for five games.

Reviewed 2026-12-13, twice. Code review before any run: no leak found (a poison check that
scrambled 15 games' box scores and closing lines moved 0 of 58 stand-in features and 57 of 58
on the true path; the 28 on-floor features by reading only); the late groups rebuilt from the
true inputs equal the stored columns (largest difference 3.8e-06); the tip-off model reproduces
its published 2024-25 figures on all 28,265 rows (minutes 4.3301 against 4.330, points 4.3785
against 4.379); fixed: variant labels, row-count checks on the yardstick joins, a zero floor on
the corrected ahead forecasts. Results review: every mean miss recomputed from the row files
(no difference), the six-hour no-market variant rerun alone and identical. Open: the absence
correction yardstick's "known" list is read from the box score (out tonight and missed the
previous game), so it is kinder than a real list; "no market" is a blank the trees mostly saw
in seasons before lines existed, and it lifts points forecasts by 0.15; the range share cannot
be recomputed from the row files (only the 10 and 90 ends are kept).

Decision: Steve's, not made. What the numbers say: a morning read of the injury report gives
the tip-off model a third of the points gap on mean miss and nothing reliable on minutes; the
starting five is worth more than the report (about 0.29 minutes and 0.06 points at every cut);
the game line is not worth an Odds API pull.

## Part R: the tip-off model refitted on game-day inputs (2026-12-14, draft)

- **Expected (written 2026-12-13 before the run, `docs/plan_tipoff_gameday.md` section 7).** Six-hour
  cut: minutes 4.45 to 4.60 (4.71 in step 1; 4.42 with the true five), points 4.40 to 4.44 (4.455
  in step 1), the low lean gone, ranges back near 80%. Evening cut: minutes level with or a little
  better than the ahead model (4.73), points 4.44 to 4.47. Confirmed five: no change from the frozen
  model (4.33 and 4.38). The single any-time model level with the per-cut fits. Against the
  closing line the gap narrows step by step through the day; against the line posted at the same
  time it stays roughly level. Starters model: agreement 93% to 95% against 91%. Landed: six-hour
  minutes 4.575 (inside); six-hour points 4.450 (just outside, 0.01 high); lean gone (+0.10 minutes,
  +0.004 points against -0.456 and -0.264); ranges 81.5% minutes (inside) and 78.8% points (not
  moved from the ahead model's 78.6%, so not "near 80%"); evening minutes 4.619, 0.114 better than
  the ahead model (more than expected), evening points 4.462 (inside); confirmed five 4.341 and
  4.392, 0.015 minutes and 0.009 points behind the frozen model (not "no change"); any-time level
  with per-cut except late (below); the line gap narrows against the close but not against the same-time
  line (below); starters 93% to 95% only on the wider row set (below).
- **Observed, review and decision.**

Three new modules (uncommitted, with tests): `nbaprops.starters` (a starters model: chance a player
starts, from the report state and his role), `nbaprops.gameday` (game-day features for 2018-19 to
2024-25 at four cuts) and `nbaprops.gamedayfit` (fits, prune, walk-forward, ranges, ladder). The cuts
are "eve" (last report printed the evening before), "six" (last report 6+ hours before tip), "last"
(last report 30+ minutes before tip) and "conf" (the confirmed five, so the true starting five is
known). There is no "morning" report cut; the plan's morning, open and closing lines are line
snapshots, paired with the cuts only approximately. The game market group is dropped (Steve,
2026-12-13). 112 game-day features in five groups: availability 22, teammates out 58, and three new
groups, starters 5, weighted absence 17 (absences weighted by what the absent player supplies) and
report detail 10 (report state, reason, days listed, hours from report to tip), 32 new in all; the
rest of the 922 wide features are unchanged. Rebuilt on true inputs they equal the stored
`features_wide` columns exactly (largest difference 0.0; 22,252 rows, 80 features, a sample of games
of every season). The tip-off model's minutes and four rate models are refitted (boosted trees,
frozen kept lists plus the new groups, tuned settings as frozen).

Data. The pulls of step 1 were finished: 3,164 + 2,457 + 670 = 6,291 report PDFs, parsed and matched
into `data/sameday/tidy_view` (step 1's six files backed up in `tidy_view_step1_backup`). Rows matched
100% for 2020-21 to 2023-24 and 99.88% for 2024-25 (two G League names, 201 rows). Regular-season
team-games whose team had not submitted at the cut, 2020-21 to 2024-25: eve 23.2%, 16.9%, 16.1%,
17.0%, 18.4%; six 11.8%, 7.2%, 8.1%, 8.3%, 11.1%; last 0.6%, 0.0%, 0.0%, 0.0%, 0.2%. 176 of 521
six-hour slots of 2020-21 have no report at the slot (only 1, 5 and 8 PM stamps existed); those games
use the latest earlier report. Plan mismatches settled before the build: "all nine seasons" is six
training seasons (2018-19 to 2023-24), four with reports; Part O's chance of appearing had no
six-hour cut, so `gameday` fits its own walk-forward chance (fixed chances by state for 2018-19 to
2020-21; a fallback rule in 2019 and 2020).

The starters model, 2024-25 (`starters_scores.csv`). Top-five agreement per team-game, eve / six /
last, model against the stand-in ("started his last game and not listed out"):

| row set | model | stand-in |
|---|---|---|
| every roster row (43,478 to 44,477 rows) | 93.1% / 93.7% / 95.4% | 91.2% / 91.7% / 93.4% |
| players who appeared (26,331 rows) | 91.5% / 91.9% / 92.6% | 91.0% / 91.2% / 91.4% |

Log loss on every roster row 0.188 / 0.171 / 0.129 against the clipped stand-in's 0.363 / 0.344 /
0.278. The 93% to 95% in the expectation is met only on every roster row, where many rows are players
who do not appear and are easy non-starters. Like for like with step 1's 91% (players who appeared)
the gain is +0.6 / +0.7 / +1.2 points (95% over game dates +0.3 to +0.9, +0.4 to +1.0, +0.8 to +1.5).
The first table counted 26,354 rows, not 26,331: 23 player-games have two roster rows (a player who
changed teams and meets his old team inside its 10-game roster window) and were counted twice.
Fixed 2026-12-14: the score now joins on game, team and player, and `starters_scores.csv` was
scored again from the stored `starters_<cut>.parquet` files (`python -m nbaprops.starters
--rescore`, no refit; the parquet files are unchanged). Only the "players who appeared" rows move
(the 26,331 are read from the box score, not from `features_wide`): the model's top five 91.54% /
91.86% / 92.62% (was 91.51% / 91.83% / 92.59%), the stand-in 90.97% / 91.19% / 91.45% (was 90.95% /
91.17% / 91.42%); the gains stay +0.6 / +0.7 / +1.2 points. The log loss of the model on these rows is
0.244 / 0.236 / 0.205 (was 0.247 / 0.238 / 0.208). The intervals over game dates were made before the
fix and not remade. The features join on game, team and player and are not affected.

The chance of appearing (`appear_scores.csv`, 2024-25, log loss, rotation players with a usable
report): eve 0.184 against 0.663 for fixed chances by state on the same 23,331 rows; six 0.158
against 0.572 (25,415); last 0.089 against 0.439 (28,535). With fallback rows included and clipped to
[0.02, 0.98]: 0.246, 0.197, 0.094 on 28,535 rows. (Part O's figures, 0.322 and 0.296 at two evening
cuts, are a different row set and fit.)

Designs and the winner. Four designs were fitted, each at four cuts: `percut_six6` (a separate fit per
cut, training 2018-19 to 2023-24), `percut_four` (per cut, the four seasons with reports), `anytime_six6`
(one fit over all cuts, six seasons) and `anytime_four` (one fit, four seasons). Average of mean miss
over the four cuts as a ratio to the ahead model (lower is better): 0.9679, 0.9689, 0.9695, 0.9702,
so `percut_six6` is the winner and is the "refit" below. The differences are small. By bootstrap
over game dates, `percut_six6` has the lowest ratio in 98.3% of draws against `percut_four` (-0.0010,
interval -0.0020 to -0.0001) and in 100% against the two any-time fits (-0.0016 and -0.0023). Per-cut
against any-time is distinguishable only at the last report (minutes -0.021, points -0.013) and the
confirmed five (-0.013, -0.007); at eve and six they are level. Six seasons against four is at the edge
of noise (clear only on minutes at eve and conf, about 0.010). Every fit is one seed, so fit-to-fit
noise is not measured. The any-time fits peaked at 14.9 GB and 12.1 GB (per-cut 6.4 GB).

The ladder, 2024-25, 26,331 regular-season player-games, the same rows for every line. Lean is
prediction minus actual (positive = forecast high). Inside 10-90 uses the walk-forward range settings
(fitted on the refit's own walk-forward predictions of 2020-21 to 2023-24); for the ahead model and
the tip-off model on after-the-fact inputs it is copied from step 1's `scores.csv`. "Step 1" is the
frozen tip-off model on stand-in inputs, no market; "after-the-fact" is the frozen model on box-score
inputs.

| minutes | mean miss | RMSE | pinball 10-90 | inside 10-90 | lean |
|---|---|---|---|---|---|
| Ahead model | 4.733 | 6.216 | 1.077 | 81.2% | +0.035 |
| Step 1, evening / six-hour / last report | 4.769 / 4.706 / 4.588 | 6.358 / 6.244 / 6.018 | 1.120 / 1.096 / 1.050 | 77.6% / 78.1% / 79.2% | -0.532 / -0.456 / -0.041 |
| Refit, evening report | 4.619 | 6.044 | 1.050 | 81.4% | +0.097 |
| Refit, six-hour report | 4.575 | 5.987 | 1.040 | 81.5% | +0.101 |
| Refit, last report | 4.463 | 5.816 | 1.011 | 81.7% | +0.161 |
| Refit, confirmed five | 4.341 | 5.634 | 0.977 | 81.6% | +0.186 |
| Tip-off model, after-the-fact inputs | 4.313 | 5.604 | 0.974 | 81.6% | +0.138 |

| points | mean miss | RMSE | pinball 10-90 | inside 10-90 | lean |
|---|---|---|---|---|---|
| Ahead model | 4.497 | 5.887 | 0.983 | 78.6% | -0.041 |
| Step 1, evening / six-hour / last report | 4.469 / 4.455 / 4.433 | 5.906 / 5.877 / 5.819 | 0.990 / 0.983 / 0.971 | 77.3% / 77.4% / 78.1% | -0.303 / -0.264 / -0.020 |
| Refit, evening report | 4.462 | 5.840 | 0.974 | 78.7% | +0.009 |
| Refit, six-hour report | 4.450 | 5.825 | 0.971 | 78.8% | +0.004 |
| Refit, last report | 4.415 | 5.782 | 0.963 | 78.8% | +0.033 |
| Refit, confirmed five | 4.392 | 5.754 | 0.957 | 78.6% | +0.055 |
| Tip-off model, after-the-fact inputs | 4.379 | 5.746 | 0.955 | 78.5% | -0.033 |

Mean miss for all seven series (ahead model; refit at eve / six / last / conf; after-the-fact):

| series | ahead | eve | six | last | conf | after-the-fact |
|---|---|---|---|---|---|---|
| minutes | 4.733 | 4.619 | 4.575 | 4.463 | 4.341 | 4.313 |
| points | 4.497 | 4.462 | 4.450 | 4.415 | 4.392 | 4.379 |
| rebounds | 1.877 | 1.865 | 1.861 | 1.847 | 1.833 | 1.832 |
| assists | 1.312 | 1.308 | 1.305 | 1.298 | 1.293 | 1.293 |
| threes | 0.884 | 0.881 | 0.881 | 0.878 | 0.875 | 0.873 |
| points + rebounds | 5.425 | 5.373 | 5.352 | 5.301 | 5.253 | 5.238 |
| points + rebounds + assists | 5.895 | 5.832 | 5.805 | 5.742 | 5.680 | 5.664 |

With the old range settings (from the after-the-fact model's own walk file) the refit's minutes
ranges were 79.2%, 79.5%, 80.3%, 81.4% inside 10-90 and points 78.0%, 78.1%, 78.5%, 78.5%. Share of
the ahead-to-after-the-fact gap recovered, refit, mean miss (95% over game dates): minutes eve 27%
(21 to 32), six 38% (32 to 43), last 64% (58 to 69), conf 93% (91 to 96); points eve 29% (21 to 36),
six 39% (31 to 46), last 69% (60 to 77), conf 89% (83 to 94). Step 1's six-hour stand-in recovered
7% of minutes (-3 to 15) and 35% of points. Each step through the day is outside noise (eve to six
-0.044 minutes, -0.012 points; six to last -0.113 and -0.035; last to conf -0.122 and -0.023).

Against the line (headline line: consensus, main, modal; the line is a yardstick, never an input).
Mean miss of our point and of the line on rows with that line, percent behind (+) the line. Points:

| version | paired with | rows | ours | line | behind | closing line, 16,789 rows: ours | behind |
|---|---|---|---|---|---|---|---|
| Ahead model | open | 9,630 | 5.400 | 5.372 | +0.53% | 5.081 | +2.23% |
| Refit eve | open | 9,630 | 5.381 | 5.372 | +0.17% | 5.049 | +1.58% |
| Refit six | morning | 12,948 | 5.191 | 5.158 | +0.64% | 5.041 | +1.43% |
| Refit last | close | 16,789 | 5.020 | 4.970 | +1.01% | 5.020 | +1.01% |
| Refit conf | close | 16,789 | 5.007 | 4.970 | +0.74% | 5.007 | +0.74% |
| After-the-fact | close | 16,789 | 4.995 | 4.970 | +0.49% | 4.995 | +0.49% |

Points + rebounds + assists, closing line (16,227 rows): ahead +3.29%, eve +2.30%, six +1.96%, last
+1.45%, conf +0.78%, after-the-fact +0.59%; against the open (7,445 rows) ahead +0.79%, eve +0.33%;
against the morning line (12,729) six +0.89%. Against the closing line the gap narrows step by step
(rebounds, assists and threes show the same order). The same-time gap is not level: on the 9,499
points rows that have a line at all three timings, eve against the open is +0.18%, six against the
morning line +0.50%, last against the close +0.89%, conf against the close +0.82%. It widens because
the line improves more between open and close than our forecast does. Line rows are the players with a
prop, not all 26,331. The paired_n differs by timing, so the percents cannot be compared down the
column. Our report is usually printed after the line it is paired with (evening report after the open
snapshot on 75% of rows, median 1.8 hours later; six-hour after the morning line on 92%, 2.7 hours;
last after the close on 99%), so the same-time comparisons flatter us a little, most at six hours.

Where the six-hour gain sits (refit against step 1's six-hour stand-in version; negative = refit
better). Minutes -0.131 (-0.164 to -0.101), points -0.005 (-0.016 to +0.006): on points the mean-miss
gain is inside noise; what the refit fixes is the lean and the squared error (33.93 against 34.54,
diff -0.62, -0.79 to -0.45). The minutes gain is on rows with a rotation player truly out (-0.170,
and -0.348 where three or more are out, 27% of rows), on teams with a report (-0.140), in the starters
chance band 0.05 to 0.50 (-0.371), and on the 8.8% of rows where the stand-in five was wrong for the
player (-1.7 to -1.8 minutes each). Where the stand-in was right (91.2%) the refit is slightly worse
than the frozen model (+0.027 minutes, +0.032 points): it hedges on the starter flag. On fallback
team-games (no report at six hours, 10.8%) it is no better than the ahead model. Against the ahead model
the six-hour refit is -0.158 minutes (-0.200 to -0.120) and -0.046 points (-0.061 to -0.033); part sits on
rows with nobody out, where the ahead model leans +1.39 minutes high and the refit +0.73. Among
players the stand-in has starting, the six-hour refit predicts 17.0, 23.7, 26.9, 31.2 minutes in
starters-chance bands under 0.2, 0.2 to 0.5, 0.5 to 0.8, 0.8 and over (actual 16.4, 23.1, 26.8, 31.0;
the frozen model 21.8, 26.2, 28.4, 31.3): the chance carries the starter signal and the flag adds
little beside it.

Confirmed five. The refit at conf (4.341 and 4.392) is 0.028 minutes (0.016 to 0.040) and 0.013
points behind the after-the-fact score, and 0.015 minutes (0.004 to 0.026) and 0.009 points
behind step 1's last report with the true five (4.326 and 4.383, the frozen model on the same inputs),
so about half the minutes gap to after-the-fact is inputs and half the refit itself. On squared error
it is level with that bound (31.742 against 31.730 minutes; 33.108 against 33.139 points). The last
report's out list equals the true list on 80.1% of rows (1.43 rotation players out per team on the
report, 1.81 true); the frozen model's loss from the difference is all on the other 19.9% (+0.063
minutes). The refit trained on report-based absences, so it trusts the list a little less: +0.025
minutes behind the frozen model where the lists agree, 0.027 ahead where they differ. The dropped game
market costs about 0.008 points and nothing on minutes (frozen model, last report, true five, against
the morning line).

Pruning (`prune.Pruner`'s method, per cut, judged on 2024-25, the scored season, so optimistic).
Pruned mean miss, minutes / points: eve 4.624 / 4.460, six 4.575 / 4.453, last 4.461 / 4.417, conf
4.337 / 4.391. Pruned minus unpruned: minutes +0.005 (-0.002 to +0.011), 0.000, -0.002, -0.004; points
-0.003, +0.003 (+0.001 to +0.005, pruned worse), +0.002, -0.001. Nothing is better outside noise. At
six hours the minutes prune kept no round (the full list), so the "pruned" minutes equal the unpruned
model. Rounds are decided on differences of 0.0005 to 0.003 in miss. Kept: minutes eve 25 of the 32
new features, six all, last 16, conf 15; points rate eve 5, six 5, last 32 (no round kept), conf 1.
`team_submitted`, `uses_fallback` and `has_report_archive` score exactly 0 on 2024-25. Quote the
unpruned winner; the pruned lists are smaller lists with the same score. Group shuffle on the full
list (percent rise in minutes miss; eve / six / last / conf): form 110 / 111 / 109 / 94; starters 3.3 /
4.0 / 6.0 / 12.0 (second group at six, last and conf); role 3.5 / 3.3 / 3.5 / 4.7; teammates out 1.8 /
1.9 / 3.2 / 3.0; availability 1.2 / 1.2 / 1.8 / 8.6; weighted absence 0.5 / 0.9 / 0.9 / 4.2; report
detail 0.1 / 0.1 / 0.1 / 0.1. On the points rate the new groups are 0.00 to 0.11: they move points
through minutes. No model is saved, so there is no feature-by-feature rank.

Review. Before the full run (stronger model): no leak. Scrambling box scores moved 0 of 112 features at
eve, six and last and 23 at conf (the two true starter features and 21 derived from them); a report
printed after a cut moved 0. Fixed: a full-run-only crash in the frame merge, early stopping on whole
player-games in the any-time design, the write guard seeing through links, stops on missing or partial
chance tables, `games_played_season` carried from the previous season, the playmaker roster built from
earlier games only. Results review: all 266 ladder rows recomputed from the row files with separate code
(largest difference 0.0 on the scores, 3.4e-14 on the gap table; bootstrap ends within 0.022); every row
file holds exactly the 26,331 rows; one version (six-hour per-cut fit, and its walk-forward ranges)
rerun and identical (preds and rows differ by 0.0; tree counts equal). The walk-forward range settings
use only earlier seasons for each walk fold (no leak); the walk fits include play-in and playoff games
while the scored rows are regular season only; walk miss on minutes at six is 4.78, 4.79, 4.73, 4.64
by season, wider than 4.575, so the ranges come out slightly wide for minutes. Did not reproduce:
nothing. Not recomputable from row files: the inside 10-90 of the ahead and after-the-fact rows (step
1's positions were not kept). `ladder.md` had no key for its labels, range_method and paired timing and lists winner rows twice
(old and walk settings); a key was added at its top on 2026-12-14 and the file written again
(`ladder.csv` and `ladder_gap.csv` came out byte for byte the same).

Read with care. 2024-25 is the season the frozen kept lists were chosen on and also the season the
design choice and the pruned lists were chosen on, so every figure is a development result; the test
seasons were not read. The confirmed five knows the true starting five. Line rows are players with a
prop, differ by timing, and the cut-to-snapshot pairing is approximate (our report is usually later).
Points moved far less than minutes: the refit's gain on points mean miss is 0.03 to 0.10 at most.
One seed per fit. Peak memory of the any-time fits was over the 10 GB rule (they
ran alone).

Open: a refit on the true absences beside the report-based ones; the confirmed five from a live source
30 minutes before tip, and ESPN statuses mapped to report states; a game-day job and nightly refresh of
the features; the in-game plan (`docs/plan_ingame_live.md`); test seasons not scored (settings are
frozen from this run only when Steve says so); a spread and total pull stays unbuilt.

Decision: Steve's, not made. What the numbers say: the refit gives the evening and six-hour cuts a
minutes gain of 0.11 to 0.16 over the ahead model and 0.13 to 0.15 over step 1's stand-in, almost
all of it where the stand-in five was wrong, and a points gain that is mostly the lean and range
fixed, not a lower miss. Per-cut fits on six seasons are marginally the best design and the pruned
lists add nothing. Against the closing line the gap narrows from 2.2% to 0.7% on points through
the day, but against the line posted at the same time it does not close.

## Part S: the game-day forecast built for live use, and the refit against what the page shows today (2026-12-14, draft)

Two pieces of work, both on 2026-12-14. First, a fairer comparison: Part R set the refit beside the
plain ahead model, but the page already lowers the ahead forecast where the injury list has players
out (`nbaprops.absent`). `eda/gameday_vs_absent.py` sets the refit beside that. Second, the refit
built for live use: a reader for the NBA's report files of 2025-26 and 2026-27 (`nbaprops.gamedayreports`),
a production forecast (`nbaprops.gamedaylive`: prepare, forecast, watch), two launchd plists and a
page option (`nbaprops.sitepage --gameday-dir`). Everything ran on the laptop. Nothing is installed on
the Mini and nothing is published. No forecast from the new path has been compared with an outcome
(the games it can reach are test-season games).

- **Expected (written by the orchestrator before the comparison, gates nothing).** The page's absence
  handling moves the ahead model's points a little (4.497 to about 4.47 to 4.48 at the six cut) and
  its minutes hardly at all (4.70 to 4.73). The refit stays ahead by about 0.12 to 0.15 minutes and
  0.01 to 0.03 points at the six cut. Landed: points 4.470, at the low edge of the range. Minutes
  4.671: outside the range, and the minutes expectation was wrong, because the handling moved minutes
  by 0.062, not "hardly at all". The refit's lead at six is 0.096 minutes (below the range) and 0.019
  points (inside).

### S1. The refit against the ahead model with the page's absence handling

2024-25, the same 26,331 regular-season player-games as Part R (the row keys of
`data/sameday/rows_ahead.parquet`). Three versions: the plain ahead model; the ahead model with
the page's absence handling (`absent.adjust_shift`: every forecast lowered a little, points 0.35 and
minutes 0.45, plus a share of the teammate-out effect, points 0.65, where a listed player is out);
and the refit (`percut_six6`, unpruned, the Part R winner). Who is out is read from the NBA report at
the cut (Out and Doubtful), at eve (the evening before), six (6+ hours before tip) and last (the last
report 30+ minutes before tip). The plain ahead row reproduces Part R: 4.7334 minutes and 4.4965
points. Run: 245 s, peak 7.90 GB, one scenario-model fit on 160,915 player-games, no network, nothing
read after 2024-25. Script `eda/gameday_vs_absent.py`; outputs in `data/gameday/absent_compare/`
(`summary.md`, `table.csv`, `diff.csv`, `rows.parquet`).

Mean miss, every row. Each cell is plain ahead / ahead with the absence handling / refit.

| series | eve | six | last |
|---|---|---|---|
| minutes | 4.733 / 4.689 / 4.619 | 4.733 / 4.671 / 4.575 | 4.733 / 4.614 / 4.463 |
| points | 4.497 / 4.474 / 4.462 | 4.497 / 4.470 / 4.450 | 4.497 / 4.459 / 4.415 |
| rebounds | 1.877 / 1.876 / 1.865 | 1.877 / 1.874 / 1.861 | 1.877 / 1.872 / 1.847 |
| assists | 1.312 / 1.312 / 1.308 | 1.312 / 1.311 / 1.305 | 1.312 / 1.313 / 1.298 |
| threes | 0.884 / 0.880 / 0.881 | 0.884 / 0.880 / 0.881 | 0.884 / 0.881 / 0.878 |
| points + rebounds | 5.425 / 5.398 / 5.373 | 5.425 / 5.388 / 5.352 | 5.425 / 5.373 / 5.301 |
| points + rebounds + assists | 5.895 / 5.862 / 5.832 | 5.895 / 5.850 / 5.805 | 5.895 / 5.827 / 5.742 |

Refit minus ahead with the handling, mean miss (negative = the refit is better). 95% interval from a
bootstrap over game dates, 1,000 draws, seed 42.

| series | eve | six | last |
|---|---|---|---|
| minutes | -0.0698 (-0.0900 to -0.0481) | -0.0958 (-0.1183 to -0.0734) | -0.1517 (-0.1781 to -0.1243) |
| points | -0.0115 (-0.0213 to -0.0018) | -0.0194 (-0.0295 to -0.0098) | -0.0439 (-0.0558 to -0.0324) |
| rebounds | -0.0106 (-0.0146 to -0.0064) | -0.0135 (-0.0176 to -0.0096) | -0.0250 (-0.0301 to -0.0200) |
| assists | -0.0035 (-0.0060 to -0.0008) | -0.0057 (-0.0084 to -0.0028) | -0.0143 (-0.0177 to -0.0108) |
| threes | +0.0010 (-0.0004 to +0.0024) | +0.0006 (-0.0008 to +0.0021) | -0.0028 (-0.0044 to -0.0012) |
| points + rebounds | -0.0250 (-0.0385 to -0.0129) | -0.0362 (-0.0504 to -0.0236) | -0.0716 (-0.0880 to -0.0547) |
| points + rebounds + assists | -0.0300 (-0.0444 to -0.0160) | -0.0447 (-0.0599 to -0.0308) | -0.0850 (-0.1033 to -0.0670) |

Squared error at six: minutes -1.31 (-1.66 to -0.97), points -0.244 (-0.361 to -0.140).

Ahead with the handling minus plain ahead, mean miss, same bootstrap. Minutes: eve -0.044 (-0.075 to
-0.022), six -0.062 (-0.094 to -0.038), last -0.119 (-0.160 to -0.087). Points: eve -0.023 (-0.031 to
-0.014), six -0.027 (-0.036 to -0.018), last -0.038 (-0.051 to -0.026). Rebounds, assists and threes
move by 0.004 or less (threes is clear of zero at every cut; assists is not; rebounds only at last).
At six the handling recovers about 40% of the refit's minutes gap to the plain ahead model (0.062 of
0.158) and about 59% of its points gap (0.027 of 0.046). So Part R's gap to the plain ahead model
overstated what switching the page would gain: the page already has part of it.

Where the refit's gain sits (six, refit minus handling). With a rotation teammate listed out (16,353
rows): minutes -0.091 (-0.119 to -0.060), points -0.021 (-0.033 to -0.009). With none (9,978 rows):
minutes -0.103 (-0.134 to -0.073), points -0.016 (-0.030 to -0.002). The one minutes or points cell
with an interval that includes zero is eve points on rows with no teammate out: -0.007 (-0.019 to
+0.006). "Rotation teammate out" means `team_out_n` above 0 at the cut, which counts fallback-rule
absences where a team had not reported. The handling's own gain at six on points is -0.049 where no
teammate is out (the fixed shift alone) and -0.013 where one is (interval -0.028 to +0.001); on
minutes -0.025 and -0.085.

Lean (forecast minus outcome), minutes / points. Six: plain ahead +0.035 / -0.041; ahead with the
handling +0.203 / +0.028; refit +0.101 / +0.004. Last: handling +0.451 / +0.201; refit +0.161 / +0.033
(Part R). The handling leans high on minutes. Share of outcomes inside the rows' own q10 to q90
(`inside_closed`) at six: points 84.0% plain, 79.1% handling, 84.1% refit; minutes 83.8%, 81.2%,
84.0%. The handling's ranges are the ahead ranges shifted by the same amount, so they cover less.
This is not like for like: the ahead ranges are the old settings, the refit's are walk-forward
settings. The ladder's inside 10-90 (Part R) exists for the refit only (81.5% minutes, 78.8% points at six).

Players listed Out or Doubtful at the cut who still played (98 rows at eve, 42 at six, 3 at last).
The page gives such a player his ahead forecast plus the fixed shift only. Six, mean miss minutes /
points: plain 2.71 / 2.23, handling 2.57 / 2.12, refit 3.02 / 2.23 (n = 42). The refit is not better
on these rows, but the interval includes zero (minutes +0.45, -0.16 to +1.12). Too few rows to say more.

How the page's handling was reproduced, and where it is approximate. The scenario model (the ahead
lists plus the teammates-out group) is fitted once on seasons before 2024-25 with the tuned
settings, as `eda/absence_adjust.py` does. The handling is that model with the listed players out
minus the same model with nobody out, applied through `adjust_shift`, floored at 0; a listed-out
player's own row is not redone. Pipeline check: fed the stored true columns it gives effects
identical to the saved `absence_adjust.py` rows (largest difference 0.0 on all 26,331 rows, five
stats). That checks the fit and base build, not the mapping of report cuts. Approximations: (1) who is
out is the report's Out and Doubtful through the rebuilt features, not ESPN's list with the page's
rotation test; (2) the effect is the difference of point predictions (as the shift was fitted), not
the page's simulation mean; (3) the base is the stored walk-forward ahead prediction, not a fit at an
as-of day; (4) the ranges are the stored q10 and q90 shifted by the same amount, unrounded.

### S2. The NBA's reports for 2025-26 and 2026-27 (`nbaprops.gamedayreports`)

Steve approved on 2026-12-14 pulling these reports as inputs to a production forecast. They are never
scored. The module reuses injhist's slot rules (lead, near, six, eve) and its parser.

- **File names changed.** Through 2025-12-20 (probed 2025-12-01 and 12-20) the name is hourly,
  `Injury-Report_YYYY-MM-DD_HHAM|PM.pdf`. From 2026-01-02 (probed 2026-01-02, 01-20, 11-10, 12-13 and
  12-14) it is `Injury-Report_YYYY-MM-DD_HH_MMAM|PM.pdf`, with minutes 00, 15, 30 and 45. The hourly
  name returns 403 on every 2026 date probed. The switch is between 2025-12-21 and 2026-01-01 and was
  not probed; the planner tries both names on those 12 days. `injhist.parse_stamp` reads both. The time
  printed in a quarter-hour file equals its stamp (checked on 10 files, so `NEW_LAG` is 0); the old
  hourly stamps print 30 minutes after the stamp.
- **Guards.** Seasons 2026 and 2027 only; no date before 2025-07-01 or after today (ET); https to
  `ak-static.cms.nba.com` only. `injhist.parse_pdf` has a new `check=False`; only gamedayreports
  passes it. The default guard (2025-06-30) is unchanged.
- **Pull.** 2,416 planned slots (2026: eve 166, lead 166, near 797, six 797; 2027: 43, 43, 202, 202).
  2,205 files new this run plus 198 already on disk from the smoke run; 13 slots have no report; 2,404 s.
  The planner reads `games.parquet`, which stops at 2026-12-03, so slots begin 2026-10-19 and end
  2026-12-03; later days need `latest` or a refreshed games table.
- **Parse.** All seasons together: 8,506 files, 0 errors, 972,259 rows, 354 s, 0.71 GB.
- **Match** (`injhist_match_rates.csv`, share of rows matched to a player): 100% for 2020-21 to
  2023-24, 99.99% for 2024-25, 99.23% for 2025-26 and 98.10% for 2026-27 (to 2026-12-03). The unmatched
  names are players with no box score yet.
- A live read at 07:45 ET on 2026-12-14 worked: 84 rows, 26 teams (Out 49, Questionable 16, Not Yet
  Submitted 11, Available 4, Probable 2, Doubtful 2). Offline, parse and match of that file worked: 71
  of 73 player rows matched. The live download inside a forecast run has not been run end to end.
- Not known: whether the NBA prints reports between about 1 AM and 6 AM ET. If it does, the six fit
  (below) would be served a report about 14 hours before tip, earlier than it was trained on.

### S3. The production forecast (`nbaprops.gamedaylive`)

Three commands. `prepare` (once a day, after the refresh and `daily`) builds the scheduled day's
rows and fits the five models of the refit (minutes and four rates) at each cut on data before the
as-of day: 224,913 training rows per cut, last game day 2026-12-02, 622 features per fit (112
game-day, 510 from `features_wide`; none in a late group, none a market or line column). It saves
`fit_<cut>.joblib`, the schedule, the rows, a name pool for matching a live report, and
`prepared.json`. `forecast` picks, for each game, the fit that fits the moment, reads the latest
report at or before now, and writes `gameday_forecast.parquet` and `.json` (70 columns, no outcome
column), `gameday_info.json` and `gameday_last_run.json`. `watch` is `forecast` for a timer: it reads
the latest report (a request to the NBA unless `--report-from view`) and rewrites the files only when
the report's stamp or a game's fit changed.

The fit rule (the orchestrator's): eve when the latest report covering the game was printed before
the game's Eastern date; six when printed on the game's date and more than 60 minutes to tip; last at
60 minutes or less. A game with no report stays on the ahead forecast (no row). No new forecast after
tip; rows of games already tipped are kept from the previous file. Starters chance and chance of
appearing follow the walk-forward convention: 2019 to 2025 are the stored chances, 2026 and 2027 are
fitted on the seasons before each. Ranges are simulation B (2,000 draws, settings fitted on the
2021 to 2024 walk files), whole-number quantiles q10 to q90; chances are `weeksheet.chance_columns`.
The absence correction and teammate scenarios are not applied. A player listed Out or Doubtful has
his state in the file and also a model range; the fit never saw an Out player's own state as a
target, so that range is "if he played" (a listed-out star got a median of 30 minutes in a test) and
the page hides it.

Time and memory (laptop, final full runs): `prepare` for three cuts 1,152 s, peak 10.4 GB (the
reviewer's two runs: 1,118 s and 10.85 GB, 1,143 s and 11.24 GB; one fit is 340 to 364 s, and the
peak is at load and upcoming, so the cut count barely changes it); `forecast` 13 to 17 s, 6.6 to 6.8
GB; an unchanged forecast 1.4 s, 0.42 GB. The Mini has 16 GB and nothing was measured there.

### S4. The dry run (described, not scored)

As-of 2026-12-03, three games, 78 rows each, from the stored reports (`--report-from view`). At 12:00
UTC all three games on the eve fit (report printed 2026-12-02 11:45 PM ET, 5 players listed out); at
19:30 UTC all three on the six fit (report 2:00 PM ET, 5 listed out); at 00:05 UTC on 12-04 two games
on the last fit and one on the six fit (report 7:00 PM ET, 6 listed out); at 02:35 UTC the one game not
yet tipped on the last fit. These are test-season games and nothing was compared with what happened.

Against the plain ahead forecast for the same 78 rows (a scratch daily run, no injury list applied),
described only: for players not listed out the median minutes moved by 1.1 (eve), 1.4 (six) and 1.4
(last) on average; 7, 9 and 12 players moved by 3 minutes or more. Most of the movement is deep-bench
players going down. For the 16 players the ahead forecast had under 12 minutes, the median went from
7.6 to 5.6 at six; their mean forecast is 7.4, so the range is skewed and the level is not lower.
Players at 24 minutes or more did not move on average (30.5 and 30.5). Team sums of the median minutes
over the listed roster were 240 to 251 for the game-day forecast against 234 to 267 for the ahead
forecast. The scratch daily run took 246 s, peak 8.77 GB.

### S5. The page (`nbaprops.sitepage --gameday-dir`)

Off by default. The file is used only if `gameday_forecast.parquet` and `gameday_info.json` both exist,
its `as_of` equals the ahead forecast's, it was made the same Eastern day as the build's `--now` and not
more than 5 minutes after it, and it is not marked stale. Otherwise the page shows the ahead forecast
and a warning goes to `site_info.json` and stdout. A game-day row replaces the ahead row for the same
game and player; the ahead model's teammate-out redo, reasons and if-starts/sits notes are cleared on
replaced rows. Each game gets one line: "Made days ahead from earlier games.", or "Updated from the NBA
injury report printed 12:15 PM ET." (the eve line prints the full date and time and adds that late news
is not in it), plus "This team had not turned in a report yet: Miami Heat." where a team had not
submitted. Where a team has submitted, the NBA report's state replaces ESPN's entry for that game; where
it has not, ESPN's stays. A listed Out or Doubtful player shows his state and no range or chances.
No picks, no sportsbook named. Without the option the page data are identical to before (checked against
the HEAD copy); the template changed, so the HTML differs by the per-game line and a script-built
legend. A node DOM stand-in (`tests/sitepage_dom.js`, run by `tests/test_sitepage.py` when node exists)
covers an ahead-only, a game-day and a mixed page. Scratch pages for the three dry-run moments are in
`data/gameday_live/page_scratch/public_eve`, `public_six` and `public_last`. The page has not been
looked at in a real browser.

### S6. Review (stronger model, before the full run)

One defect that would have made every forecast wrong, and five smaller ones; all fixed and tested.
1. Playmaker features (`team_playmaker_out`, `team_playmaker_out_ast`, and two crossed with assisted
   share) were blank on every scheduled row, because the season's minutes pivot drops a game with no
   minutes. `LiveBuilder.cut_part` rebuilds them on a copy with zeros in the placeholder rows.
2. A fit left by an earlier day could serve today's games. A cut is now served only if `prepared.json`
   lists it for this as-of day and the file's own `as_of` matches.
3. `prepare` wrote in place; a stopped rerun could leave a truncated model beside a valid
   `prepared.json`. Now `prepared.json` is removed first and files are written to a temp name and renamed.
4. The watch plist lacked the `pdf` group (every run would have exited 0 without forecasting); added.
   Its schedule is now `StartCalendarInterval` at minutes 3, 18, 33 and 48 (launchd rule), not `StartInterval 900`.
5. The watch asked the NBA site for a report after every game had tipped; it now exits first.
6. The saved name pool read box scores of games on the as-of day (names only); it now stops before the day.

Poison test on real data, as-of 2026-12-03: every box, play, stint and `features_wide` row of the three
games deleted (78, 1,556, 104 and 65 rows) and their final scores changed; full three-cut `prepare` and
forecasts at the three moments, on the real folder and the poison folder. The forecast files are
identical at eve, six and last (78 rows, 70 columns, exact apart from `made_utc`), and so are the rows,
schedule and name pool. Two refits gave the same numbers. A fake report listing all 78 players Out and
printed 15 minutes after `now` changed nothing; printed 15 minutes before, 55 columns moved and 78 of 78
were listed out, so the test is not empty. Consistency: with the training clock, 0 of 112 features differ
from the stored ones at three cuts on 166 common rows of 2025-01-08 (4 differed before fix 1). Guards:
`starters` and `gameday features` refuse 2026; neither new module computes a score. Suite: 556 passed,
9 skipped; ruff clean. Where the review and a builder disagreed, the review was later and is used here.
Departures: the builder's six-moment `--now` of 17:00 UTC gives the eve fit with the stored view (the
first game-day report for 12-03 is 1:30 PM ET), so 19:30 UTC is used; the brief expected 7.5 to 8.5 GB
for `prepare` and 10.4 to 11.2 GB was measured.

### Read with care

2024-25 is the season the kept lists, the refit's design and the pruned lists were chosen on, and the
absence correction is out of sample there only because it was fitted through 2023-24. The comparison's
handling is a reproduction with the approximations above, not the page's own run. The dry-run
comparison with the ahead forecast describes movement, not accuracy. The `--render-only` mode of
`eda/gameday_vs_absent.py` uses constants copied from the run, and a full rerun rewrites `summary.md`
from the script's own prose.

### Not done

Nothing installed on the Mini; nothing published. The live path (`--report-from latest`, a request to
the NBA at forecast time) has not been run end to end, only its parts. The page has not been looked at
in a real browser. No confirmed-five source. The laptop's game tables stop at 2026-12-03, so no forecast
for a game not yet played has been made. The watch job downloads live reports but does not add them to `data/gameday/reports_view`; the nightly
refresh does (added 2026-12-14 after this entry was drafted: `gamedayreports refresh`, run first by
`prepare --refresh-reports`; it fetches only the slots of finished games not held, never a slot before
30 minutes past its cut, parses only the new files and matches again; in a scratch copy with the files
of 2026-12-02 and 12-03 removed it fetched 18 files and the view came out equal to the full build, 26 s;
it has not run on the Mini or on a night with new games). `prepare` peaks near 10.4 to 11.2 GB and the Mini has 16 GB.
A player whose first game for a team is on the as-of day is name-matched from that game's box score in a
past-date dry run (names only). The refit on the true absences, the test-season score and the spread and
total pull are still open.

### Decisions

The orchestrator's (Claude), for Steve to overrule: which fit serves which moment (above); starters
chance and chance of appearing follow the walk-forward convention; a player listed Out or Doubtful shows
his state and no range; where a team has submitted, the NBA report's state replaces ESPN's entry for that
game; the page uses the game-day file only if made the same Eastern day with a matching as_of; the watch
plist runs at minutes 3, 18, 33 and 48. Steve's decision (2026-12-14, after
reading this entry): adopt the refit for the page. It goes live when the jobs are installed on the
Mini; until then the page shows the ahead model.

## Part T: the live feed, judged on every captured night (2026-12-16)

Step 1 of `docs/plan_ingame_live.md`. `python -m nbaprops.livegame --check --data-dir data/mini`
rerun on every captured game that has a final snapshot: 37 games played from 2026-12-05 to
2026-12-12 (the 2026-12-11 look had 28), 3,761 live snapshots, stored files only, no request (39 s,
0.2 GB). These are 2026-27 games: the feed is judged, no model prediction is scored on them.

**What is compared.** At each snapshot the ten on the floor are rebuilt from the plays the feed has
shown so far (`floor_now`) and set beside the after-the-game rebuild at the same game clock (the
clock of the newest play in the snapshot). So a wrong lineup here is not "the snapshot is a minute
old": it is a substitution missing from the feed although later plays are already in it.

**Expected** (2026-12-13, in the plan): nothing new, the 2026-12-11 figures (80.9% of snapshots with
all ten right, substitutions a median 82 seconds late).

**Observed.**

- All ten right in 81.3% of snapshots; 9.65 of ten on average. Wrong by one player in 10.1% of
  snapshots, two in 3.9%, three or more in 4.7%. By game: 66% to 92%, median 82%.
- Feed lag (fetch time minus the newest play's stamp), seconds: 5th 26, 10th 29, 25th 36, median 48,
  75th 62, 90th 83, 95th 113, 99th 231.
- Substitution lag (first snapshot holding it minus its stamp), seconds, 2,527 substitutions: 5th 35,
  10th 43, 25th 57, median 79, 75th 106, 90th 202, 95th 242, 99th 289. 18% are over two minutes, 0.7%
  over five. A substitution reaches the feed about half a minute later than the plays around it,
  which is what makes the lineup wrong at a clock the feed has already reached. 19 were never seen
  live, all in the last minute of their game, after the capture had stopped. (Snapshots are 60 seconds apart, 123 seconds at the 90th percentile, so part of each figure
  is our own polling.)
- The errors are short. 543 runs of wrong snapshots: the median run is one snapshot, the 90th
  percentile two, the 99th five; 7% of the wrong snapshots are in runs of five or more.
- By minutes into a period (all periods): 0 to 1 minute 93.3% all ten right, 1 to 2 90.5%, 2 to 4
  82.3%, 4 to 6 74.8%, 6 to 12 80.3%. The weak stretch is where the first substitutions of a period
  come. The table by period is the module's printed output; the second period's minutes 4 to 6 are
  the lowest cell (66.9%), the fourth's 2 to 4 next (68.7%).
- By feed lag at the snapshot: under 40 seconds 88.1%, 40 to 60 81.7%, 60 to 90 73.5%, 90 or more
  71.4%.
- Plays after publication, per game (about 490 plays): a median 72 had their text changed later
  (34 to 121), a median 4 final plays were never seen live (at most 14; all 166 are in the last minute of
  their game, when the capture had stopped, so nothing was found that never reaches the feed), and
  a median 4 live plays are not in the final log (at most 20).

**Against expectation.** As expected: the nine more games move nothing (81.3% against 80.9%, 79
seconds against 82).

**What follows for step 2.** A live reader has two separate handicaps: everything it knows is 30 to
80 seconds old, and the lineup at the clock it has reached is wrong in about one snapshot in five,
nearly always for a minute or two. Counts that build up (minutes so far, points so far) are barely
touched by the second; "is on the floor now" is.

**Limits.** One source, nine nights. The yardstick is the same rebuild on the final log, so an error
both share does not show. One snapshot a minute: a faster reader would see a substitution sooner, by
at most the polling share of the lag.

### T2: what the live feed costs the checkpoint trees (2026-12-16)

Step 2 of the plan, for the checkpoint trees only (`eda/ingame_live_inputs.py`). The published
trees (`nbaprops.ingamemodel`, ahead-model pre-game forecasts) are fitted as before and not
refitted; the 2024-25 rows they are scored on are rebuilt from the plays a live reader would have
had. Same 27,515 player-games at each checkpoint, scored on the final total (what the reader has so
far plus the forecast of the rest). No line. 2024-25 is the season the ahead model's kept lists
were chosen on. One seed (42) for the feed's delays.

**The simulated feed.** Each play of a 2024-25 game reaches the feed at its stamp plus a delay drawn
from a shifted lognormal fitted to the captures of Part T, where each play's arrival is known only
to lie between two snapshots a minute apart (interval likelihood; 13,977 other plays, 1,645
substitutions). Fitted delay, seconds: other plays 5th 19, median 29, 90th 55, 99th 111;
substitutions 27, 43, 80, 152. Read once a minute it reproduces the observed first-seen times
(median 63 against 64 seconds; substitutions 77 against 78). Judged as Part T judged the real feed
(150 games, 20,474 snapshots): all ten right 79.6%, 9.59 of ten, against the real 81.3% and 9.65, so
the simulated feed is slightly harsher than the real one.

**Versions.** stored: the published rows. cut: every play up to the checkpoint clock is in, and the
lineups are rebuilt from those plays alone. late: the moment the feed first shows a play past the
checkpoint clock; plays up to the clock that have not arrived are missing. stale (minutes 6, 18, 30,
42): the real moment the clock passes the checkpoint; the reader has what has arrived, believes the
clock is at its newest play (25 seconds of game clock earlier on average) and forecasts from there,
with that earlier clock given to the trees as the checkpoint.

**Expected** (in the script, before the first run): cut level with stored; late within 0.2% at the
quarter ends, minutes 0.5% to 2% worse and the stats under 0.5% worse at the mid-quarter
checkpoints; stale 1% to 3% worse on every target, most at 42.

**Observed.** Mean miss of the final total against stored, percent worse:

| Checkpoint | late: minutes | late: points | stale: minutes | stale: points |
|---|---|---|---|---|
| 6 | 0.09 | 0.04 | 0.70 | 0.49 |
| 12 | 0.00 | 0.00 | | |
| 18 | 0.28 | 0.09 | 2.20 | 0.84 |
| 24 | 0.00 | 0.00 | | |
| 30 | 0.14 | 0.11 | 0.79 | 1.07 |
| 36 | 0.02 | 0.00 | | |
| 42 | 1.35 | 0.49 | 10.60 | 4.65 |

- cut equals stored exactly (0.00% on every target and checkpoint; every on-floor flag equal in
  every game). The rebuild from the plays so far is not the problem.
- late: nothing at the quarter ends, where the break lets the feed catch up. Mid-quarter 0.04% to
  0.28% on mean miss through minute 30, and 0.4% to 0.6% on the stats and 1.35% on minutes at 42.
  Pinball: 0.07% to 0.36% through 30; at 42 0.7% to 0.9% on the stats and 1.5% on minutes. Every
  on-floor flag of a game equals stored in 93% to 95% of games at the mid-quarter checkpoints.
- stale: rebounds, assists and threes move as points does (0.4% to 0.6% at 6, 0.8% to 0.9% at 18,
  1.0% to 1.4% at 30, 4.4% to 4.6% at 42). Pinball: points 0.5%, 0.9%, 1.3% and 5.4%; minutes
  1.1%, 2.0%, 0.8% and 12.8%. The minutes range at 42 is too narrow on stale inputs (73% inside
  10-90 against 80%); the other ranges hold (within 1 point of stored).
- In absolute terms the largest loss is small: at 42 the points miss goes from 1.338 to 1.401 and
  the minutes miss from 1.280 to 1.415.

**Against expectation.** cut as expected. late is smaller than expected on minutes (0.1% to 0.3%
where I expected 0.5% to 2%, except 1.35% at 42). stale is smaller than expected through minute 30
(0.5% to 1.4%, and 2.2% on minutes at 18) and larger at 42 (4.4% to 10.6%), where 25 seconds is 7%
of the six minutes left and the minutes model leans hardest on who is on the floor.

**Reading it.** Late substitutions cost the trees almost nothing. What costs is that the whole feed
is about half a minute behind the game, and only near the end of a game is that a large share of
what is left. A forecast shown at a quarter break loses nothing.

**Limits.** Trees only: the possession network, which reads the lineup at every possession, is not
scored on live-style inputs yet and should be hurt more. One seed. Delays are drawn independently
by play (substitutions at one clock together), from nine nights of one source, with a snapshot a
minute. stale also asks the trees to work at a clock between the seven they were fitted on; a refit
on live-style rows at any clock is the plan's remedy and was not run. A first run took the 166
plays "never seen live" for plays that never arrive and showed losses of 2% to 10% at late
checkpoints; those plays are the last minute of each captured game, the run was wrong and is not
reported. Text of plays changed after publication (a median 72 a game) is not simulated.

### T3: what the live feed costs the possession GRU (2026-12-16)

Step 2b of `docs/plan_ingame_live.md` (`eda/possession_live_inputs.py`). The possession GRUs of
Part H (`nbaprops.possnet` gru_s42, gru_s43, gru_s44, round 2 with the clock steps of H7) are
fitted as before and not refitted. The 2024-25 sequences they read are rebuilt from the plays a
live reader would have had, with the same simulated feed as T2 (`publish_times`,
`data/ingame_live/delays.json`, seed 42) and the same three versions (cut, late, stale; see T2).
Same 27,515 player-games at each checkpoint, scored on the final total (what the reader has so
far plus the forecast of the rest). No line. 2024-25 is the season the ahead model's kept lists
were chosen on. The roster and the per-player statics (pre-game forecasts, home, started) are
the stored ones, as in T2. "Miss" here is the average gap from the 50% quantile (the network has
no mean), so its stored values are the `median_miss` column of Part H, not T2's mean miss.

What is rebuilt: stints from the visible plays alone (`lineups.game_stints`), possessions
(`possessions.build`), and the steps (`possseq.build_game`, with a clock step at every third
minute up to the read). A mid-quarter cut leaves the last possession open: the builder closes it
as "end of period" because the plays stop, so it is held open (its end set to the end of its
period) and the clock step takes its plays so far; where the last possession had ended and the
next has no action yet, a possession for the other side is started at the previous end (the
builder drops a possession with no action). stale places a clock step at the reader's believed
clock (the network reads at any clock), after the steps at every third minute before it.

**Expected** (in the script docstring, before the first scored run). cut equal to stored: within
0.1% on every target and checkpoint, quarter-end checkpoints identical, most mid-quarter step
inputs identical. late: the quarter ends (12, 24, 36) within 0.2% of stored; minutes 6, 18, 30
and 42 0.3% to 1% worse on miss through 30 and 1% to 2% at 42. stale: 1% to 2.5% worse through
minute 30 and 5% to 12% at 42, somewhat more than the trees on minutes. The network's lead over
the trees on minutes at 30 and 36 (about 1% to 1.7% for the seed mean, H7) does not survive
live inputs at 30. One stated doubt: the network already reads at any clock, so its stale loss
could be below the trees'.

**Cost** (laptop): rebuild and network reads for 1,300 games and 18 version-checkpoint reads
each, a few minutes on 6 workers; under 8 GB.

**Correctness check of the rebuild** (`--check-games 100`, 100 random 2024-25 games, 7 s): the
steps rebuilt from the cut plays equal the stored steps exactly for every player-game at 12, 24
and 36 minutes (100%), and for 95.3%, 93.2%, 93.8% and 93.6% at 6, 18, 30 and 42. The rest
differ in one or two inputs of the last two steps: a foul or free throw after a turnover is filed
with the turnover's possession when nothing later is visible yet (the stored build sees the next
play and files it with the next possession), so the time of that step differs by seconds.
This is how a live reader's rebuild behaves, not an error of the rebuild.

**Run.** `--build`: 1,315 games, 495,270 sequences (27,515 player-games x 18 version-checkpoint
reads), three GRU seeds read, 196 s on 6 workers, peak 8.3 GB (the cost line above guessed under
8 GB and a few minutes); `--score` 7 s. Outputs `data/ingame_live/poss_live_rows_s42.parquet`,
`poss_live_rows_s42_gru_s4{2,3,4}_rest_q.npy`, `poss_live_scores_s42.csv` and
`poss_live_scores_with_mean_s42.csv` (T2's files are untouched). Across the full run the cut steps
equal the stored ones for 100% of player-games at 12, 24 and 36 and 97.1%, 95.7%, 96.2% and 95.8%
at 6, 18, 30 and 42.

**Observed.** Miss (average gap from the 50% quantile) of the final total against stored, percent
worse, seed mean of the three GRUs; the trees' figures (T2's files, same median-miss measure) beside
them. Pinball is within 0.1 points of miss in every cell shown except minutes at 42 on stale
(10.5% on pinball against 11.1% on miss).

| Checkpoint | target | GRU late | trees late | GRU stale | trees stale |
|---|---|---|---|---|---|
| 6 | minutes | 0.12 | 0.10 | 0.91 | 1.09 |
| 6 | points | 0.10 | 0.08 | 0.46 | 0.52 |
| 18 | minutes | 0.23 | 0.27 | 1.84 | 2.11 |
| 18 | points | 0.13 | 0.14 | 0.88 | 0.90 |
| 30 | minutes | 0.15 | 0.15 | 0.92 | 0.75 |
| 30 | points | 0.25 | 0.21 | 1.23 | 1.22 |
| 42 | minutes | 1.55 | 1.64 | 11.13 | 12.84 |
| 42 | points | 0.74 | 0.69 | 5.06 | 5.44 |

- cut equals stored: 0.00% to 0.01% on every target and checkpoint, miss and pinball (the one
  0.02% is minutes at 42). The quarter-end checkpoints are bit-identical in the inputs.
- late: at 12, 24 and 36 within 0.02% (nothing). Mid-quarter, rebounds, assists and threes 0.12% to
  0.41% through 30 and 0.8% to 1.1% at 42, as points and minutes above.
- stale: rebounds, assists and threes 0.5% to 0.6% at 6, 1.0% to 1.1% at 18, 1.0% to 2.1% at 30,
  5.0% to 5.7% at 42. Pinball: points 0.43%, 0.90%, 1.31%, 5.14%; minutes 0.86%, 1.81%, 0.96%,
  10.5%. Seeds agree within 1.1 points on pinball (the widest is minutes at 42: 10.1%, 10.3%,
  11.2%) and within 1.4 on miss (the same cell: 10.5%, 11.1%, 11.9%).
- The network's lead over the trees on minutes (pinball, seed mean against the T2 trees on the
  same version): stored 1.22% at 30 and 1.71% at 36 (the H7 figures); late 1.21% and 1.73%; stale
  at 30 1.11%. At 42 the network is 0.6% behind the trees on stored inputs and 1.4% ahead on stale
  inputs, because it loses less. Each seed alone is ahead at 30 and 36 (0.75% to 1.93%) on
  stored, late and (at 30) stale alike. At 42 the seeds do not agree on stored inputs (0.5%
  ahead, 2.0% behind, 0.4% behind); on stale inputs all three are ahead (0.5% to 2.0%).
- Ranges (seed mean, share inside 10-90; figures after the review's scoring fix below): within
  0.5 points of stored for every stat on cut, late and stale. Minutes: cut equals stored at
  every checkpoint (0.779 at 36, 0.826 at 42); at 42 late is 0.820 and stale 0.814 against
  0.826, so the network's minutes range holds on stale inputs where the trees' does not (0.733
  against 0.804, T2).

**Against expectation.** cut, and late at the quarter ends, as expected. late mid-quarter was
smaller than expected for minutes and points (0.1% to 0.3% through 30 where 0.3% to 1% was
expected; 1.5% at 42 on minutes, in the 1% to 2% expected). stale as expected through 30 on
points (0.5% to 1.3%) and a little below on minutes (0.9% to 1.8%, 2.5% was the top of the guess);
at 42 5% on the stats and 11% on minutes, inside the 5% to 12% expected. Wrong: the network does
not lose more than the trees to late substitutions or to the stale clock (0.0 to 0.4 points
apart on mean miss; below the trees by 1.7 points on stale minutes at 42, and above by 0.2 at
30), so the guess that reading the lineup at every possession makes it more fragile did not
hold. Wrong: the minutes lead over the trees at 30 and 36 survives live inputs (1.1% to 1.7%).
The stated doubt holds a little at 42 minutes.

**Reading it.** Rebuilding the possessions from what a live reader has costs the network what it
costs the trees: nothing at a quarter break, 0.1% to 0.4% mid-quarter through minute 30 from
late substitutions, and what the feed's 25 seconds of clock lag costs, which is large only at 42.
The network's gain over the trees on minutes at 30 and 36 is not a lineup-timing artefact.

**Limits.** One seed of delays (42) and one fitted feed (T2's limits apply). The roster, who
started and the pre-game forecasts are the stored ones, as in T2, so the roster is the list of
players who appeared in the game; the live-style version of "who is in the game" is not tested.
Final totals are the real finals (the same for every version). stale places a clock step at the
believed clock b; a reader that read at the last third-minute step instead would lose more, not
tried. A mid-quarter cut treats the last possession as open and starts an empty one for the other
side where the previous possession had ended; the other rebuild choices (a foul after a turnover
filed with the turnover) account for the 3% to 5% of player-games whose steps differ from stored.
Plays whose text changes after publication are not simulated. Trees' figures use T2's feed and
rows, so the table compares like with like. No refit; 2c (a refit on rows at any clock) is left
undone.

**Review (2026-12-16).** Read for leaks and rerun by a second agent.

- Leaks: none found. The rebuild is handed only the visible plays, the box score with minutes
  set to 0 (it uses who appeared, the side and the starter flag) and the stored roster; the
  GRUs were fitted on 2020-21 to 2023-24; every one of the 1,315 scored games is a 2024-25 game;
  no line is read. On 200 games every late and stale sequence was opened: the last step is a
  clock step at the believed clock in all of them, no step has a time after it, time never
  runs backwards, and the step's points and floor minutes equal the so-far values scored.
- The same feed as T2: for all 495,270 rows the believed clock and the so-far points, rebounds,
  assists and threes equal those of T2's row file (`live_rows_s42.parquet`) exactly, and so-far
  minutes within 0.000002. The 27,515 player-games are the same set in every version and
  checkpoint, with no duplicate. The trees' file has 27,515 rows in every cell too.
- Numbers: miss and pinball of all 270 version, seed, target and checkpoint cells recomputed
  from the row file and the stored quantiles with separate code: equal to the score file. The
  stored column equals the published scores of H7 (`possession_scores.parquet`) in every cell.
  `--check-games 100` repeated (95.3%, 93.2%, 93.8%, 93.6%), and a 60-game `--build` in a
  scratch folder gave rows and quantiles identical to the full run's for those games.
- Changed, scoring: the share inside 10-90 was computed with the final in float64 and the
  quantiles in float32. A player whose night is over has low rest quantiles of exactly 0, so
  his final equals them, and rounding noise then put him outside the range. Both are float32
  now, as in H7's file. Minutes, stored: 0.740 and 0.697 at 36 and 42 became 0.779 and 0.826
  (H7's published figures), cut 0.766 and 0.785 became 0.779 and 0.826. The first text here
  put the gap down to so-far minutes kept to 0.01; that was not the cause. Miss and pinball did
  not move (8th decimal). `--score` rerun (7 s, 1.4 GB); the two score files were rewritten.
- Changed, text: the per-seed lead at 30 and 36 is 0.75% to 1.93% (0.88% to 1.92% left out the
  stale read at 30); the seed spread is 1.1 points on pinball and 1.4 on miss; the pinball
  sentence under the table named cells that were within 0.1 points; the seeds' disagreement at
  42 on stored inputs is now stated.
- One doubt tried: at a stale read the reader's newest play has often just ended a possession,
  so the read step says neither side has the ball in 55% to 62% of game reads, against 6% of
  the stored mid-quarter clock steps (100% at a quarter end). Giving the other side the ball
  instead (200 games, gru_s42, scratch only) moves the stale scores by 0.2% of the miss or
  less (minutes at 42 0.20% better, points 0.16% better), so it does not explain the stale
  loss.
- What stands: the table, cut equal to stored, nothing lost at quarter ends, the network losing
  about what the trees lose, and its minutes lead at 30 and 36 surviving live inputs. The 0.6%
  behind at 42 on stored inputs is inside the seeds' spread; that all three seeds are ahead of
  the trees on stale inputs at 42 is the firmer statement.

### T4: the in-game models on a second season, 2023-24 (2026-12-16)

Step 3 of `docs/plan_ingame_live.md`. The checkpoint models (`nbaprops.ingamemodel`: straight
line, pre-game rule, boosted trees; `nbaprops.ingameseq`: the checkpoint GRU) are refitted with
the new option `--dev` (train through 2022-23, score 2023-24; defaults unchanged; outputs
`data/ingame_dev/ingame_{predictions,scores,importance}_dev.parquet`, the 2024-25 files in
`data/tidy_long` untouched). The possession GRU is not refitted: it is possjoint's dev refit
(`data/tidy_long/possjoint_work/gru_dev_s42` and `_s43`, fitted on 2020-21 to 2022-23, Part K),
read at the clock steps of the seven checkpoints by `eda/ingame_second_season.py gru`. Scores
and the side-by-side tables by `eda/ingame_second_season.py score`. No line, nothing live, no
row of 2024-25 or later in any 2023-24 fit or score. Which model and inputs: ahead-model
pre-game forecasts (below), the stints rebuilt after the game, as in Parts G and H.

**What `--dev` changes.** `set_dev_fold()` sets `TRAIN_THROUGH` 2023, `VALIDATION` 2024 and
`MAX_SEASON` 2024 in `ingamemodel` (`ingameseq` reads these names, so it follows). Every use
follows from that: the parquet reads (checkpoint table and walk-forward file) are filtered to
season <= 2024, so no 2024-25 row is read; the fit, early-stopping and calibration games are
drawn from games of 2018-19 to 2022-23 only (`split_games`, seed 42; the possjoint dev fold drew
this split over games through 2023-24 instead, which changes which training games are fit, stop
and calibration, not which results are seen); the straight line, the trees, the ranges (from the
calibration games) and the GRU's scaler and early stopping use training seasons only; the
"usual" is the mean of earlier games only. Tests: `tests/test_ingamemodel.py` and
`tests/test_ingameseq.py` (constants move only when called, nothing later than 2023-24 is
read, the dev files are separate names).

**The pre-game forecasts the models take.** Both fits read `walkforward_ahead.parquet` (the
ahead model, no night-of-game inputs): for each season S the model is fitted on seasons before S
and predicts S, so every forecast, in the training rows (2020-21 to 2022-23, which are the
trees' training rows) and in 2023-24, comes from a model that had not seen that game. For
2023-24 the forecast comes from a model fitted on seasons through 2022-23. Limits that remain:
the ahead model's kept lists and tuned settings were chosen on 2024-25, so 2023-24 is not a
clean test of that part (the walk-forward file is the same used in Parts F to R); and the
walk-forward models of 2021 to 2023 have no usable game-market signal (see `walkforward`), as
the 2024-25 fit's early seasons did not either. The dev trees have three seasons of training
rows (450,800 fit rows) against four for 2024-25.

**Rows.** The same rule as 2024-25, from `ingamemodel`: season types 2 and 3, not game
401838140, players with stint time, a pre-game prediction and a usual (five earlier games), all
seven checkpoints; the possession GRU reads the same player-games and none was dropped. 2024-25:
27,515 player-games in 1,315 games (192,605 rows). 2023-24: 27,489 player-games in 1,313 games
(192,423 rows). Same set for every model in a season.

**Runs.** `ingamemodel --dev`: 274 s, 4.5 GB (trees: minutes 1,448, points 949, rebounds 719,
assists 703, threes 343); `ingameseq --dev`: 50 s, 3.9 GB (best epoch 45 of 51, 41 s of training
on MPS, 64,400 fit and 7,947 stop sequences); possession GRU reads, two seeds each season: 19 s,
6.8 GB; `score`: 9 s, 10.5 GB. The reads of the main fold equal `possession_predictions.parquet`
(H7) in points exactly and in minutes within 0.005 (so-far minutes there are the sequence's,
here the checkpoint table's).

**Expected** (written before the run, in the script): the same order of models on 2023-24 (line
and pre-game rule behind; trees, checkpoint GRU and possession GRU close together); each model's
standing against the trees within 1 percentage point of its 2024-25 standing on pinball at every
target and checkpoint, up to 2 points on minutes at 42 and for the possession GRU on threes (two
seeds only); trees about 0.5% to 1.5% worse on their own scores with one fewer training season.

**Observed.** Pinball of the final total, trees (the yardstick), then every model as % against
the trees (negative = better), 2024-25 then 2023-24:

| Target, checkpoint | trees 24-25 | trees 23-24 | line | pre-game rule | checkpoint GRU | possession GRU |
|---|---|---|---|---|---|---|
| minutes, all | 1.157 | 1.174 | +14.5, +13.3 | +13.2, +12.4 | -0.6, -0.1 | -0.4, +0.1 |
| minutes, 30 | | | +18.5, +16.7 | +18.5, +17.1 | -1.1, -1.1 | -1.4, -1.1 |
| minutes, 36 | | | +19.0, +19.1 | +19.6, +19.8 | -1.8, -1.6 | -1.8, -1.2 |
| minutes, 42 | 0.453 | 0.443 | +57.5, +60.3 | +62.4, +66.2 | +1.3, +7.1 | +0.7, +7.1 |
| points, all | 1.086 | 1.075 | +5.2, +5.0 | +3.8, +3.5 | -0.2, -0.5 | -0.3, -0.4 |
| points, 24 | 1.130 | 1.116 | +3.3, +3.1 | +2.9, +2.5 | -0.5, -0.4 | -0.2, -0.3 |
| points, 36 | 0.764 | 0.759 | +7.1, +7.6 | +7.3, +7.8 | -0.9, -1.0 | -0.8, -1.0 |
| points, 42 | 0.448 | 0.441 | +16.6, +17.5 | +16.9, +17.9 | +1.3, -1.0 | -0.4, -0.5 |
| rebounds, all | | | +4.6, +4.1 | +3.6, +3.2 | -0.4, -0.2 | -0.2, -0.1 |
| assists, all | | | +4.2, +3.4 | +2.7, +2.1 | +0.2, -0.2 | +0.1, 0.0 |
| threes, all | | | +2.6, +2.5 | +1.6, +1.2 | -1.0, -1.3 | -1.0, -1.1 |

The full table (every target and checkpoint, median miss and pinball, inside 10-90, and the
standing change) is `data/ingame_dev/second_season_side_by_side.csv` (printed in
`second_season_score.log`). Trees' own scores, 2024-25 then 2023-24, all checkpoints: pinball
minutes 1.157 / 1.174, points 1.086 / 1.075, rebounds 0.443 / 0.440, assists 0.296 / 0.297,
threes 0.193 / 0.185; inside 10-90 0.81 / 0.80, 0.79 / 0.79, 0.81 / 0.81, 0.81 / 0.81, 0.81 /
0.81.

- Order of models: the same. In both seasons the straight line and the pre-game rule are behind
  the trees on pinball in every one of the 35 target-checkpoint cells (line at least 1.7% behind,
  pre-game rule 0.1% to 0.6% at the smallest, at checkpoint 6 on threes and assists, up to 66% on
  minutes at 42). The checkpoint and possession GRUs are within 2% of the trees in every cell
  except minutes at 42 (7.1% behind in 2023-24, see below) and threes at 42 (the checkpoint GRU
  3.3% ahead in 2023-24, the possession GRU 2.5% ahead in 2024-25).
- Standing against the trees, change from 2024-25 to 2023-24, pinball, in percentage points,
  over the 35 cells (seven checkpoints, five targets): straight line within 1 point in 28
  (outside: minutes at 6 to 30 by -1.1 to -1.8 and at 42 by +2.8, assists at 18 by -1.1),
  pre-game rule in 28 (minutes at 12 to 30 by -1.3 to -2.0 and at 42 by +3.8, points at 42 +1.0,
  threes at 42 -1.0), checkpoint GRU in 32 (outside: minutes at 42 +5.9, points at 42 -2.4,
  threes at 42 -2.5), possession GRU in 33 (outside: minutes at 42 +6.4, threes at 42 +1.4).
  Every departure beyond 2 points is at checkpoint 42 on minutes or the two models' own cells
  at 42.
- Minutes at 42 is the one clear departure. In 2023-24 both GRUs are 7.1% behind the trees
  (checkpoint GRU 0.475, possession GRU two-seed mean 0.475 against 0.443; 2024-25: 0.458, 0.456
  against 0.453). For the possession GRU that is one seed: dev seed 42 is 0.508 (14.6% behind)
  with only 52% of finals inside its 10-90 range, dev seed 43 is 0.441 (0.4% better than the
  trees, 85% inside). The two-seed mean hides this, and the 2024-25 seed spread (H7: gru_s42
  0.450 against gru_s43 0.462) was smaller. For the checkpoint GRU (one seed in the table, 0.475,
  76% inside) the cell is as noisy between seeds as between seasons (Review below: three seeds run
  -0.2% to +6.8% against the trees in 2024-25 and +4.4% to +7.1% in 2023-24), so one seed cannot
  say whether this is the season; on the seed mean the checkpoint GRU is 2.6% behind in 2024-25
  and 5.4% behind in 2023-24.
- The minutes lead of the possession GRU over the trees at 30 and 36 (T3, H7: 1.2% and 1.7%)
  repeats: two-seed mean 1.4% and 1.8% in 2024-25 (this table), 1.1% and 1.2% in 2023-24. The
  checkpoint GRU's lead is the same (1.1% and 1.8%; 1.1% and 1.6%). The lead over the trees on
  threes (about 1% on pinball at every checkpoint, both seasons) also repeats.
- Absolute scores: the trees' pinball is within 1.5% of their 2024-25 score on minutes (1.174
  against 1.157, 1.5% worse) and better on the stats (threes 0.185 against 0.193, 4% better,
  points 1.1% and rebounds 0.8% better, assists level). The expected 0.5% to 1.5% worse on all targets did not hold: only minutes is worse.

**Against expectation.** Order: as expected. Standing within 1 point: held in 28 to 33 of 35
cells per model; the exceptions beyond the allowance are minutes at 42 (both GRUs, +5.9 and
+6.4; the line and the pre-game rule +2.8 and +3.8, too) and the checkpoint GRU on points and
threes at 42 (-2.4 and -2.5). The possession GRU on threes needed no wider allowance (1.4 at 42
only).
Wrong: trees worse by 0.5% to 1.5% (only minutes; threes and points are better in 2023-24).

**Limits.** 2023-24 is a second season, not a test season: the ahead model's kept lists were
chosen by fits that trained on seasons through 2023-24 and were scored on 2024-25, so the lists
have seen 2023-24 results as training rows (and 2024-25 results as the score they were picked
on); neither season is clean on that part, and which is cleaner is not measured. The
walk-forward file used here is the one at fixed settings, so the tuned settings play no part.
One seed for the trees and the checkpoint GRU, two seeds for
the possession GRU (2024-25 has a third seed in H7; the table uses two in both seasons so the
rows compare). The dev possession GRUs are possjoint's refits with that module's own game split
(possnet's, seed 42), a different split from the one used by the dev trees. The possjoint dev
trees, refitted on the possjoint game split, differ from `ingamemodel --dev` by a median 0.13
points of the points median (99th percentile 1.2, largest 5.0): the same recipe on a different
split of training games. Three training seasons, not four. No fouls, no live inputs.

**Where the forecasts are, for a later step** (final points per player-game and checkpoint;
`espn_game_id`, `espn_player_id`, `checkpoint` 6 to 42 are the keys; final = so far + rest, in
points; mid and the 19 quantiles q05 to q95 as `<model>__pts__mid` and `<model>__pts__q05` to
`__q95`, float32):
- 2024-25, trees and checkpoint GRU: `data/tidy_long/ingame_predictions.parquet`, models
  `boosted` and `network` (also `linear`, `pregame`); `final_pts` is the actual, `pts` the so far,
  `pred_pts` the pre-game forecast.
- 2023-24, trees and checkpoint GRU: `data/ingame_dev/ingame_predictions_dev.parquet`, same
  columns and models.
- Possession GRU, both seasons, seeds 42 and 43: `data/ingame_dev/poss_gru_pts_both_seasons.parquet`,
  columns `gru_s42__pts__mid` and `__q05` to `__q95`, same for `gru_s43`, plus `final_pts`,
  `season` (2025 and 2024) and the keys. Their full rest-of-game quantiles for all five targets
  are the arrays `data/ingame_dev/poss_gru_{main,dev}_s{42,43}_rest_q.npy` (player-game, checkpoint,
  target in the order minutes, pts, reb, ast, fg3m, 19 quantiles; rows ordered as
  `poss_gru_{main,dev}_keys.parquet`).
- Scores: `data/ingame_dev/second_season_scores.parquet` (long, model `poss_gru` is the mean of the
  two seeds' scores), `second_season_side_by_side.csv`.

**Review (2026-12-16).** Read for leaks and rerun by a second agent.

- Leaks: none found. With `--dev` every season constant is 2023 / 2024 / 2024, and the split,
  the straight-line fit, the trees, their early stopping, the ranges and the GRU's scaler and
  early stopping all take rows of seasons through 2022-23 only (fit and stop sequences of the
  checkpoint GRU are 2020-21 to 2022-23). Tried on poisoned data: a scratch copy of the
  checkpoint table with 2024-25 and later removed and the rest-of-game points, rebounds, assists
  and threes of every 2023-24 row replaced by wrong numbers gave, for `ingamemodel --dev` (277 s,
  4.3 GB) and `ingameseq --dev` (50 s, 3.6 GB), forecasts identical to the stored ones in every
  column of every model (largest difference 0.0). So no 2023-24 result reaches a fit, an
  early-stopping slice or a calibration, and both runs repeat exactly. Rest-of-game minutes was
  not poisoned (a player's usual minutes are built from it for his later games); it takes the
  same code path.
- Pre-game forecasts: `pred_pts` of every 2023-24 row equals `walkforward_ahead.parquet`, fold
  "walk", season 2024 (fitted on seasons before 2024; `walkforward` trains on `season < S`); the
  2024-25 rows are fold "validation". No line.
- The dev possession GRUs: their fit logs list seasons 2021, 2022 and 2023 only (64,349 fit and
  8,020 stop sequences), fitted on 2026-12-06 and not touched. The reads were repeated: on MPS
  equal to the stored arrays exactly, on the CPU within 0.00004.
- Rows: 192,605 rows, 27,515 player-games, 1,315 games, all season 2025; 192,423 rows, 27,489
  player-games, 1,313 games, all season 2024 (tips 2023-10-24 to 2024-06-18). Seven checkpoints
  for every player-game, no duplicate, no blank forecast, and every model is scored on the same
  rows of its season.
- Numbers: pinball, median miss and the share inside q10 to q90 of all 560 fold, model, target
  and checkpoint cells recomputed from the row files and the stored arrays with separate code:
  equal to `second_season_scores.parquet` (difference 0.0), and the 2024-25 cells equal the
  published `ingame_scores.parquet`. Every figure of the table above and the counts of cells
  within 1 point (28, 28, 32, 33) were checked against that.
- Defaults: no file in `data/tidy_long` has changed (the in-game files are dated 2026-12-02 to
  2026-12-05); without `--dev` the code path is the old one (same constants, outputs in the tidy
  folder), and a default-settings fit of the checkpoint GRU, seed 42, reproduced the stored
  2024-25 `network` columns exactly.
- Changed, text: the Limits said the kept lists were chosen "on 2024-25 only, so 2023-24 is
  closer to clean". The pruning fits trained on seasons through 2023-24, so the lists have seen
  2023-24 results too; reworded, and the tuned settings are not in this walk-forward file.
  Points and rebounds are 1.1% and 0.8% better in 2023-24 (1.0% and 0.7% were written). The
  possession GRU on threes at 42 in 2024-25 (2.5% ahead) was missing from the cells outside 2%.
  The pre-game rule's smallest gap is 0.1% to 0.6%, not 0.1% to 0.4%.
- Changed, reading of minutes at 42: the entry called the 2023-24 result "a seed that fitted
  badly, not a season effect" for both GRUs. For the possession GRU the seeds do say that: dev
  seed 42 gives a player whose night is over (8,187 of the 27,489 rows at 42 have nothing left) a
  10% point of 0.38 more minutes on average and none of them falls inside its range, where seed
  43 gives 0.02 and the trees 0.04. For the checkpoint GRU it was a guess from one seed, so two
  more seeds were fitted in each season (scratch only, nothing stored; about 35 s a fit).
  Pinball against the trees at 42, seeds 42, 43, 44: minutes +1.3%, +6.8%, -0.2% in 2024-25 and
  +7.1%, +4.4%, +4.6% in 2023-24; points +1.3%, +1.7%, -0.4% and -1.0%, +2.5%, -0.6%; threes
  -0.7%, +2.6%, -2.7% and -3.3%, -0.8%, -2.8%. So on the seed mean the checkpoint GRU's standing
  at 42 moves by +2.7 points on minutes (not +5.9), -0.6 on points (not -2.4) and -2.0 on threes
  (not -2.5), each about the size of the spread between seeds within one season (7 points on
  minutes in 2024-25). At 36 the three seeds are 1.8%, 1.8% and 1.9% ahead of the trees on
  minutes in 2024-25 and 1.6%, 0.6% and 1.2% in 2023-24.
- What stands: the order of the models in both seasons; the straight line and the pre-game rule
  behind the trees in every cell; both GRUs within about 1 point of their 2024-25 standing
  everywhere before minute 42; the minutes lead of both GRUs over the trees at 30 and 36 and
  the threes lead, in both seasons. What does not stand as written: any reading of a single
  cell at 42. One seed there is worth plus or minus 3 to 7 points against the trees, for either
  GRU, in either season.
- Not rechecked: the sentence on possjoint's dev trees (median 0.13 points apart).

### T5: the in-game models against in-play points lines (2026-12-16, step 2)

Step 4 of `docs/plan_ingame_live.md`, part b. Our forecast of a player's final points beside the
in-play points line at the same game clock, on 2023-24 and 2024-25, both from the checkpoint at
game minutes 6 to 42. Step 2 of the project objective: the line is a yardstick and never an input;
no model was fitted or changed, nothing was requested, the stored forecasts were read.
`nbaprops.inplaytidy` builds the table (`data/inplay_tidy/`, 64 to 73 s, 9 GB, no network);
`eda/ingame_vs_inplay.py` scores (31 s, 5.5 GB, outputs `data/inplay_tidy/ingame_vs_inplay_*`).
Seasons: only 2023-24 (label 2024) and 2024-25 (label 2025) are read into any score; the tidy table
also holds 2025-26 and 2026-27 games (market data), and the script drops them before an outcome is
touched and stops if one is left.

**What was checked in the tidy table first.** Row counts reproduce (1,478,683 consensus rows;
1,319 and 1,321 games in 2023-24 and 2024-25). The game clock was placed again by hand on five
games (26 snapshots): every snapshot's game second equals the last play stamped at or before it
(no difference), and the clock never runs backwards inside a game except in 1 of 68,702 steps.
`final_pts` in the table equals the score tables' `final_pts` for all 20,574 player-games of
2024-25 that appear in both. One thing found and handled in the scorer, not in the table: two
spellings of one player share an ESPN id in 7,807 of 1.47 million consensus rows (0.5%); the
scorer counts a book once per player and line. Nothing in `src/nbaprops/inplaytidy.py` needed
fixing; what its quotes mean did ("Which quotes are an in-play line", below).
The snapshot time is the API's own (a constant 4.4 minutes before the label), as the tidy report
says; the clock uses it.

**Coverage by season** (from `inplay_coverage.csv`; the season is the year it ends). Games and
player-lines are all that have any in-play points quote, live or not; "near" is a snapshot placed
at most 3 game minutes before the checkpoint, never after.

| Season | Games in snapshots | Games matched | Snapshots | Player-lines | Player-games with a line (appeared) | Books per row |
|---|---|---|---|---|---|---|
| 2022-23 (spring only) | 35 | 35 | 1,088 | 82,915 | 597 (591) | 4.60 |
| 2023-24 | 1,319 | 1,319 | 37,304 | 2,328,006 | 22,064 (21,755) | 4.21 |
| 2024-25 | 1,321 | 1,321 | 39,479 | 1,730,419 | 21,147 (20,738) | 3.18 |
| 2025-26 (not read) | 1,316 | 1,316 | 39,933 | 2,754,324 | 20,982 (20,421) | 3.38 |
| 2026-27 (not read) | 71 | 71 | 2,289 | 124,582 | 1,012 (1,009) | 4.03 |

**Which quotes are an in-play line (found in review, 2026-12-16; the first version of this entry
scored every quote).** The snapshots hold quotes that are not a live line for the whole game. A
live line can never sit at or below the points a player already has, so that is the test
(`ingame_vs_inplay_book_check.csv`: by book and stretch of the game, the share of quotes at or below
the player's points at the snapshot, points counted from the plays stamped at or before it):

- One book (Bovada) keeps a number near the pre-game line on show all game in 2024-25, with a
  fresh stamp: a player on 43 points after three quarters was still listed at 23.5, his pre-game
  line. Among its quotes stamped within 2 minutes, 2.0% are at or below points already scored in
  game minutes 12 to 24, 9.3% in 24 to 36, 26.7% in 36 to 42 and 41.1% in 42 to 48 (2024-25). The
  other books: 0.2% to 0.4% in 24 to 36 (one book 1.9%) and 0.9% to 2.0% in 36 to 42 (the same book
  7.8%). In 2023-24 Bovada looks like the others (0.8% and 2.6%). Late in a game it is often the
  only book with a quote, so the modal line was its number.
- Three books (and a fourth with few rows) quote only through the first quarter with a stamp a
  median 7.6 to 8.5 minutes old: the pre-game line left up.
- Every book leaves a line on show after it stopped pricing it. The stamp (`last_update`) is the
  book's stamp for the whole points market of the game, not for one player, so a fresh stamp does
  not prove a player's line is live.

So the in-play line scored below ("the live line") is the modal line among quotes that (1) are not
from Bovada, (2) have a stamp at most 2 minutes old at the snapshot, and (3) sit above the points
the player had at the snapshot. All three use only what was known at the snapshot; none was chosen
by a score. The ladder below gives the result with each filter added in turn, so the first
version's figures are the top row.

Share of the score rows (every player-game that has an in-game forecast; 27,515 in 2024-25 and
27,489 in 2023-24) that has a live line near the checkpoint, and the share that also has a
pre-game closing line (the rows every score below uses). Last columns: mean seconds of game clock
the snapshot sits before the checkpoint, and the share of snapshots at the checkpoint clock itself
(a quarter break).

| Season, checkpoint | Any quote near it | Live line near it | Live line and closing line | Seconds before (mean) | At the checkpoint clock |
|---|---|---|---|---|---|
| 2024-25, 6 | 19,927 | 18,074 (65.7%) | 16,493 (59.9%) | 57 | 1% |
| 12 | 19,161 | 18,471 (67.1%) | 16,841 (61.2%) | 15 | 64% |
| 18 | 18,591 | 17,778 (64.6%) | 16,345 (59.4%) | 64 | 1% |
| 24 | 18,446 | 17,943 (65.2%) | 16,441 (59.8%) | 2 | 97% |
| 30 | 17,116 | 15,920 (57.9%) | 14,851 (54.0%) | 63 | 2% |
| 36 | 16,282 | 14,401 (52.3%) | 13,550 (49.2%) | 24 | 56% |
| 42 | 13,204 | 8,951 (32.5%) | 8,587 (31.2%) | 76 | 1% |
| 2023-24, 6 | 19,857 | 19,197 (69.8%) | 15,729 (57.2%) | 62 | 1% |
| 12 | 19,465 | 18,701 (68.0%) | 15,449 (56.2%) | 19 | 61% |
| 18 | 17,702 | 16,856 (61.3%) | 14,276 (51.9%) | 66 | 1% |
| 24 | 16,975 | 16,507 (60.0%) | 14,192 (51.6%) | 5 | 95% |
| 30 | 14,492 | 13,524 (49.2%) | 12,078 (43.9%) | 65 | 2% |
| 36 | 12,766 | 10,543 (38.4%) | 9,378 (34.1%) | 40 | 43% |
| 42 | 8,006 | 4,635 (16.9%) | 4,359 (15.9%) | 79 | 1% |

A closing line exists for 17,998 of 27,515 rows in 2024-25 (65%) and 16,466 of 27,489 in 2023-24
(60%): the repo's closing line (`features.market_rows`: the line most books hang in the "close"
snapshot, a median 54 minutes before the scheduled tip; player played, both prices, a push is
dropped) is also only posted for part of the rotation.

**Who is missing.** The comparison is on players with a live line, and says so everywhere. Lines go
to the rotation: by the ahead model's predicted minutes, at checkpoint 12 in 2024-25 a live line
near it exists for 7% of players under 15 predicted minutes, 62% of 15 to 24, 93% of 24 to 30 and
99% of 30 or more; at checkpoint 36, 3%, 38%, 74% and 89%. In 2023-24 it is 8%, 69%, 93%, 97% at 12
and 2%, 24%, 47%, 76% at 36. Players with a live line at 12 average 27.9 final minutes and 13.6
predicted points; players without 12.7 and 4.9 (2024-25). Books also stop quoting a player who has
sat down or fouled out, and the table cannot tell a suspended market from "no book posting" (empty
snapshots are not saved). At 42 only 33% (2024-25) and 17% (2023-24) of rows have a live line.

**Expected** (written 2026-12-16 in the plan, before any scored run): the in-play line beats our
in-game models on points by 1% to 3% at every checkpoint, with the smallest gap early; both beat
the pre-game closing line from minute 12 on; after a hot start the line and our median move by
similar amounts. Costs expected: no fit, under 2 minutes, under 4 GB. Before the corrected run
(review): the line's miss at 42 falls well below the first version's 2.86 and the trees' lead from
30 on shrinks to single figures; about 1 minute and 5 GB.

**What is compared.** Final points of a player-game, on rows with a live line near the checkpoint
(the snapshot closest to the checkpoint clock, at most 3 game minutes before it, never after) and a
closing line. Mean miss = average of |final - x|, x being:

- the in-play line: the modal line among the live quotes at the snapshot (most books; ties to
  the line whose books' mean chance is nearest 50%);
- the pre-game closing line (`features.market_rows`, as the repo's other closing-line scores);
- the checkpoint trees' median (`boosted__pts__q50`; their mean is not used here), the straight
  line's median, the checkpoint GRU's median (seed 42, the stored one), and the possession GRU's
  median for seeds 42 and 43 (2023-24: the dev fits; seed 42's dev fit is the one whose minutes at
  42 are broken, T4 Review; its points look ordinary).

A line is close to a median of the final total, not a mean, so our median is compared with it.
Gaps are the model's mean miss against the in-play line's, in percent (negative is better than the
line), with a 95% interval from 2,000 resamplings of whole games (seed 42). The rows are the same
for every model in a cell. No line is an input to any model.

**Observed: what the definition of the line does** (`ingame_vs_inplay_ladder.csv`). The trees'
gap to the in-play line, percent, each row on its own player-games:

| 2024-25, line made from | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
|---|---|---|---|---|---|---|---|
| Every quote (the first version) | -2.6 | -0.4 | -2.7 | -2.4 | -9.2 | -16.2 | -44.8 |
| Without Bovada | -2.3 | -0.2 | -2.2 | -1.1 | -6.6 | -10.1 | -31.3 |
| and stamp at most 2 minutes old | +0.3 | +0.2 | -2.0 | -0.9 | -6.0 | -7.7 | -23.4 |
| and line above points scored (the live line) | +0.3 | +0.2 | -1.9 | -1.0 | -5.7 | -7.1 | -22.0 |
| The line's mean miss, every quote | 4.90 | 4.44 | 4.18 | 3.66 | 3.35 | 2.93 | 2.86 |
| The line's mean miss, live line | 4.80 | 4.44 | 4.16 | 3.62 | 3.26 | 2.71 | 2.25 |

| 2023-24, line made from | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
|---|---|---|---|---|---|---|---|
| Every quote (the first version) | -0.8 | -0.1 | -1.5 | -1.1 | -7.0 | -10.2 | -27.4 |
| Without Bovada | -1.1 | -0.1 | -1.4 | -0.7 | -6.7 | -9.9 | -26.8 |
| and stamp at most 2 minutes old | +0.6 | +0.2 | -1.1 | -0.4 | -6.1 | -5.5 | -15.4 |
| and line above points scored (the live line) | +0.6 | +0.2 | -1.1 | -0.5 | -6.0 | -5.3 | -14.9 |

About half of the first version's late lead was quotes that were not a live line.

**Observed: the live line.** Mean miss of final points, points; gap to the in-play line in percent
(95% interval for the trees). 2024-25:

| Checkpoint | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
|---|---|---|---|---|---|---|---|
| Rows | 16,493 | 16,841 | 16,345 | 16,441 | 14,851 | 13,550 | 8,587 |
| In-play line (live) | 4.80 | 4.44 | 4.16 | 3.62 | 3.26 | 2.71 | 2.25 |
| Pre-game closing line | 5.06 | 5.04 | 5.06 | 5.06 | 5.10 | 5.11 | 5.20 |
| Trees (median) | 4.82 | 4.44 | 4.08 | 3.59 | 3.07 | 2.52 | 1.76 |
| Straight line (median) | 4.96 | 4.57 | 4.25 | 3.68 | 3.24 | 2.67 | 1.95 |
| Checkpoint GRU | 4.84 | 4.45 | 4.08 | 3.59 | 3.07 | 2.51 | 1.77 |
| Possession GRU seed 42 | 4.82 | 4.46 | 4.09 | 3.61 | 3.08 | 2.52 | 1.76 |
| Possession GRU seed 43 | 4.83 | 4.45 | 4.09 | 3.59 | 3.08 | 2.52 | 1.77 |
| Gap, closing line | +5.2 | +13.7 | +21.5 | +39.7 | +56.6 | +88.4 | +131.1 |
| Gap, trees | +0.3 | +0.2 | -1.9 | -1.0 | -5.7 | -7.1 | -22.0 |
| Interval, trees | -0.2 to +0.9 | -0.4 to +0.7 | -2.5 to -1.3 | -1.5 to -0.4 | -6.5 to -4.9 | -8.1 to -6.1 | -23.4 to -20.3 |
| Gap, straight line | +3.2 | +3.1 | +2.1 | +1.4 | -0.5 | -1.7 | -13.5 |
| Gap, checkpoint GRU | +0.8 | +0.3 | -1.9 | -1.0 | -5.9 | -7.3 | -21.6 |
| Gap, possession GRU (seed 42 / 43) | +0.3 / +0.5 | +0.5 / +0.4 | -1.7 / -1.7 | -0.4 / -1.0 | -5.4 / -5.6 | -7.1 / -7.1 | -22.0 / -21.4 |

2023-24 (fitted on earlier seasons; the dev fits of T4):

| Checkpoint | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
|---|---|---|---|---|---|---|---|
| Rows | 15,729 | 15,449 | 14,276 | 14,192 | 12,078 | 9,378 | 4,359 |
| In-play line (live) | 4.75 | 4.42 | 4.17 | 3.65 | 3.32 | 2.83 | 2.49 |
| Pre-game closing line | 5.00 | 5.00 | 5.07 | 5.10 | 5.17 | 5.23 | 5.56 |
| Trees (median) | 4.78 | 4.43 | 4.12 | 3.64 | 3.12 | 2.68 | 2.12 |
| Straight line (median) | 4.93 | 4.56 | 4.30 | 3.74 | 3.30 | 2.85 | 2.35 |
| Checkpoint GRU | 4.77 | 4.43 | 4.13 | 3.66 | 3.13 | 2.69 | 2.15 |
| Possession GRU seed 42 | 4.79 | 4.43 | 4.13 | 3.65 | 3.12 | 2.68 | 2.13 |
| Possession GRU seed 43 | 4.80 | 4.46 | 4.15 | 3.65 | 3.12 | 2.68 | 2.13 |
| Gap, closing line | +5.1 | +13.1 | +21.5 | +39.5 | +55.8 | +84.6 | +123.0 |
| Gap, trees | +0.6 | +0.2 | -1.1 | -0.5 | -6.0 | -5.3 | -14.9 |
| Interval, trees | 0.0 to +1.2 | -0.4 to +0.7 | -1.8 to -0.5 | -1.0 to +0.1 | -6.9 to -5.2 | -6.4 to -4.3 | -16.4 to -13.3 |
| Gap, straight line | +3.7 | +3.1 | +3.0 | +2.4 | -0.5 | +0.7 | -5.9 |
| Gap, checkpoint GRU | +0.4 | +0.2 | -0.9 | +0.1 | -5.6 | -4.9 | -13.8 |
| Gap, possession GRU (seed 42 / 43) | +0.8 / +1.0 | +0.2 / +1.0 | -1.1 / -0.5 | -0.2 / -0.2 | -6.0 / -6.0 | -5.5 / -5.3 | -14.5 / -14.7 |

Against the closing line on the same rows the trees are 4.7% better at 6, 11.9% at 12, 29.1% at 24,
50.7% at 36 and 66.2% at 42, and the live line 5.0%, 12.0%, 28.4%, 46.9% and 56.7% (2024-25;
2023-24 within 2 points of these except the trees at 42, 61.8%).

**The snapshot is not at the checkpoint, and that decides the mid-quarter columns**
(`ingame_vs_inplay_bracket.csv`, `_timing.csv`). The line used is from a snapshot at or before the
checkpoint: a mean 57 to 79 seconds of game clock before it at 6, 18, 30 and 42, and mostly at the
quarter break itself at 12, 24 and 36. Our forecast knows the plays up to the checkpoint, so the
headline favours us wherever the snapshot is early (the first version said the opposite). Two
checks. (1) Rows whose snapshot is within 6 seconds of the checkpoint, trees against the live line:
12, +0.8% (+0.2 to +1.4; 11,631 rows); 24, -0.8% (-1.3 to -0.3; 16,108); 36, -5.1% (-6.4 to -3.9;
8,198) in 2024-25, and +0.2% (-0.4 to +0.9), -0.4% (-1.0 to +0.2) and -3.2% (-4.4 to -1.9) in
2023-24. (2) A bracket: on the player-games that also have a live line in the first snapshot at or
after the checkpoint (at most 3 game minutes after; that line has seen more than our forecast, so
it is the other bound, never a headline), the trees against the line before and the line after:

| Checkpoint | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
|---|---|---|---|---|---|---|---|
| 2024-25 rows | 15,351 | 16,470 | 15,467 | 16,134 | 13,645 | 11,354 | 5,315 |
| Seconds before / after (mean) | 58 / 79 | 13 / 18 | 64 / 71 | 0 / 0 | 62 / 68 | 13 / 20 | 68 / 65 |
| Trees against the line before | +0.3 | +0.2 | -1.9 | -0.8 | -5.3 | -5.4 | -17.9 |
| Trees against the line after | +2.7 | +0.9 | +1.8 | -0.3 | +0.3 | -3.5 | -5.1 |
| 2023-24 rows | 14,230 | 14,612 | 12,683 | 13,787 | 10,088 | 6,286 | 1,941 |
| Trees against the line before | +0.7 | +0.3 | -1.0 | -0.4 | -5.4 | -3.0 | -11.8 |
| Trees against the line after | +3.0 | +0.9 | +2.0 | -0.2 | +1.4 | -0.9 | +4.3 |

(Intervals are about 0.6 points either side through 30, 1.1 at 36 and 2 to 2.5 at 42.) A
same-moment comparison lies between the two rows. So: through minute 30 the live line and the
trees are level (the trees' 5% to 6% at 30 in the headline is the minute the line is behind; with
the line a minute ahead it is gone). At 36 the trees are 1% to 5% ahead on either bound. At 42 the
two bounds are on opposite sides in 2023-24 and both on the trees' side in 2024-25 (-17.9 and
-5.1), on few rows.

**Where the late lead sits: games already decided** (`ingame_vs_inplay_margin.csv`; the margin at
the checkpoint is known then). Trees against the live line by the score margin at the checkpoint,
2024-25: at 36, -4.8% at 0 to 10 points, -6.0% at 11 to 20 and -21.1% at 21 or more (1,663 rows, on
which 51% of players score no more points and the final beats the line in 34%); at 42, -14.9%,
-26.7% and -59.7% (775 rows; 78% score no more; over in 24%). 2023-24: -3.6%, -5.7%, -19.7% at 36.
In a blowout the listed line still prices a player as if he will play the rest, and our trees
(which see who is on the floor and the margin) do not. Whether such a line could have been bet is
not in the data: the stamp is the market's, not the player's.

**The line as a quantile** (`ingame_vs_inplay_pinball.csv`; added by the first version after its
first result). With the books' vig-removed chance p of an over at the modal line, the line is the
(1 - p) quantile of the final result; our 19 stored quantiles are read at the same level and both
are scored with pinball loss. Trees against the live line: +0.4, +0.3, -1.8, -0.8, -5.4, -6.7 and
-21.8 at 6 to 42 in 2024-25, and +0.7, +0.3, -0.9, -0.3, -5.7, -5.2, -14.5 in 2023-24: the same as
the mean-miss gaps. The books' over chance at the modal line averages 0.49 to 0.50 at every
checkpoint, and the final went over the live line in 48.9%, 48.3%, 48.8%, 48.7%, 46.9%, 43.6% and
40.9% of rows in 2024-25 (2023-24: 48.0%, 47.7%, 48.9%, 48.7%, 47.8%, 46.8%, 46.9%): late in
2024-25 the listed line is above where half of finals land (the blowout rows above).

**Hot and cold starts at minute 12** (`ingame_vs_inplay_hotcold.csv`). Excess = points at minute 12
minus the pre-game closing line times 12/48 (a fixed quarter of the line; it tilts toward stars).
Both seasons pooled, among player-games with a live line at 12 and a closing line: hot = excess of
4.125 points or more (the top tenth; 1,850 players in 2024-25 and 1,687 in 2023-24, their real
range 4.12 to 18.88 and 4.12 to 21.88), cold = -3.125 or less (the bottom tenth; 1,711 and 1,666,
range -7.62 to -3.12 and -8.38 to -3.12), middle between. Averages for 2024-25 (the move of our
median is from the ahead model's pre-game number, the move of the line from the closing line; the
final result is the mean of final minus the closing line). In the "all" row the line is at the
closing line (+0.04) and the trees' median sits 0.59 under the ahead model's number (a median is
under a mean for points).

| Group, checkpoint | n | closing line | line | move of line | our median | move of our median | final minus closing line |
|---|---|---|---|---|---|---|---|
| Hot, 12 | 1,850 | 15.90 | 21.53 | +5.63 | 21.51 | +5.53 | +6.41 |
| Hot, 24 | 1,823 | 15.99 | 21.89 | +5.90 | 21.68 | +5.63 | +6.45 |
| Hot, 36 | 1,624 | 16.36 | 22.84 | +6.48 | 22.37 | +5.99 | +6.57 |
| Cold, 12 | 1,711 | 18.84 | 14.71 | -4.13 | 13.56 | -4.99 | -4.28 |
| Cold, 24 | 1,693 | 18.88 | 14.38 | -4.50 | 13.83 | -4.76 | -4.24 |
| Cold, 36 | 1,515 | 19.07 | 14.92 | -4.15 | 14.24 | -4.51 | -3.84 |
| Middle, 12 | 13,280 | 13.04 | 12.85 | -0.20 | 12.42 | -0.88 | +0.07 |
| All, 12 | 16,841 | 13.95 | 13.99 | +0.04 | 13.53 | -0.59 | +0.32 |

2023-24 is the same shape (hot at 12: line +5.60, median +5.55, final +6.06; cold: -4.21, -5.01,
-4.29). After a hot start the line and our median move by about the same amount at 12 (5.6 against
5.5) and the line a little more by 36 (6.5 against 6.0); both stop short of the mean final result's
move (6.4 to 6.6; the line is a median and the final a mean, which is part of it). After a cold
start the line moves -4.13, -4.50 and -4.15 against a final result of -4.28, -4.24 and -3.84. Our
median moves -4.99, -4.76 and -4.51 from the ahead model's number; taking out the 0.59, 0.42 and
0.06 that it sits under that number on everyone, -4.40, -4.34 and -4.45, which is 0.1 to 0.6 points
further than the final result. So neither moves clearly too little; if either overshoots it is our
median after a cold start. The 24 and 36 rows are the players of the group who still have a live
line then, and the groups are chosen by the first 12 minutes, so some regression to the mean is in
the final result for both.

**Against expectation.** The expectation (the line 1% to 3% ahead at every checkpoint) is not what
the data show, and neither is the first version's reading (the line far behind from 30 on). With
the line made from live quotes: at 6 and 12 the line and our models are level (trees +0.2% to +0.6%,
intervals reach zero in three of four cells); at 18 and 24 the trees are 0.5% to 1.9% ahead with a
line that is a minute old at 18, and the line a minute newer is 2% ahead; at 30 the same, 6% ahead
of the older line and level with the newer one. At 36 the trees are ahead on either bound (1% to
5%), and at 42 by 15% to 22% against the line before and -5% to +4% against the line after. The
late lead sits mostly in games decided by 21 or more. The straight line is 1% to 4% behind the
live line through 24 and level with it at 30 and 36. The GRUs sit within about 1 point of the
trees everywhere. Both beat the closing line from minute 6. Hot starts: as expected.

**Timing and what the line sees that we do not.** Our rows are after-the-game rebuilds of who was on
the floor; the book's price was live. T2 and T3 measure what a live feed would cost the same
models: 0.3% or less on mean miss through minute 30 for late substitutions and 0.5% to 1.4% for the
feed being about 25 seconds behind through minute 30, then 4% to 11% at 42 for the trees. Those
costs are as large as the trees' lead through 24 and as large as the same-moment lead at 36 (1% to
5%). So a live version of these models would probably be level with the live line through minute
30 and at best slightly ahead at 36, on players who have a line, with what remains sitting in
blowouts where the listed line may not be bettable. The books also know things we do not: fouls, a
player in the locker room, a coach's decision. Nothing here measures that.

**Limits.** Players with a live line only (33% to 67% of rows in 2024-25 by checkpoint and 17% to
70% in 2023-24; with a closing line too, 31% to 61% and 16% to 57%); the rotation, so the rows are
the easy ones for both sides. The three filters are a rule, not knowledge of what was bettable: a
player's line can be on show with a fresh market stamp after the book stopped pricing it, and 6.1%
(2024-25) and 5.2% (2023-24) of live lines at 42 are still below the player's points at the
checkpoint (1.1% and 1.6% at 36), mostly points scored in the minute between snapshot and
checkpoint. Bovada is dropped in both seasons though its quotes look ordinary in 2023-24 (dropping
it moves that season's figures by 0.6 points or less). One other book has 7.8% of fresh quotes
below points scored in minutes 36 to 42 of 2024-25; the third filter removes those quotes, not the
book. The modal line is often one or two books late in the game. The closing line is the "close"
snapshot about 54 minutes before the scheduled tip; it drops a push and anyone who did not play.
Both seasons' kept lists were chosen with 2024-25 results (T4 Limits): 2023-24 is not clean
either. The hot and cold groups use a fixed 12/48 share of the closing line, not a role-aware
expectation. Seed 42's dev possession GRU minutes at 42 are broken; points only are used here.
Nothing about prices or returns was computed: the in-play line is a yardstick, not an edge to
trade.

**Review (2026-12-16).** Checked: the game clock of 30 snapshots in five games placed again from the
raw files and the stored plays (all equal; teams and dates of the Odds API event and the ESPN game
agree); name matches sampled by method (one wrong player in the two seasons: 54 quote rows of one
book in one 2023-24 game, a pre-game line for a player who sat out, given to a teammate with a
similar name in the first 8 minutes; left as it is, `tidy.match_players` is shared); only seasons 2023-24 and 2024-25
are in any score (read-time filters and the row file hold labels 2024 and 2025 only); the first
version's headline mean misses recomputed from its row file (all reproduced); no line is a model
input (stored forecasts only); nothing under `data/tidy_long` was written; the script run twice
gives identical files; the corrected headline recomputed from the row file with a separate script.
Changed: the in-play line. The first version took the modal line among every quote, and 16.1%
(2024-25) and 11.3% (2023-24) of those lines at 42 were below the points the player already had
(4.7% and 3.7% at 36): pre-game numbers left on show, mostly one book's. The line is now made from
live quotes (above); the trees' lead moved from -9.2%, -16.2% and -44.8% at 30, 36 and 42 to -5.7%,
-7.1% and -22.0% (2024-25) and from -7.0%, -10.2% and -27.4% to -6.0%, -5.3% and -14.9% (2023-24),
and at 6 from -2.6% and -0.8% to +0.3% and +0.6%. The freshness table is gone: it read the market
stamp as a player's, and the book that restamps is the one that is not live. Added: the book check,
the ladder, the bracket with the line just after the checkpoint, and the split by margin. Corrected
in the text: an early snapshot favours us, not the line. What stands: the tidy table and its clock;
the closing-line comparison; the hot and cold reading. What does not: "the line is far behind from
30 on". The supported reading is level through 30, the trees slightly ahead at 36 and mostly in
blowouts, 42 unsettled.

### T2c: the checkpoint trees refitted on rows between checkpoints (2026-12-16)

Step 2c of `docs/plan_ingame_live.md`, trees only (`eda/ingame_live_refit.py`, sibling of
`eda/ingame_live_inputs.py`; no module under `src/` changed, no stored file overwritten). The question:
T2 found the published trees lose 0.5% to 1.4% on mean miss through minute 30 and 4% to 11% at 42
when the reader believes the clock is where its newest play is (about 25 seconds early), and part of
that could be that the trees were fitted on seven exact clocks only. Does a refit on rows cut between
the checkpoints get it back? Scored on 2024-25 (27,515 player-games per checkpoint), nothing sees a
line, no row of 2025-26 or later is read. 2024-25 is the season the ahead model's kept lists were
chosen on.

**What was fitted.** Training rows: the training games of the published trees (seasons 2020-21 to
2023-24 with a pre-game forecast, the same fit / stop / calibration split by game), the 756,945 stored
rows of the seven checkpoints plus 1,513,814 "stale" rows: for each game the simulated feed of T2 was
drawn twice (seeds 1000 and 1001; the scoring feed is seed 42) and at every one of the seven
checkpoints a row was cut exactly as the scoring cuts it (the real moment the clock passes the
checkpoint, only the plays that have reached the feed, the believed clock as the checkpoint value; the
believed clock is 0 to 86 seconds early in all but ten games with play stamps out of order (see the Review), 15 to 25 seconds on average, more at the mid-quarter
checkpoints than at quarter ends). The target of a stale row is the final total minus what the reader
counts. Features and tree settings as published (`ingamemodel.fit_trees`, poisson boosted trees,
checkpoint a continuous input, trees counted on the early-stopping games, same cap of 1,500). Trees
chosen, minutes / points / rebounds / assists / threes: 1,489 / 1,059 / 1,296 / 1,206 / 1,091
(published 1,482 / 1,099 / 1,297 / 981 / 609). Ranges are fitted on the calibration games two ways: A
from stored rows (used on stored rows) and B from the stale rows of those games (used on stale rows).
Draws per game and the choice of "rows drawn from the fitted feed" over a fixed set of earlier clocks
(15, 30, 45, 60 seconds) are mine: the feed draw gives the clocks the reader will really have, and
the same late-substitution gaps. Two draws, not more, to keep the fit under 10 GB. Cost: row build
659 s for the training rows plus 48 s for the floor rows, on 6 workers (peak memory not measured for the full build; a 20-games-a-season trial peaked at 3.4 GB), fit 429 s and 8.3 GB peak, score
28 s and 1.3 GB. Models are in `data/ingame_live/trees_refit_k2.pkl`, rows in
`refit_train_rows_k2.parquet` and `floor_rows_s42.parquet`, scores in `refit_scores_s42_k2.csv`.

**The floor.** A reader 25 seconds behind does not know what happened in those seconds. The floor
rows are the stale rows' believed clock with every play up to it in the feed and the true lineups
(what a reader who is exactly at that earlier clock, and has nothing missing, would have). The
published trees on these rows lose whatever no input can recover: the forecast is made from an
earlier moment.

**Expected** (written before the fit, in the script): the refit gets back about half of the stale
loss at 42 (minutes 1.415 to about 1.35 against stored 1.280, points 1.401 to about 1.37 against
1.338), under a quarter of it elsewhere, and costs under 0.3% on the stored rows.

**Observed.** Mean miss of the final total, percent worse than the published trees on the stored
rows (published trees on stale rows reproduce T2 exactly):

| Checkpoint | target | published, stale | refit, stored | refit, stale | published, floor |
|---|---|---|---|---|---|
| 6 | minutes | 0.70 | 0.07 | 0.73 | 0.61 |
| 6 | points | 0.49 | 0.03 | 0.46 | 0.45 |
| 18 | minutes | 2.20 | -0.16 | 1.80 | 2.00 |
| 18 | points | 0.84 | 0.00 | 0.93 | 0.81 |
| 30 | minutes | 0.79 | 0.08 | 0.89 | 0.73 |
| 30 | points | 1.07 | -0.02 | 1.11 | 1.00 |
| 42 | minutes | 10.60 | 0.79 | 11.43 | 9.86 |
| 42 | points | 4.65 | 0.54 | 5.48 | 4.31 |

- The refit gets nothing back. At 42 it is worse on stale rows than the published trees: minutes
  1.426 against 1.415, points 1.412 against 1.401, and rebounds, assists and threes 0.4% to 0.7%
  worse than the published stale loss (points 5.48% against 4.65%, rebounds 5.50% against 4.51%,
  assists 5.08% against 4.43%, threes 5.19% against 4.57%: 0.6 to 1.0 points of a percent more).
  Through minute 30 it is level with the published trees on points, rebounds, assists and threes
  (within 0.25 points of a percent in every cell); the one gain is minutes at 18
  (3.554 stored, stale 3.632 published, 3.618 refit: 2.20% to 1.80%, which is 0.4 points of a percent
  and 18% of the loss), and minutes at 6 and 30 are 0.0 to 0.1 points of a percent worse.
- It costs something where the published trees are at home, at the end. On the stored rows the refit
  is within 0.16% of published on every target and checkpoint through 36 (most cells within 0.1%; the one exception is threes at 36, 0.54% better),
  but at 42 it is 0.79% worse on minutes, 0.54% on points, 0.68% on rebounds, 0.55% on assists and
  has no change on threes (-0.12%). So the stored-rows cost is over the 0.3% I expected, at 42 only.
  On the floor rows (an earlier clock, nothing missing) the refit is also behind the published trees
  (minutes at 42 10.72% against 9.86%).
- The floor explains almost all of the stale loss. The published trees on rows at the earlier clock
  with nothing missing lose 9.86% of mean miss on minutes at 42 against 10.60% on stale rows (93%
  of it), 4.31% against 4.65% on points (93%), 4.15% to 4.42% against 4.43% to 4.57% on the other
  three; at 18 and 30 on minutes 2.00% of 2.20% and 0.73% of 0.79%, and on points 0.81% of 0.84% and
  1.00% of 1.07%. What is left for the missing plays and substitutions is 0.15 to 0.75 points of a
  percent of mean miss at 42 (0.74 on minutes). So most of the stale loss is a forecast made 25 seconds early about a game that
  is 6 minutes from the end, not a model working off its fitted clocks.
- Ranges: the minutes range at 42 on stale rows was too narrow for the published trees (73.3% inside
  10-90 against 80.4% on stored). With ranges fitted on stale calibration rows (B) it is 79.8% for the
  refit, and 80.2% for the published trees with their own B ranges (a side check in a scratch script,
  same recipe on the published models): so the fix for the range is the re-fitted range, not the
  refit. Pinball for minutes at 42 on stale rows: published 0.511 (12.8% worse than stored 0.453),
  refit with stored ranges 0.510, refit with stale ranges 0.506 (11.8%), published trees with stale
  ranges 0.507. The other ranges are within 1 point of 80% everywhere, both versions.

**Against expectation.** Wrong on the main point: I expected the refit to get back about half of the
stale loss at 42, and it gets back none; the loss belongs to the earlier clock, not to the trees
being asked to work between their clocks. The cost on stored rows was meant to be under 0.3% and is
that through minute 36 but 0.5% to 0.8% at 42. A guess for the 42 cost, not tested: the last six
minutes depend on the exact clock more than any other part, and rows spread over many clocks near the
end make the trees fit that dependence more roughly at the one clock where they were already exact.

**What it means for the possession GRU (one sentence).** T3 found the GRU's stale loss close to the
trees' (seed mean 11.1% on minutes at 42 against 12.8% on the trees), and since the trees' floor
shows that almost all of that is the earlier clock, a refit of the GRU on rows between checkpoints is
not worth running before something other than the clock is shown to be lost; not run.

**Limits.** Trees only, one feed seed (42) for scoring and two for training (the training draws could
differ from the real feed in ways T2's limits describe: independent delays by play, nine nights, one
source, a simulated feed slightly harsher than the real one). The floor shows the loss that a reader
at the earlier clock has, not that a smarter reader with the same feed cannot do better (for example
by projecting the clock forward from the feed's lag, which this does not try). One refit with the
published settings, no tuning of the number of trees or the weight of stale rows. The scores are on
2024-25, the season the kept lists were chosen on. A test, `tests/test_ingame_live_refit.py`, covers
the construction of a training row only.

**Review (2026-12-16).** Read for leaks and rerun by a second agent; the conclusion stands, with one
correction to the training rows and two cautions on how the cells are read.

- Checked, no leak found. The refit reads seasons 2020-21 to 2023-24 only (no 2024-25 game among the
  training rows; fit 1,821,359 rows = 607,145 stored + 1,214,214 stale, stop 226,422, as the split by
  game gives), with the published trees' own settings (every parameter of the two sets of models
  compared and equal). Every tree input that changes during a game (counts, last stretch, fouls,
  margin, minutes, on-floor flag, the clock) is replaced by the reader's value in a stale row; what is
  left from the stored row is the starter flag and the pre-game forecast, both known at tip. No line.
  The 2024-25 rows are the same 27,515 player-games at each checkpoint for stored, stale and floor;
  the stale and floor rows have the same keys and the same believed clock, and a floor row never has
  less than its stale row.
- Reran. The mean miss of all six versions recomputed from the stored models and rows with a separate
  script equals the score file to 1e-15; the published trees' stale and stored figures equal T2's file
  exactly; `--score` rerun into a scratch folder gave a byte-identical file (27 s, 1.2 GB); a 16-game
  training build and a 6-game floor build gave rows identical to the stored ones. Nothing under
  `data/tidy_long` and no earlier file under `data/ingame_live` was modified; `nbaprops.ingamemodel`'s
  defaults are as committed (its uncommitted `--dev` option, from step 3, is not used here).
- Corrected: the training rows were not all "0 to 70 seconds early". 99.9% are 0 to 66 seconds early
  (mean 15 at quarter ends, 25 mid-quarter, the largest 86), but ten training games have play stamps
  out of order and gave 1,062 of the 1,515,144 rows a believed clock after the checkpoint (926 rows,
  up to 42 minutes after) or 6 minutes before it (136 rows). The 2024-25 scoring rows have none. The
  text above is corrected, and the fit was run again without those rows (`--usual-clocks`, new files
  `trees_refit_k2_usual.pkl` and `refit_scores_s42_k2_usual.csv`; expected before the run: every cell
  within 0.15 points of a percent of the first refit and the loss at 42 unchanged; 443 s, 8.6 GB).
  Observed: trees 1,481 / 925 / 1,053 / 1,246 / 616. At 42 on stale rows, percent worse than the
  published trees on stored rows, first refit and this one: minutes 11.43 and 11.28, points 5.48 and
  5.44, rebounds 5.50 and 5.39, assists 5.08 and 5.34, threes 5.19 and 5.51 (published trees 10.60,
  4.65, 4.51, 4.43, 4.57). On stored rows at 42: minutes 0.79 and 0.60, points 0.54 and 0.53, rebounds
  0.68 and 0.59, assists 0.55 and 0.57, threes -0.12 and +0.21. Minutes at 18 on stale rows: 1.80 and
  1.78 (published 2.20). So the verdict does not move. The expectation was wrong on size: the two
  refits differ by up to 0.44 points of a percent in a cell (threes on stored rows at 36: -0.54 and
  -0.11) although only 0.07% of the rows changed, because the number of trees is chosen on a flat
  curve. The table above is the first refit's.
- Caution 1, what a cell can carry. A difference between refit and published under about 0.4 points
  of a percent in one cell is inside what a second fit changes: "threes at 36, 0.54% better" and "no
  change on threes at 42" should not be read as findings. What repeats in both refits and is outside
  the game-by-game spread (paired difference in mean miss, refit minus published, 95% interval from
  resampling games, first refit): at 42 the refit is worse on stale rows on every target (minutes
  +0.0105, +0.0069 to +0.0141; points +0.0111, +0.0094 to +0.0128) and on stored rows on minutes,
  points, rebounds and assists (minutes +0.0101, +0.0079 to +0.0124); minutes at 18 is better on stale
  rows (-0.0142, -0.0192 to -0.0089), part of which is there on stored rows too (-0.0058).
- Caution 2, it is not a 2024-25 effect. On the 503 calibration games of the training seasons (no
  tree of either model was fitted on them; 74,326 stored and 148,652 stale rows, mean miss of the rest
  of the game) the first refit is again behind the published trees at 42: on stored rows 0.87% on
  minutes, 0.71% points, 0.75% rebounds, 0.54% assists, 0.15% threes; on stale rows 0.19%, 1.04%,
  0.84%, 0.65%, 0.75%; and within 0.32% in every cell before 42 (minutes at 18 on stale rows 0.26%
  better). The published trees' stale loss there is about the same as in 2024-25 (minutes at 42 11.1%,
  points 4.1%). Why the refit is behind at 42 on every kind of row is still a guess; the same shortfall
  on stored, stale and floor rows (about 0.010 minutes each; points 0.007, 0.011 and 0.011) says it is something the
  refit does to the last checkpoint as a whole, not to rows off the fitted clocks.
- Reproduced: the range side check (published trees with ranges fitted on their own stale calibration
  rows: 80.2% inside 10-90 and pinball 0.507 on minutes at 42; the refit 79.8% and 0.506).
- Not measured before, measured now: the 16-game training build peaked at 3.4 GB. The test file has a
  second test, for the `--usual-clocks` filter.
- Stands: a refit on rows between the checkpoints gets back none of the stale loss at 42 and costs
  0.5% to 0.8% there on stored rows; the floor (the published trees at the earlier clock with nothing
  missing) carries 93% of the stale loss at 42 on minutes and points; the range is fixed by refitting
  the range. Open: one scoring feed seed; no control fit that would say why 42 gets worse (for example
  stale rows at the mid-quarter checkpoints only, or a higher cap on trees: minutes stops at 1,481 to
  1,489 of 1,500 in every fit, published included).

### T6: the shadow run built and replayed on the laptop (2026-12-21)

Step 6 of `docs/plan_ingame_live.md`, build steps 1 to 3: a row builder for one live snapshot
(`nbaprops.ingamelive`), a forecast pass (`nbaprops.ingameforecast`) and the job that stores the
forecasts (`nbaprops.ingameshadow`). Built by a workflow of six agents in sequence (an implementer
and a reviewer per step), on the laptop only. Nothing is installed on the Mini, no request was made,
and **no forecast on a 2026-27 game was compared with an outcome**: the 37 captured games were used
to compare inputs with inputs, to time the pass and to describe the forecasts. Every score in this
entry is on 2024-25 (27,515 player-games, the season the ahead model's kept lists were chosen on).
Nothing sees a line. The models are used as fitted (seasons through 2023-24).

**What was settled before the build** (the plan's five questions, answered from the code; Steve agreed
and added the step trees as a third stored forecast).

1. Trees at any clock: the published trees take the feed's own clock as their `checkpoint` input,
   with the range table of the nearest checkpoint (a tie goes to the earlier one). The
   between-checkpoint refit (T2c, with its ranges fitted on stale rows) is stored beside them, and
   so are the step trees (`nbaprops.posstrees`, fitted at every possession).
2. After minute 42: forecasts are stored and flagged (`past_scored`). The trees' share of the game
   left is clipped at 0 in overtime and they use the 42 table.
3. Who is in the game: every player dressed in the snapshot's own box score. A row is `appeared`,
   `listed` (dressed, not yet played) or `no_pregame` (no row in the daily forecast; his counts are
   stored, no forecast is made).
4. Scoring 2026-27 games: Steve's call, not given yet.
5. As fitted, not refitted through 2024-25.

**Seven forecasts per player and read:** `trees`, `trees_refit`, `steptrees`, `gru_s42`, `gru_s43`,
`gru_s44` and `gru_mean` (the sorted mean of the three seeds' rest-of-game quantiles). The pre-game
inputs are the `<stat>_mean` columns of the most recent daily forecast run before the game's tip
(the walk-forward quantity, before the absence shift).

**Expected** (the plan, 2026-12-19, and the workflow's proposal, before any run; gates nothing).
Stat so far equal to the box score at the same feed clock in 99% or more of player rows; rows at
quarter breaks identical to rows from the finished game; all ten on the floor right in about 81% of
reads. A pass for 10 or more games: under 15 s and under 2 GB with every model. On 2024-25 between
the checkpoints: the published trees within 1% of the step trees on points, 1% to 3% behind on
minutes, and 5% or more behind at minute 45. The saved step trees equal to the stored step-trees
columns to rounding.

**Observed: the row builder** (`eda/ingame_live_rows.py`, 37 captured games, inputs only).

- Deterministic, and no leak found. A test on real data (6 games at 7 clocks, 42 reads) rebuilt
  every read with the later plays removed, the plays shuffled and every box-score number replaced
  by random numbers: tree features, GRU steps, so-far counts, on-floor flags and row kinds were
  identical in all 42.
- So-far counts against the snapshot's own box score: all four equal in 98.93% of player rows over
  all 3,762 live snapshots (96,895 rows; 99.17% on the 706 reads picked nearest the clock marks).
  Where they differ the box is ahead of the plays (points 0.43% of rows, rebounds 0.44%, assists
  0.20%, threes 0.10%). So just under the 99% expected.
- Quarter-break rows are **not** identical to the finished game's: 85% to 96% of rows, because ESPN
  edits plays after the fact. Minutes and on-floor flags are 100% equal there. Over the 706 picked
  reads against the finished game cut at the same clock: all four counts equal 94.88%, minutes
  within 0.05 in 99.48%, on-floor flag equal 99.74%.
- All ten on the floor right, against after-the-game lineups, over all snapshots: 81.15% (9.643 of
  ten) by the lineup after every play in the snapshot (`livegame.floor_now`'s rule; catalog T has
  81.3%), but **66.41% (9.295 of ten) by the flag the models read**. The models' flag follows the
  checkpoint rule they were fitted with (a stint with start < clock <= end), which leaves out a
  substitution stamped at the feed clock's own second, and a live snapshot often ends on one
  because the feed stops at dead balls. The two flags differ in 16.78% of snapshots. The implementer's first
  figure of 80.03% came from the 706 picked reads, which lean to quarter breaks (all 100%); the
  reviewer found the gap. Both flags are stored (`on_floor` as fitted, `on_floor_feed`).
- 32 of 3,762 snapshots give no read (under 2 plays, or the clock at or under 30 s). A read costs
  0.06 to 0.08 s once warm.

**Observed: the step trees saved.** `posstrees --save-models` refits them (855 s) and the saved
models reproduce the stored 2024-25 step-trees columns exactly (412,725 rows by 19 quantiles, five
targets, largest difference 0). Slim copies of every model for the Mini are 49 to 51 MB
(`data/ingame_shadow_models/`).

**Observed: the published trees between their checkpoints** (`eda/ingame_trees_any_clock.py`,
2024-25, rows cut from finished games at every third minute from 3 to 45, true lineups; the
controls at the seven checkpoints equal the stored figures to 4e-6 %; recomputed by the reviewer
with separate scoring code, all 150 cells equal). Pinball loss of the final total; "trees behind"
is the published trees against the step trees, positive means the trees are worse.

| Read at minute | minutes: trees | step trees | GRU | trees behind | points: trees | step trees | GRU | trees behind |
|---|---|---|---|---|---|---|---|---|
| 3 | 1.720 | 1.705 | 1.704 | +0.9% | 1.619 | 1.620 | 1.618 | 0.0% |
| 9 | 1.600 | 1.579 | 1.574 | +1.3% | 1.503 | 1.502 | 1.500 | +0.1% |
| 15 | 1.454 | 1.433 | 1.419 | +1.4% | 1.366 | 1.363 | 1.359 | +0.2% |
| 21 | 1.245 | 1.212 | 1.211 | +2.7% | 1.204 | 1.201 | 1.197 | +0.3% |
| 27 | 1.206 | 1.114 | 1.105 | +8.2% | 1.071 | 1.063 | 1.056 | +0.8% |
| 33 | 1.029 | 0.989 | 0.967 | +4.0% | 0.885 | 0.881 | 0.873 | +0.5% |
| 39 | 0.759 | 0.709 | 0.696 | +7.2% | 0.626 | 0.621 | 0.616 | +0.9% |
| 45 | 0.431 | 0.207 | 0.218 | +109% | 0.290 | 0.275 | 0.273 | +5.5% |

The GRU column is the mean of the three seeds' scores, as in catalog H. At the checkpoints
themselves (6, 12, ..., 42) the trees are within -0.57% to +0.14% of the step trees on every
target. Rebounds between checkpoints: +0.2% to +1.0% (+4.8% at 45); assists +0.2% to +0.6%; threes
+0.1% to +0.4% (-1.8% at 45).

- Points: as expected (within 0.9% through 39, 5.5% behind at 45).
- Minutes: as expected through 21 (0.9% to 2.7%), **worse than expected after half-time** (8.2% at
  27, 4.0% at 33, 7.2% at 39) and far worse at 45 (109%).
- Why. Inside the published trees the clock is a step: the `checkpoint` input's split thresholds
  are exactly 9, 15, 21, 27, 33 and 39, so a read in (21, 27] is treated as half-time, (27, 33] as
  minute 30, and so on. Only the two continuous inputs made from the clock (`floor_share`,
  `left_pred_*`) move between. The minutes scored above sit exactly on those thresholds, so the
  table is the worst case between checkpoints, not a typical minute. At 27, read just past the
  threshold (27.01, table 30), the trees' minutes pinball is 1.152 against 1.206: about 60% of the
  gap to the step trees there is reading minute 27 as half-time. At 39 the earlier side is the
  better one (0.759 against 0.807); at 9, 15, 21 and 33 the two sides are within 0.5%.
- The refit (T2c) against the published trees: within 0.2% at the checkpoints (minutes at 42 0.6%
  worse), 0 to 0.9% ahead between them, 4.7% ahead on minutes at 27, 1.2% worse on minutes at 3,
  and 71% to 189% worse at 45 (minutes 1.027 against 0.431). It must not be read past minute 42.
- Ranges, share inside 10-90: the trees 78% to 84% on minutes at every read minute except 39
  (88.9%, the 36 table is too wide there); points 82.6% at 39 and 84.6% at 45. The refit at 45:
  54.1% on minutes, 70.8% on points.

**Observed: the pass and the job** (laptop; forecasts described, never scored).

- A 12-game slate replayed with every model: a pass with 10 or more games takes a median 1.7 to 1.8
  s (largest 2.5), start-up 1.7 s; trees and refit alone 1.23 s. Of a pass, the row and step build
  is 0.87 s, each tree family 0.17 to 0.19 s and each GRU 0.04 s. So the expectation (under 15 s)
  was far too cautious and a one-minute cadence holds on the laptop.
- Memory: 0.65 GB at a pass as a live process would hold it (0.7 to 0.8 GB on the job's live
  path), 0.40 GB with the trees alone. A process per pass costs 4.7 s, so the job loads once and
  loops.
- The job on a 13-game night (2026-12-10, replayed on a simulated clock): 1,320 reads in 341 passes,
  412 s, pass median 1.19 s (largest 1.93), peak 1.12 GB for the whole replay, 200 MB stored (15 MB
  a game). 13.6% of reads are past minute 42 and 1.1% in overtime. With no game in progress it
  exits 0 in 0.01 to 0.12 s before loading a model. A pass keeps about 7 cores busy for its second.
- With every socket refused the job made 0 connection attempts and opened only snapshots tagged
  `live`. It never opens a final summary and stores no outcome column.
- Stored forecasts: 0 missing values, 0 inverted ranges, 0 finals below the count so far; the
  quantiles of ten reads rebuilt from their snapshots equal the stored ones to 4e-6.
- A forecast is made a median 27 s after its snapshot was fetched (passes every 30 s).
- Pre-game inputs: on the one night with a real daily forecast (2026-12-12, run 2.6 to 7.6 hours
  before the tips; all 18,499 player-reads use a forecast run before tip), **9.8% of player-reads
  are `no_pregame`**: 21 of 210 dressed players, and 13 of the 177 who played (7%), three starters
  among them (Stephen Curry, Evan Mobley, Lauri Markkanen). The archived forecast of that day has
  no row for them at all; why is not traced.

**Found and fixed in review.**

- A start of the job that fell between two snapshots exited with a game in progress (the state file
  now keeps each game's newest snapshot time).
- The feed clock in minutes could land a hair below its own second (492 / 60 * 60 < 492), which
  dropped the plays stamped at that second from the so-far counts and the GRU's last step: 23 of
  1,320 reads (1.7%) on one night. Fixed (`ingamelive.feed_minutes`). No 2024-25 score is touched.
- The replay script imported torch for the trees-only timing; a first report said no player was
  `no_pregame` in the replay (816 of 31,756 rows were) and gave the wrong range share at 39.
- Two guards added: a finished game stored under a live tag is not read, and a daily forecast file
  replaced between reading its run time and its table is refused.

**Against expectation.** Right: points between checkpoints, the cost of a pass (by a wide margin),
the saved step trees. Close: so-far counts (98.9% against 99%). Wrong: quarter-break rows are not
identical to the finished game's (later edits by ESPN); the on-floor share is 81% only by the
feed's latest lineup, 66% by the flag the models read; the published trees' minutes forecast
between checkpoints after half-time is 4% to 8% behind, not 1% to 3%. Not expected at all: one
player in fourteen who played had no pre-game row.

**Decisions** (Steve, 2026-12-21).

- The **step trees are the lead tree forecast** of the shadow run: they have no steps in the clock
  and are the only trees scored past 42. The published trees and the refit stay stored beside
  them.
- The models read the on-floor flag they were fitted with; both flags are stored. A switch to the
  feed's latest lineup is a change to measure on 2024-25 first, not made.
- A player with no pre-game row gets his counts stored and no forecast, and is counted.
- The refit is stored past minute 42, flagged, and not read there.

**Limits.**

- Nothing here says what the real feed costs a forecast: that is the comparison of stored live
  forecasts with outcomes, which waits for the run and for Steve's word on scoring 2026-27.
- The any-clock score uses rows cut from finished games with true lineups, on 2024-25, at the
  trees' worst minutes. A typical minute between checkpoints was not scored.
- T2's "late substitutions cost 0.3% or less" was measured on a simulated feed; whether that feed
  ended on a substitution as often as the real one (one snapshot in six) was not checked, so the
  real cost of the models' flag may be larger.
- The stand-in pre-game inputs used to time the nights of 2026-12-05 to 12-11 come from a forecast
  made after those games. They are labelled in every row and must never be scored.
- The last reads of a game hold so-far counts that are in effect its final box score (4 of the 37
  games have a live snapshot at 0.0 of the fourth quarter): "stores no outcome" is true of columns.
- One captured overtime game; double overtime is covered by a synthetic test only
  (`ingame.cut_period`, new, equal to the old rule up to 48 minutes).
- The GRU's `started` input is the box-score starter flag; the fitted sequences used "on the floor
  at the first possession". Not compared.
- The 37-game input comparison was not rerun after the feed-clock fix, and its stored csvs lack
  the two columns for the feed's lineup that the reviewer added.
- Unmeasured on the Mini: whether torch installs, memory beside the game-day `watch`, and speed.
  The step trees need torch through an import (`posstrees` imports `possnet`), so without torch
  only `trees` and `trees_refit` run there.

**Open.** Why the daily forecast has no row for some dressed players (and a starter returning that
night); whether the published trees should read a clock just past a threshold on the later side
(better at 27, worse at 39); the pass interval (`--every 10` or 15 would cut the 27 s lag); the
Mini (build step 4); the scored comparison after two to three weeks of games (to be T7).
