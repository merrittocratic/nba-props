"""Entry point: python -m nbaprops.chain --tidy-dir data/tidy_long --check (step 4 runs on top
of steps 2 and 3; there is no separate entry point, since it plays the step 3 chain).

Step 4 of the Markov chain work (2026-12-05): players, who gets the stat. Steps 1 to 3 play a
game of team possessions. Here every simulated possession also names its players: given the
five on the floor for each side and how the possession ended, it draws who took the shot,
who assisted, who rebounded, who turned it over and who was fouled. This step uses the real
lineups (stints as played, rebuilt after the game), so it is scored without a substitution
rule (step 5). The team chain is players + score with net inputs (catalog I2); its games
play exactly as in step 3 (the player draws use their own generator).

The credit, per possession:
  made two / made three: the shooter, drawn from the offense's five by their made-two or
    made-three shares; he gets the possession's points (an and-one included) and, for a
    three, one made three. Assisted or not: the shooter's earlier assisted rate on that
    kind of make, shrunk toward the league's; the assister is drawn from the other four by
    their assist shares.
  free throws (and the few points on other endings): the fouled player, by free-throw
    shares; he gets the points.
  turnover: a player with the league chance that a turnover has one (team turnovers go to
    nobody), drawn by turnover shares.
  offensive rebounds: the chain's possession has no inside, so the number of player
    offensive rebounds in it is drawn from the real counts for its ending (training
    seasons), tilted by the two teams' earlier offensive-rebound rates (P(n) times f^n,
    f = offense factor x defense factor, each shrunk with K_OREB possessions); each goes to
    an offense player by offensive-rebound shares. Team rebounds go to nobody.
  defensive rebounds: the number of player defensive rebounds is drawn from the real counts
    for the ending and points (a miss and defensive rebound has one unless a team rebound;
    a missed last free throw can have one); each goes to a defender by rebound shares.
A share is a player's events of that kind over his team's events of that kind in
possessions that started with him in the five (start_stint, finding 3) and whose credited
player was in the five; for assists the shooter is left out. Shares come from his earlier
games only: last N games (across seasons) plus the season to date, as in step 2, shrunk
toward one in five (one in four for assists) with K events. N and one K per kind are chosen
on 2020-21 to 2023-24 by the log likelihood of the real credited player among the five
(catalog H2: a player's shot share carries over, slope 0.948). Normalised over the five.

Real lineups on the simulated clock: each simulated possession takes the stint on the floor
in the real game at the same period and seconds into it (the stint that starts at or before
that moment). A simulated overtime the real game did not have takes the real last five
minutes of period 4; a second simulated overtime the real game did not have takes its last
real overtime. A real overtime the simulated game did not play is lost, so those minutes are
missing from the chain. The chain's minutes for a player are the simulated seconds of the
possessions he was on the floor for.

Scored per player-game on the 2024-25 regular season (the 1,231 games of steps 2 and 3,
players with a walk-forward row and a stint), 400 simulated games per matchup, seed 42: pts,
reb, ast, fg3m against the box score (mean miss of the simulated median, pinball over 19
quantiles, share inside 10-90, bias), all rows and split by games with a final margin of 20
or more. Beside it, on the same rows:
  ahead model: the walk-forward prediction (pred_<stat>, made before the season with
    predicted minutes) and its ranges from nbaprops.simulate (statmodel and version A);
  ahead per-36 x real minutes: the walk-forward per-36 rate times the real minutes, ranges
    from a negative binomial with one dispersion per stat fitted on the walk rows of
    2020-21 to 2023-24 (real minutes, 4 or more). This is the like-for-like yardstick: the
    chain with real lineups knows each player's minutes, the ahead model does not.
  credit on real possessions: the same credit draws on the real 2024-25 possessions (real
    endings, points, lineups and rebound counts), 100 draws. It shows how much of the miss is
    who gets the stat and how much is the team chain.
--check adds a player table (chain_check_players.csv): means, spreads and tails of the four
stats per player-game, double-doubles, turnovers and minutes, real against the chain and
against credit on real possessions. The game columns are step 3's (the games are the same).
Outputs in --tidy-dir: chain_player_scores.csv, chain_player_rows.parquet,
chain_player_grid.csv, chain_check_players.csv.

Expected (written 2026-12-05 before the first run). Yardsticks on the scored rows (26,331
walk-forward rows of the 1,231 games): ahead model mean miss pts 4.50, reb 1.88, ast 1.31,
fg3m 0.884; ahead per-36 x real minutes 3.67, 1.59, 1.19, 0.806 (both computed before writing
this). Shares: N 20 to 40, K 10 to 50 events per kind; the log likelihood gain over equal
shares is large for shots, assists and defensive rebounds, smaller for free throws and
turnovers. Chain with real lineups: pts 3.80, reb 1.63, ast 1.22, fg3m 0.82, about 3% behind
per-36 x real minutes (the boosted per-36 rates use far more than earlier shares; the
shares do know the teammates on the floor) and about 15% ahead of the ahead model (it knows
the minutes). Its ranges a little narrow: a player's share has no hot or cold night, so
inside 10-90 about 72% to 76% on points, and pinball 2% to 5% behind per-36 x real minutes.
Credit on real possessions: pts 3.0, reb 1.40, ast 1.05, fg3m 0.70. The chain's minutes miss
the real minutes by about 1 minute on average (the clock mapping and overtime mismatches).
Means per player-game: points within 1% of real (the step 3 chain is +0.3 points a team high),
rebounds and assists within 3%. Blowout games (final margin 20 or more): the chain is further
behind per-36 x real minutes there than elsewhere, since the team chain's blowout effect
and the real bench lineups both lower the scoring.

Observed (2026-12-05; seed 42, 400 games per matchup; the whole --check about 7.5 minutes and
6.8 GB at its peak; the step 3 games repeat exactly with the callback). Settings chosen on
2020-21 to 2023-24: N 40; K 10 events for made twos, made threes, free throws drawn, assists
and offensive rebounds, 30 for turnovers and defensive rebounds; assisted rate K 10. Per
credited event the log likelihood moves from equal shares (-1.609 among five) to -1.514 (made
twos), -1.446 (made threes), -1.469 (free throws), -1.544 (turnovers), -1.396 (offensive
rebounds), -1.544 (defensive rebounds); assists -1.387 to -1.261 among four. League assisted
rate 0.514 (twos), 0.826 (threes); 95.4% of turnovers have a player; offensive-rebound factor
sd 0.13 (log) across held games. 26,330 of the 26,331 walk-forward rows have a stint; 6,245
are in games with a final margin of 20 or more.
Mean miss / pinball, all rows (pts, reb, ast, fg3m):
  chain, real lineups:          3.688 / 1.365, 1.577 / 0.583, 1.164 / 0.431, 0.764 / 0.282
  credit on real possessions:   3.407 / 1.261, 1.418 / 0.525, 1.112 / 0.412, 0.672 / 0.247
  ahead per-36 x real minutes:  3.668 / 1.361, 1.587 / 0.578, 1.192 / 0.426, 0.806 / 0.279
  ahead model (statmodel range): 4.497 / 1.649, 1.877 / 0.684, 1.312 / 0.469, 0.884 / 0.305
  ahead model, version A range: pinball 1.656, 0.683, 0.468, 0.305
Final margin 20 or more: chain 3.529 / 1.303 on pts against 3.499 / 1.305 for per-36 x real
minutes (under 20: 3.738 / 1.384 against 3.720 / 1.379); reb 1.479 against 1.493, ast 1.099
against 1.140, fg3m 0.725 against 0.774. Inside 10-90 (pts, reb, ast, fg3m): chain 85%, 87%,
90%, 93%; per-36 x real minutes 79%, 88%, 92%, 94%; ahead model 86%, 89%, 91%, 94%. The chain's
median is below the mean (bias of the median -0.32 pts, -0.16 ast, -0.16 fg3m) while its means
per player-game are right. Chain minutes against real minutes: mean miss 0.41, bias -0.05
(the ahead model's predicted minutes miss by 4.73).
--check, players (real / chain / credit on real possessions): pts per player-game 10.64 /
10.69 / 10.63; reb 4.13 / 4.23 / 4.13; ast 2.48 / 2.49 / 2.49; fg3m 1.27 / 1.27 / 1.27; tov
1.26 / 1.31 / 1.28; sd of pts 8.80 / 8.11 / 8.25, reb 3.47 / 3.36 / 3.31, ast 2.62 / 2.36 /
2.39, fg3m 1.53 / 1.47 / 1.48; 20 or more pts 16.0% / 14.6% / 14.8%; 30 or more 3.8% / 2.6% /
2.8%; 10 or more ast 2.4% / 1.3% / 1.4%; double-doubles 8.5% / 7.2% / 7.0%.
Against expectation (rewritten in review, see Review below): (1) the chain is 1% to 2% behind
per-36 x real minutes on every stat once both are scored on the same kind of point, close to
the 3% expected. The first table's "mean miss" compares the chain's median with the
yardstick's mean, and a median beats a mean on absolute miss for skewed counts, so it flatters
the chain (0.5% behind on points, 0.6%, 2.3% and 5.2% ahead on rebounds, assists and threes).
Like for like (pts, reb, ast, fg3m), chain against per-36 x real minutes:
  mean point:          3.742 / 3.668, 1.614 / 1.587, 1.212 / 1.192, 0.819 / 0.806 (2.0%, 1.7%,
                       1.7%, 1.6% behind)
  median point:        3.688 / 3.655, 1.577 / 1.559, 1.164 / 1.149, 0.764 / 0.759 (0.9%, 1.2%,
                       1.3%, 0.7% behind)
  root mean square:    5.002 / 4.935, 2.145 / 2.124, 1.667 / 1.647, 1.162 / 1.148 (1.4%, 1.0%,
                       1.2%, 1.2% behind)
  pinball:             0.3%, 0.9%, 1.2% and 1.1% behind
Against the ahead model, median against median, it is 17.3%, 14.8%, 8.1% and 7.2% ahead (mean
against mean 16.8%, 14.0%, 7.6%, 7.4%; expected about 15%), all of it from knowing the minutes.
(2) Its ranges are not narrow in the middle (85% inside 10-90 on points, expected 72% to 76%)
but its tails are short: 30-point games 2.6% against 3.8%, 10-assist games 1.3% against 2.4%,
sd of points 8.1 against 8.8. A player's share has no hot or cold night. (3) Credit on real
possessions is worse than expected (pts 3.41, expected 3.0; reb 1.42, ast 1.11, fg3m 0.67):
even knowing the real team endings, who gets them misses 3.4 points a player-game. Most of the
chain's miss is the credit, not the team chain (3.41 to 3.69 on points). (4) Minutes are closer
than expected (0.41 against about 1). (5) Blowouts are not worse, against expectation: on the
mean point the chain is 2.1% behind per-36 x real minutes on points in games with a final
margin of 20 or more and 2.0% elsewhere (median point 0.6% and 1.0%; pinball 0.1% ahead and
0.4% behind). (6) Means as expected, rebounds 2.5% high (the chain plays 1% more possessions,
catalog I2).
Where the chain loses: to per-36 x real minutes on every stat and every measure scored like
for like, by 0.3% to 2.0%, and in the tails.

Review (2026-12-05): a rerun of the builder's code repeated its files byte for byte. One
scoring problem, fixed: mean miss set the chain's simulated median beside the yardsticks'
mean predictions. score_rows now also scores every method on its mean, on its median (the 50%
quantile of its range) and on root mean square miss; chain_player_scores.csv has the three new
columns and --check prints them. No other number changed, and two runs after the fix gave
identical files. The box score read (turnovers) is now cut to the held games. No leak found:
with every count of a held game and all later games wiped, that game's shares and
offensive-rebound factors do not move (three games checked); the counts tables, N, K and the
negative binomial dispersion come from seasons before 2024-25. Seed noise is small: over seeds
42 to 44 the chain's mean miss moves by 0.002 or less and its pinball by 0.001 or less, so the
1% to 2% gaps to per-36 x real minutes are not noise. The negative binomial ranges of that
yardstick are narrow on points (79% inside 10-90), so a better-fitted range would beat the
chain's pinball by a little more than shown.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chain
from nbaprops import chainteams as ct

TYPES = ["fg2", "fg3", "ftd", "ast", "tov", "oreb", "dreb"]
FG2, FG3, FTD, AST, TOV, OREB, DREB = range(len(TYPES))
PRIOR_SHARE = np.array([0.2, 0.2, 0.2, 0.25, 0.2, 0.2, 0.2])
GRID_N = (10, 20, 40, 80)
GRID_K = (3, 10, 30, 100, 300)
K_OREB = 1000.0  # possessions; team offensive-rebound rates (fixed, not chosen)
MAX_OREB, MAX_DREB = 4, 2
STATS = ["pts", "reb", "ast", "fg3m", "tov"]
SCORED = ["pts", "reb", "ast", "fg3m"]
DRAWS_REAL = 100
BLOWOUT = 20
MEDIAN = 9  # position of the 50% quantile in ct.QUANTILES
GAP = 10000.0  # seconds between games in the stint key (a game is under 4,500 seconds)
M2, M3 = chain.ENDINGS.index("made_two"), chain.ENDINGS.index("made_three")
FT, TO = chain.ENDINGS.index("free_throws"), chain.ENDINGS.index("turnover")


# --------------------------------------------------------------------------- loading

CREDIT_COLS = ["espn_game_id", "season", "possession", "period", "start_seconds", "offense_home",
               "start_kind", "ending", "points", "length", "shooter_id", "assister_id",
               "fouled_id", "turnover_id", "offense_players", "defense_players"]  # fmt: skip


def load_credit(tidy: Path, game_ids) -> pd.DataFrame:
    """Possessions of the given games (sorted as chain.prepare sorts them) with the chain's
    codes (ending with other as turnover, points capped) and per possession the counts of
    player offensive and defensive rebounds and their lists."""
    p = pd.read_parquet(tidy / "possessions.parquet", columns=CREDIT_COLS)
    p = p[(p.season <= ct.HELD) & p.espn_game_id.isin(set(game_ids))]
    p = p.sort_values(["espn_game_id", "possession"], kind="stable").reset_index(drop=True)
    code = chain.prepare(p)
    p["raw_ending"] = p.ending.astype(str)
    p["end"], p["pts"] = code.ending.to_numpy(), code.points.to_numpy()
    ev_cols = ["espn_game_id", "possession", "espn_player_id", "kind"]
    ev = pd.read_parquet(tidy / "possession_events.parquet", columns=ev_cols)
    ev = ev[ev.kind.astype(str).isin(["oreb", "dreb"]) & ev.espn_player_id.notna()]
    ev = ev[ev.espn_game_id.isin(set(game_ids))]
    row = pd.Series(np.arange(len(p)), index=p.espn_game_id + "|" + p.possession.astype(str))
    ev = ev.assign(row=row.reindex(ev.espn_game_id + "|" + ev.possession.astype(str)).to_numpy())
    ev = ev.dropna(subset=["row"])
    for kind in ("oreb", "dreb"):
        e = ev[ev.kind.astype(str) == kind]
        p[f"n_{kind}"] = np.bincount(e.row.astype(int), minlength=len(p))
        lists = e.groupby(e.row.astype(int)).espn_player_id.agg(list)
        p[f"{kind}_ids"] = lists.reindex(np.arange(len(p))).to_numpy()
    return p


def lineup_codes(lists, index: pd.Index) -> np.ndarray:
    """(n, 5) codes of the players in each list (first five; -1 pads)."""
    lens = np.fromiter((len(x) for x in lists), int, len(lists))
    flat = index.get_indexer(np.concatenate(lists).astype(str))
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    out = np.full((len(lists), 5), -1)
    for j in range(5):
        ok = lens > j
        out[ok, j] = flat[start[ok] + j]
    return out


# --------------------------------------------------------------------------- shares


@dataclass
class Credits:
    """Per player-game (pg) counts and the credited events for choosing N and K."""

    pid: np.ndarray  # pg -> player code
    game: np.ndarray  # pg -> game code (games in date order)
    keys: np.ndarray  # sorted pid * G + game
    opps: np.ndarray  # (n_pg, types) team events while he was in the five
    hits: np.ndarray  # (n_pg, types) his events
    made: np.ndarray  # (n_pg, 2) his made twos and threes
    assisted: np.ndarray  # (n_pg, 2) of those, assisted
    events: dict  # type -> (fives (m, 5) pg ids, eligible (m, 5), actor position (m,), season)
    shots: tuple  # (shooter pg, two or three, assisted, season) per made shot
    n_games: int


def pg_lookup(keys: np.ndarray, pid, game, n_games: int) -> np.ndarray:
    k = np.asarray(pid) * n_games + np.asarray(game)
    pos = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
    return np.where((np.asarray(pid) >= 0) & (keys[pos] == k), pos, -1)


def credits(p: pd.DataFrame, games: pd.DataFrame, index: pd.Index) -> Credits:
    """Count opportunities and events per player-game from the possessions (load_credit)."""
    G = len(games)
    gi = pd.Index(games.espn_game_id).get_indexer(p.espn_game_id)
    off = lineup_codes(p.offense_players.to_numpy(), index)
    dfn = lineup_codes(p.defense_players.to_numpy(), index)
    allk = np.concatenate([(off * G + gi[:, None])[off >= 0], (dfn * G + gi[:, None])[dfn >= 0]])
    keys = np.unique(allk)
    fives = {0: pg_lookup(keys, off, gi[:, None], G), 1: pg_lookup(keys, dfn, gi[:, None], G)}
    n_pg = len(keys)
    opps, hits = np.zeros((n_pg, len(TYPES))), np.zeros((n_pg, len(TYPES)))
    season = p.season.to_numpy()
    raw = p.raw_ending.to_numpy()
    sh = pg_lookup(keys, index.get_indexer(p.shooter_id.fillna("").astype(str)), gi, G)

    def actor_rows(rows, ids):
        return rows, pg_lookup(keys, index.get_indexer(pd.Series(ids).fillna("").astype(str)),
                               gi[rows], G)  # fmt: skip

    made2, made3 = raw == "made_two", raw == "made_three"
    spec = {
        FG2: (0, *actor_rows(np.flatnonzero(made2 & p.shooter_id.notna()),
                             p.shooter_id[made2 & p.shooter_id.notna()])),
        FG3: (0, *actor_rows(np.flatnonzero(made3 & p.shooter_id.notna()),
                             p.shooter_id[made3 & p.shooter_id.notna()])),
        FTD: (0, *actor_rows(np.flatnonzero((raw == "free_throws") & p.fouled_id.notna()),
                             p.fouled_id[(raw == "free_throws") & p.fouled_id.notna()])),
        AST: (0, *actor_rows(np.flatnonzero((made2 | made3) & p.assister_id.notna()),
                             p.assister_id[(made2 | made3) & p.assister_id.notna()])),
        TOV: (0, *actor_rows(np.flatnonzero((raw == "turnover") & p.turnover_id.notna()),
                             p.turnover_id[(raw == "turnover") & p.turnover_id.notna()])),
    }  # fmt: skip
    for t, kind, side in ((OREB, "oreb", 0), (DREB, "dreb", 1)):
        lists = p[f"{kind}_ids"]
        has = lists.notna().to_numpy()
        n = np.fromiter((len(x) for x in lists[has]), int, int(has.sum()))
        rows = np.repeat(np.flatnonzero(has), n)
        ids = np.concatenate(lists[has].to_numpy()) if has.any() else np.array([], str)
        spec[t] = (side, *actor_rows(rows, ids))
    events = {}
    for t, (side, rows, actor) in spec.items():
        f = fives[side][rows]
        elig = f >= 0
        if t == AST:
            elig &= f != sh[rows][:, None]
        hit = (f == actor[:, None]) & elig & (actor[:, None] >= 0)
        in5 = hit.any(axis=1)
        opps[:, t] += np.bincount(f[elig & in5[:, None]], minlength=n_pg)
        hits[:, t] += np.bincount(actor[in5], minlength=n_pg)
        events[t] = (f[in5], elig[in5], hit[in5].argmax(axis=1), season[rows][in5])
    made, assisted = np.zeros((n_pg, 2)), np.zeros((n_pg, 2))
    shot_rows = np.flatnonzero((made2 | made3) & (sh >= 0))
    kind = made3[shot_rows].astype(int)
    ast = p.assister_id.notna().to_numpy()[shot_rows].astype(float)
    for j in (0, 1):
        r = shot_rows[kind == j]
        made[:, j] = np.bincount(sh[r], minlength=n_pg)
        assisted[:, j] = np.bincount(sh[r], weights=ast[kind == j], minlength=n_pg)
    shots = (sh[shot_rows], kind, ast, season[shot_rows])
    return Credits(keys // G, keys % G, keys, opps, hits, made, assisted, events, shots, G)


def prior_frame(cr: Credits, games: pd.DataFrame, n_last: int) -> pd.DataFrame:
    """Sums over each player's earlier games (ct.prior_sums: last n_last plus season to date;
    the game itself never included). Rows are already sorted by player, then date."""
    cols = ([f"o{t}" for t in range(len(TYPES))] + [f"h{t}" for t in range(len(TYPES))]
            + ["m0", "m1", "a0", "a1"])  # fmt: skip
    df = pd.DataFrame(np.column_stack([cr.opps, cr.hits, cr.made, cr.assisted]), columns=cols)
    df["pid"] = cr.pid
    df["season"] = games.season.to_numpy()[cr.game]
    return ct.prior_sums(df, "pid", cols, n_last)


def shares(prior: pd.DataFrame, k: np.ndarray) -> np.ndarray:
    """(n_pg, types) shares shrunk toward PRIOR_SHARE with k (types,) events."""
    o = prior[[f"o{t}" for t in range(len(TYPES))]].to_numpy()
    h = prior[[f"h{t}" for t in range(len(TYPES))]].to_numpy()
    return (h + k * PRIOR_SHARE) / (o + k)


def assisted_rate(prior: pd.DataFrame, k: float, league: np.ndarray) -> np.ndarray:
    """(n_pg, 2) chance a made two / three of his is assisted, shrunk toward the league."""
    m, a = prior[["m0", "m1"]].to_numpy(), prior[["a0", "a1"]].to_numpy()
    return (a + k * league) / (m + k)


def share_loglik(s: np.ndarray, ev: tuple, mask) -> float:
    f, elig, pos, _ = ev
    f, elig, pos = f[mask], elig[mask], pos[mask]
    w = np.where(elig, s[np.maximum(f, 0)], 0.0)
    return float(np.log(w[np.arange(len(w)), pos] / w.sum(axis=1)).mean())


def choose(cr: Credits, games: pd.DataFrame, league_ast: np.ndarray):
    """N (one for all kinds) and K (one per kind, and one for the assisted rate) by the log
    likelihood of the real credited player among the five, on 2020-21 to 2023-24."""
    rows, best = [], {}
    for n in GRID_N:
        prior = prior_frame(cr, games, n)
        total = 0.0
        for t in range(len(TYPES)):
            mask = np.isin(cr.events[t][3], ct.TRAIN_SEASONS)
            lls = []
            for k in GRID_K:
                kk = np.full(len(TYPES), float(k))
                ll = share_loglik(shares(prior, kk)[:, t], cr.events[t], mask)
                rows.append((n, TYPES[t], k, ll, int(mask.sum())))
                lls.append(ll)
            j = int(np.argmax(lls))
            best[(n, t)] = GRID_K[j]
            total += lls[j] * mask.sum()
        sh, kind, ast, season = cr.shots
        mask = np.isin(season, ct.TRAIN_SEASONS)
        lls = []
        for k in GRID_K:
            pa = assisted_rate(prior, k, league_ast)[sh[mask], kind[mask]]
            ll = float((ast[mask] * np.log(pa) + (1 - ast[mask]) * np.log(1 - pa)).mean())
            rows.append((n, "assisted", k, ll, int(mask.sum())))
            lls.append(ll)
        best[(n, "assisted")] = GRID_K[int(np.argmax(lls))]
        rows.append((n, "all kinds", 0, total, 0))
    grid = pd.DataFrame(rows, columns=["n_last", "kind", "k", "loglik", "events"])
    # equal shares over the eligible five, for scale
    for t in range(len(TYPES)):
        f, elig, pos, season = cr.events[t]
        mask = np.isin(season, ct.TRAIN_SEASONS)
        ll = float(-np.log(elig[mask].sum(axis=1)).mean())
        grid.loc[len(grid)] = (0, TYPES[t], 0, ll, int(mask.sum()))
    tot = grid[grid.kind == "all kinds"]
    n_best = int(tot.loc[tot.loglik.idxmax(), "n_last"])
    k = np.array([best[(n_best, t)] for t in range(len(TYPES))], float)
    return n_best, k, float(best[(n_best, "assisted")]), grid


# --------------------------------------------------------------------------- counts tables


@dataclass
class Counts:
    oreb: np.ndarray  # (endings, MAX_OREB + 1) chance of n player offensive rebounds
    dreb: np.ndarray  # (endings, points 0..4, MAX_DREB + 1) chance of n player def. rebounds
    tov_player: float  # chance a turnover ending has a player
    league_ast: np.ndarray  # (2,) league assisted rate of made twos and threes
    oreb_rate: float  # player offensive rebounds per possession (training seasons)


def count_tables(p: pd.DataFrame) -> Counts:
    """From possessions of the seasons before HELD."""
    e = len(chain.ENDINGS)
    oreb = np.zeros((e, MAX_OREB + 1))
    np.add.at(oreb, (p.end, np.minimum(p.n_oreb, MAX_OREB)), 1.0)
    oreb = (oreb + 1e-3) / (oreb + 1e-3).sum(axis=1, keepdims=True)
    dreb = np.zeros((e, chain.MAX_POINTS + 1, MAX_DREB + 1))
    np.add.at(dreb, (p.end, p.pts, np.minimum(p.n_dreb, MAX_DREB)), 1.0)
    marg = dreb.sum(axis=1, keepdims=True)
    dreb = dreb + 1.0 * marg / np.maximum(marg.sum(axis=2, keepdims=True), 1.0)
    dreb /= dreb.sum(axis=2, keepdims=True)
    raw = p.raw_ending.to_numpy()
    to = raw == "turnover"
    tov_player = float(p.turnover_id.notna().to_numpy()[to].mean())
    made = np.isin(raw, ["made_two", "made_three"])
    ast = p.assister_id.notna().to_numpy()
    league_ast = np.array([ast[made & (raw == "made_two")].mean(),
                           ast[made & (raw == "made_three")].mean()])  # fmt: skip
    return Counts(oreb, dreb, tov_player, league_ast, float(p.n_oreb.mean()))


def oreb_factors(p: pd.DataFrame, games: pd.DataFrame, n_last: int, rate: float):
    """Per game: the factor f on player offensive rebounds when the home ([:, 0]) or away
    ([:, 1]) side has the ball, from earlier games: (offense rate shrunk / league) x (the
    defense's rate allowed shrunk / league), K_OREB possessions. Indexed like games."""
    side = p.groupby(["espn_game_id", "offense_home"]).agg(n=("n_oreb", "size"),
                                                          r=("n_oreb", "sum"))  # fmt: skip
    rows = []
    for home in (True, False):
        o = side.xs(home, level="offense_home").add_prefix("o_")
        d = side.xs(not home, level="offense_home").add_prefix("d_")
        t = games.assign(team=games.home_team if home else games.away_team, home=home)
        rows.append(t.join(o, on="espn_game_id").join(d, on="espn_game_id"))
    tg = pd.concat(rows, ignore_index=True).fillna(0.0)
    tg = tg.sort_values(["team", "date"], kind="stable").reset_index(drop=True)
    pr = ct.prior_sums(tg, "team", ["o_n", "o_r", "d_n", "d_r"], n_last)
    tg["off"] = (pr.o_r + K_OREB * rate) / (pr.o_n + K_OREB) / rate
    tg["dfn"] = (pr.d_r + K_OREB * rate) / (pr.d_n + K_OREB) / rate
    h = tg[tg.home].set_index("espn_game_id").reindex(games.espn_game_id)
    a = tg[~tg.home].set_index("espn_game_id").reindex(games.espn_game_id)
    f = np.column_stack([h.off.to_numpy() * a.dfn.to_numpy(), a.off.to_numpy() * h.dfn.to_numpy()])
    return np.nan_to_num(f, nan=1.0)


def tilt(prob: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(n, 2, endings, k) chances: prob (endings, k) times f^n, renormalised; f (n, 2)."""
    w = prob[None, None] * f[:, :, None, None] ** np.arange(prob.shape[1])
    return w / w.sum(axis=3, keepdims=True)


# --------------------------------------------------------------------------- the draws


class Credit:
    """Draws who gets each possession's stats and adds them up per unit (a simulated or
    replayed game) and slot (a player of the game). W (games, slots + 1, types) are the
    shares and PA (games, slots + 1, 2) the assisted rates; the last slot is a dump with
    weight 0 (lineup pads, events that go to nobody)."""

    def __init__(self, n_units: int, W, PA, counts: Counts, seed: int):
        self.W, self.PA, self.c = W, PA, counts
        self.dump = W.shape[1] - 1
        self.acc = np.zeros((n_units, W.shape[1], len(STATS)), np.int16)
        self.sec = np.zeros((n_units, W.shape[1]), np.float32)
        self.rng = np.random.default_rng([seed, 4])

    def pick(self, g, five, t, excl=None) -> np.ndarray:
        w = self.W[g[:, None], five, t]
        if excl is not None:
            w = np.where(five == excl[:, None], 0.0, w)
        c = np.cumsum(w, axis=1)
        u = self.rng.random(len(g)) * c[:, -1]
        j = np.minimum((u[:, None] >= c).sum(axis=1), 4)
        return np.where(c[:, -1] > 0, five[np.arange(len(g)), j], self.dump)

    def add(self, unit, slot, stat: int, val=1) -> None:
        np.add.at(self.acc, (unit, slot, stat), np.asarray(val, np.int16))

    def credit(self, unit, g, off5, def5, end, pts, n_oreb, n_dreb=None) -> None:
        S = STATS.index
        scorer = np.full(len(unit), self.dump)
        for e, t in ((M2, FG2), (M3, FG3)):
            m = end == e
            scorer[m] = self.pick(g[m], off5[m], t)
        m = (end == FT) | ((pts > 0) & (end != M2) & (end != M3))
        scorer[m] = self.pick(g[m], off5[m], FTD)
        m = pts > 0
        self.add(unit[m], scorer[m], S("pts"), pts[m])
        m = end == M3
        self.add(unit[m], scorer[m], S("fg3m"))
        shot = np.flatnonzero((end == M2) | (end == M3))
        pa = self.PA[g[shot], scorer[shot], (end[shot] == M3).astype(int)]
        a = shot[self.rng.random(len(shot)) < pa]
        who = self.pick(g[a], off5[a], AST, excl=scorer[a])
        self.add(unit[a], who, S("ast"))
        t = np.flatnonzero(end == TO)
        t = t[self.rng.random(len(t)) < self.c.tov_player]
        self.add(unit[t], self.pick(g[t], off5[t], TOV), S("tov"))
        for k in range(1, MAX_OREB + 1):
            m = np.flatnonzero(n_oreb >= k)
            if len(m) == 0:
                break
            self.add(unit[m], self.pick(g[m], off5[m], OREB), S("reb"))
        if n_dreb is None:
            n_dreb = chain.draw(self.c.dreb[end, pts], self.rng.random(len(unit)))
        for k in range(1, MAX_DREB + 1):
            m = np.flatnonzero(n_dreb >= k)
            if len(m) == 0:
                break
            self.add(unit[m], self.pick(g[m], def5[m], DREB), S("reb"))


class ChainCredit(Credit):
    """The step 4 callback for chain.simulate: real lineups laid on the simulated clock."""

    def __init__(self, sims, lineups: dict, oreb_prob, W, PA, counts, seed):
        super().__init__(len(W) * sims, W, PA, counts, seed)
        self.sims, self.lu, self.oreb_prob = sims, lineups, oreb_prob

    def lineup_at(self, g, period, clock):
        """Stint row on the floor for simulated games g at period and seconds played."""
        real = self.lu["periods"][g]
        pm = np.where(period <= real, period, np.where(real > chain.REGULATION, real, 4))
        late = (period > real) & (real == chain.REGULATION)
        sec = np.where(late, chain.PERIOD_SECONDS - chain.OVERTIME_SECONDS + clock, clock)
        t = chain.period_start_seconds(pm) + sec
        return np.searchsorted(self.lu["key"], g * GAP + t, side="right") - 1

    def __call__(self, idx, period, clock, side, end, pts, length):
        g = idx // self.sims
        pos = self.lineup_at(g, period, clock)
        h5, a5 = self.lu["home"][pos], self.lu["away"][pos]
        home = (side == 0)[:, None]
        off5, def5 = np.where(home, h5, a5), np.where(home, a5, h5)
        ten = np.concatenate([h5, a5], axis=1)
        np.add.at(self.sec, (np.repeat(idx, 10), ten.ravel()), np.repeat(length, 10))
        n_oreb = chain.draw(self.oreb_prob[g, side, end], self.rng.random(len(idx)))
        self.credit(idx, g, off5, def5, end, pts, n_oreb)


# --------------------------------------------------------------------------- held games


def held_lineups(tidy: Path, held: pd.DataFrame):
    """Slots (players) of each held game from its stints, and the stint table on slots:
    key (game * GAP + start), home and away fives (pads: the dump slot), real periods."""
    s = pd.read_parquet(tidy / "stints.parquet",
                        filters=[("espn_game_id", "in", list(held.espn_game_id))])  # fmt: skip
    s["g"] = pd.Index(held.espn_game_id).get_indexer(s.espn_game_id)
    s = s.sort_values(["g", "start_seconds", "stint"], kind="stable").reset_index(drop=True)
    long = pd.DataFrame({
        "g": np.concatenate([np.repeat(s.g.to_numpy(), s.home_players.map(len)),
                             np.repeat(s.g.to_numpy(), s.away_players.map(len))]),
        "pid": np.concatenate(list(s.home_players) + list(s.away_players)).astype(str),
    }).drop_duplicates().sort_values(["g", "pid"], kind="stable")  # fmt: skip
    long["slot"] = long.groupby("g").cumcount()
    n_slots = int(long.slot.max()) + 1
    slot_index = pd.Index(long.g.astype(str) + "|" + long.pid)

    def five(lists):
        lens = np.fromiter((len(x) for x in lists), int, len(lists))
        g = np.repeat(s.g.to_numpy(), lens)
        flat = slot_index.get_indexer(g.astype(str) + "|" + np.concatenate(lists).astype(str))
        start = np.concatenate([[0], np.cumsum(lens)[:-1]])
        out = np.full((len(lists), 5), n_slots)
        for j in range(5):
            ok = lens > j
            out[ok, j] = long.slot.to_numpy()[flat[start[ok] + j]]
        return out

    lu = {"key": s.g.to_numpy() * GAP + s.start_seconds.to_numpy(),
          "home": five(s.home_players.to_numpy()), "away": five(s.away_players.to_numpy()),
          "periods": s.groupby("g").period.max().reindex(range(len(held))).to_numpy()}  # fmt: skip
    return lu, long.reset_index(drop=True), slot_index, n_slots


def slot_weights(long, n_held, n_slots, held_codes, cr, S, PA, index, counts):
    """W (held games, slots + 1, types) and PA (held games, slots + 1, 2) for the slot players
    at each held game; a player with no row in that game takes the prior shares."""
    W = np.zeros((n_held, n_slots + 1, len(TYPES)))
    A = np.zeros((n_held, n_slots + 1, 2))
    pg = pg_lookup(cr.keys, index.get_indexer(long.pid), held_codes[long.g.to_numpy()],
                   cr.n_games)  # fmt: skip
    ok = pg >= 0
    w = np.where(ok[:, None], S[np.maximum(pg, 0)], PRIOR_SHARE)
    a = np.where(ok[:, None], PA[np.maximum(pg, 0)], counts.league_ast)
    W[long.g.to_numpy(), long.slot.to_numpy()] = w
    A[long.g.to_numpy(), long.slot.to_numpy()] = a
    return W, A, float(ok.mean())


def real_credit(p_held, held, slot_index, long, n_slots, W, A, counts, draws, seed):
    """The credit draws on the real possessions of the held games (real endings, points,
    lineups and rebound counts), draws replays each; units are game * draws + replay."""
    g = pd.Index(held.espn_game_id).get_indexer(p_held.espn_game_id)

    def five(lists):
        lens = np.fromiter((len(x) for x in lists), int, len(lists))
        gg = np.repeat(g, lens)
        flat = slot_index.get_indexer(gg.astype(str) + "|" + np.concatenate(lists).astype(str))
        slots = np.where(flat >= 0, long.slot.to_numpy()[np.maximum(flat, 0)], n_slots)
        start = np.concatenate([[0], np.cumsum(lens)[:-1]])
        out = np.full((len(lists), 5), n_slots)
        for j in range(5):
            ok = lens > j
            out[ok, j] = slots[start[ok] + j]
        return out

    off5, def5 = five(p_held.offense_players.to_numpy()), five(p_held.defense_players.to_numpy())
    cr = Credit(len(held) * draws, W, A, counts, seed)
    end, pts = p_held.end.to_numpy(), p_held.pts.to_numpy()
    n_o = np.minimum(p_held.n_oreb.to_numpy(), MAX_OREB)
    n_d = np.minimum(p_held.n_dreb.to_numpy(), MAX_DREB)
    for d in range(draws):
        cr.credit(g * draws + d, g, off5, def5, end, pts, n_o, n_d)
    return cr


# --------------------------------------------------------------------------- scoring


def nb_alpha(walk: pd.DataFrame) -> dict:
    """Method-of-moments dispersion per stat of the count given per-36 x real minutes."""
    w = walk[walk.minutes >= 4]
    out = {}
    for s in SCORED:
        mu = (w[f"pred_rate36_{s}"] * w.minutes / 36).to_numpy()
        y = w[s].to_numpy()
        out[s] = max(float(((y - mu) ** 2).mean() - mu.mean()) / float((mu**2).mean()), 1e-3)
    return out


def nb_draws(mu: np.ndarray, alpha: float, n: int, rng) -> np.ndarray:
    mu = np.maximum(mu, 1e-6)
    r = 1.0 / alpha
    return rng.negative_binomial(r, (r / (r + mu))[:, None], size=(len(mu), n))


def score_rows(point, q, y, mean=None) -> dict:
    """mean miss is of the method's own point (the simulated median for the chain, the
    prediction for the yardsticks). A median beats a mean on absolute miss for skewed counts,
    so both are also scored for every method: the mean (of the draws, or the prediction) and
    the median (the 50% quantile of its range)."""
    mean = point if mean is None else mean
    return {"mean miss": float(np.abs(y - point).mean()), "bias": float((point - y).mean()),
            "pinball": ct.pinball(y, q),
            "inside 10-90": float(((y >= q[:, 1]) & (y <= q[:, 17])).mean()),
            "mean miss, mean point": float(np.abs(y - mean).mean()),
            "mean miss, median point": float(np.abs(y - q[:, MEDIAN]).mean()),
            "root mean square miss, mean point": float(np.sqrt(((y - mean) ** 2).mean())),
            }  # fmt: skip


def from_draws(x: np.ndarray):
    return np.median(x, axis=1), np.quantile(x, ct.QUANTILES, axis=1).T


@dataclass
class Result:
    n_last: int
    k: np.ndarray
    k_assisted: float
    grid: pd.DataFrame
    scores: pd.DataFrame  # long: method, stat, split, measures
    rows: pd.DataFrame  # per scored player-game
    check: pd.DataFrame  # the player --check table
    notes: dict


def check_table(rows: pd.DataFrame, draws: dict) -> pd.DataFrame:
    """Real against simulated, per player-game: means, spreads, tails, double-doubles."""

    def summ(get) -> dict:
        x = {s: get(s) for s in STATS + ["min"]}
        dd = sum((x[s] >= 10).astype(int) for s in ("pts", "reb", "ast")) >= 2
        out = {f"{s} per player-game": float(np.mean(x[s])) for s in STATS + ["min"]}
        out.update({f"sd of {s}": float(np.std(x[s])) for s in SCORED})
        out["pts 20 or more, share"] = float((x["pts"] >= 20).mean())
        out["pts 30 or more, share"] = float((x["pts"] >= 30).mean())
        out["reb 10 or more, share"] = float((x["reb"] >= 10).mean())
        out["ast 10 or more, share"] = float((x["ast"] >= 10).mean())
        out["fg3m 4 or more, share"] = float((x["fg3m"] >= 4).mean())
        out["double-double, share"] = float(dd.mean())
        return out

    t = {"real 2024-25": summ(lambda s: rows[s if s != "min" else "minutes"].to_numpy())}
    for name, d in draws.items():
        t[name] = summ(lambda s, d=d: d[s].ravel())
    return pd.DataFrame(t)


def run(res2: ct.Result, res3, tidy: Path, sims: int = ct.SIMS) -> Result:
    ctx, st = res2.ctx, res2.settings
    games, held, tables = ctx["games"], ctx["held"], ctx["tables"]
    p = load_credit(tidy, games.espn_game_id)
    index = pd.Index(pd.unique(np.concatenate([np.concatenate(p.offense_players.to_numpy()),
                                               np.concatenate(p.defense_players.to_numpy())])
                               ).astype(str))  # fmt: skip
    cr = credits(p, games, index)
    counts = count_tables(p[p.season < ct.HELD])
    n_last, k, k_ast, grid = choose(cr, games, counts.league_ast)
    prior = prior_frame(cr, games, n_last)
    S, PA = shares(prior, k), assisted_rate(prior, k_ast, counts.league_ast)

    lu, long, slot_index, n_slots = held_lineups(tidy, held)
    held_codes = pd.Index(games.espn_game_id).get_indexer(held.espn_game_id)
    W, A, covered = slot_weights(long, len(held), n_slots, held_codes, cr, S, PA, index, counts)
    f = oreb_factors(p, games, st.n_last, counts.oreb_rate)[held_codes]
    oreb_prob = tilt(counts.oreb, f)

    # the step 3 chain (players + score, net inputs), played again with the credit callback
    net, eff = res3.ctx["net"], res3.ctx["effect"]
    pos = pd.Series(np.arange(len(net["tg"])),
                    index=net["tg"].espn_game_id + np.where(net["tg"].home, "h", "a"))  # fmt: skip
    jh = pos.reindex(held.espn_game_id + "h").to_numpy().astype(int)
    ja = pos.reindex(held.espn_game_id + "a").to_numpy().astype(int)
    off, mult = ct.game_offsets(net["players"], net["tg"], net["league"], net["home"])
    offset = np.repeat(np.stack([off[jh], off[ja]], axis=1), sims, axis=0)
    pace = np.repeat(np.stack([mult[jh], mult[ja]], axis=1), sims, axis=0)
    cb = ChainCredit(sims, lu, oreb_prob, W, A, counts, ct.SEED)
    sim = chain.simulate(tables, len(held) * sims, ct.SEED, offset=offset, pace=pace,
                         by_score=eff, on_possession=cb)  # fmt: skip
    step3 = res3.sims["players + score, net inputs"]
    same = bool((sim.home_points.to_numpy() == step3.home_points.to_numpy()).all()
                and (sim.away_points.to_numpy() == step3.away_points.to_numpy()).all())  # fmt: skip
    p_held = p[p.season == ct.HELD]
    rc = real_credit(p_held, held, slot_index, long, n_slots, W, A, counts, DRAWS_REAL, ct.SEED)

    # scored rows: walk-forward rows of the held games with a slot
    cols = ["espn_game_id", "espn_player_id", "player_name", "team", "season", "fold", "minutes",
            *SCORED, "pred_minutes", *[f"pred_{s}" for s in SCORED],
            *[f"pred_rate36_{s}" for s in SCORED]]  # fmt: skip
    wf = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet", columns=cols)
    wf = wf[wf.season <= ct.HELD]
    wf["espn_game_id"], wf["espn_player_id"] = (
        wf.espn_game_id.astype(str),
        wf.espn_player_id.astype(str),
    )
    alpha = nb_alpha(wf[(wf.fold == "walk") & wf.season.isin(ct.TRAIN_SEASONS)])
    rows = wf[wf.espn_game_id.isin(set(held.espn_game_id))].copy()
    n_wf = len(rows)
    rows["g"] = pd.Index(held.espn_game_id).get_indexer(rows.espn_game_id)
    j = slot_index.get_indexer(rows.g.astype(str) + "|" + rows.espn_player_id)
    rows = rows[j >= 0].copy()
    rows["slot"] = long.slot.to_numpy()[j[j >= 0]]
    box = pd.read_parquet(tidy / "box_scores.parquet",
                          columns=["espn_game_id", "espn_player_id", "tov"])  # fmt: skip
    box = box[box.espn_game_id.astype(str).isin(set(held.espn_game_id))].copy()
    box["espn_game_id"], box["espn_player_id"] = (
        box.espn_game_id.astype(str),
        box.espn_player_id.astype(str),
    )
    rows = rows.merge(box.drop_duplicates(["espn_game_id", "espn_player_id"]), how="left",
                      on=["espn_game_id", "espn_player_id"]).reset_index(drop=True)  # fmt: skip
    margin = (held.home_score - held.away_score).abs().to_numpy()
    rows["blowout"] = margin[rows.g] >= BLOWOUT
    g, sl = rows.g.to_numpy(), rows.slot.to_numpy()
    acc = cb.acc.reshape(len(held), sims, n_slots + 1, len(STATS))
    racc = rc.acc.reshape(len(held), DRAWS_REAL, n_slots + 1, len(STATS))
    dr_chain = {s: acc[g, :, sl, i].astype(float) for i, s in enumerate(STATS)}
    dr_chain["min"] = cb.sec.reshape(len(held), sims, n_slots + 1)[g, :, sl] / 60.0
    dr_real = {s: racc[g, :, sl, i].astype(float) for i, s in enumerate(STATS)}
    dr_real["min"] = np.repeat(rows.minutes.to_numpy()[:, None], DRAWS_REAL, axis=1)

    rng = np.random.default_rng([ct.SEED, 44])
    ahead = pd.read_parquet(tidy / "simulated_validation_ahead.parquet")
    ahead["espn_game_id"] = ahead.espn_game_id.astype(str)
    ahead["espn_player_id"] = ahead.espn_player_id.astype(str)
    qn = [f"q{round(100 * q):02d}" for q in ct.QUANTILES]
    methods = {}
    for s in SCORED:
        y = rows[s].to_numpy(float)
        mu = (rows[f"pred_rate36_{s}"] * rows.minutes / 36).to_numpy()
        m = {
            "chain, real lineups": from_draws(dr_chain[s]),
            "credit on real possessions": from_draws(dr_real[s]),
            "ahead per-36 x real minutes": (mu, from_draws(nb_draws(mu, alpha[s], sims, rng))[1]),
        }
        for model, tag in (("statmodel", "ahead model"), ("A", "ahead model, version A")):
            a = ahead[ahead.model == model].set_index(["espn_game_id", "espn_player_id"])
            q = a.reindex(pd.MultiIndex.from_frame(rows[["espn_game_id", "espn_player_id"]]))
            q = q[[f"{s}_{c}" for c in qn]].to_numpy(float)
            m[tag] = (rows[f"pred_{s}"].to_numpy(), q)
        means = {"chain, real lineups": dr_chain[s].mean(axis=1),
                 "credit on real possessions": dr_real[s].mean(axis=1)}  # fmt: skip
        methods[s] = (y, m, means)
        rows[f"chain_{s}_median"], rows[f"chain_{s}_q10"] = (
            m["chain, real lineups"][0],
            m["chain, real lineups"][1][:, 1],
        )
        rows[f"chain_{s}_q90"] = m["chain, real lineups"][1][:, 17]
        rows[f"chain_{s}_mean"] = dr_chain[s].mean(axis=1)
        rows[f"credit_real_{s}_median"] = m["credit on real possessions"][0]
        rows[f"per36_real_minutes_{s}"] = mu
    rows["chain_minutes_mean"] = dr_chain["min"].mean(axis=1)
    out = []
    splits = {"all": np.ones(len(rows), bool), "final margin 20 or more": rows.blowout.to_numpy(),
              "final margin under 20": ~rows.blowout.to_numpy()}  # fmt: skip
    for s, (y, m, means) in methods.items():
        common = np.logical_and.reduce([np.isfinite(q).all(axis=1) for _, q in m.values()])
        for name, (point, q) in m.items():
            mean = means.get(name, point)
            for sp, mask in splits.items():
                ok = mask & common
                r = score_rows(point[ok], q[ok], y[ok], mean[ok])
                out.append({"method": name, "stat": s, "split": sp, "rows": int(ok.sum()), **r})
    scores = pd.DataFrame(out)
    mins = rows.minutes.to_numpy()
    tv = rows.tov.notna().to_numpy()
    rows_chk = rows[tv].reset_index(drop=True)
    sub = {
        "chain, real lineups": {s: v[tv] for s, v in dr_chain.items()},
        "credit on real possessions": {s: v[tv] for s, v in dr_real.items()},
    }
    check = check_table(rows_chk, sub)
    notes = {
        "possessions read (seasons to 2024-25)": len(p),
        "player-games with shares": len(cr.keys),
        "settings (chosen on 2020-21 to 2023-24)": f"N {n_last}, K by kind "
        + ", ".join(f"{t} {v:g}" for t, v in zip(TYPES, k, strict=True))
        + f", assisted rate K {k_ast:g}",
        "league assisted rate (two, three)": counts.league_ast.round(3).tolist(),
        "player share of turnovers": round(counts.tov_player, 3),
        "player offensive rebounds per possession": round(counts.oreb_rate, 4),
        "offensive rebound factor sd (held games)": round(float(np.std(np.log(f))), 3),
        "negative binomial dispersion (per-36 x real minutes)": {
            s: round(v, 3) for s, v in alpha.items()
        },
        "held slots with a share row": round(covered, 4),
        "walk-forward rows of the held games": n_wf,
        "scored rows (with a stint)": len(rows),
        "rows in games with a final margin of 20 or more": int(rows.blowout.sum()),
        "team games repeat step 3 exactly": same,
        "chain minutes, mean miss against real minutes": float(
            np.abs(rows.chain_minutes_mean - mins).mean()
        ),
        "chain minutes, bias against real minutes": float((rows.chain_minutes_mean - mins).mean()),
        "ahead model minutes, mean miss": float(np.abs(rows.pred_minutes - mins).mean()),
    }
    return Result(n_last, k, k_ast, grid, scores, rows, check, notes)


def wide_scores(scores: pd.DataFrame, split: str = "all") -> pd.DataFrame:
    t = scores[scores.split == split].copy()
    t["cell"] = t["mean miss"].map("{:.3f}".format) + " / " + t.pinball.map("{:.3f}".format)
    order = ["chain, real lineups", "credit on real possessions", "ahead per-36 x real minutes",
             "ahead model", "ahead model, version A"]  # fmt: skip
    return t.pivot(index="method", columns="stat", values="cell").reindex(order)[SCORED]


def report(res: Result, tidy: Path) -> None:
    print("\nstep 4: players, who gets the stat (real lineups)")
    for k, v in res.notes.items():
        print(f"{k}: {v}")
    best = res.grid[res.grid.n_last.isin([res.n_last, 0])]
    print(best.to_string(float_format="{:.5f}".format))
    for split in ("all", "final margin 20 or more", "final margin under 20"):
        print(f"\nstep 4 scores, mean miss / pinball, {split}")
        print(wide_scores(res.scores, split).to_string())
    t = res.scores[res.scores.split == "all"]
    print("\ninside 10-90 and bias, all rows")
    print(t.pivot(index="method", columns="stat", values=["inside 10-90", "bias"]).to_string(
        float_format="{:.3f}".format))  # fmt: skip
    print("\nmean miss with the same kind of point for every method, all rows")
    like = ["mean miss, mean point", "mean miss, median point",
            "root mean square miss, mean point"]  # fmt: skip
    print(t.pivot(index="method", columns="stat", values=like).to_string(
        float_format="{:.3f}".format))  # fmt: skip
    print("\n--check, players: real 2024-25 against the chain (real lineups) and credit on real")
    print(res.check.to_string(float_format="{:.3f}".format))
    res.scores.to_csv(tidy / "chain_player_scores.csv", index=False)
    res.grid.to_csv(tidy / "chain_player_grid.csv", index=False)
    res.check.to_csv(tidy / "chain_check_players.csv")
    keep = [c for c in res.rows.columns if c not in ("g", "slot")]
    res.rows[keep].to_parquet(tidy / "chain_player_rows.parquet", index=False)
