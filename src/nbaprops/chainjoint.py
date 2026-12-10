"""Scoring for step 6 of the Markov chain work (nbaprops.chainwhole): single stats and combined
totals against the ahead model and nbaprops.simulate, the joint outcomes (two teammates, a
player with the game total), chances against nbaprops.likelihoods, the --check player table and
the in-game scores. The runs, the expectation and the results are in nbaprops.chainwhole.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import chainplayers as cp
from nbaprops import chainsubs as cs
from nbaprops import chainteams as ct

SERIES = ["pts", "reb", "ast", "fg3m", "pts+reb", "pts+reb+ast"]
STAT_IX = {s: cp.STATS.index(s) for s in ("pts", "reb", "ast", "fg3m")}
IG_SAVED = ["pregame", "linear", "boosted", "network"]
IG_POSS = ["steptrees", "gru_s42", "gru_ens"]
IG_TARGETS = {"pts": "final_pts", "reb": "final_reb", "ast": "final_ast", "fg3m": "final_fg3m",
              "minutes": "final_min"}  # fmt: skip
TOP = 5  # teammates and player-with-total: each team's five highest predicted minutes
RHO_BINS = 5
MIN_DRAWS = 20  # a pair or row needs this many simulated games with its players available
CLIP = 1e-3  # chances clipped for log loss
QN = [f"q{round(100 * q):02d}" for q in ct.QUANTILES]


# --------------------------------------------------------------------------- helpers


def masked_moments(d: np.ndarray, mask: np.ndarray):
    n = mask.sum(axis=1)
    mean = np.where(mask, d, 0.0).sum(axis=1) / np.maximum(n, 1)
    var = np.where(mask, (d - mean[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(n, 1)
    return mean, np.sqrt(var), n


def masked_corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Correlation of x and y across the masked columns of each row; nan if too few or flat."""
    n = mask.sum(axis=1)
    w = mask.astype(float)
    mx = (w * x).sum(axis=1) / np.maximum(n, 1)
    my = (w * y).sum(axis=1) / np.maximum(n, 1)
    dx, dy = (x - mx[:, None]) * w, (y - my[:, None]) * w
    vx, vy = (dx * dx).sum(axis=1), (dy * dy).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (dx * dy).sum(axis=1) / np.sqrt(vx * vy)
    return np.where((n >= MIN_DRAWS) & (vx > 0) & (vy > 0), r, np.nan)


def masked_chance(event: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = mask.sum(axis=1)
    return np.where(n > 0, (event & mask).sum(axis=1) / np.maximum(n, 1), 0.0)


def chance_scores(p: np.ndarray, y: np.ndarray) -> dict:
    pc = np.clip(p, CLIP, 1 - CLIP)
    return {"rows": int(len(y)), "mean chance": float(p.mean()), "real rate": float(y.mean()),
            "log loss": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()),
            "Brier": float(((p - y) ** 2).mean())}  # fmt: skip


def dependence(pj: np.ndarray, pa: np.ndarray, pb: np.ndarray, ha: np.ndarray, hb: np.ndarray):
    """How far two events move together: the chain's joint chance minus the product of its
    single chances, and the real covariance of the two events around those single chances
    (centred, so a single chance that runs low or high does not count as moving together)."""
    ea, eb = ha - pa, hb - pb
    return {"chain: joint minus product": float((pj - pa * pb).mean()),
            "real: covariance around the single chances": float(
                (ea * eb).mean() - ea.mean() * eb.mean())}  # fmt: skip


def shifted_sum(a: np.ndarray, b: np.ndarray, mask: np.ndarray):
    """a + b over each row's masked games with b's taken from the next masked game: the same
    games and the same two ranges as the joint sum, with nothing moving together. Returns the
    sums (masked games first) and their mask."""
    c = mask.sum(axis=1)
    order = np.argsort(~mask, axis=1, kind="stable")
    k = np.arange(mask.shape[1])[None, :]
    nxt = np.where(k < c[:, None], (k + 1) % np.maximum(c, 1)[:, None], k)
    a_s, b_s = np.take_along_axis(a, order, axis=1), np.take_along_axis(b, order, axis=1)
    return a_s + np.take_along_axis(b_s, nxt, axis=1), k < c[:, None]


def quantile_draws(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Draws from 19 quantiles (straight lines between them, outer tails padded as
    eda/possession_scores.cdf_at), at uniform u (rows, k); not below 0."""
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], ct.QUANTILES, [1.0]])
    i = np.clip(np.searchsorted(levels, u, side="right"), 1, len(levels) - 1)
    lo, hi = levels[i - 1], levels[i]
    rows = np.arange(len(q))[:, None]
    a, b = knots[rows, i - 1], knots[rows, i]
    return np.maximum(a + (u - lo) / (hi - lo) * (b - a), 0.0)


def cdf_above(q: np.ndarray, mark: np.ndarray) -> np.ndarray:
    """P(result > mark) from 19 quantiles, as quantile_draws reads them."""
    knots = np.hstack([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]])
    levels = np.concatenate([[0.0], ct.QUANTILES, [1.0]])
    idx = np.clip((knots <= mark[:, None]).sum(axis=1), 1, len(levels) - 1)
    r = np.arange(len(mark))
    lo, hi = knots[r, idx - 1], knots[r, idx]
    w = hi - lo
    f = np.clip(np.where(w > 0, (mark - lo) / np.where(w > 0, w, 1.0), 1.0), 0.0, 1.0)
    below = levels[idx - 1] + f * (levels[idx] - levels[idx - 1])
    return 1.0 - np.where(mark < knots[:, 0], 0.0, below)


# --------------------------------------------------------------------------- pre-game scores


def ahead_ranges(tidy: Path, rows: pd.DataFrame) -> dict:
    """(model, series) -> (rows, 19) ranges of nbaprops.simulate on the rows (nan if none)."""
    a = pd.read_parquet(tidy / "simulated_validation_ahead.parquet")
    a = a[a.season <= ct.HELD].astype({"espn_game_id": str, "espn_player_id": str})
    mi = pd.MultiIndex.from_frame(rows[["espn_game_id", "pid"]])
    out = {}
    for model in ("statmodel", "A", "B"):
        t = a[a.model == model].set_index(["espn_game_id", "espn_player_id"]).reindex(mi)
        for s in [*SERIES, "minutes"]:
            out[(model, s)] = t[[f"{s}_{c}" for c in QN]].to_numpy(float)
    return out


def single_scores(rows, runs: dict, ranges: dict) -> pd.DataFrame:
    out = []
    splits = {"all": np.ones(len(rows), bool), "final margin 20 or more": rows.blowout.to_numpy(),
              "final margin under 20": ~rows.blowout.to_numpy()}  # fmt: skip
    for s in [*SERIES, "minutes"]:
        y = rows[s if s != "minutes" else "minutes"].to_numpy(float)
        pred = rows[f"pred_{s}" if s != "minutes" else "pred_minutes"].to_numpy(float)
        meth = {}
        for name, (d, mask) in runs.items():
            med, q, mean = cs.summarise(d[s], mask)
            meth[name] = (med, q, mean)
        for model, tag in (("statmodel", "ahead model"), ("A", "ahead model, version A"),
                           ("B", "ahead model, version B")):  # fmt: skip
            q = ranges[(model, s)]
            if np.isfinite(q).any():
                meth[tag] = (pred, q, pred)
        common = np.logical_and.reduce([np.isfinite(q).all(axis=1) for _, q, _ in meth.values()])
        for name, (pt, q, mean) in meth.items():
            for sp, m in splits.items():
                ok = m & common
                r = cp.score_rows(pt[ok], q[ok], y[ok], mean[ok])
                out.append({"method": name, "series": s, "split": sp, "rows": int(ok.sum()), **r})
    return pd.DataFrame(out)


def pairs_of(rows: pd.DataFrame):
    """Row positions (i, j) of every pair of teammates among each team's top five."""
    top = rows[rows.top5]
    i, j = [], []
    for _, grp in top.groupby(["g", "side"], sort=True):
        for a, b in itertools.combinations(grp.index.to_numpy(), 2):
            i.append(a)
            j.append(b)
    return np.array(i, int), np.array(j, int)


def rho_bins(rho: np.ndarray, za: np.ndarray, zb: np.ndarray, tag: str) -> list[dict]:
    ok = np.isfinite(rho) & np.isfinite(za) & np.isfinite(zb)
    rho, za, zb = rho[ok], za[ok], zb[ok]
    out = [{"what": tag, "bin": "all", "n": int(ok.sum()), "chain correlation": float(rho.mean()),
            "real correlation": float(np.corrcoef(za, zb)[0, 1])}]  # fmt: skip
    edges = np.quantile(rho, np.linspace(0, 1, RHO_BINS + 1))
    b = np.clip(np.searchsorted(edges, rho, side="right") - 1, 0, RHO_BINS - 1)
    for k in range(RHO_BINS):
        m = b == k
        out.append({"what": tag, "bin": f"{edges[k]:+.3f} to {edges[k + 1]:+.3f}",
                    "n": int(m.sum()), "chain correlation": float(rho[m].mean()),
                    "real correlation": float(np.corrcoef(za[m], zb[m])[0, 1])})  # fmt: skip
    return out


def joint_scores(rows, d: dict, mask, totals: np.ndarray, ranges: dict, sims: int, seed: int):
    """Teammates and player-with-total: correlation bins, pair sums, joint chances."""
    rng = np.random.default_rng([seed, 6])
    corr, sums, events = [], [], []
    y = rows.pts.to_numpy(float)
    pred = rows.pred_pts.to_numpy(float)
    P = d["pts"]
    mean, sd, _ = masked_moments(P, mask)
    z = (y - mean) / np.where(sd > 0, sd, np.nan)
    i, j = pairs_of(rows)
    mp = mask[i] & mask[j]
    rho = masked_corr(P[i], P[j], mp)
    corr += rho_bins(rho, z[i], z[j], "teammates' points")
    ra, rb = y[i] - pred[i], y[j] - pred[j]
    corr.append({"what": "teammates' points, ahead model misses", "bin": "all", "n": len(i),
                 "chain correlation": np.nan,
                 "real correlation": float(np.corrcoef(ra, rb)[0, 1])})  # fmt: skip
    # the pair's points together
    yy = y[i] + y[j]
    med, q, mn = cs.summarise(P[i] + P[j], mp)
    med2, q2, mn2 = cs.summarise(*shifted_sum(P[i], P[j], mp))
    qa = ranges[("A", "pts")]
    u = rng.random((len(i), sims))
    v = rng.random((len(i), sims))
    ok_a = np.isfinite(qa[i]).all(axis=1) & np.isfinite(qa[j]).all(axis=1)
    xa = np.zeros((len(i), sims))
    xa[ok_a] = quantile_draws(qa[i][ok_a], u[ok_a]) + quantile_draws(qa[j][ok_a], v[ok_a])
    qa_sum = np.quantile(xa, ct.QUANTILES, axis=1).T
    pa = pred[i] + pred[j]
    meth = {"chain (joint)": (med, q, mn), "chain, one player's games shifted": (med2, q2, mn2),
            "ahead model, version A drawn independently": (pa, qa_sum, pa)}  # fmt: skip
    for name, (pt, qq, mm) in meth.items():
        r = cp.score_rows(pt[ok_a], qq[ok_a], yy[ok_a], mm[ok_a])
        sums.append({"method": name, "rows": int(ok_a.sum()), **r})
    # both clear their mark
    mk = np.floor(pred) + 0.5
    over = P > mk[:, None]
    ha, hb = (y[i] > mk[i]).astype(float), (y[j] > mk[j]).astype(float)
    hit = ha * hb
    pj = masked_chance(over[i] & over[j], mp)
    p1 = masked_chance(over, mask)
    # single chances on the games the joint chance is counted on (both available), so that
    # joint against product differs only in whether the two move together
    pa_, pb_ = masked_chance(over[i], mp), masked_chance(over[j], mp)
    a_over = np.where(np.isfinite(qa).all(axis=1), cdf_above(np.nan_to_num(qa), mk), np.nan)
    ok = ok_a & (mp.sum(axis=1) >= MIN_DRAWS)
    for name, p in (("chain (joint)", pj), ("chain, product of single chances", pa_ * pb_),
                    ("ahead model, version A, product", a_over[i] * a_over[j])):  # fmt: skip
        events.append({"event": "two teammates both clear their mark", "method": name,
                       **chance_scores(p[ok], hit[ok])})  # fmt: skip
    events[-3].update(dependence(pj[ok], pa_[ok], pb_[ok], ha[ok], hb[ok]))
    # a player's points with the game total
    top = np.flatnonzero(rows.top5.to_numpy())
    T = totals[rows.g.to_numpy()[top]]
    rt = masked_corr(P[top], T, mask[top])
    tmean, tsd = T.mean(axis=1), T.std(axis=1)
    ty = rows.real_total.to_numpy(float)[top]
    corr += rho_bins(rt, z[top], (ty - tmean) / np.where(tsd > 0, tsd, np.nan),
                     "player's points with the game total")  # fmt: skip
    corr.append(
        {
            "what": "player's points with the game total, ahead model misses",
            "bin": "all",
            "n": len(top),
            "chain correlation": np.nan,
            "real correlation": float(np.corrcoef(y[top] - pred[top], ty - tmean)[0, 1]),
        }
    )
    mt = np.floor(np.median(T, axis=1)) + 0.5
    t_over = T > mt[:, None]
    ha, hb = (y[top] > mk[top]).astype(float), (ty > mt).astype(float)
    hit = ha * hb
    pj = masked_chance(over[top] & t_over, mask[top])
    pt_ = masked_chance(t_over, mask[top])  # on the games he is available in, as the joint
    ok = mask[top].sum(axis=1) >= MIN_DRAWS
    for name, p in (("chain (joint)", pj), ("chain, product of single chances", p1[top] * pt_)):
        events.append({"event": "player clears his mark and the game its median total",
                       "method": name, **chance_scores(p[ok], hit[ok])})  # fmt: skip
    events[-2].update(dependence(pj[ok], p1[top][ok], pt_[ok], ha[ok], hb[ok]))
    notes = {"teammate pairs": len(i), "pairs with both available in 20+ games": int(
        (mp.sum(axis=1) >= MIN_DRAWS).sum())}  # fmt: skip
    return pd.DataFrame(corr), pd.DataFrame(sums), pd.DataFrame(events), notes, rho


FIXED_PLAYER_MARKS = (9.5, 14.5, 19.5, 24.5, 29.5)
FIXED_TOTAL_MARKS = (215.5, 225.5, 235.5)


def fixed_mark_events(rows, pts: np.ndarray, mask, totals: np.ndarray) -> pd.DataFrame:
    """A player's points over a fixed mark with the game total over a fixed mark, on the
    top-five rows: every pair of FIXED_PLAYER_MARKS and FIXED_TOTAL_MARKS, and all of them
    pooled. The marks depend on no forecast, so the events (and the real rates) are the same
    for every method and the log losses can be set side by side; joint_scores' event uses each
    method's own median total, so its log losses cannot. Joint against the product of the
    single chances on the same draws. Added in review (2026-12-06); used by nbaprops.gamesim,
    not yet by the chain's runs."""
    top = np.flatnonzero(rows.top5.to_numpy())
    T = totals[rows.g.to_numpy()[top]]
    P, m = pts[top], mask[top]
    y = rows.pts.to_numpy(float)[top]
    ty = rows.real_total.to_numpy(float)[top]
    ok = m.sum(axis=1) >= MIN_DRAWS
    out = []
    pool: dict[str, list] = {"joint": [], "product of single chances": [], "hit": []}
    for a in FIXED_PLAYER_MARKS:
        over = P > a
        pa = masked_chance(over, m)
        for b in FIXED_TOTAL_MARKS:
            t_over = T > b
            hit = ((y > a) & (ty > b)).astype(float)[ok]
            ps = {"joint": masked_chance(over & t_over, m)[ok],
                  "product of single chances": (pa * masked_chance(t_over, m))[ok]}  # fmt: skip
            pool["hit"].append(hit)
            for name, p in ps.items():
                pool[name].append(p)
                out.append({"player mark": a, "total mark": b, "method": name,
                            **chance_scores(p, hit)})  # fmt: skip
    hit = np.concatenate(pool["hit"])
    for name in ("joint", "product of single chances"):
        out.append({"player mark": np.nan, "total mark": np.nan, "method": name,
                    **chance_scores(np.concatenate(pool[name]), hit)})  # fmt: skip
    return pd.DataFrame(out)


def likelihood_scores(tidy: Path, rows, d: dict, mask) -> pd.DataFrame:
    """Double-double, triple-double and the ladder: the chain's chance against likelihoods."""
    lk = pd.read_parquet(tidy / "likelihood_check_validation.parquet")
    lk = lk.astype({"espn_game_id": str, "espn_player_id": str})
    pos = pd.Series(np.arange(len(rows)), index=rows.espn_game_id + "|" + rows.pid)
    lk["r"] = pos.reindex(lk.espn_game_id + "|" + lk.espn_player_id).to_numpy()
    lk = lk.dropna(subset=["r"])
    lk["r"] = lk.r.astype(int)
    n10 = sum((d[s] >= 10).astype(np.int8) for s in ("pts", "reb", "ast"))
    lk["chain"] = np.nan
    for series in lk.series.unique():
        m = (lk.series == series).to_numpy()
        r = lk.r.to_numpy()[m]
        if series in ("double_double", "triple_double"):
            ev = n10 >= (2 if series == "double_double" else 3)
            lk.loc[m, "chain"] = masked_chance(ev, mask)[r]
            continue
        k = lk.at_least.to_numpy()[m]
        ch = np.zeros(m.sum())
        for mark in np.unique(k):
            sel = k == mark
            ch[sel] = masked_chance(d[series] >= mark, mask)[r[sel]]
        lk.loc[m, "chain"] = ch
    out = []
    for series, g in lk.groupby("series", sort=False):
        y = g.happened.to_numpy(float)
        for name, col in (("whole chain", "chain"), ("likelihoods (version B)", "chance"),
                          ("base rate", "base_rate")):  # fmt: skip
            out.append({"series": series, "method": name,
                        **chance_scores(g[col].to_numpy(float), y)})  # fmt: skip
    return pd.DataFrame(out)


def player_check(rows, d: dict, mask, rule_stats: dict | None, rho_pairs: float) -> dict:
    """Means, spreads, tails per player-game (every row weighs the same), minutes, churn."""
    w = mask / np.maximum(mask.sum(axis=1, keepdims=True), 1)

    def avg(v):
        return float((v * w).sum() / w.sum())

    out = {}
    for s in ["pts", "reb", "ast", "fg3m", "minutes"]:
        out[f"{s} per player-game"] = avg(d[s])
    for s in ["pts", "reb", "ast", "fg3m", "minutes"]:
        out[f"sd of {s}"] = avg((d[s] - out[f"{s} per player-game"]) ** 2) ** 0.5
    out["pts 20 or more, share"] = avg(d["pts"] >= 20)
    out["pts 30 or more, share"] = avg(d["pts"] >= 30)
    out["reb 10 or more, share"] = avg(d["reb"] >= 10)
    out["ast 10 or more, share"] = avg(d["ast"] >= 10)
    out["fg3m 4 or more, share"] = avg(d["fg3m"] >= 4)
    n10 = sum((d[s] >= 10).astype(int) for s in ("pts", "reb", "ast"))
    out["double-double, share"] = avg(n10 >= 2)
    out["triple-double, share"] = avg(n10 >= 3)
    out["teammates' points, correlation (top five; real: ahead model misses)"] = rho_pairs
    if rule_stats is not None:
        st = rule_stats
        out["new five, share of team possessions (not period starts)"] = st["new fives"] / (
            st["team possessions"] - st["period starts"])  # fmt: skip
        out["run of one five (possessions)"] = st["team possessions"] / (
            st["new fives"] + st["new fives at period starts"])  # fmt: skip
    return out


def real_check(rows: pd.DataFrame, pairs_real: float) -> dict:
    one = np.ones((len(rows), 1), bool)
    d = {s: rows[s].to_numpy(float)[:, None] for s in ["pts", "reb", "ast", "fg3m", "minutes"]}
    return player_check(rows, d, one, None, pairs_real)


def ingame_scores(tidy: Path, rows: pd.DataFrame, d: dict, minute: int,
                  mask: np.ndarray | None = None) -> pd.DataFrame:  # fmt: skip
    """The chain from the real state after minute against the saved in-game models, on the
    rows they share with the walk rows: median miss, pinball (also with every model's quantiles
    rounded to whole numbers), inside 10-90 of the final. mask (rows, sims): the simulated
    games each row is read on (nbaprops.gamenet's roster known at the checkpoint); default
    all."""
    keys = ["espn_game_id", "espn_player_id"]
    ig = pd.read_parquet(
        tidy / "ingame_predictions.parquet",
        filters=[("season", "==", ct.HELD), ("checkpoint", "==", minute)],
    )
    ig = ig.astype({"espn_game_id": str, "espn_player_id": str})
    want = [f"{m}__{t}__{c}" for m in IG_POSS for t in IG_TARGETS for c in QN]
    pp = pd.read_parquet(
        tidy / "possession_predictions.parquet",
        columns=[*keys, *want],
        filters=[("season", "==", ct.HELD), ("read_minute", "==", minute)],
    )
    pp = pp.astype({"espn_game_id": str, "espn_player_id": str})
    base = rows[["espn_game_id", "pid"]].rename(columns={"pid": "espn_player_id"})
    base["r"] = np.arange(len(rows))
    if mask is None:
        mask = np.ones((len(rows), next(iter(d.values())).shape[1]), bool)
    m = base.merge(ig, on=keys).merge(pp, on=keys)
    r = m.r.to_numpy()
    out = []
    for t, fc in IG_TARGETS.items():
        y = m[fc].to_numpy(float)
        meth = {}
        med, q, mean = cs.summarise(d[t][r], mask[r])
        meth["whole chain"] = (q, mean)
        for mod in IG_SAVED + IG_POSS:
            meth[mod] = (m[[f"{mod}__{t}__{c}" for c in QN]].to_numpy(float), None)
        meth["ck_ens"] = ((meth["boosted"][0] + meth["network"][0]) / 2, None)
        for name, (qq, mn) in meth.items():
            out.append({"minute": minute, "target": t, "model": name, "rows": len(r),
                        "median miss": float(np.abs(y - qq[:, cp.MEDIAN]).mean()),
                        "pinball": ct.pinball(y, qq),
                        # the chain's quantiles are (nearly) whole numbers, which pinball favours
                        # on small counts; rounding every model's quantiles puts them alike
                        "pinball, quantiles rounded": ct.pinball(y, np.round(qq)),
                        "inside 10-90": float(((y >= qq[:, 1]) & (y <= qq[:, 17])).mean()),
                        "mean miss, mean point": float(np.abs(y - mn).mean()) if mn is not None
                        else np.nan})  # fmt: skip
    return pd.DataFrame(out)
