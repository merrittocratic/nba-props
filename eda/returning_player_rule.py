"""The returning-player rule, measured on 2024-25 (catalog F9). MEASURE ONLY: nothing under src/
changes, Steve chooses a rule after seeing the numbers.

    uv run --group model python eda/returning_player_rule.py [--tidy-dir data/tidy_long]
        [--view-dir data/sameday/tidy_view] [--out-dir data/returning_rule] [--draws 2000]

The gap. nbaprops.upcoming.rotation_table gives a player a forecast row only if his latest game
was for this team and he played in 3 of the team's last 10 games (rule A). A regular back from a
long absence gets no row for his first games back.

Rules, each read with history before the game's tip only (a team-game's earlier games; the
latest game of a player is the latest one he PLAYED before this tip, as rotation_table has it):
  A  the current rule.
  B  A or (latest game for this team and he played the team's last game).
  C  A or (latest game for this team and he played 1 of the team's last 3 games).
  D  A or (latest game for this team, 10 or more starts for it this season, and not listed Out or
     Doubtful on the NBA injury report known the day before: the latest report printed by 11:59
     PM ET on the day before the game's Eastern date, sameday.report_cut("eve"), the cut of
     catalog Part Q). A team with no usable report at that cut (none carrying the game, or
     "not yet submitted") has nobody ruled out. The candidate must also be a row the table
     could hold (he appeared in the team's last 20 games, rotation_table's window); players
     outside that window who played are counted separately.
  Dn D without the injury condition, for comparison.
Season 2025, season_type 2 only (26,331 played player-games). History includes earlier seasons
and playoffs, as upcoming's history does (wide.load). "First game back" is a player whose latest
game was for this team and who did not play its previous game; a player whose latest game was
for another team (or who is new) is his own group and is not counted as a first game back.
upcoming cuts history at the as-of day, not at the tip: with the day cut rule A gives 33,027
rows, 23 more than here, none of them a player who played (a traded player whose new team
tipped earlier the same evening).

Forecast quality, no refit: data/tidy_long/walkforward_ahead_tuned.parquet (the frozen ahead
model's out-of-sample predictions, season 2025 fold validation) for the player-games that were
played. Mean absolute miss and mean signed error (prediction minus outcome) for minutes, points,
rebounds, assists and threes, by group, and the difference from rule A's rows with a bootstrap
interval over game days (seed 42, 1,000 draws, 95%). Ranges: nbaprops.simulate version A, fitted
on the walk fold and drawn for the validation rows (2,000 draws, seed simulate.SEED), as
nbaprops.gamesim does; "inside 10-90" is quantile_report's randomised position, as
simulate.score_table has it, for minutes and points.

Expectation (written before the first run; it gates nothing):
  * rule A misses more than 3% of played player-games (the plan expected under 3%; a sizing count
    gave 8.6%: 26,331 played, 24,073 covered), mostly first games back and players whose latest
    game was for another team;
  * the rows B, C and D add miss minutes by more than ordinary rows: about 5.5 to 6.5 minutes of
    mean miss against about 4.7 for rows A covers;
  * the forecast for them runs high on minutes (prediction above outcome, a positive signed
    error), because a returning player's minutes are often limited;
  * their ranges cover under 80% inside 10-90 on minutes and on points;
  * first-game-back rows are the worst group on every one of those.

Caveats, said plainly:
  * predictions exist only for players who played, so a row that did not play has no score; the
    "rows given that did not play" are the cost of a rule in a different sense (a forecast for a
    player who sat);
  * walk-forward rows use features as of the game day, which equal upcoming's rows only for a
    team's first scheduled game of the as-of day (upcoming.compare_with_wide);
  * 2024-25 is the season the kept lists were chosen on; no later season is read or scored;
  * players whose latest game was for another team (traded) are a separate gap no candidate
    fixes (rotation_table's `mine`);
  * adding a player to the roster also changes the teammate-style features of the others in
    upcoming.build_rows (the roster goes into wide.build as future players); this script does
    not rebuild rows, so it does not measure that.
"""

from __future__ import annotations

import argparse
import resource
import time
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gamefeatures, sameday, simulate, wide
from nbaprops.statmodel import STATS, VALIDATION
from nbaprops.upcoming import LEFT_OUT_WINDOW, ROTATION_GAMES, ROTATION_WINDOW

SEED = 42
BOOT = 1000
SERIES = ["minutes", *STATS]  # pts, reb, ast, fg3m
STARTS = 10  # rule D: starts for the team this season
RULES = ["A", "B", "C", "D", "Dn"]
RULE_TEXT = {
    "A": "A current (3 of last 10)",
    "B": "B or played last game",
    "C": "C or played 1 of last 3",
    "D": "D or 10+ starts, not out on the day-before report",
    "Dn": "Dn or 10+ starts (no injury test)",
}


# --------------------------------------------------------------------------- the rows


def candidate_rows(games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """One row per (2024-25 regular-season team-game, player in the team's last-20-game pool or
    who played that night): the rule flags, built from games before the tip only."""
    g = games[["espn_game_id", "tip_utc", "season", "season_type"]]
    box = box.merge(g, on="espn_game_id")
    box["played"] = ~box.did_not_play.astype(bool) & box.minutes.notna()
    pl = box[box.played].sort_values(["tip_utc", "espn_game_id"], kind="stable")
    ptips: dict = {}
    pteams: dict = {}
    for pid, tip, team in zip(pl.espn_player_id, pl.tip_utc, pl.team, strict=True):
        ptips.setdefault(pid, []).append(tip)
        pteams.setdefault(pid, []).append(team)
    tg = (
        box[["espn_game_id", "team", "tip_utc", "season", "season_type"]]
        .drop_duplicates()
        .sort_values(["tip_utc", "espn_game_id"], kind="stable")
    )
    who = {k: set(v) for k, v in pl.groupby(["espn_game_id", "team"]).espn_player_id}
    starters = {
        k: set(v)
        for k, v in pl[pl.starter.astype(bool)].groupby(["espn_game_id", "team"]).espn_player_id
    }
    rows = []
    for team, sub in tg.groupby("team"):
        gids = sub.espn_game_id.tolist()
        tips = sub.tip_utc.tolist()
        seas = sub.season.tolist()
        typ = sub.season_type.tolist()
        for i in range(LEFT_OUT_WINDOW, len(gids)):
            if seas[i] != VALIDATION or typ[i] != 2:
                continue
            prev = [who.get((gids[j], team), set()) for j in range(i - LEFT_OUT_WINDOW, i)]
            pool = set().union(*prev)
            today = who.get((gids[i], team), set())
            season_prev = [j for j in range(i) if seas[j] == VALIDATION]
            starts_by: dict = {}
            for j in season_prev:
                for p in starters.get((gids[j], team), ()):
                    starts_by[p] = starts_by.get(p, 0) + 1
            for pid in pool | today:
                times = ptips[pid]
                k = bisect_left(times, tips[i])  # his played games before this tip
                mine = k > 0 and pteams[pid][k - 1] == team
                p10 = sum(pid in s for s in prev[-ROTATION_WINDOW:])
                p3 = sum(pid in s for s in prev[-3:])
                rows.append(
                    {
                        "espn_game_id": gids[i],
                        "team": team,
                        "tip_utc": tips[i],
                        "espn_player_id": pid,
                        "played": pid in today,
                        "in_pool": pid in pool,
                        "mine": mine,
                        "p1": pid in prev[-1],
                        "p3": p3,
                        "p10": p10,
                        "starts": starts_by.get(pid, 0),
                    }
                )
    d = pd.DataFrame(rows)
    d["first_back"] = ~d.p1
    return d


def day_before_outs(d: pd.DataFrame, view_dir: Path) -> tuple[pd.Series, dict]:
    """True where the NBA report at 11:59 PM ET the day before lists the player Out or Doubtful.
    The reports are sameday.load_reports(view_dir), cut at 2025-06-30."""
    rep = sameday.load_reports(view_dir)
    tgs = d[["espn_game_id", "team", "tip_utc"]].drop_duplicates().reset_index(drop=True)
    tgs["game_day"] = gamefeatures.eastern_date(tgs.tip_utc)
    tgs["cut_utc"] = sameday.report_cut("eve", tgs.tip_utc, tgs.game_day)
    chosen = sameday.choose_reports(rep, tgs)
    outs, unmatched = sameday.report_outs(rep, chosen)
    fallback = sameday.fallback_games(tgs, chosen)
    key = ["espn_game_id", "team", "espn_player_id"]
    have = pd.MultiIndex.from_frame(outs[key].astype(str))
    is_out = pd.MultiIndex.from_frame(d[key].astype(str)).isin(have)
    notes = {
        "team_games": len(tgs),
        "with_usable_report": len(tgs) - len(fallback),
        "without": len(fallback),
        "out_rows": len(outs),
        "unmatched_out_rows_in_archive": unmatched,
        "report_view": str(view_dir),
        "cut": "latest report printed by 11:59 PM ET the day before the game's Eastern date",
    }
    return pd.Series(is_out, index=d.index), notes


def add_rules(d: pd.DataFrame, is_out: pd.Series) -> pd.DataFrame:
    d = d.copy()
    d["A"] = d.mine & (d.p10 >= ROTATION_GAMES)
    d["B"] = d.A | (d.mine & d.p1)
    d["C"] = d.A | (d.mine & (d.p3 >= 1))
    starter = d.mine & (d.starts >= STARTS) & d.in_pool
    d["D"] = d.A | (starter & ~is_out)
    d["Dn"] = d.A | starter
    d["is_out"] = is_out
    d["D_wide_extra"] = d.mine & (d.starts >= STARTS) & ~d.in_pool & ~is_out  # outside the table
    return d


# --------------------------------------------------------------------------- counts


def rule_counts(d: pd.DataFrame) -> pd.DataFrame:
    played = d.played
    rows = []
    for r in RULES:
        m = d[r]
        rows.append(
            {
                "rule": RULE_TEXT[r],
                "rows_given": int(m.sum()),
                "played": int((m & played).sum()),
                "did_not_play": int((m & ~played).sum()),
                "share_did_not_play": float((m & ~played).sum() / max(m.sum(), 1)),
                "played_missed": int((played & ~m).sum()),
                "share_of_played_missed": float((played & ~m).sum() / played.sum()),
            }
        )
    return pd.DataFrame(rows)


def add_counts(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in RULES[1:]:
        add = d[d[r] & ~d.A]
        for label, sel in (
            ("all added", add),
            ("first game back", add[add.first_back]),
            ("others (played the previous game)", add[~add.first_back]),
        ):
            rows.append(
                {
                    "rule": RULE_TEXT[r],
                    "added rows": label,
                    "rows": len(sel),
                    "played": int(sel.played.sum()),
                    "did_not_play": int((~sel.played).sum()),
                    "share_played": float(sel.played.mean()) if len(sel) else np.nan,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ranges


def ahead_ranges(tidy: Path, draws: int) -> pd.DataFrame:
    """Walk-forward ahead rows of the validation season with q10 and q90 of version A, minutes
    and points (simulate.simulate, parameters fitted on the walk fold, as gamesim)."""
    wf = pd.read_parquet(tidy / "walkforward_ahead_tuned.parquet")
    wf = wf[wf.season <= VALIDATION].reset_index(drop=True)
    params = simulate.fit_params(wf)
    val = wf[wf.fold == "validation"].reset_index(drop=True)
    q = simulate.simulate(params, val, draws, False)
    out = val[["espn_game_id", "espn_player_id", "minutes", *STATS, "pred_minutes"]].copy()
    out = out.join(val[[f"pred_{s}" for s in STATS]])
    for s in ("minutes", "pts"):
        out[f"pos_{s}"] = quantile_report_pos(out[s].to_numpy(float), q[s])
        out[f"q10_{s}"] = q[s][:, 1]
        out[f"q90_{s}"] = q[s][:, 17]
    out["espn_game_id"] = out.espn_game_id.astype(str)
    out["espn_player_id"] = out.espn_player_id.astype(str)
    return out


def quantile_report_pos(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The randomised cdf position quantile_report uses for a count (integer=True)."""
    from nbaprops.quantiles import cdf_at

    below, above = cdf_at(q, y - 0.5), cdf_at(q, y + 0.5)
    below = np.where(y <= 0, 0.0, below)
    return below + np.random.default_rng(SEED).uniform(size=len(y)) * (above - below)


# --------------------------------------------------------------------------- scores


def groups_of(p: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks over the played, predicted rows."""
    g = {
        "A covers": p.A,
        "A misses": ~p.A,
        # the three parts of A's misses do not overlap: a player new to the team did not play
        # its previous game either, so he is kept out of "first game back"
        "A misses, first game back": ~p.A & p.mine & p.first_back,
        "A misses, played previous game": ~p.A & p.mine & ~p.first_back,
        "A misses, not his latest team": ~p.A & ~p.mine,
        "first game back (all rows)": p.mine & p.first_back,
    }
    for r in RULES[1:]:
        add = p[r] & ~p.A
        g[f"{r} adds"] = add
        g[f"{r} adds, first game back"] = add & p.first_back
        g[f"{r} adds, others"] = add & ~p.first_back
    return {k: np.asarray(v, bool) for k, v in g.items()}


def boot_weights(n_days: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=BOOT).astype(float)


def mean_diff_ci(day: np.ndarray, n_days: int, w: np.ndarray, x: np.ndarray, m: np.ndarray,
                 base: np.ndarray) -> tuple[float, float, float]:  # fmt: skip
    """Mean of x over mask m minus mean over mask base; 95% interval, bootstrap over game days."""

    def per_day(mask):
        n = np.bincount(day[mask], minlength=n_days).astype(float)
        s = np.bincount(day[mask], weights=x[mask], minlength=n_days)
        return n, s

    ng, sg = per_day(m)
    nb, sb = per_day(base)
    point = x[m].mean() - x[base].mean() if m.any() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ sg) / (w @ ng) - (w @ sb) / (w @ nb)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if m.any() else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


def score_groups(p: pd.DataFrame) -> pd.DataFrame:
    day, days = pd.factorize(gamefeatures.eastern_date(p.tip_utc))
    w = boot_weights(len(days))
    groups = groups_of(p)
    base = groups["A covers"]
    rows = []
    for gname, m in groups.items():
        for s in SERIES:
            pred = p["pred_minutes" if s == "minutes" else f"pred_{s}"].to_numpy(float)
            y = p[s].to_numpy(float)
            err = pred - y
            ab = np.abs(err)
            rec = {"group": gname, "series": s, "n": int(m.sum())}
            if m.any():
                rec["mean_actual"] = float(y[m].mean())
                rec["mean_pred"] = float(pred[m].mean())
                rec["mean_miss"] = float(ab[m].mean())
                rec["bias_pred_minus_actual"] = float(err[m].mean())
                d, lo, hi = mean_diff_ci(day, len(days), w, ab, m, base)
                rec |= {"miss_diff_vs_A": d, "miss_lo": lo, "miss_hi": hi}
                d, lo, hi = mean_diff_ci(day, len(days), w, err, m, base)
                rec |= {"bias_diff_vs_A": d, "bias_lo": lo, "bias_hi": hi}
            if s in ("minutes", "pts") and m.any():
                pos = p[f"pos_{s}"].to_numpy(float)
                inside = ((pos >= 0.1) & (pos < 0.9)).astype(float)
                rec["inside_10_90"] = float(inside[m].mean())
                rec["below_10"] = float((pos[m] < 0.1).mean())
                rec["above_90"] = float((pos[m] >= 0.9).mean())
                d, lo, hi = mean_diff_ci(day, len(days), w, inside, m, base)
                rec |= {"inside_diff_vs_A": d, "inside_lo": lo, "inside_hi": hi}
            rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- output


def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float | np.floating):
                cells.append("" if pd.isna(v) else format(v, fmt.get(c, ".3f")))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def summary(counts, adds, scores, notes, extra) -> str:
    def pick(series, cols):
        t = scores[scores.series == series][["group", "n", *cols]]
        return t.reset_index(drop=True)

    parts = ["# Returning-player rule, 2024-25 regular season (catalog F9)\n"]
    parts.append("Measure only. Nothing under src/ changed.\n")
    parts.append("## Rows each rule gives\n" + md_table(counts, {"share_did_not_play": ".1%",
                 "share_of_played_missed": ".1%"}) + "\n")  # fmt: skip
    parts.append(
        "## Rows each rule adds beyond A\n" + md_table(adds, {"share_played": ".0%"}) + "\n"
    )
    for s in SERIES:
        cols = [
            "mean_actual",
            "mean_pred",
            "mean_miss",
            "bias_pred_minus_actual",
            "miss_diff_vs_A",
            "miss_lo",
            "miss_hi",
        ]
        if s in ("minutes", "pts"):
            cols += ["inside_10_90", "below_10", "above_90", "inside_diff_vs_A"]
        parts.append(f"## {s}: mean miss, bias (prediction minus outcome), inside 10-90\n"
                     + md_table(pick(s, cols), {"inside_10_90": ".3f"}) + "\n")  # fmt: skip
    parts.append("## Notes\n" + "\n".join(f"- {k}: {v}" for k, v in {**notes, **extra}.items()))
    return "\n".join(parts) + "\n"


def make_figure(scores: pd.DataFrame, out: Path) -> None:
    try:
        import plotly.express as px
    except ImportError:
        return
    t = scores[(scores.series == "minutes") & scores.mean_miss.notna()]
    fig = px.bar(t, x="group", y="mean_miss", text=t.mean_miss.round(2),
                 title="Minutes: mean miss of the ahead model, 2024-25 regular season")  # fmt: skip
    fig.update_layout(yaxis_title="minutes (mean of |prediction - outcome|)", xaxis_title="")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--view-dir", type=Path, default=Path("data/sameday/tidy_view"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/returning_rule"))
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # wide.load's own filter (regular season, play-in, playoffs, real clubs), without plays
    games, box, *_ = wide.prepare(
        pd.read_parquet(args.tidy_dir / "games.parquet"),
        pd.read_parquet(args.tidy_dir / "box_scores.parquet"),
        None, None, None,
    )  # fmt: skip
    games = games[games.season <= VALIDATION]
    box = box[box.espn_game_id.isin(set(games.espn_game_id))]
    d = candidate_rows(games, box)
    is_out, rep_notes = day_before_outs(d, args.view_dir)
    d = add_rules(d, is_out)
    d["espn_game_id"] = d.espn_game_id.astype(str)
    d["espn_player_id"] = d.espn_player_id.astype(str)
    print(f"candidate rows {len(d):,}; played {int(d.played.sum()):,}")
    counts, adds = rule_counts(d), add_counts(d)
    print("\nRows each rule gives\n" + counts.to_string(float_format="{:.3f}".format))
    print("\nRows each rule adds beyond A\n" + adds.to_string(float_format="{:.3f}".format))

    rng_rows = ahead_ranges(args.tidy_dir, args.draws)
    played = d[d.played]
    p = played.merge(rng_rows, on=["espn_game_id", "espn_player_id"], how="left", indicator=True)
    no_pred = int((p._merge == "left_only").sum())
    wf_rows = len(rng_rows)
    p = p[p._merge == "both"].drop(columns="_merge").reset_index(drop=True)
    # the walk-forward file also holds playoff rows: only the regular season rows were merged
    extra = {
        "played player-games (regular season)": int(d.played.sum()),
        "of them with a walk-forward prediction": len(p),
        "played rows without a prediction": no_pred,
        "walk-forward validation rows (all, incl. playoffs)": wf_rows,
        "played rows outside the 20-game table that D could add (10+ starts, not out)": int(
            (played.D_wide_extra).sum()
        ),
        "played rows outside the table with 10+ starts, any": int(
            (played.mine & (played.starts >= STARTS) & ~played.in_pool).sum()
        ),
        "A misses, did not play the team's previous game (his latest game was for this team)": int(
            (played.mine & ~played.A & played.first_back).sum()
        ),
        "A misses, played the previous game (latest game for this team)": int(
            (played.mine & ~played.A & ~played.first_back).sum()
        ),
        "A misses, latest game for another team or first for this one": int(
            (~played.mine & ~played.A).sum()
        ),
        "injury report cut": rep_notes["cut"],
        "report view": rep_notes["report_view"],
        "team-games with a usable report at the cut": (
            f"{rep_notes['with_usable_report']} of {rep_notes['team_games']}"
        ),
        "rows the report lists Out or Doubtful": int(d.is_out.sum()),
    }
    scores = score_groups(p)
    print("\nMinutes and points by group")
    show = scores[scores.series.isin(["minutes", "pts"])]
    print(show.to_string(float_format="{:.3f}".format))

    counts.to_csv(args.out_dir / "rule_counts.csv", index=False)
    adds.to_csv(args.out_dir / "rule_adds.csv", index=False)
    scores.to_csv(args.out_dir / "scores.csv", index=False)
    d.to_parquet(args.out_dir / "rows.parquet", index=False)
    (args.out_dir / "summary.md").write_text(summary(counts, adds, scores, rep_notes, extra))
    make_figure(scores, Path("eda/figures/returning_rule_minutes_miss.html"))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    print(f"\nwrote {args.out_dir}; {time.time() - t0:.0f} s, peak {peak:.1f} GB")


if __name__ == "__main__":
    main()
