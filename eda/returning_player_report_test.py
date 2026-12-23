"""A positive test for the returning regular's forecast row, on game day (catalog F9, second
part; measure only, no refit, nothing under src/ reads this).

    uv run --group model python eda/returning_player_report_test.py
        [--rows data/returning_rule/rows.parquet] [--view-dir data/sameday/tidy_view]
        [--tidy-dir data/tidy_long] [--out-dir data/returning_rule]

Run eda/returning_player_rule.py first: this reads its row table (one row per team-game and
player of the 2024-25 regular season, with the rule flags and whether he played).

Question (Steve, 2026-12-23). Rule D of F9 gave a row to a regular (10+ starts for the team
this season, in its last 20 games) who is "not listed Out or Doubtful". That only removes
players known to be out, and 71% of the rows it added beyond rules A and B were players who
sat. Steve's point: before forecasting such a player, something should say he is coming back.
The NBA injury report is the only such thing before the starting five, and it exists only
from the evening before, so this is a game-day test, not a days-ahead one.

Who is measured. The returning regulars: latest game for this team, 10+ starts for it this
season, appeared in its last 20 games, and not covered by rule A (3 of the last 10) or B
(played the team's last game). For each of three report cuts (sameday.report_cut: "eve" is
11:59 PM ET the day before, "six" is 6 hours before tip, "last" is 30 minutes before tip) the
player's state on the latest report printed by the cut: Out, Doubtful, Questionable, Probable,
Available, "not on the report" (his team has submitted and he is not listed, which under the
NBA's rules means available), or "no report" (none carries the game yet, or his team has not
submitted).

Tests compared, per cut:
  weak      not Out or Doubtful (rule D as first built; no report counts as passing)
  cleared   Probable, Available, or not on a submitted report
  cleared+Q cleared, or Questionable
Per test: rows given, how many played, how many sat, and how many of the returning regulars
who played get no row. The ahead model's minutes miss on the rows that played (walk-forward
predictions, as F9) is shown with the row count; the groups are small.

Expected (written before the first run, 2026-12-23; gates nothing): under "cleared" the share
of rows that sat falls from about 71% to between 30% and 50%, and most of the 69 first games
back that the weak test caught are kept at the six-hour and last cuts, fewer at the evening
cut (24% of rows are on teams that have not reported by then, catalog Part O). Questionable
plays about half the time (46% in Part O), so "cleared+Q" adds rows that sit about as often as
they play.

Read with care: 2024-25 only (the season the kept lists were chosen on); a few hundred rows;
the live page would read these states from the live NBA report (nbaprops.gamedaylive), which
this does not test; players out for more than the team's last 20 games are outside the group
(counted in a note from the rows that played).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import gamefeatures, sameday

STARTS = 10
CUTS = ("eve", "six", "last")
STATES = ["Out", "Doubtful", "Questionable", "Probable", "Available", "not on the report",
          "no report"]  # fmt: skip
TESTS = {
    "weak (not Out or Doubtful)": ["Questionable", "Probable", "Available", "not on the report",
                                   "no report"],
    "cleared (Probable, Available, or not on a submitted report)": [
        "Probable", "Available", "not on the report"],
    "cleared+Q (cleared, or Questionable)": [
        "Questionable", "Probable", "Available", "not on the report"],
}  # fmt: skip
KEY = ["espn_game_id", "team", "espn_player_id"]


def states_at(d: pd.DataFrame, rep: pd.DataFrame, cut: str) -> pd.Series:
    """The player's state on the latest report printed by the cut, for every row of d."""
    tgs = d[["espn_game_id", "team", "tip_utc"]].drop_duplicates().reset_index(drop=True)
    tgs["game_day"] = gamefeatures.eastern_date(tgs.tip_utc)
    tgs["cut_utc"] = sameday.report_cut(cut, tgs.tip_utc, tgs.game_day)
    chosen = sameday.choose_reports(rep, tgs)
    usable = chosen[~chosen.nys]
    listed = usable[["espn_game_id", "team", "report_stamp", "game_date"]].merge(
        rep.loc[rep.pid.notna(), ["report_stamp", "game_date", "team", "pid", "status"]],
        on=["report_stamp", "game_date", "team"],
    )
    listed = listed.assign(espn_player_id=listed.pid.astype(str))
    listed = listed.drop_duplicates(KEY, keep="last")[[*KEY, "status"]]
    m = d[KEY].merge(usable[["espn_game_id", "team"]].assign(has=True), how="left")
    m = m.merge(listed, on=KEY, how="left")
    state = np.where(m.has.isna(), "no report", m.status.fillna("not on the report"))
    return pd.Series(state, index=d.index)


def line(rows: pd.DataFrame, label: str, total_played: int) -> dict:
    played = rows[rows.played]
    return {
        "group": label,
        "rows": len(rows),
        "played": len(played),
        "sat": len(rows) - len(played),
        "share_sat": (len(rows) - len(played)) / len(rows) if len(rows) else np.nan,
        "played_without_a_row": total_played - len(played),
        "minutes_miss_when_played": played.miss.mean() if len(played) else np.nan,
        "minutes_bias_when_played": played.err.mean() if len(played) else np.nan,
    }


def md(df: pd.DataFrame) -> str:
    def cell(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else (f"{v:.0%}" if 0 <= v <= 1 else f"{v:.2f}")
        return str(v)

    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in r) + " |" for r in df.to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=Path("data/returning_rule/rows.parquet"))
    ap.add_argument("--view-dir", type=Path, default=Path("data/sameday/tidy_view"))
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/returning_rule"))
    args = ap.parse_args()

    d = pd.read_parquet(args.rows)
    for c in ("espn_game_id", "espn_player_id"):
        d[c] = d[c].astype(str)
    wf = pd.read_parquet(args.tidy_dir / "walkforward_ahead_tuned.parquet")
    wf = wf[wf.season == 2025][["espn_game_id", "espn_player_id", "minutes", "pred_minutes"]]
    for c in ("espn_game_id", "espn_player_id"):
        wf[c] = wf[c].astype(str)
    d = d.merge(wf, on=["espn_game_id", "espn_player_id"], how="left")
    d["err"] = d.pred_minutes - d.minutes
    d["miss"] = d.err.abs()

    regular = d.mine & (d.starts >= STARTS)
    group = d[regular & d.in_pool & ~d.A & ~d.p1].copy()
    far = d[regular & ~d.in_pool & d.played]
    total_played = int(group.played.sum())
    print(
        f"returning regulars not covered by A or B: {len(group):,} rows, {total_played} played,"
        f" {len(group) - total_played:,} sat ({1 - group.played.mean():.0%})"
    )
    print(f"outside the group (out for more than the last 20 team games) and played: {len(far)}")

    rep = sameday.load_reports(args.view_dir)
    by_state, by_test = [], []
    for cut in CUTS:
        group[f"state_{cut}"] = states_at(group, rep, cut)
        for s in STATES:
            part = group[group[f"state_{cut}"] == s]
            by_state.append({"cut": cut, **line(part, s, total_played)})
            by_state[-1].pop("played_without_a_row")
        for name, ok in TESTS.items():
            part = group[group[f"state_{cut}"].isin(ok)]
            by_test.append({"cut": cut, **line(part, name, total_played)})
    by_state, by_test = pd.DataFrame(by_state), pd.DataFrame(by_test)
    by_state = by_state.rename(columns={"group": "state on the report"})
    by_test = by_test.rename(columns={"group": "test"})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_state.to_csv(args.out_dir / "report_test_states.csv", index=False)
    by_test.to_csv(args.out_dir / "report_test_tests.csv", index=False)
    group.to_parquet(args.out_dir / "report_test_rows.parquet", index=False)
    text = (
        "# A positive test for the returning regular, 2024-25 regular season\n\n"
        f"Returning regulars not covered by rules A or B: {len(group):,} rows, {total_played}"
        f" played, {len(group) - total_played:,} sat. Cuts: eve = 11:59 PM ET the day before,"
        " six = 6 hours before tip, last = 30 minutes before tip. Minutes miss and bias"
        " (prediction minus outcome) are the ahead model's, on rows that played.\n\n"
        "## By the player's state on the report\n\n" + md(by_state) + "\n\n"
        "## By test\n\n" + md(by_test) + "\n\n"
        f"Outside the group (out for more than the team's last 20 games) and played: {len(far)}.\n"
    )
    (args.out_dir / "report_test_summary.md").write_text(text)
    with pd.option_context("display.width", 250, "display.max_columns", 20,
                           "display.float_format", "{:.2f}".format):  # fmt: skip
        print(by_state.to_string(index=False))
        print(by_test.to_string(index=False))


if __name__ == "__main__":
    main()
