"""Live row builder for the in-game shadow run (plan_ingame_live.md, step 6, build step 1).

From ONE stored live summary of ESPN's game page (as nbaprops.livegame stores it) and the
pre-game inputs, build for every player in the box score what the two in-game models read at
the feed's own clock:

- the checkpoint trees' row (nbaprops.ingamemodel.make_features reads it; "checkpoint" is the
  feed clock in game minutes, a continuous input), with the usual so-far counts and the last
  six game minutes (as eda/ingame_live_inputs.py rows_at builds them);
- the possession GRU's steps (nbaprops.possseq.build_game): a clock step at every third game
  minute before the feed clock, then one at the feed clock (the "stale" version of catalog T3),
  with the eight statics (pre-game forecasts, has_pregame, home, started).

The feed clock is the game clock of the newest play in the snapshot. The builder reads the plays
of the snapshot and its box score only: nothing from the finished game. Box minutes are not used
(they are whole numbers and lag); minutes so far come from the lineups rebuilt from the plays.

Two on-floor flags. `on_floor` follows the checkpoint table's rule (the stint that covers the
clock, start < clock <= end), so a substitution stamped at the feed clock's own second is not
in it; it is the models' input, as fitted and as scored in catalog T2 and T3. `on_floor_feed` is
the lineup after every play in the snapshot (livegame.floor_now's rule). Snapshots often end on
a substitution (the feed stops at dead balls): the two differ in 16.8% of the 3,730 captured
live snapshots, and against the after-the-game lineups all ten are right in 66.4% of snapshots
by on_floor and 81.2% by on_floor_feed (reviewed 2026-12-19).

Who is in the game. The roster is the snapshot's box score. Row kind (one per row):
"appeared" (has been on the floor, or has a play, or the feed's box shows him in), "listed"
(dressed, not yet in) and "no_pregame" (no pre-game forecast row for him: so-far counts are kept
and nothing should be forecast, no model has ever seen a missing pre-game input).
For the lineup rebuild the roster is the five box-score starters of each side plus anyone seen
in a play so far (never the box's did_not_play flag, which says "not yet" in a live box and
"never" in a final one), so a snapshot and the finished game cut at the same clock see the same
roster.

Past the scored range. The trees were fitted at checkpoints 6 to 42 and the GRU's clock steps
stop at 45; reads past minute 42 and in overtime are made and flagged (past_42, overtime), they
were never scored. In overtime the trees get the real clock with the share of the game left
clipped at 0 (tree_features); the range table is the nearest checkpoint's (nearest_checkpoint).

Moved here from eda/ingame_live_inputs.py (reader_stints, rows_at) and
eda/possession_live_inputs.py (reader_steps), behaviour unchanged; the EDA scripts import them.

Expected (written 2026-12-19, before the first run; gates nothing). Against rows rebuilt from
the finished game's own plays cut at the same clock: points, rebounds, assists and threes so
far equal in 99% or more of player rows, rows at quarter breaks identical, all ten on the floor
right in about 81% of reads (the feed's late substitutions). Checked by eda/ingame_live_rows.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GAME_MINUTES = 48
MIN_PLAYS = 2  # reader_steps needs two; fewer and a read returns None
MIN_CLOCK = 0.5  # game minutes: before 30 seconds of game clock nothing is read (as T2)
TABLE_CHECKPOINTS = [6, 12, 18, 24, 30, 36, 42]  # the keys of the published range tables
PRE = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m"]
KEYS = ["espn_game_id", "espn_player_id"]
SO_FAR_STATS = ["pts", "reb", "ast", "fg3m"]
KINDS = ("appeared", "listed", "no_pregame")
STATIC_COLUMNS = ["pred_minutes", "pred_pts", "pred_reb", "pred_ast", "pred_fg3m",
                  "has_pregame", "home", "started"]  # fmt: skip
ID_COLUMNS = ("player_id", "assist_id", "block_id", "steal_id", "sub_out_id")


# ---------------------------------------------------------------------------------------
# Moved from the EDA scripts (behaviour unchanged)


def reader_stints(gid: str, plays: pd.DataFrame, box0: pd.DataFrame) -> pd.DataFrame:
    """The lineups rebuilt from these plays alone (livegame.floor_now's rebuild, all stints)."""
    from nbaprops import lineups
    from nbaprops.livegame import MARK

    last = plays.iloc[[-1]].copy()
    for c in ("player_id", "assist_id", "block_id", "steal_id", "sub_out_id"):
        last[c] = None
    last["category"], last["type"], last["score_value"] = MARK, MARK, 0
    last["home"] = pd.array([pd.NA], dtype="boolean")
    both = pd.concat([plays.astype({"category": object, "type": object}), last])
    _, rows = lineups.game_stints(gid, both.reset_index(drop=True), box0)
    return pd.DataFrame(rows, columns=lineups.STINT_COLUMNS)


def rows_at(gid, visible, cut_minutes, box, box0, games) -> pd.DataFrame | None:
    """The checkpoint table's row block for one game at one cut, from the visible plays."""
    from nbaprops import ingame

    if len(visible) == 0:
        return None
    stints = reader_stints(gid, visible, box0)
    if stints.empty:
        return None
    marks = [cut_minutes] if cut_minutes <= 6 else [cut_minutes - 6, cut_minutes]
    t = ingame.build(visible, stints, box, games, checkpoints=marks)
    return t[t.checkpoint == cut_minutes]


def reader_steps(gid, visible, box0, players, marks, plays_cols):
    """Possession steps of one game from the visible plays only.

    Returns (x (P, T, 48) float16 up to and including the last clock step, so_far (P, 5)) or
    None if the reader has nothing to go on. marks: game minutes of the clock steps, increasing;
    the last one is the read."""
    from nbaprops import lineups, possessions, possseq
    from nbaprops.livegame import MARK

    if len(visible) < 2:
        return None
    last = visible.iloc[[-1]].copy()
    for c in ("player_id", "assist_id", "block_id", "steal_id", "sub_out_id"):
        last[c] = None
    last["category"], last["type"], last["score_value"] = MARK, MARK, 0
    last["home"] = pd.array([pd.NA], dtype="boolean")
    both = pd.concat([visible.astype({"category": object, "type": object}), last])
    both = both.reset_index(drop=True)
    stint_of, rows = lineups.game_stints(gid, both, box0)
    stints = pd.DataFrame(rows, columns=lineups.STINT_COLUMNS)
    if stints.empty:
        return None
    plays = visible.reset_index(drop=True).copy()
    plays["stint"] = stint_of[:-1]
    poss, ev, _ = possessions.build(plays, stints)
    if poss.empty:
        return None
    poss = poss.sort_values("possession").reset_index(drop=True)
    per = int(plays.period.iloc[-1])
    done = bool((plays.category.astype(str).eq("period_end") & (plays.period == per)).any())
    end_last = str(poss.ending.iloc[-1])
    if not done and end_last == "end_period":
        # finish() closed the possession in progress because the plays stop: hold it open
        poss.loc[poss.index[-1], "end_seconds"] = possessions.period_stop(per)
    elif end_last != "end_period" and not done:
        # the last possession ended and the next has begun but nobody has acted in it yet:
        # the other side has the ball since the last one ended (a possession with no action
        # is dropped by the builder, the stored sequence has it from the first action later)
        a = poss.iloc[-1]
        extra = {c: a[c] for c in ("period", "start_stint")}
        extra |= {"possession": int(a.possession) + 1, "start_seconds": float(a.end_seconds),
                  "end_seconds": possessions.period_stop(int(a.period)),
                  "offense_home": not bool(a.offense_home), "ending": "other"}  # fmt: skip
        poss = pd.concat([poss, pd.DataFrame([extra])], ignore_index=True)
    res = possseq.build_game(poss, ev, stints, players, marks)
    k = int(res["clk"][-1])
    x = res["x"][: k + 1].transpose(1, 0, 2).astype(np.float16)
    return x, res["so_far"][k]


# ---------------------------------------------------------------------------------------
# Small rules


def nearest_checkpoint(clock: float) -> int:
    """The published range table to use at a feed clock (game minutes): the nearest of the
    checkpoints 6, 12, ..., 42; a tie goes to the earlier one; under 6 is 6, over 42 is 42."""
    return min(TABLE_CHECKPOINTS, key=lambda c: (abs(c - clock), c))


def feed_minutes(game_seconds: float) -> float:
    """The feed clock in game minutes, never a hair below its own second. The checkpoint table
    cuts at minutes x 60 and keeps plays at or before the cut; seconds / 60 x 60 comes back just
    under the second for about 1 clock in 60 (492 s is one), which dropped the plays stamped at
    the feed clock's own second from the so-far counts. Moved up by the smallest float steps
    until minutes x 60 is not below the second."""
    c = float(game_seconds) / 60.0
    while c * 60.0 < game_seconds:
        c = float(np.nextafter(c, np.inf))
    return c


def sort_plays(plays: pd.DataFrame) -> pd.DataFrame:
    """Plays in game order (period, game clock, sequence), the order livegame.plays_frame gives."""
    keys = [c for c in ("period", "game_seconds", "sequence") if c in plays.columns]
    return plays.sort_values(keys, kind="stable").reset_index(drop=True)


def feed_clock(plays: pd.DataFrame) -> tuple[int, float] | None:
    """(period, game seconds) of the newest play, or None with no plays."""
    if len(plays) == 0:
        return None
    last = sort_plays(plays).iloc[-1]
    return int(last.period), float(last.game_seconds)


def cut_plays(plays: pd.DataFrame, period: int, game_seconds: float) -> pd.DataFrame:
    """Every play up to a clock: an earlier period, or this period at or before the second."""
    p = sort_plays(plays)
    return p[(p.period < period) | ((p.period == period) & (p.game_seconds <= game_seconds))]


def played_ids(plays: pd.DataFrame) -> set[str]:
    """Every player id named in these plays (actor, assist, block, steal, player going out)."""
    out: set[str] = set()
    for c in ID_COLUMNS:
        if c in plays.columns:
            out |= set(plays[c].dropna().astype(str))
    return out


def stint_box(box: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """The box score the lineup rebuild gets: minutes 0, and "did not play" for everyone who is
    neither a starter nor in a play so far (the roster rule of the module docstring)."""
    seen = played_ids(plays)
    starter = box.starter.fillna(False).astype(bool)
    on = starter | box.espn_player_id.astype(str).isin(seen)
    return box.assign(minutes=0.0, did_not_play=~on)


def build_box(box: pd.DataFrame) -> pd.DataFrame:
    """The box score ingame.build gets: every dressed player is a row (minutes 1, played)."""
    out = box.assign(minutes=1.0, did_not_play=False)
    for c in (
        "pts",
        "reb",
        "ast",
        "fg3m",
        "fg3a",
        "fgm",
        "fga",
        "ftm",
        "fta",
        "oreb",
        "dreb",
        "stl",
        "blk",
        "tov",
        "pf",
    ):
        if c in out.columns:  # a player not yet in has empty stats in a live box; unused here
            out[c] = out[c].fillna(0)
    return out


def games_stub(game: dict, box: pd.DataFrame) -> pd.DataFrame:
    """The one-row games table ingame.build reads for opponent, season and tip-off. Scores are
    unknown while the game is on and are left empty (final margin is never read)."""
    home = box[box.home]
    away = box[~box.home]
    return pd.DataFrame([{
        "espn_game_id": str(game["espn_game_id"]),
        "home_team": game.get("home_team") or (home.team.iloc[0] if len(home) else None),
        "away_team": game.get("away_team") or (away.team.iloc[0] if len(away) else None),
        "season": game.get("season"), "season_type": game.get("season_type"),
        "tip_utc": game.get("tip_utc"), "home_score": np.nan, "away_score": np.nan,
    }])  # fmt: skip


# ---------------------------------------------------------------------------------------
# The read


@dataclass
class LiveRead:
    """One snapshot's inputs for every player in its box score."""

    game_id: str
    period: int
    game_seconds: float  # the newest play's game clock
    clock: float  # the same in game minutes: the trees' "checkpoint"
    n_plays: int
    rows: pd.DataFrame  # one row per player (trees' inputs, so-far counts, kind, flags)
    statics: np.ndarray  # (P, 8) float32: the GRU's per-player inputs, rows' order
    marks: list[float]  # game minutes of the GRU's clock steps, the last is the read
    steps: np.ndarray | None  # (P, T, 48) float16, rows' order; None if the plays gave none
    so_far_steps: np.ndarray | None  # (P, 5) the GRU builder's own so-far (min, pts, reb, ast, 3pm)
    flags: dict = field(default_factory=dict)


def gru_marks(clock: float) -> list[float]:
    """The clock steps of the stale version (catalog T3): every third game minute before the
    feed clock, then one at the feed clock."""
    from nbaprops.possseq import CLOCK_MINUTES

    return [m for m in CLOCK_MINUTES if m < clock] + [clock]


def with_pregame(box: pd.DataFrame, pregame: pd.DataFrame | None) -> pd.DataFrame:
    """The box rows (one per player) with the five pre-game forecasts and any other column the
    caller keeps about them (source, as-of, run time) merged on espn_player_id."""
    out = box.assign(espn_player_id=box.espn_player_id.astype(str))
    out = out.drop_duplicates("espn_player_id")
    if pregame is None or len(pregame) == 0:
        for c in PRE:
            out[c] = np.nan
        return out
    pg = pregame.assign(espn_player_id=pregame.espn_player_id.astype(str))
    pg = pg.drop_duplicates("espn_player_id")
    for c in PRE:
        if c not in pg.columns:
            pg[c] = np.nan
    extra = [c for c in pg.columns if c != "espn_player_id" and c not in out.columns]
    return out.merge(pg[["espn_player_id", *extra]], on="espn_player_id", how="left")


def read_frames(
    gid: str,
    plays: pd.DataFrame,
    box: pd.DataFrame,
    game: dict,
    pregame: pd.DataFrame | None = None,
    *,
    upto: tuple[int, float] | None = None,
    use_box_flags: bool = True,
    with_steps: bool = True,
) -> LiveRead | None:
    """Inputs at the feed clock from plays and a box score (the frames livegame.plays_frame,
    livegame.box_frame and tidy.parse_summary's game row give).

    upto (period, game seconds) first cuts the plays at that clock, so a longer log can be read
    as of an earlier moment (used to set a snapshot beside the finished game). use_box_flags
    False ignores the box's did_not_play flag when deciding who has appeared (use it with a
    finished game's box, whose flag looks ahead). Returns None when the plays are too few, the
    clock is under MIN_CLOCK minutes, or no lineup can be rebuilt."""
    gid = str(gid)
    plays = sort_plays(plays)
    if upto is not None:
        plays = cut_plays(plays, *upto)
    if len(plays) < MIN_PLAYS or len(box) == 0:
        return None
    last = plays.iloc[-1]
    period, secs = int(last.period), float(last.game_seconds)
    if not np.isfinite(secs):
        return None
    clock = feed_minutes(secs)
    if clock <= MIN_CLOCK:
        return None
    box = with_pregame(box, pregame)
    sbox = stint_box(box, plays)
    games = games_stub(game, box)
    t = rows_at(gid, plays, clock, build_box(box), sbox, games)
    if t is None or t.empty:
        return None
    t = t.copy()
    t["espn_player_id"] = t.espn_player_id.astype(str)
    keep = box.drop_duplicates("espn_player_id").set_index("espn_player_id")
    t = t[t.espn_player_id.isin(keep.index)].reset_index(drop=True)
    # order: home side first, then by player id (the order of the stored sequences)
    t = t.sort_values(["home", "espn_player_id"], ascending=[False, True], kind="stable")
    ids = t.espn_player_id.to_numpy()
    b = keep.reindex(ids)
    seen = played_ids(plays)
    appeared = (t["min"].to_numpy(float) > 0) | np.isin(ids, list(seen))
    if use_box_flags:
        appeared = appeared | ~b.did_not_play.fillna(True).astype(bool).to_numpy()
    pre = b[PRE].to_numpy(float)
    has_pre = ~np.isnan(pre).any(axis=1)
    kind = np.where(~has_pre, "no_pregame", np.where(appeared, "appeared", "listed"))
    rows = t.drop(columns=[c for c in t.columns if c.startswith(("rest_", "final_"))]).copy()
    rows = rows.reset_index(drop=True)
    for c in PRE:
        rows[c] = b[c].to_numpy(float)
    for c in b.columns:
        if c not in rows.columns and c not in ("minutes", "did_not_play", "dnp_reason"):
            rows[c] = b[c].to_numpy()
    rows["kind"] = kind
    rows["appeared"] = appeared
    rows["has_pregame"] = has_pre
    rows["on_floor"] = rows.on_floor.astype(bool)
    # on_floor is the checkpoint rule (a stint that covers the clock: start < clock <= end), so
    # a substitution stamped at the feed clock's own second is not in it yet; that is what the
    # models were fitted and scored on. on_floor_feed is the lineup after every play the
    # snapshot holds (livegame.floor_now's rule), the flag to judge the feed's lineups by.
    live_stints = reader_stints(gid, plays, sbox)
    now_on: set[str] = set()
    if len(live_stints):
        end = live_stints.iloc[-1]
        now_on = set(map(str, end.home_players)) | set(map(str, end.away_players))
    rows["on_floor_feed"] = rows.espn_player_id.isin(now_on).to_numpy()
    rows["started"] = rows.started.astype(bool)
    rows["period"] = period
    rows["clock"] = clock
    rows["game_seconds"] = secs
    rows["past_42"] = bool(clock > 42.0)
    rows["overtime"] = bool(period > 4)
    rows["table_checkpoint"] = nearest_checkpoint(clock)
    rows["n_plays"] = len(plays)
    rows["checkpoint"] = clock
    statics = np.column_stack([
        np.where(has_pre[:, None], pre, 0.0),
        has_pre, rows.home.to_numpy(bool), rows.started.to_numpy(bool),
    ]).astype(np.float32)  # fmt: skip
    marks = gru_marks(clock)
    steps = so = None
    if with_steps:
        players = rows[["espn_player_id", "home"]].reset_index(drop=True)
        got = reader_steps(gid, plays, sbox, players, marks, None)
        if got is not None:
            steps, so = got
    return LiveRead(gid, period, secs, clock, len(plays), rows, statics, marks, steps, so)


def read_snapshot(
    summary: dict, pregame: pd.DataFrame | None = None, *, with_steps: bool = True
) -> LiveRead | None:
    """Inputs for every player of one stored live summary (ESPN's game summary json as
    nbaprops.livegame stores it) at the clock of its newest play. None when it has too few
    plays or nothing can be rebuilt. `pregame`: one row per player with espn_player_id and the
    five PRE columns (and any extra columns to keep on the rows, such as the forecast's source
    and run time); a player without a row is read as kind "no_pregame"."""
    from nbaprops.livegame import box_frame, plays_frame
    from nbaprops.tidy import parse_summary

    plays = plays_frame(summary)
    if len(plays) < MIN_PLAYS:
        return None
    box = box_frame(summary)
    if len(box) == 0:
        return None
    game = parse_summary(summary)[0]
    return read_frames(game["espn_game_id"], plays, box, game, pregame, with_steps=with_steps)


def tree_features(rows: pd.DataFrame) -> pd.DataFrame:
    """The trees' input matrix for a read's rows (nbaprops.ingamemodel.make_features), with the
    "left" columns' share of the game left clipped at 0 so overtime is not a negative amount."""
    from nbaprops import ingamemodel as im

    x = im.make_features(rows)
    share = np.clip((GAME_MINUTES - rows["checkpoint"].to_numpy(float)) / GAME_MINUTES, 0.0, None)
    for col in im.PRE:
        x[f"left_{col}"] = (rows[col].to_numpy(float) * share).astype("float32")
    return x[im.FEATURES]
