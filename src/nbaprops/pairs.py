"""Pair features for the wide table: what a player has done without the teammates who are
out tonight (EDA catalog entry D5).

The availability group already says how much is missing tonight (minutes, points and
shots of the rotation players who are out). These features say what that absence has
meant for THIS player before, from two kinds of history with each absent teammate:

    on/off     within earlier games both played: the player's per-36-minute rates with
               the teammate sitting minus with him also on the floor (needs the plays and
               stints tables)
    without    the player's per-game numbers in earlier games the teammate missed
               entirely, minus his numbers in games both played (box scores only)

Both are shrunk toward zero when there is little history, so a pair with no history
contributes nothing: an on/off change is multiplied by apart / (apart + 150) and by
together / (together + 150), in minutes; a without difference by n / (n + 5) for the
games without and again for the games together. Each comes over two spans: every earlier
game the pair shared on this team ("all") and this season only ("season"). A teammate's
games count from his first game for the team to his latest.

Who is out is read from tonight's box score, like the availability group, so these are
known shortly before tip-off and not from earlier games alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "teammates out"
ON_STATS = ["pts", "fga", "fg3a", "fta", "ast", "reb"]  # counted from the plays table
GAME_STATS = ["minutes", "pts", "reb", "ast", "fg3m", "fga"]  # from the box score
SHRINK_MINUTES, SHRINK_GAMES = 150, 5
SPANS = {"all": "all earlier games the two shared on this team", "season": "this season"}
CHUNKS = 40
LOOKBACK_GAMES = 5  # a teammate who played in one of the team's last 5 games is expected


def on_floor(plays: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """One row per player per stint: seconds on the floor and what he did in it."""
    parts = []
    for col, home in (("home_players", True), ("away_players", False)):
        long = stints[["espn_game_id", "stint", "seconds", col]].explode(col)
        parts.append(long.rename(columns={col: "espn_player_id"}).assign(home=home))
    on = pd.concat(parts, ignore_index=True).dropna(subset=["espn_player_id"])
    acted = plays[plays.player_id.notna()]
    shot = acted.category == "shot"
    own = pd.DataFrame(
        {
            "espn_game_id": acted.espn_game_id.astype(str),
            "stint": acted.stint,
            "espn_player_id": acted.player_id,
            "pts": acted.score_value.where(acted.category.isin(["shot", "free_throw"]), 0),
            "fga": shot.astype(int),
            "fg3a": (shot & (acted.points_attempted == 3).fillna(False)).astype(int),
            "fta": (acted.category == "free_throw").astype(int),
            "reb": (acted.category == "rebound").astype(int),
        }
    )
    keys = ["espn_game_id", "stint", "espn_player_id"]
    own = own.groupby(keys, as_index=False).sum()
    passed = plays[plays.assist_id.notna()]
    ast = passed.groupby([passed.espn_game_id.astype(str), "stint", "assist_id"]).size()
    ast = ast.rename("ast").reset_index().rename(columns={"assist_id": "espn_player_id"})
    on = on.merge(own, on=keys, how="left").merge(ast, on=keys, how="left")
    return on.fillna({s: 0 for s in ON_STATS})


def shared_floor(on: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per game: each player's on-floor totals, and his totals with each teammate also on."""
    cols = ["seconds", *ON_STATS]
    keys = ["espn_game_id", "espn_player_id"]
    shared = []
    for chunk in np.array_split(on.espn_game_id.unique(), CHUNKS):  # in chunks, for memory
        part = on[on.espn_game_id.isin(chunk)]
        mates = part[["espn_game_id", "stint", "home", "espn_player_id"]]
        mates = mates.rename(columns={"espn_player_id": "mate"})
        both = part.merge(mates, on=["espn_game_id", "stint", "home"])
        both = both[both.espn_player_id != both.mate]
        shared.append(both.groupby([*keys, "mate"], as_index=False)[cols].sum())
    shared = pd.concat(shared, ignore_index=True).rename(columns={c: f"{c}_with" for c in cols})
    total = on.groupby(keys, as_index=False)[cols].sum()
    return total.rename(columns={c: f"{c}_on" for c in cols}), shared


def pair_games(p: pd.DataFrame, floor=None) -> pd.DataFrame:
    """One row per player, teammate and game the player played while the teammate was with
    the team: from the teammate's first game for it to LOOKBACK_GAMES after his latest.

    The span must not end at the teammate's latest game in the data. A teammate who is out
    tonight has missed the games since he last played, and those games would then count as
    "games without him" only if he plays for the team again later, which is not known at
    tip-off (found by the leak audit, 2026-12-02). He can only be listed as out if he
    played in one of the team's previous LOOKBACK_GAMES games, so the extended span covers
    every game a lookup needs whatever happens afterwards.

    Columns: n_wi / n_wo (the teammate played / did not), the player's box-score stats in
    each case (wi_*, wo_*), and, when `floor` is given, his on-floor seconds and stats
    with the teammate on the floor (*_with) and sitting (*_apart) in games both played.
    """
    parts = []
    for _, g in p.groupby("team", sort=False):
        span = g.groupby("espn_player_id").team_game_no.agg(["min", "max"])
        no = g.team_game_no.to_numpy()[:, None]
        last = span["max"].to_numpy()[None, :] + LOOKBACK_GAMES
        inside = (span["min"].to_numpy()[None, :] <= no) & (no <= last)
        r, c = np.nonzero(inside)
        parts.append(pd.DataFrame({"row": g.index.to_numpy()[r], "mate": span.index.to_numpy()[c]}))
    pg = pd.concat(parts, ignore_index=True)
    base = p.loc[pg.row, ["espn_game_id", "espn_player_id", "team", "team_game_no", "season"]]
    pg = pd.concat([pg, base.reset_index(drop=True)], axis=1)
    pg = pg[pg.espn_player_id != pg.mate].reset_index(drop=True)
    played = p[["team", "team_game_no", "espn_player_id"]].rename(
        columns={"espn_player_id": "mate"}
    )
    pg = pg.merge(played.assign(both=1.0), on=["team", "team_game_no", "mate"], how="left")
    both = pg.both.fillna(0).to_numpy(dtype="float32")
    out = {"n_wi": both, "n_wo": 1 - both}
    for s in GAME_STATS:
        v = p[s].to_numpy(dtype="float32")[pg.row.to_numpy()]
        out[f"wi_{s}"], out[f"wo_{s}"] = v * both, v * (1 - both)
    if floor is not None:
        total, shared = floor
        keys = ["espn_game_id", "espn_player_id"]
        m = pg[[*keys, "mate"]].merge(total, on=keys, how="left")
        m = m.merge(shared, on=[*keys, "mate"], how="left").fillna(0)
        for c in ["seconds", *ON_STATS]:
            together = m[f"{c}_with"].to_numpy(dtype="float32") * both
            out[f"{c}_with"] = together
            out[f"{c}_apart"] = (m[f"{c}_on"].to_numpy(dtype="float32") * both - together).clip(0)
    keep = pg[["espn_player_id", "mate", "team", "team_game_no", "season"]]
    return pd.concat([keep, pd.DataFrame(out, index=pg.index)], axis=1)


def history(pg: pd.DataFrame, wanted: pd.DataFrame, by_season: bool) -> pd.DataFrame:
    """For each wanted (player, teammate, team, game): the pair's totals before that game."""
    ids = ["espn_player_id", "mate", "team"] + (["season"] if by_season else [])
    sums = [c for c in pg.columns if c not in ("espn_player_id", "mate", "team", "team_game_no",
                                               "season")]  # fmt: skip
    pg = pg.sort_values("team_game_no", kind="stable")
    running = pg.groupby(ids, sort=False)[sums].cumsum()
    state = pd.concat([pg[[*ids, "team_game_no"]], running], axis=1)
    order = wanted.sort_values("team_game_no", kind="stable")
    found = pd.merge_asof(
        order[["key", *ids, "team_game_no"]],
        state,
        on="team_game_no",
        by=ids,
        allow_exact_matches=False,  # tonight's game is never part of the history
    )
    return found.set_index("key")[sums].reindex(wanted.key).fillna(0)


def values(h: pd.DataFrame, has_floor: bool) -> pd.DataFrame:
    """Shrunk on/off changes and without-him differences for each (player, teammate out)."""
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = h.n_wo / (h.n_wo + SHRINK_GAMES) * h.n_wi / (h.n_wi + SHRINK_GAMES)
        for s in GAME_STATS:
            diff = h[f"wo_{s}"] / h.n_wo - h[f"wi_{s}"] / h.n_wi
            out[f"without_{s}"] = (weight * diff).fillna(0)
        out["games_without"] = h.n_wo
        if has_floor:
            apart, together = h.seconds_apart / 60, h.seconds_with / 60
            weight = apart / (apart + SHRINK_MINUTES) * together / (together + SHRINK_MINUTES)
            for s in ON_STATS:
                change = (h[f"{s}_apart"] / apart - h[f"{s}_with"] / together) * 36
                out[f"onoff_{s}"] = (weight * change).fillna(0)
            out["min_apart"], out["min_with"] = apart, together
    return pd.DataFrame(out, index=h.index)


def option_features(p: pd.DataFrame, rotation: pd.DataFrame, own_attempts) -> dict:
    """Where the player stands in his team's scoring order, usually and tonight.

    Scoring attempts = shots + 0.44 x free throws per game over the previous 10 games.
    """
    mine = pd.DataFrame(
        {
            "row": p.index,
            "espn_player_id": p.espn_player_id,
            "team": p.team,
            "team_game_no": p.team_game_no,
            "own": np.asarray(own_attempts, dtype=float),
        }
    )
    mates = rotation[["team", "team_game_no", "espn_player_id", "attempts", "playing"]]
    mates = mates.rename(columns={"espn_player_id": "mate"})
    m = mine.merge(mates, on=["team", "team_game_no"])
    m = m[(m.espn_player_id != m.mate) & (m.attempts > m.own)]
    m["out_attempts"] = m.attempts.where(~m.playing, 0)
    by = m.groupby("row").agg(
        above=("mate", "size"), above_out=("playing", lambda s: (~s).sum()),
        attempts_out=("out_attempts", "sum"),
    )  # fmt: skip
    by = by.reindex(p.index).fillna(0)
    known = mine.own.notna().to_numpy()
    blank = np.where(known, 0.0, np.nan)
    words = "scoring attempts (shots + 0.44 x free throws) per game over the previous 10 games"
    return {
        "option_rank": (
            by.above.to_numpy() + 1 + blank,
            f"His rank among his team's rotation players by {words} (1 = first option)",
        ),
        "option_rank_tonight": (
            (by.above - by.above_out).to_numpy() + 1 + blank,
            "The same rank counting only the rotation players who play tonight",
        ),
        "options_above_out": (
            by.above_out.to_numpy() + blank,
            "Rotation teammates out tonight who rank above him in that scoring order",
        ),
        "attempts_above_out": (
            by.attempts_out.to_numpy() + blank,
            "Scoring attempts per game of the teammates out tonight who rank above him",
        ),
    }


def features(p: pd.DataFrame, rotation: pd.DataFrame, plays, stints, own_attempts) -> dict:
    """Feature name -> (values in p's row order, plain-English meaning).

    p: one row per player-game with a 0..n-1 index; rotation: the expected rotation players
    per team-game (wide.expected_rotation), with `playing` False for those out tonight.
    """
    floor = None
    if plays is not None and stints is not None:
        stints = stints[stints.espn_game_id.isin(set(p.espn_game_id))]
        plays = plays[plays.espn_game_id.isin(set(p.espn_game_id))]
        floor = shared_floor(on_floor(plays, stints))
    pg = pair_games(p, floor)

    out = rotation.loc[~rotation.playing, ["team", "team_game_no", "espn_player_id", "pts"]]
    out = out.rename(columns={"espn_player_id": "mate", "pts": "mate_pts"})
    rows = p[["espn_player_id", "team", "team_game_no", "season"]].assign(row=p.index)
    wanted = rows.merge(out, on=["team", "team_game_no"]).reset_index(drop=True)
    wanted["key"] = wanted.index
    # Ties on the points average go to the lower player id, so a rebuild picks the same one.
    top = (
        wanted.sort_values(["mate_pts", "mate"], ascending=[False, True], kind="stable")
        .drop_duplicates("row")
        .key
    )

    result = option_features(p, rotation, own_attempts)
    stat_words = {s: f"{s} per 36 minutes" for s in ON_STATS}
    for span, span_words in SPANS.items():
        v = values(history(pg, wanted, by_season=span == "season"), floor is not None)
        total = v.groupby(wanted.row.to_numpy()).sum().reindex(p.index).fillna(0)
        main = v.loc[top].set_axis(wanted.row[top].to_numpy()).reindex(p.index).fillna(0)

        def add(name, column, frame, meaning, span=span, span_words=span_words):
            result[f"{name}_{span}"] = (frame[column].to_numpy(), f"{meaning} ({span_words})")

        for s in GAME_STATS:
            add(f"mates_out_without_{s}", f"without_{s}", total,
                f"His {s} per game in earlier games each teammate out tonight missed, minus"
                " in games both played; shrunk toward 0 with few games, summed over the"
                " teammates out")  # fmt: skip
            add(f"top_out_without_{s}", f"without_{s}", main,
                f"The same {s} difference, highest-scoring teammate out tonight only")  # fmt: skip
        add("mates_out_games_without", "games_without", total,
            "Earlier games he played that a teammate out tonight missed, summed over the"
            " teammates out")  # fmt: skip
        if floor is None:
            continue
        for s in ON_STATS:
            add(f"mates_out_onoff_{s}", f"onoff_{s}", total,
                f"His {stat_words[s]} with each teammate out tonight sitting, minus with him"
                " on the floor, in earlier games both played; shrunk toward 0 with few"
                " minutes, summed over the teammates out")  # fmt: skip
            add(f"top_out_onoff_{s}", f"onoff_{s}", main,
                f"The same {stat_words[s]} change for the highest-scoring teammate out"
                " tonight only")  # fmt: skip
        add("mates_out_min_apart", "min_apart", total,
            "Minutes he has played with a teammate out tonight sitting, in games both"
            " played, summed over the teammates out")  # fmt: skip
        add("mates_out_min_with", "min_with", total,
            "Minutes he has played alongside the teammates out tonight, summed")  # fmt: skip
    return result
