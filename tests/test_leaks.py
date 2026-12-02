"""Regression tests for the four leaks found by the 2026-12-02 audit.

Each test fails on the code as it was before its fix: a teammate's span ending at his last
game in the data, "playmaker out" read from tonight's minutes, game lines taken from
snapshots after tip-off, and a healthy player the coach left on the bench counted as out.
"""

import numpy as np
import pandas as pd
import pytest
from test_pairs import player_games, rotation_for
from test_wide import STAT_COLS, TEAMS

from nbaprops import pairs, wide

GAMES = 30
SITTER = "Alpha6"  # a rotation player and the team's top playmaker (30 minutes, 15 assists)
INJURY = "RIGHT ANKLE SPRAIN"
COACH = "COACH'S DECISION"
UTC = "UTC"


def tip(g: int) -> pd.Timestamp:
    return pd.Timestamp("2025-01-01 02:00", tz=UTC) + pd.Timedelta(days=2 * g)


def league(tmp_path, name, absences=None, last_game=None, lines=None):
    """Two teams, eight players each, 30 games. SITTER is in the rotation and the playmaker.

    absences: {game number: reason}. A reason string means a box line with did_not_play True
    and that dnp_reason; "ZERO" means a box line with did_not_play False and 0 minutes; None
    means no box line at all. last_game: drop every game after this one from every table.
    lines: rows for game_lines.parquet (tip_ts filled in by the caller).
    """
    absences = absences or {}
    rng = np.random.default_rng(42)
    games, box = [], []
    for g in range(GAMES):
        games.append(
            {
                "espn_game_id": f"g{g}", "tip_utc": tip(g), "season": 2025, "season_type": 2,
                "status": "STATUS_FINAL", "home_team": TEAMS[g % 2], "away_team": TEAMS[1 - g % 2],
                "home_score": 100, "away_score": 98, "game_date_et": tip(g).date(),
            }
        )  # fmt: skip
        for team in TEAMS:
            for k in range(8):
                stats = rng.integers(1, 12, size=len(STAT_COLS)).astype(float)
                if k == 6:
                    stats[STAT_COLS.index("minutes")] = 30.0
                    stats[STAT_COLS.index("ast")] = 15.0
                who = f"{team}{k}"
                row = {
                    "espn_game_id": f"g{g}", "espn_player_id": who, "player_name": f"{team} {k}",
                    "player_key": f"{team.lower()} {k}", "team": team,
                    "home": team == TEAMS[g % 2], "starter": k < 5, "did_not_play": False,
                    "dnp_reason": None, **dict(zip(STAT_COLS, stats, strict=True)),
                }  # fmt: skip
                if who == SITTER and g in absences:
                    reason = absences[g]
                    if reason is None:
                        continue
                    row["minutes"] = 0.0
                    if reason != "ZERO":
                        row["did_not_play"], row["dnp_reason"] = True, reason
                box.append(row)
    games, box = pd.DataFrame(games), pd.DataFrame(box)
    if last_game is not None:
        keep = [f"g{g}" for g in range(last_game + 1)]
        games, box = games[games.espn_game_id.isin(keep)], box[box.espn_game_id.isin(keep)]
    out = tmp_path / name
    out.mkdir()
    games.to_parquet(out / "games.parquet")
    box.to_parquet(out / "box_scores.parquet")
    if lines is not None:
        frame = pd.DataFrame(lines)
        if last_game is not None:
            frame = frame[frame.espn_game_id.isin(keep)]
        frame.to_parquet(out / "game_lines.parquet")
    return out


@pytest.fixture(autouse=True)
def small_league(monkeypatch):
    monkeypatch.setattr(wide, "REAL_TEAM_GAMES", 1)


def line(g, kind, hours, book, spread, total):
    return {
        "kind": kind, "espn_game_id": f"g{g}", "book": book,
        "snapshot_ts": tip(g) + pd.Timedelta(hours=hours), "home_spread": spread, "total": total,
    }  # fmt: skip


def all_lines():
    """Every game has pre-tip closes; the last game also has an in-game snapshot."""
    rows = []
    for g in range(GAMES):
        rows += [
            line(g, "close", -3, "A", -2.0, 200.0 + g),
            line(g, "close", -1, "A", -4.0, 210.0 + g),
        ]
        rows += [line(g, "close", -1, "B", -6.0, 214.0 + g)]
    rows += [line(GAMES - 1, "close", 1, "A", -25.0, 150.0)]  # in-game price
    return rows


def at(table, who, game, name):
    row = table[(table.espn_player_id == who) & (table.espn_game_id == f"g{game}")]
    return float(row[name].iloc[0])


# (a) -------------------------------------------------------------------------------------


def test_truncating_the_data_after_a_game_moves_no_feature_on_that_game(tmp_path):
    """The same game built with and without every later game: identical feature rows."""
    g = 19
    sits = {17: INJURY, 18: INJURY, 19: INJURY}  # misses two games and tonight, then returns
    whole, dictionary = wide.build(league(tmp_path, "whole", sits, None, all_lines()))
    cut, _ = wide.build(league(tmp_path, "cut", sits, g, all_lines()))

    rows = lambda t: t[t.espn_game_id == f"g{g}"].reset_index(drop=True)  # noqa: E731
    assert len(rows(whole)) == len(rows(cut)) == 15  # 16 players, the sitter has no played row
    features = dictionary.name.tolist()
    assert {"mates_out_without_pts_all", "top_out_without_pts_all", "team_out_n",
            "game_total", "team_playmaker_out"} <= set(features)  # fmt: skip
    assert (
        rows(whole).query("team == 'Alpha'").team_out_n == 1
    ).all()  # the sitter really is out in the game tested
    pd.testing.assert_frame_equal(rows(whole)[features], rows(cut)[features])


# (b) -------------------------------------------------------------------------------------


@pytest.mark.parametrize("returns", [False, True])
def test_games_an_absent_teammate_just_missed_count_as_games_without_him(returns):
    p = player_games()
    p = p[~((p.espn_player_id == "b") & (p.team_game_no >= 7))]  # "b" is gone from game 7
    if returns:  # ... and comes back in game 10, which must not matter for games 7 to 9
        back = player_games()
        p = pd.concat([p, back[(back.espn_player_id == "b") & (back.team_game_no == 10)]])
    pg = pairs.pair_games(p.reset_index(drop=True))
    a_b = pg[(pg.espn_player_id == "a") & (pg.mate == "b")].set_index("team_game_no")

    assert a_b.loc[[7, 8, 9], "n_wo"].tolist() == [1, 1, 1]
    assert a_b.loc[[7, 8, 9], "n_wi"].tolist() == [0, 0, 0]


# (c) -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "out"), [(COACH, 0), (INJURY, 1), (None, 1)], ids=["coach", "injury", "no_line"]
)
def test_only_a_stated_reason_or_no_box_line_counts_as_out(tmp_path, reason, out):
    table, _ = wide.build(league(tmp_path, "x", {22: reason}))
    mate = "Alpha0"
    assert at(table, mate, 22, "team_out_n") == out
    assert at(table, mate, 21, "team_out_n") == 0


# (d) -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "out"), [("ZERO", 0), (INJURY, 1)], ids=["zero_minutes_with_a_box_line", "injured"]
)
def test_playmaker_out_comes_from_availability_not_tonights_minutes(tmp_path, reason, out):
    table, _ = wide.build(league(tmp_path, "x", {22: reason}))
    assert at(table, "Alpha0", 22, "team_playmaker_out") == out
    assert at(table, "Alpha0", 22, "team_playmaker_out_ast") == out * 15
    assert at(table, "Alpha0", 21, "team_playmaker_out") == 0


# (e) -------------------------------------------------------------------------------------


def test_game_lines_use_the_last_snapshot_before_tip_off(tmp_path):
    g = 25  # Beta is at home in odd games
    rows = [
        line(g, "close", -3, "A", -3.0, 200.0), line(g, "close", -3, "B", -5.0, 202.0),
        line(g, "close", -1, "A", -4.0, 210.0), line(g, "close", -1, "B", -6.0, 212.0),
        line(g, "close", -1, "C", -8.0, 220.0),  # last pre-tip snapshot: median -6, 212
        line(g, "close", 1, "A", -20.0, 150.0), line(g, "close", 1, "B", -22.0, 152.0),
        line(g, "open", -30, "A", -9.0, 999.0),
        line(g + 1, "close", 1, "A", -20.0, 150.0),  # only an in-game price
    ]  # fmt: skip
    table, _ = wide.build(league(tmp_path, "x", lines=rows))

    assert at(table, "Beta0", g, "game_total") == 212
    assert at(table, "Alpha0", g, "game_total") == 212
    assert at(table, "Beta0", g, "team_spread") == -6  # home team gives the points
    assert at(table, "Alpha0", g, "team_spread") == 6
    assert at(table, "Beta0", g, "abs_spread") == 6
    assert np.isnan(at(table, "Beta0", g + 1, "game_total"))
    assert np.isnan(at(table, "Alpha0", g + 1, "team_spread"))
    assert np.isnan(at(table, "Alpha0", g - 1, "game_total"))  # no lines at all


# (f) -------------------------------------------------------------------------------------


def two_absent_teammates():
    """ "b" and "d" are both out in game 11 with the same rotation points average, but "a"
    scored more without "d" (he was also out in game 1, when "a" got 50)."""
    p = player_games()
    d = p[(p.espn_player_id == "b")].assign(espn_player_id="d")
    p = pd.concat([p, d])
    p = p[~((p.espn_player_id == "d") & (p.team_game_no == 1))]
    p.loc[(p.espn_player_id == "a") & (p.team_game_no == 1), "pts"] = 50.0
    return p.reset_index(drop=True)


def test_top_teammate_out_does_not_depend_on_row_order():
    base = two_absent_teammates()
    rotation = rotation_for(base)
    rotation = pd.concat([rotation, rotation[rotation.espn_player_id == "b"].assign(
        espn_player_id="d")]).reset_index(drop=True)  # fmt: skip
    rotation.loc[rotation.espn_player_id == "d", "pts"] = 25.0  # tied with "b"
    rotation["attempts"] = rotation.pts

    def value(seed):
        p = base.sample(frac=1, random_state=seed).reset_index(drop=True)
        r = rotation.sample(frac=1, random_state=seed).reset_index(drop=True)
        feats = pairs.features(p, r, None, None, own_attempts=p.pts.to_numpy())
        row = ((p.espn_player_id == "a") & (p.team_game_no == 11)).to_numpy()
        return {k: float(v[row][0]) for k, (v, _) in feats.items() if k.startswith("top_out")}

    first = value(0)
    assert first["top_out_without_pts_all"] != 0
    # the lower id, "b": games 4, 5, 8 without him (30 points) against 23.75 with him (the
    # 50 of game 1 is one of his eight), shrunk by 3/8 and 8/13; "d" would give 3.89
    expected = 6.25 * (3 / 8) * (8 / 13)
    assert first["top_out_without_pts_all"] == pytest.approx(expected, rel=1e-5)
    for seed in range(1, 25):
        assert value(seed) == first
