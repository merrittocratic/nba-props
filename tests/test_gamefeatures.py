"""Game-flow features (nbaprops.gamefeatures): built from earlier games only, and the numbers
come out right on a small league where every play is known.

The fake league has two teams, 30 games, one stint per period with the starters on the
floor, and plays that follow a fixed script (see `script`). Games 0, 5, 10... are blowouts
by the home team (30 points of extra threes in the first quarter), so the whole fourth
quarter is garbage time.
"""

import numpy as np
import pandas as pd
import pytest

from nbaprops import gamefeatures, wide

TEAMS = ["Alpha", "Beta"]
STAT_COLS = ["minutes", "pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "oreb",
             "dreb", "stl", "blk", "tov", "pf", "plus_minus"]  # fmt: skip
GAMES, BLOWOUT_EVERY = 30, 5
LATE = {"availability", "teammates out", "game market"}


def is_blowout(g: int) -> bool:
    return g % BLOWOUT_EVERY == 0


def play(g, period, second, team, home, category, who, **kw) -> dict:
    row = {
        "espn_game_id": f"g{g}", "period": period, "game_seconds": float(second),
        "clock_seconds": 720.0 - (second - 720 * (period - 1)), "category": category,
        "type": kw.pop("type", ""), "team": team, "home": home, "player_id": who,
        "assist_id": kw.pop("assist", None), "made": kw.pop("made", None),
        "points_attempted": kw.pop("attempted", None), "score_value": kw.pop("points", 0),
        "x": kw.pop("x", None), "y": kw.pop("y", None), "shot_distance": kw.pop("dist", None),
        "stint": period - 1,
    }  # fmt: skip
    return row | kw


def script(g: int, change: bool) -> list[dict]:
    """Every play of game g, in order, with the running score."""
    home_team = TEAMS[g % 2]
    rows = []
    for q in (1, 2, 3, 4):
        start = 720 * (q - 1)
        for team in TEAMS:
            home, off = team == home_team, 0 if team == home_team else 5
            me = lambda k, team=team: f"{team}{k}"  # noqa: E731
            for k in range(5):
                rows.append(play(
                    g, q, start + 10 + 40 * k + off, team, home, "shot", me(k), type="Layup",
                    made=True, attempted=2, points=2, x=25, y=2, dist=2.0,
                    assist=me((k + 1) % 5) if k % 2 == 0 else None))  # fmt: skip
            rows.append(play(g, q, start + 215 + off, team, home, "shot", me(0), type="Jumper",
                             made=False, attempted=3, x=3, y=5, dist=5.0))  # fmt: skip
            if q == 2:
                rows.append(play(g, q, start + 230 + off, team, home, "shot", me(1), type="Jumper",
                                 made=True, attempted=3, points=3, x=25, y=25,
                                 dist=25.0))  # fmt: skip
            if q == 4:
                rows.append(play(g, q, start + 235 + off, team, home, "free_throw", me(1),
                                 made=True, attempted=1, points=1))  # fmt: skip
            fouls = {1: [(0, 2 if g % 2 == 0 else 0), (4, 0)], 2: [(3, 1)], 3: [(0, 1)]}
            for k, n in fouls.get(q, []):
                for i in range(n):
                    rows.append(play(g, q, start + 240 + 5 * i + off, team, home, "foul", me(k),
                                     type="Personal Foul"))  # fmt: skip
            if q == 1:
                rows.append(play(g, q, start + 260 + off, team, home, "foul", me(4),
                                 type="Technical Foul"))  # fmt: skip
            rows.append(play(g, q, start + 300 + off, team, home, "turnover", me(3)))
            rows.append(play(g, q, start + 600 + off, team, home, "rebound", me(2),
                             type="Defensive Rebound"))  # fmt: skip
        if q == 1 and (is_blowout(g) or (change and g == GAMES - 1)):
            for i in range(10):  # thirty extra home points
                rows.append(play(g, q, start + 400 + 5 * i, home_team, True, "shot",
                                 f"{home_team}4", type="Jumper", made=True, attempted=3,
                                 points=3, x=25, y=25, dist=25.0))  # fmt: skip
        if q == 1 and change and g == GAMES - 1:
            for i in range(4):
                rows.append(play(g, q, start + 450 + 5 * i, TEAMS[1 - g % 2], False, "foul",
                                 f"{TEAMS[1 - g % 2]}0", type="Personal Foul"))  # fmt: skip
    rows.sort(key=lambda r: (r["game_seconds"], r["team"]))
    score = {True: 0, False: 0}
    for r in rows:
        score[bool(r["home"])] += r["score_value"]
        r["home_score"], r["away_score"] = score[True], score[False]
    for i, r in enumerate(rows):
        r["sequence"] = i
    return rows


def tidy_dir(tmp_path, name, change_last=False, swap_last=False, alternate=False):
    """The fake league. change_last: alter box stats and plays of the last game. swap_last:
    change who starts the last game. alternate: the starting five alternates by game."""
    rng = np.random.default_rng(42)
    games, box, plays = [], [], []
    for g in range(GAMES):
        tip = pd.Timestamp("2025-01-01 02:00", tz="UTC") + pd.Timedelta(days=2 * g)
        games.append(
            {
                "espn_game_id": f"g{g}", "tip_utc": tip, "season": 2025, "season_type": 2,
                "status": "STATUS_FINAL", "home_team": TEAMS[g % 2], "away_team": TEAMS[1 - g % 2],
                "home_score": 100, "away_score": 98, "game_date_et": tip.date(),
            }
        )  # fmt: skip
        for team in TEAMS:
            for k in range(8):
                stats = rng.integers(1, 12, size=len(STAT_COLS)).astype(float)
                if k == 7:  # the team's playmaker: 30 minutes and 15 assists, sits every third
                    stats[STAT_COLS.index("minutes")] = 30.0
                    stats[STAT_COLS.index("ast")] = 15.0
                if change_last and g == GAMES - 1:
                    stats = stats + 50
                start = k < 5
                if alternate:
                    start = k < 5 if g % 2 == 0 else 1 <= k <= 5
                if swap_last and g == GAMES - 1:
                    start = k in (1, 2, 3, 4, 5)
                box.append(
                    {
                        "espn_game_id": f"g{g}", "espn_player_id": f"{team}{k}",
                        "player_name": f"{team} {k}", "player_key": f"{team.lower()} {k}",
                        "team": team, "home": team == TEAMS[g % 2], "starter": start,
                        "did_not_play": k == 7 and g % 3 == 0,
                        **dict(zip(STAT_COLS, stats, strict=True)),
                    }
                )  # fmt: skip
        plays += script(g, change_last)
    stint_rows = []
    for g in range(GAMES):
        for q in (1, 2, 3, 4):
            stint_rows.append(
                {
                    "espn_game_id": f"g{g}", "stint": q - 1, "period": q,
                    "start_seconds": 720.0 * (q - 1), "end_seconds": 720.0 * q, "seconds": 720.0,
                    "home_players": [f"{TEAMS[g % 2]}{k}" for k in range(5)],
                    "away_players": [f"{TEAMS[1 - g % 2]}{k}" for k in range(5)],
                    "home_points": 0, "away_points": 0, "guessed": False,
                }
            )  # fmt: skip
    out = tmp_path / name
    out.mkdir()
    pd.DataFrame(games).to_parquet(out / "games.parquet")
    pd.DataFrame(box).to_parquet(out / "box_scores.parquet")
    pd.DataFrame(plays).to_parquet(out / "plays.parquet")
    pd.DataFrame(stint_rows).to_parquet(out / "stints.parquet")
    return out


@pytest.fixture(autouse=True)
def small_league(monkeypatch):
    monkeypatch.setattr(wide, "REAL_TEAM_GAMES", 1)
    monkeypatch.setattr(gamefeatures, "MIN_LEAGUE_SHOTS", 1)
    monkeypatch.setattr(gamefeatures, "MIN_LEAGUE_GAMES", 1)


@pytest.fixture(scope="module")
def league(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("league")
    return {name: tidy_dir(tmp, name, **kw) for name, kw in {
        "base": {}, "changed": {"change_last": True}, "swapped": {"swap_last": True},
        "alternate": {"alternate": True},
    }.items()}  # fmt: skip


@pytest.fixture(scope="module")
def built(league):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wide, "REAL_TEAM_GAMES", 1)
        mp.setattr(gamefeatures, "MIN_LEAGUE_SHOTS", 1)
        mp.setattr(gamefeatures, "MIN_LEAGUE_GAMES", 1)
        return {name: wide.build(path) for name, path in league.items()}


def row(table, who, game):
    return table[(table.espn_player_id == who) & (table.espn_game_id == f"g{game}")].iloc[0]


NEW = [
    "team_lineups_10", "part_time_starter", "exp_pace_ratio_10", "early_foul_trouble_10",
    "q1_points_share_10", "self_created_share_10", "shot_quality_10", "clean_minutes_avg10",
    "team_garbage_games_10", "opp_garbage_games_10", "reb_chance_share_10",
    "exp_reb_chances_10", "team_playmaker_out",
]  # fmt: skip


# --------------------------------------------------------------------------- leak tests


def test_plays_based_features_do_not_use_the_game_being_predicted(built):
    (base, dictionary), (changed, _) = built["base"], built["changed"]
    last = base.espn_game_id == f"g{GAMES - 1}"

    assert last.sum() == 16
    assert not np.allclose(base.loc[last, "pts"], changed.loc[last, "pts"])  # box moved
    assert set(NEW) <= set(dictionary.name)
    features = dictionary.name.tolist()
    pd.testing.assert_frame_equal(base.loc[last, features], changed.loc[last, features])


def test_changing_only_tonights_plays_moves_no_feature(tmp_path):
    """Alter the plays of the last game (box score left as it was): no feature moves, and
    nothing before the last game moves either."""
    base = tidy_dir(tmp_path, "a")
    other = tidy_dir(tmp_path, "b", change_last=True)
    pd.read_parquet(base / "box_scores.parquet").to_parquet(other / "box_scores.parquet")
    assert len(pd.read_parquet(other / "plays.parquet")) > len(
        pd.read_parquet(base / "plays.parquet")
    )
    a, dictionary = wide.build(base)
    b, _ = wide.build(other)
    names = dictionary.name.tolist()
    pd.testing.assert_frame_equal(a[names], b[names])


def test_only_late_features_read_tonights_starters(built):
    (base, dictionary), (swapped, _) = built["base"], built["swapped"]
    last = base.espn_game_id == f"g{GAMES - 1}"
    early = dictionary[~dictionary.group.isin(LATE)].name.tolist()
    pd.testing.assert_frame_equal(base.loc[last, early], swapped.loc[last, early])
    assert (base.loc[last, "team_five_same_as_last"] == 1).all()
    assert (swapped.loc[last, "team_five_same_as_last"] == 0).all()


def test_new_late_features_are_in_late_groups(built):
    _, dictionary = built["base"]
    group = dict(zip(dictionary.name, dictionary.group, strict=True))
    for name in ("team_five_same_as_last", "team_playmaker_out", "team_playmaker_out_ast",
                 "playmaker_out_x_assisted_share_10",
                 "playmaker_out_x_assisted_share_20"):  # fmt: skip
        assert group[name] == "availability"
    new = dictionary[dictionary.group.isin({"game flow"})]
    assert len(new) > 30
    assert dictionary.meaning.map(lambda s: s.isascii() and len(s) > 10).all()


# --------------------------------------------------------------------------- known values


def test_league_before_leaves_out_the_same_day():
    day = pd.DataFrame({"n": [10.0, 20.0, 40.0]},
                       index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-05"]),
                       )  # fmt: skip
    assert gamefeatures.league_before(day).n.tolist() == [0, 10, 30]
    # a two-day look back: the 5th sees nothing from the 1st (4 days back) or the 2nd (3 back)
    assert gamefeatures.league_before(day, 2).n.tolist() == [0, 10, 0]
    assert gamefeatures.league_before(day, 3).n.tolist() == [0, 10, 20]


def test_league_pace_ignores_games_on_the_same_day():
    def tg(pace_today):
        rows = []
        for d, pace in enumerate([96.0, 100.0, pace_today]):
            for team in TEAMS:
                rows.append({"espn_game_id": f"g{d}", "team": team, "pace": pace,
                             "tip_utc": pd.Timestamp("2025-02-01 02:00", tz="UTC")
                             + pd.Timedelta(days=d)})  # fmt: skip
        return pd.DataFrame(rows)

    a, b = gamefeatures.league_pace(tg(110.0)), gamefeatures.league_pace(tg(50.0))
    got = a.league_pace.to_numpy()
    assert np.isnan(got[0]) and got[1] == 96.0
    assert got[2] == 98.0  # the average of days 0 and 1, never day 2 itself
    assert np.array_equal(got, b.league_pace.to_numpy(), equal_nan=True)


def test_player_game_plays_counts():
    plays = pd.DataFrame(script(1, change=False))
    got = gamefeatures.player_game_plays(plays).set_index("espn_player_id")
    k0, k1, k4 = got.loc["Beta0"], got.loc["Beta1"], got.loc["Beta4"]  # g1: Beta is home
    assert (k0.fouls_q1, k0.fouls_half) == (0, 0)  # odd game: no first-quarter fouls
    assert k4.fouls_q1 == 0  # his technical foul does not count
    assert (k0.pts_q1, k0.pts_q4, k0.pts_all) == (2, 2, 8)
    assert k0.pts_assisted == 8 and k1.pts_assisted == 0
    assert (k1.pts_all, k1.pts_q4) == (8 + 3 + 1, 2 + 1)
    assert (k0.n_rim, k0.n_corner, k0.p_corner) == (4, 4, 0)
    assert (k1.n_above, k1.p_above, k1.shots) == (1, 3, 5)
    even = gamefeatures.player_game_plays(pd.DataFrame(script(2, change=False)))
    k0 = even.set_index("espn_player_id").loc["Alpha0"]
    assert (k0.fouls_q1, k0.fouls_half) == (2, 2)


def test_garbage_time_and_rebound_chances_per_stint():
    for g, garbage in ((5, 605.0), (6, 0.0)):
        plays = pd.DataFrame(script(g, change=False))
        stints = pd.DataFrame(
            [
                {"espn_game_id": f"g{g}", "stint": q - 1, "seconds": 720.0,
                 "home_players": [f"{TEAMS[g % 2]}{k}" for k in range(5)],
                 "away_players": [f"{TEAMS[1 - g % 2]}{k}" for k in range(5)]}
                for q in (1, 2, 3, 4)
            ]
        )  # fmt: skip
        floor = gamefeatures.floor_table(plays, stints).set_index("espn_player_id")
        # the fourth quarter's plays run to 605 seconds in: that stretch is garbage time
        assert (floor.g_seconds == garbage).all()
        assert (floor.chances == 8).all() and (floor.seconds == 2880).all()
        game = gamefeatures.game_table(plays).iloc[0]
        assert (game.game_garbage, game.game_chances) == pytest.approx((garbage / 60, 8))


def test_lineup_features_known_values(built):
    table, _ = built["base"]
    a = row(table, "Alpha1", 12)
    assert np.isnan(a.team_lineups_20)  # needs 20 earlier games
    assert a.team_lineups_5 == 1 and a.team_last_two_fives_same == 1
    assert a.team_five_same_as_last == 1 and a.part_time_starter == 0  # started all 10
    assert row(table, "Alpha7", 19).part_time_starter == 0  # never starts either

    alt, _ = built["alternate"]
    g = row(alt, "Alpha0", 12)  # starts even games only
    assert (g.team_lineups_5, g.team_lineups_10) == (2, 2)
    assert g.team_last_two_fives_same == 0 and g.team_five_same_as_last == 0
    assert g.part_time_starter == 1  # 5 of his previous 10
    assert row(alt, "Alpha1", 12).part_time_starter == 0  # all 10


def test_foul_and_quarter_known_values(built):
    table, _ = built["base"]
    k0 = row(table, "Alpha0", 12)  # games 2..11: first-quarter fouls in the five even ones
    assert k0.early_foul_trouble_10 == pytest.approx(0.5)
    assert k0.first_half_fouls_avg10 == pytest.approx(1.0)
    assert row(table, "Alpha1", 12).early_foul_trouble_10 == 0
    # Alpha1 scores 2 a quarter plus 3 in the second and 1 free throw in the fourth
    k1 = row(table, "Alpha1", 12)
    assert k1.q1_points_share_10 == pytest.approx(2 / 12, rel=1e-5)
    assert k1.q4_points_share_10 == pytest.approx(3 / 12, rel=1e-5)


def test_shot_creation_and_mix_known_values(built):
    table, _ = built["base"]
    k0, k1 = row(table, "Alpha0", 12), row(table, "Alpha1", 12)
    assert k0.self_created_share_10 == 0  # every basket assisted
    assert k1.self_created_share_10 == 1  # none assisted, free throws count as self-created
    # League points per shot: rim 2.0, above-the-break three 3.0, corner three 0.0.
    assert k1.shot_quality_10 == pytest.approx((4 * 2 + 1 * 3) / 5, rel=1e-5)
    assert k1.points_per_shot_10 == pytest.approx(11 / 5, rel=1e-5)
    assert k1.shot_quality_gap_10 == pytest.approx(0, abs=1e-5)
    assert k0.shot_quality_10 == pytest.approx(1.0, rel=1e-5)
    assert k0.shot_quality_gap_10 == pytest.approx(0, abs=1e-5)


def test_garbage_features_known_values(built):
    table, _ = built["base"]
    # Game 10 was a blowout; games 7..11 hold only it. Ten garbage minutes out of 5 games.
    k = row(table, "Alpha1", 12)
    assert k.team_garbage_games_5 == pytest.approx(0.2) and k.opp_garbage_games_5 == pytest.approx(
        0.2
    )
    assert k.team_garbage_minutes_5 == pytest.approx(605 / 60 / 5, rel=1e-5)
    assert row(table, "Alpha1", 9).team_garbage_games_5 == pytest.approx(0.2)  # game 5 only
    # He was on the floor for the garbage time of games 5 and 10 (capped at his box minutes).
    assert 0 < k.garbage_share_20 < 1
    assert k.clean_minutes_avg5 <= row(table, "Alpha1", 12).minutes_avg5


def test_pace_and_rebound_features_are_consistent(built):
    table, _ = built["base"]
    t = table[table.espn_game_id == "g12"]
    ratio = (t.team_pace_avg_5 + t.opp_pace_avg_5) / 2 / t.team_pace_avg_5
    assert np.allclose(t.exp_pace_ratio_5, ratio, rtol=1e-4)
    assert np.allclose(t.exp_pace_5, (t.team_pace_avg_5 + t.opp_pace_avg_5) / 2, rtol=1e-4)
    assert np.allclose(t.exp_pace_vs_league_ratio_5,
                       (t.team_pace_avg_5 + t.opp_pace_avg_5 - t.league_pace_prior)
                       / t.team_pace_avg_5, rtol=1e-4)  # fmt: skip
    k = row(table, "Alpha2", 12)  # eight rebound chances a game, he takes one a quarter
    boxed = table[table.espn_player_id == "Alpha2"].sort_values("tip_utc").reb.to_numpy()
    assert k.reb_chance_share_10 == pytest.approx(boxed[2:12].sum() / 80, rel=1e-5)  # box rebounds
    assert k.reb_chances_per36_10 == pytest.approx(8 / 48 * 36, rel=1e-5)
    assert k.reb_share_x_exp_chances_10 == pytest.approx(
        k.reb_chance_share_10 * k.exp_reb_chances_10
    )
    bench = row(table, "Alpha6", 12)  # never in a stint: no floor figures, not zeros
    assert np.isnan(bench.reb_chance_share_10) and np.isnan(bench.garbage_share_10)


def test_playmaker_out_flag(built):
    table, _ = built["base"]
    # Alpha7 (15 assists a game) is the playmaker; he sits games 12, 15, 18, ...
    assert row(table, "Alpha0", 12).team_playmaker_out == 1
    assert row(table, "Alpha0", 13).team_playmaker_out == 0
    assert row(table, "Alpha0", 12).team_playmaker_out_ast == pytest.approx(15)
    assert row(table, "Alpha0", 13).team_playmaker_out_ast == 0
    k = row(table, "Alpha0", 12)
    assert k.playmaker_out_x_assisted_share_10 == pytest.approx(k.assisted_share_10)
    assert row(table, "Alpha0", 13).playmaker_out_x_assisted_share_10 == 0
    assert np.isnan(row(table, "Alpha0", 3).team_playmaker_out)  # too little history
