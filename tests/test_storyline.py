"""nbaprops.storyline: season-to-date tables for a storyline data packet (pandas only)."""

import numpy as np
import pandas as pd
import pytest

from nbaprops import storyline as st

TEAMS = ["Ayes", "Bees", "Cees"]


def box_row(gid, team, pid, minutes, pts, fga, fgm, tov=1, dnp=False, **more):
    row = dict(
        espn_game_id=gid, espn_player_id=pid, player_name=f"Player {pid}", player_key=pid,
        team=team, home=False, starter=pid.endswith("1"), did_not_play=dnp,
        minutes=np.nan if dnp else minutes, pts=pts, reb=4, ast=2, fg3m=1, fg3a=3, fgm=fgm,
        fga=fga, ftm=2, fta=2, oreb=1, dreb=3, stl=1, blk=0, tov=tov, pf=2, plus_minus=0,
    )  # fmt: skip
    row.update(more)
    return row


def season():
    """Three teams, each pair meets once; team X's two players score 60/40 of its points."""
    plan = [("g1", "Ayes", "Bees", 110, 100), ("g2", "Bees", "Cees", 90, 104),
            ("g3", "Cees", "Ayes", 99, 102)]  # fmt: skip
    games, box = [], []
    for k, (gid, home, away, hs, as_) in enumerate(plan):
        games.append(dict(
            espn_game_id=gid, tip_utc=pd.Timestamp("2026-11-01", tz="UTC") + pd.Timedelta(days=k),
            season=2027, season_type=2, status="STATUS_FINAL", home_team=home, away_team=away,
            home_score=hs, away_score=as_, game_date_et=f"2026-11-0{k + 1}"))  # fmt: skip
        for team, score in ((home, hs), (away, as_)):
            a = round(score * 0.6)
            box.append(box_row(gid, team, team[0] + "1", 144, a, 50, 24))
            box.append(box_row(gid, team, team[0] + "2", 96, score - a, 40, 16))
            box.append(box_row(gid, team, team[0] + "3", 0, 0, 0, 0, dnp=True))
    return pd.DataFrame(games), pd.DataFrame(box)


def test_team_games_mirror_each_other_and_points_match_the_score():
    games, box = season()
    tg = st.team_games(games, box)
    assert len(tg) == 6
    a, b = tg[(tg.espn_game_id == "g1") & (tg.team == "Ayes")].iloc[0], None
    b = tg[(tg.espn_game_id == "g1") & (tg.team == "Bees")].iloc[0]
    assert (a.pts, a.opp_pts, a.win, a.home) == (110, 100, True, True)
    assert (b.pts, b.opp_pts, b.win, b.home) == (100, 110, False, False)
    assert a.poss == pytest.approx(b.poss)  # one possession count for the game
    assert a.off_rtg == pytest.approx(b.def_rtg) and a.net_rtg == pytest.approx(-b.net_rtg)
    # FGA 90, FTA 4, OREB 2, TOV 2 on both sides
    assert a.poss == pytest.approx(90 + 0.44 * 4 - 2 + 2)
    assert a.pace == pytest.approx(48 * a.poss / 48)  # 240 team minutes is a 48-minute game
    assert a.efg == pytest.approx((40 + 0.5 * 2) / 90)


def test_team_season_sums_totals_and_ranks_one_as_best():
    games, box = season()
    tg = st.team_games(games, box)
    t = st.team_season(tg).set_index("team")
    assert (t.wins.sum(), t.losses.sum()) == (3, 3)
    assert (t.loc["Ayes", "wins"], t.loc["Bees", "wins"], t.loc["Cees", "wins"]) == (2, 0, 1)
    assert t.loc["Ayes", "ppg"] == pytest.approx(106)
    assert t.loc["Ayes", "win_pct_rank"] == 1 and t.loc["Bees", "win_pct_rank"] == 3
    # a column where low is good: the fewest points allowed is rank 1
    assert t.loc[t.opp_ppg.idxmin(), "opp_ppg_rank"] == 1
    assert t.loc[t.def_rtg.idxmin(), "def_rtg_rank"] == 1
    assert t.loc["Ayes", "close_wins"] == 1  # 102-99
    sched = st.schedule(tg, t.reset_index()).set_index("team")
    assert sched.loc["Bees", "losses_vs_500"] == 2 and sched.loc["Ayes", "wins_vs_500"] == 1


def test_player_season_usage_pool_and_with_without():
    games, box = season()
    tg = st.team_games(games, box)
    pg = st.player_games(games, box, tg)
    assert not (pg.espn_player_id.str.endswith("3")).any()  # a DNP is not a game played
    table, pool = st.player_season(pg, tg)
    p = table.set_index("espn_player_id")
    assert p.loc["A1", "gp"] == 2 and p.loc["A1", "team_games"] == 2
    # usage: (50 + 0.88 + 1) of the team's (90 + 1.76 + 2), scaled by 240 / 5 / 144 minutes
    assert p.loc["A1", "usage"] == pytest.approx(100 * 51.88 * 48 / (144 * 93.76))
    assert p.loc["A1", "pts_per36"] == pytest.approx(36 * p.loc["A1", "pts"] / 288)
    assert pool["qualifiers"] == 6 and p.loc["A1", "ppg_rank"] == 1
    none, small = st.player_season(pg, tg, min_mpg=200)
    assert small["qualifiers"] == 0 and none.ppg_rank.isna().all()
    # drop A1 from g3: the team's line splits into with (g1) and without (g3)
    pg2 = pg[~((pg.espn_player_id == "A1") & (pg.espn_game_id == "g3"))]
    ww = st.with_without(tg, pg2, "A1", "Ayes").set_index("team")
    assert (ww.loc["with", "games"], ww.loc["without", "games"]) == (1, 1)
    assert ww.loc["with", "ppg"] == 110 and ww.loc["without", "ppg"] == 102


def test_on_off_is_per_48_minutes_from_the_stints():
    games, box = season()
    five = lambda t, last: np.array([t + "1", t + "2", "x", "y", last])  # noqa: E731
    stints = pd.DataFrame([
        dict(espn_game_id="g1", seconds=1440.0, home_players=five("A", "z"),
             away_players=five("B", "z"), home_points=60, away_points=40),
        dict(espn_game_id="g1", seconds=1440.0, home_players=np.array(["A2", "x", "y", "z", "w"]),
             away_players=five("B", "z"), home_points=50, away_points=60),
    ])  # fmt: skip
    out = st.on_off(stints, games, box, "Ayes").set_index("espn_player_id")
    assert out.loc["A1", "minutes_on"] == 24 and out.loc["A1", "minutes_off"] == 24
    assert out.loc["A1", "net_on"] == pytest.approx(40) and out.loc["A1", "net_off"] == -20
    assert out.loc["A1", "on_off"] == pytest.approx(60)
    assert out.loc["A2", "minutes_off"] == 0 and np.isnan(out.loc["A2", "net_off"])


def test_shot_zones_by_team_and_by_defense():
    games, _ = season()
    shot = lambda team, dist, three, made: dict(  # noqa: E731
        espn_game_id="g1", category="shot", team=team, player_id="p", made=made,
        points_attempted=3 if three else 2, shot_distance=dist)  # fmt: skip
    plays = pd.DataFrame([shot("Ayes", 2, False, True), shot("Ayes", 3, False, False),
                          shot("Ayes", 10, False, True), shot("Ayes", 18, False, False),
                          shot("Ayes", 25, True, True), shot("Bees", 24, True, False)])  # fmt: skip
    z = st.shot_zones(plays).set_index("team")
    assert z.loc["Ayes", "shots"] == 5 and z.loc["Ayes", "rim_share"] == pytest.approx(0.4)
    assert z.loc["Ayes", "rim_pct"] == 0.5 and z.loc["Ayes", "three_pct"] == 1.0
    assert z.loc["Ayes", "long_mid_share"] == pytest.approx(0.2)
    d = st.shot_zones(st.with_opponent(plays, games), by="defense").set_index("opponent")
    assert d.loc["Bees", "shots"] == 5 and d.loc["Ayes", "three_share"] == 1.0


def test_the_command_reads_a_folder_and_names_the_teams_when_one_is_misspelt(tmp_path, capsys):
    games, box = season()
    games.to_parquet(tmp_path / "games.parquet")
    box.to_parquet(tmp_path / "box_scores.parquet")
    assert st.main(["--tidy-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "3 regular-season games, 2026-11-01 to 2026-11-03" in out and "Ayes" in out
    # an All-Star side filed under the regular season is not a team once real teams have 5 games
    more = [games.assign(espn_game_id=games.espn_game_id + str(k)) for k in range(3)]
    star = games.iloc[[0]].assign(espn_game_id="s", home_team="Team Stars", away_team="Team World")
    pd.concat([*more, star]).to_parquet(tmp_path / "games.parquet")
    loaded, _ = st.load(tmp_path)
    assert len(loaded) == 9 and "Team Stars" not in set(loaded.home_team)
    games.to_parquet(tmp_path / "games.parquet")
    assert st.main(["--tidy-dir", str(tmp_path), "--team", "Aye"]) == 1
    assert "Ayes, Bees, Cees" in capsys.readouterr().out
    assert st.main(["--tidy-dir", str(tmp_path), "--player", "Player A1"]) == 0
    assert "2 of 2 team games" in capsys.readouterr().out
