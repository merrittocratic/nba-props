"""nbaprops.gameday: the rebuilt late groups at each cut, the leak tests (a report after the cut,
tonight's box score), the appearance classifier's walk-forward, the guards and the feature lists,
on a small synthetic league (no real data, no plays)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

import gameday_fixtures as gf  # noqa: E402

from nbaprops import gameday as gd  # noqa: E402
from nbaprops import sameday  # noqa: E402
from nbaprops import starters as st  # noqa: E402

ABSENT = {(0, 70): [1], (1, 75): [4], (2, 80): [0, 2]}
LATE_CUTS = ("eve", "six", "last")


def make_builder(tmp_path, games=None, box=None, matched_extra=None):
    g, b = gf.make_league(ABSENT) if games is None else (games, box)
    index, matched = gf.reports(matched_extra)
    tidy, view = gf.write_tidy(tmp_path, g, b, index, matched)
    stored = b[["espn_game_id", "espn_player_id"]].assign(
        assisted_share_10=0.3, assisted_share_20=0.3
    )
    return gd.Builder(tidy, view, seasons=[2023, 2024], stored=stored, floor=False)


@pytest.fixture(scope="module")
def league():
    return gf.make_league(ABSENT)


def late_frame(b, season, cut, true_five=False):
    p_s, _ = b.season_rows(season)
    frame = b.late(season, cut, true_five=true_five)
    frame.index = pd.MultiIndex.from_frame(p_s[["espn_game_id", "espn_player_id"]])
    return frame.sort_index()


def test_rebuilt_columns_and_no_market(tmp_path, league):
    b = make_builder(tmp_path, *league)
    late = late_frame(b, 2024, "six")
    assert not set(late.columns) & set(sameday.MARKET_COLUMNS)
    assert {"starting", "team_five_same_as_last", "team_out_n", "opp_out_n"} <= set(late.columns)
    assert any(c.startswith("mates_out_without_") for c in late.columns)
    assert late.shape[0] == len(b.p[b.p.season == 2024])


def test_rule_marks_out_and_doubtful_from_the_report_at_the_cut(tmp_path, league):
    b = make_builder(tmp_path, *league)
    games = league[0]
    day = 75
    g = games[(games.season == 2024) & (games.tip_utc == gf.tip_of(day))].espn_game_id.iloc[0]
    eve = late_frame(b, 2024, "eve")
    last = late_frame(b, 2024, "last")
    row_a = ("team_out_n",)
    # Team A's player 0 is Out on every report; team C's player 2 only Doubtful on the late one
    for col in row_a:
        a_rows = [(g, f"0{i}") for i in range(9) if (g, f"0{i}") in eve.index]
        if a_rows:
            assert (eve.loc[a_rows, col] >= 1).all()
    c_games = games[(games.season == 2024) & (games.home_team == "Team C")].espn_game_id
    c_game = c_games.iloc[10]
    c_rows = [(c_game, f"2{i}") for i in range(9) if (c_game, f"2{i}") in eve.index]
    assert c_rows and (last.loc[c_rows, "team_out_n"] >= eve.loc[c_rows, "team_out_n"]).all()
    assert (last.loc[c_rows, "team_out_n"] > eve.loc[c_rows, "team_out_n"]).any()


def test_report_after_the_cut_changes_no_feature_at_that_cut(tmp_path, league):
    games, box = league
    base = make_builder(tmp_path / "a", games, box)
    with_a = games[
        (games.season == 2024) & ((games.home_team == "Team A") | (games.away_team == "Team A"))
    ]
    last_game = with_a.sort_values("tip_utc").espn_game_id.iloc[-1]
    day = pd.Timestamp(games[games.espn_game_id == last_game].tip_utc.iloc[0]).normalize()
    stamp = "after_last_cut"
    idx_row = {"stamp": stamp, "report_ts_utc": day + pd.Timedelta(hours=23, minutes=20),
               "rows": 1, "pages": 1}  # fmt: skip
    row = {"report_stamp": stamp, "game_date": day.tz_localize(None), "team": gf.TEAMS[0],
           "status": "Out", "pid": "01", "reason_cat": "rest", "season": 2024}  # fmt: skip
    index, matched = gf.reports()
    index = pd.concat([index, pd.DataFrame([idx_row])], ignore_index=True)
    matched = pd.concat([matched, pd.DataFrame([row])], ignore_index=True)
    tidy, view = gf.write_tidy(tmp_path / "b", games, box, index, matched)
    stored = box[["espn_game_id", "espn_player_id"]].assign(
        assisted_share_10=0.3, assisted_share_20=0.3
    )
    other = gd.Builder(tidy, view, seasons=[2023, 2024], stored=stored, floor=False)
    for cut in LATE_CUTS:
        pd.testing.assert_frame_equal(late_frame(base, 2024, cut), late_frame(other, 2024, cut))
        a = base.new_features(2024, cut, None, None)
        b2 = other.new_features(2024, cut, None, None)
        pd.testing.assert_frame_equal(a, b2)
    # a report printed before the cut does change that cut (so the test above is not vacuous)
    early = {**row, "report_stamp": "am_extra", "pid": "02"}
    idx2 = {**idx_row, "stamp": "am_extra", "report_ts_utc": day + pd.Timedelta(hours=16)}
    index = pd.concat([index, pd.DataFrame([idx2])], ignore_index=True)
    both = pd.DataFrame([early, {**early, "pid": "00"}])  # a report lists everyone out at its time
    matched = pd.concat([matched, both], ignore_index=True)
    tidy, view = gf.write_tidy(tmp_path / "c", games, box, index, matched)
    third = gd.Builder(tidy, view, seasons=[2023, 2024], stored=stored, floor=False)
    assert late_frame(third, 2024, "six").loc[last_game].team_out_n.max() > (
        late_frame(base, 2024, "six").loc[last_game].team_out_n.max()
    )


def test_tonights_box_score_changes_no_feature_but_the_confirmed_five(tmp_path, league):
    games, box = league
    base = make_builder(tmp_path / "a", games, box)
    last_game = games[games.season == 2024].sort_values("tip_utc").espn_game_id.iloc[-1]
    changed = box.copy()
    sel = changed.espn_game_id == last_game
    # swap who started, and move every number of the night; who appears does not change
    changed.loc[sel, "starter"] = ~changed.loc[sel, "starter"]
    for c in ("minutes", "pts", "reb", "ast", "fga"):
        changed.loc[sel, c] = changed.loc[sel, c] + 7
    other = make_builder(tmp_path / "b", games, changed)

    def rows_of(frame):
        return frame.loc[last_game]

    for cut in LATE_CUTS:
        pd.testing.assert_frame_equal(
            rows_of(late_frame(base, 2024, cut)), rows_of(late_frame(other, 2024, cut))
        )
        pd.testing.assert_frame_equal(
            base.new_features(2024, cut, None, None), other.new_features(2024, cut, None, None)
        )
    a, b2 = (rows_of(late_frame(x, 2024, "last", true_five=True)) for x in (base, other))
    differing = [c for c in a.columns if not np.allclose(a[c], b2[c], equal_nan=True)]
    assert differing and set(differing) <= {"starting", "team_five_same_as_last"}
    # the new starter candidates at conf carry the true flag
    new = other.new_features(2024, "conf", None, None)
    p_s = other.season_rows(2024)[0]
    assert np.array_equal(new.starters_chance.to_numpy(), p_s.starter.astype(float).to_numpy())


def test_standin_starting_is_last_start_and_not_listed_out(tmp_path, league):
    b = make_builder(tmp_path, *league)
    last = late_frame(b, 2024, "last")
    p_s = b.season_rows(2024)[0].set_index(["espn_game_id", "espn_player_id"]).sort_index()
    # every player of team A's player 0 rows: listed Out on each report, so never `starting`
    a0 = last[last.index.get_level_values(1) == "00"]
    assert (a0.starting == 0).all()
    full = last[(last.index.get_level_values(1) == "13")]
    assert (full.starting == 1).all()
    assert len(p_s) == len(last)


def test_new_features_report_detail_and_no_market_names(tmp_path, league):
    b = make_builder(tmp_path, *league)
    new = b.new_features(2024, "six", None, None)
    assert set(new.columns) <= set(gd.NEW_FEATURES)
    banned = ("spread", "total", "implied", "line", "price", "odds", "pricecompare")
    names = list(gd.NEW_FEATURES) + list(late_frame(b, 2024, "six").columns)
    assert not [n for n in names if any(w in n for w in banned)]
    assert not set(names) & set(sameday.MARKET_COLUMNS)
    pm_cols = {"timing", "point", "market", "hours", "consensus"}
    assert not set(names) & pm_cols
    p_s = b.season_rows(2024)[0]
    t = new.assign(player=p_s.espn_player_id.to_numpy(), game=p_s.espn_game_id.to_numpy())
    one = t[(t.player == "13")].iloc[5]
    assert one.own_state == 3.0 and one.team_submitted == 1.0 and one.uses_fallback == 0.0
    assert one.hours_report_to_tip == pytest.approx(8.5)
    mate = t[(t.player == "10")].iloc[5]
    assert mate.mates_questionable == 1.0
    assert one.mates_questionable == 0.0  # his own state is not counted among his mates
    eve = b.new_features(2024, "eve", None, None)
    assert eve.team_submitted.eq(1.0).all()


def test_weighted_absence_uses_the_chance_and_leaves_own_share_out(tmp_path, league):
    b = make_builder(tmp_path, *league)
    rot = b.rot_season(2024)
    chance = rot[["espn_game_id", "team", "espn_player_id"]].assign(season=2024, chance=1.0)
    chance.loc[chance.espn_player_id == "00", "chance"] = 0.25
    new = b.new_features(2024, "six", None, chance)
    p_s = b.season_rows(2024)[0]
    t = new.assign(player=p_s.espn_player_id.to_numpy(), team=p_s.team.to_numpy())
    mate = t[(t.team == "Team A") & (t.player == "01")].iloc[10]
    m0 = rot[(rot.espn_player_id == "00")].minutes
    assert mate.team_wabs_rot_n == pytest.approx(0.75)
    assert mate.team_wabs_rot_minutes > 0
    assert (m0 > 10).all()
    own = t[(t.team == "Team A") & (t.player == "00")].iloc[10]
    assert own.team_wabs_rot_n == pytest.approx(0.0)  # his own share is left out of his team's
    assert own.own_appear_chance == pytest.approx(0.25)
    vs_a = t.assign(opp=p_s.opponent.to_numpy())
    other_side = vs_a[(vs_a.opp == "Team A") & (vs_a.team == "Team B")].iloc[10]
    assert other_side.opp_wabs_rot_n == pytest.approx(0.75)


def synthetic_appear(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for s in (2021, 2022, 2023, 2024, 2025):
        n = 300
        d = pd.DataFrame({c: rng.normal(size=n) for c in gd.APPEAR_FEATURES})
        d["state_code"] = rng.integers(0, 6, n).astype(float)
        d["season"], d["season_type"] = s, 2
        d["team_submitted"] = 1.0
        d["out_by_rule"] = 0.0
        d["target_playing"] = (d.state_code < 4).astype(float)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_appear_walk_forward_ignores_the_held_season_and_later():
    rows = synthetic_appear(3)
    chance, source = gd.appear_chance(rows)
    assert set(source[rows.season == 2021]) == {"prior_state"}
    assert set(source[rows.season == 2023]) == {"model"}
    other = rows.copy()
    sel = other.season >= 2024
    rng = np.random.default_rng(5)
    other.loc[sel, "target_playing"] = rng.integers(0, 2, sel.sum()).astype(float)
    other.loc[sel, "minutes"] = rng.normal(size=sel.sum())
    c2, _ = gd.appear_chance(other)
    keep = (rows.season < 2024).to_numpy()
    assert np.allclose(c2[keep], chance[keep])
    # fallback rows: out by the rule -> 0, else 1
    fb = rows.copy()
    fb["team_submitted"] = 0.0
    fb["state_code"] = np.nan
    fb["out_by_rule"] = (np.arange(len(fb)) % 2).astype(float)
    c3, s3 = gd.appear_chance(fb)
    assert set(s3) == {"fallback_rule"} and set(c3) == {0.0, 1.0}


def test_feature_piece_and_dictionary(tmp_path, league):
    b = make_builder(tmp_path, *league)
    out = tmp_path / "out"
    frame = gd.feature_piece(b, 2024, "last", out)
    assert {"espn_game_id", "espn_player_id", "season", "tip_utc", "team"} <= set(frame.columns)
    assert frame.season.eq(2024).all()
    conf = gd.feature_piece(b, 2024, "conf", out)
    assert conf.starters_chance.eq(b.season_rows(2024)[0].starter.astype(float).to_numpy()).all()
    assert gd.guard_path(out) == out.resolve()
    with pytest.raises(ValueError):
        gd.guard_path("data/tidy_long/features_last.parquet")


def test_no_test_season_rows_in_a_build(tmp_path):
    games, box = gf.make_league(ABSENT, extra_test_game=True)
    b = make_builder(tmp_path, games, box)
    assert b.p.season.max() == 2024
    with pytest.raises(ValueError):
        gd.starters.check_rows(pd.DataFrame({"season": [2026]}), "features")
    assert st.VALIDATION == 2025


def test_a_build_stops_without_the_starters_and_appearance_tables(tmp_path, league):
    b = make_builder(tmp_path, *league)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="appear"):
        gd.feature_piece(b, 2024, "six", out, required=True)
    keys = b.season_rows(2023)[0][["espn_game_id", "team", "espn_player_id", "season"]]
    keys.assign(chance=0.9, team_game_no=1, state_code=0.0).to_parquet(out / "appear_six.parquet")
    with pytest.raises(FileNotFoundError, match="starters"):
        gd.feature_piece(b, 2024, "six", out, required=True)
    keys.assign(chance=0.5, standin=1.0).to_parquet(out / "starters_six.parquet")
    with pytest.raises(ValueError, match="no row of season 2024"):  # tables of another season
        gd.feature_piece(b, 2024, "six", out, required=True)


def test_the_available_roster_is_built_from_earlier_games_only(tmp_path, league):
    b = make_builder(tmp_path, *league)
    rot = b.rot_season(2024)
    got = b.universe(2024, "six", rot)
    assert len(got) and not got.duplicated().any()
    p_s = b.p[b.p.season == 2024]
    first = p_s.groupby(["team", "espn_player_id"]).team_game_no.min().rename("first_no")
    m = got.merge(first.reset_index(), on=["team", "espn_player_id"], how="left")
    rotation = set(zip(rot.team, rot.team_game_no, rot.espn_player_id, strict=True))
    in_rot = [k in rotation for k in zip(m.team, m.team_game_no, m.espn_player_id, strict=True)]
    # every roster member played for the team in an earlier game of the season or is an expected
    # rotation player (earlier games too): nobody is there because of tonight or a later game
    assert ((m.first_no < m.team_game_no) | np.asarray(in_rot)).all()
    # and the playmaker features are those of the whole-season roster step 1 used
    wide_roster = (
        p_s[["team", "espn_player_id"]]
        .drop_duplicates()
        .merge(b.tg.loc[b.tg.season == 2024, ["espn_game_id", "team", "team_game_no"]], on="team")
    )
    cols = ["espn_game_id", "team", "team_game_no", "espn_player_id"]
    both = pd.concat([wide_roster[cols], rot[cols]]).drop_duplicates()
    old = both.loc[~b.out_fn("six")(both.assign(season=2024)), cols[1:]]
    p_rows, _ = b.season_rows(2024)
    a = gd.gamefeatures.playmaker_out(p_rows, got).sort_values(["team", "team_game_no"])
    c = gd.gamefeatures.playmaker_out(p_rows, old).sort_values(["team", "team_game_no"])
    pd.testing.assert_frame_equal(a.reset_index(drop=True), c.reset_index(drop=True))
    assert a.playmaker_out.sum() > 0  # Team A's player 0 is listed Out all season
