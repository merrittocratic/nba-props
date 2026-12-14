"""nbaprops.starters: the write guard, the test-season guard, the walk-forward leak test, the
candidate roster and its features, on a small synthetic league (no real data)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

import gameday_fixtures as gf  # noqa: E402

from nbaprops import starters as st  # noqa: E402


def make_context(tmp_path, games=None, box=None, matched_extra=None, seasons=None):
    g, b = gf.make_league() if games is None else (games, box)
    index, matched = gf.reports(matched_extra)
    tidy, view = gf.write_tidy(tmp_path, g, b, index, matched)
    return st.Context(tidy, view, floor=False, seasons=seasons or [2023, 2024])


def test_write_guard_refuses_frozen_directories(tmp_path):
    for bad in ("data/tidy_long/x.parquet", "data/sameday/rows.csv", "data/tidy_long"):
        with pytest.raises(ValueError):
            st.guard_path(bad)
        with pytest.raises(ValueError):
            st.write_parquet(pd.DataFrame({"a": [1]}), bad)
    ok = st.guard_path(tmp_path / "gameday" / "x.parquet")
    assert ok.name == "x.parquet"
    st.write_csv(pd.DataFrame({"a": [1]}), tmp_path / "gameday" / "x.csv")
    assert (tmp_path / "gameday" / "x.csv").exists()


def test_test_season_guard_raises(tmp_path):
    with pytest.raises(ValueError):
        st.check_rows(pd.DataFrame({"season": [2025, 2026]}), "rows")
    with pytest.raises(ValueError):
        st.check_rows(pd.DataFrame({"tip_utc": [pd.Timestamp("2025-07-01", tz="UTC")]}), "rows")
    games, box = gf.make_league(extra_test_game=True)
    ctx = make_context(tmp_path, games, box)
    assert ctx.p.season.max() == 2024 and ctx.tg.season.max() == 2024
    assert "9999" not in set(ctx.p.espn_game_id)
    with pytest.raises(ValueError):
        make_context(tmp_path / "again", games, box, seasons=[2024, 2026])


def test_reports_after_last_day_are_dropped(tmp_path):
    index, matched = gf.reports()
    late = index.iloc[[0]].copy()
    late["stamp"] = "late"
    late["report_ts_utc"] = pd.Timestamp("2025-07-02", tz="UTC")
    index = pd.concat([index, late], ignore_index=True)
    row = matched.iloc[[0]].copy()
    row["report_stamp"] = "late"
    matched = pd.concat([matched, row], ignore_index=True)
    tidy, view = gf.write_tidy(tmp_path, *gf.make_league(), index, matched)
    rep = st.load_report_rows(view)
    assert "late" not in set(rep.report_stamp)


def synthetic_rows(seed: int, seasons=(2019, 2020, 2021, 2022)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 400
    parts = []
    for s in seasons:
        x = rng.normal(size=(n, len(st.STARTER_FEATURES)))
        df = pd.DataFrame(x, columns=st.STARTER_FEATURES)
        df["season"] = s
        df["target"] = (x[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(float)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def test_walk_forward_season_s_ignores_season_s_and_later():
    rows = synthetic_rows(1)
    base = st.walk_forward(rows)
    assert base[rows.season == 2019].isna().all()  # nothing earlier: blank
    assert base[rows.season == 2020].notna().all()
    for s in (2020, 2021, 2022):
        other = rows.copy()
        late = other.season >= s  # change season s and every later season, features and target
        rng = np.random.default_rng(99)
        other.loc[late, st.STARTER_FEATURES] = rng.normal(
            size=(late.sum(), len(st.STARTER_FEATURES))
        )
        other.loc[late, "target"] = rng.integers(0, 2, late.sum())
        changed = st.walk_forward(other)
        before = rows.season < s
        assert np.allclose(
            changed[rows.season == s - 1], base[rows.season == s - 1], equal_nan=True
        )
        assert np.allclose(changed[before], base[before], equal_nan=True)
    # season 2021's chance comes from seasons 2019 and 2020 only: changing 2021 targets alone
    other = rows.copy()
    other.loc[other.season == 2021, "target"] = 1.0 - other.loc[other.season == 2021, "target"]
    changed = st.walk_forward(other)
    assert np.allclose(changed[rows.season == 2021], base[rows.season == 2021])


def test_top_five_and_scores():
    rows = pd.DataFrame(
        {
            "espn_game_id": ["g"] * 7,
            "team": ["t"] * 7,
            "espn_player_id": list("abcdefg"),
            "season": 2024,
            "season_type": 2,
            "chance": [0.9, 0.8, 0.7, 0.6, 0.55, 0.3, 0.1],
            "standin": [1, 1, 1, 1, 0, 1, 0],
            "target": [1, 1, 1, 1, 1, 0, 0],
        }
    )
    assert st.top_five(rows).tolist() == [1, 1, 1, 1, 1, 0, 0]
    table = pd.DataFrame(st.score_table(rows, "eve", None, 2024))
    top = table[table.method == "model top five per team-game"].agreement.iloc[0]
    stand = table[table.method.str.startswith("stand-in:")].agreement.iloc[0]
    assert top == 1.0 and stand == pytest.approx(5 / 7)


def traded_player_rows():
    """One game, team A has the players a..f, team B's roster window still lists player f (who
    changed teams): two roster rows for f in the same game, one per team."""
    rows = pd.DataFrame(
        {
            "espn_game_id": ["g"] * 8,
            "team": ["A"] * 6 + ["B", "B"],
            "espn_player_id": list("abcdef") + ["f", "z"],
            "season": 2025,
            "season_type": 2,
            "chance": [0.9, 0.8, 0.7, 0.6, 0.55, 0.1, 0.9, 0.2],
            "standin": [1, 1, 1, 1, 1, 0, 1, 0],
            "target": [1, 1, 1, 1, 1, 0, 0, 0],
        }
    )
    scored = pd.DataFrame(  # f appeared for team A only
        {
            "espn_game_id": ["g"] * 6,
            "team": ["A"] * 6,
            "espn_player_id": list("abcdef"),
            "starter": [True] * 5 + [False],
        }
    )
    return rows, scored


def test_scored_player_rows_count_a_traded_player_once():
    rows, scored = traded_player_rows()
    table = pd.DataFrame(st.score_table(rows, "eve", scored, 2025))
    appeared = table[table.row_set.str.startswith("scored")]
    assert (appeared.n == 6).all()  # not 7: f has a roster row for each team
    top = appeared[appeared.method == "model top five per team-game"].agreement.iloc[0]
    assert top == 1.0  # f's team-A row (chance 0.1, target 0) is the one scored, not team B's
    with pytest.raises(AssertionError):  # a player-game twice in the scored rows is refused
        st.score_table(rows, "eve", pd.concat([scored, scored.iloc[[0]]]), 2025)


def test_rescore_reads_the_stored_files_and_counts_each_player_game_once(tmp_path):
    rows, scored = traded_player_rows()
    out, tidy, same = tmp_path / "out", tmp_path / "tidy", tmp_path / "same"
    for d in (out, tidy, same):
        d.mkdir()
    rows["tip_utc"] = pd.Timestamp("2025-01-05 00:00", tz="UTC")
    rows.to_parquet(out / "starters_eve.parquet")
    ids = ["espn_game_id", "espn_player_id"]
    pd.DataFrame(scored[ids].assign(stat="minutes", variant="ahead")).to_parquet(
        same / "rows_ahead.parquet"
    )
    box = scored.assign(player_name="x")
    box.to_parquet(tidy / "box_scores.parquet")
    table = st.rescore(tidy, same, ["eve"], out)
    appeared = table[table.row_set.str.startswith("scored")]
    assert (appeared.n == 6).all()
    assert list(out.glob("*")) == [out / "starters_eve.parquet"]  # nothing written by rescore


def test_candidates_use_earlier_games_and_the_report_at_the_cut(tmp_path):
    ctx = make_context(tmp_path)
    cand = ctx.candidates("six", 2024)
    assert set(st.STARTER_FEATURES) <= set(cand.columns)
    first = cand[cand.espn_game_id == cand.sort_values("tip_utc").espn_game_id.iloc[0]]
    # the very first 2024 game: roster is the nine players of each team from the previous games
    assert first.groupby("team").size().eq(9).all()
    assert first.target.sum() == 10  # five starters a team
    row = cand[(cand.espn_player_id == "00")].sort_values("tip_utc").iloc[3]
    assert row.last_started == 1.0 and row.share_started_10 == 1.0
    assert row.state_code == 5.0  # Out on the morning report, the six-hour cut
    assert row.team_submitted == 1.0 and row.hours_to_tip == pytest.approx(8.5)
    assert row.has_archive == 1.0 and row.out_by_rule == 1.0


def test_candidates_ignore_tonights_box_score_and_later_reports(tmp_path):
    games, box = gf.make_league()
    base = make_context(tmp_path / "a", games, box)
    last_game = games[games.season == 2024].sort_values("tip_utc").espn_game_id.iloc[-1]
    changed = box.copy()
    sel = changed.espn_game_id == last_game
    changed.loc[sel, "starter"] = ~changed.loc[sel, "starter"]
    changed.loc[sel, "minutes"] = changed.loc[sel, "minutes"] + 9
    changed.loc[sel, "pts"] = changed.loc[sel, "pts"] + 20
    other = make_context(tmp_path / "b", games, changed)
    for cut in ("eve", "six", "last"):
        a = base.candidates(cut, 2024)
        b = other.candidates(cut, 2024)
        a, b = (x[x.espn_game_id == last_game].sort_values("espn_player_id") for x in (a, b))
        assert len(a) == len(b) > 0
        feats = [*st.STARTER_FEATURES, "standin"]
        pd.testing.assert_frame_equal(
            a[feats].reset_index(drop=True), b[feats].reset_index(drop=True)
        )
        assert not (a.target.to_numpy() == b.target.to_numpy()).all()  # only the target moved
    # a report printed after the cut changes nothing at that cut
    last_day = pd.Timestamp(games[games.espn_game_id == last_game].tip_utc.iloc[0]).normalize()
    stamp = "after"
    extra_idx = {"stamp": stamp, "report_ts_utc": last_day + pd.Timedelta(hours=23, minutes=20)}
    index, matched = gf.reports()
    index = pd.concat([index, pd.DataFrame([{**extra_idx, "rows": 1, "pages": 1}])])
    day = last_day.tz_localize(None)
    row = {"report_stamp": stamp, "game_date": day, "team": gf.TEAMS[0], "status": "Out",
           "pid": "01", "reason_cat": "rest", "season": 2024}  # fmt: skip
    matched = pd.concat([matched, pd.DataFrame([row])], ignore_index=True)
    tidy, view = gf.write_tidy(tmp_path / "c", games, box, index, matched)
    late_ctx = st.Context(tidy, view, floor=False, seasons=[2023, 2024])
    for cut in ("eve", "six", "last"):
        a = base.candidates(cut, 2024)
        b = late_ctx.candidates(cut, 2024)
        key = ["espn_game_id", "espn_player_id"]
        pd.testing.assert_frame_equal(
            a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
        )


def test_fallback_when_no_report_and_blank_report_features(tmp_path):
    ctx = make_context(tmp_path)
    cand = ctx.candidates("eve", 2023)  # the fixture has no report for any 2023 game
    assert cand.state_code.isna().all() and cand.hours_to_tip.isna().all()
    assert (cand.team_submitted == 0).all()


def test_write_guard_sees_through_links_both_ways(tmp_path, monkeypatch):
    # a link inside tidy_long that points out of it (as game_lines.parquet does), and a link
    # outside it that points in (as data/sameday/tidy_view does): both are refused
    frozen = tmp_path / "data" / "tidy_long"
    frozen.mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (frozen / "lines.parquet").symlink_to(tmp_path / "elsewhere" / "lines.parquet")
    (frozen / "kept.txt").write_text("x")
    (tmp_path / "view").mkdir()
    (tmp_path / "view" / "kept.txt").symlink_to(frozen / "kept.txt")
    monkeypatch.chdir(tmp_path)
    for bad in ("data/tidy_long/lines.parquet", "view/kept.txt", "data/../data/tidy_long/new.csv"):
        with pytest.raises(ValueError):
            st.guard_path(bad)
    with pytest.raises(ValueError):
        st.write_csv(pd.DataFrame({"a": [1]}), "data/tidy_long/lines.parquet")
    assert not (tmp_path / "elsewhere" / "lines.parquet").exists()
    assert st.guard_path("data/gameday/x.parquet").name == "x.parquet"


def test_games_played_this_season_starts_at_zero(tmp_path):
    ctx = make_context(tmp_path)
    cand = ctx.candidates("six", 2024).sort_values("tip_utc")
    first = cand[cand.espn_game_id == cand.espn_game_id.iloc[0]]
    assert first.games_played_season.eq(0.0).all()  # not the count of last season's games
    assert first.share_started_10.notna().all()  # his form still carries over
    later = cand[cand.espn_player_id == "01"]
    assert later.games_played_season.tolist() == list(range(len(later)))


def test_a_full_fit_needs_the_pieces_of_every_season(tmp_path):
    rows = synthetic_rows(3)
    rows["standin"] = 0.0
    for extra in ("espn_game_id", "team", "espn_player_id", "tip_utc", "season_type"):
        if extra not in rows:
            rows[extra] = "x" if extra != "tip_utc" else pd.Timestamp("2022-01-01", tz="UTC")
    work = tmp_path / "out" / "work"
    work.mkdir(parents=True)
    for s in (2021, 2022):
        rows[rows.season == s].to_parquet(work / f"starters_rows_six_{s}.parquet")
    with pytest.raises(FileNotFoundError, match="needs"):
        st.fit_and_write(tmp_path, ["six"], [2021, 2022], tmp_path / "out", smoke=False)
    assert not (tmp_path / "out" / "starters_six.parquet").exists()
