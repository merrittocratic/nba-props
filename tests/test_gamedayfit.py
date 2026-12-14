"""nbaprops.gamedayfit on small synthetic frames (no real data): the write and test-season guards,
the feature lists (no game market feature, no pricecompare column), the walk-forward leak test, the
any-time stacked rows, the ladder's line join, the row file's recomputable scores, the gap share
and the winner rule."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from nbaprops import gamedayfit as gfit  # noqa: E402
from nbaprops import statmodel  # noqa: E402
from nbaprops.quantiles import QUANTILES, quantile_report  # noqa: E402

LISTS = {m: ["f1", "f2", "a_late", "n_new"] for m in gfit.MODELS}


@pytest.fixture(autouse=True)
def small_trees(monkeypatch):
    monkeypatch.setattr(statmodel, "TUNED", {})
    monkeypatch.setitem(statmodel.BOOSTED, "max_iter", 15)


def make_frame(seed=0, per_season=240, seasons=range(2019, 2026), shift=0.0):
    rng = np.random.default_rng(seed)
    parts = []
    for s in seasons:
        n = per_season
        f1, f2 = rng.normal(size=n), rng.normal(size=n)
        late = rng.normal(size=n) + shift
        minutes = np.clip(24 + 6 * f1 + 3 * late + rng.normal(0, 4, n), 0, 46).round()
        rate = 0.4 * (1 + 0.2 * f2)
        day = pd.Timestamp(f"{s - 1}-11-01", tz="UTC") + pd.to_timedelta(
            rng.integers(0, 150, n), "D"
        )
        parts.append(
            pd.DataFrame(
                {
                    "espn_game_id": [f"{s}{i // 8:04d}" for i in range(n)],
                    "espn_player_id": [f"p{i}" for i in range(n)],
                    "player_name": "x",
                    "team": "AAA",
                    "opponent": "BBB",
                    "tip_utc": day + pd.Timedelta(hours=1),
                    "season": s,
                    "season_type": 2,
                    "minutes": minutes,
                    "pts": rng.poisson(minutes * rate),
                    "reb": rng.poisson(minutes * 0.15),
                    "ast": rng.poisson(minutes * 0.1),
                    "fg3m": rng.poisson(minutes * 0.05),
                    "f1": f1.astype("float32"),
                    "f2": f2.astype("float32"),
                    "a_late": late.astype("float32"),
                    "n_new": rng.normal(size=n).astype("float32"),
                }
            )
        )
    return gfit.order_rows(pd.concat(parts, ignore_index=True))


# ---------------------------------------------------------------------------------- guards


def test_write_guard_refuses_frozen_directories(tmp_path):
    for bad in ("data/tidy_long/x.parquet", "data/sameday/rows.csv", "data/tidy_long"):
        with pytest.raises(ValueError):
            gfit.write_text("x", bad)
        with pytest.raises(ValueError):
            gfit.write_parquet(pd.DataFrame({"a": [1]}), bad)
        with pytest.raises(ValueError):
            gfit.write_csv(pd.DataFrame({"a": [1]}), bad)
    with pytest.raises(ValueError):
        gfit.main(["ladder", "--out-dir", "data/tidy_long"])
    gfit.write_text("ok", tmp_path / "a" / "x.txt")
    assert (tmp_path / "a" / "x.txt").read_text() == "ok"


def test_test_season_guard(tmp_path):
    # a frame carrying season 2026 is cut to <= 2025 by check_frame; tips after 2025-06-30 raise
    cut = gfit.check_frame(pd.DataFrame({"season": [2025, 2026], "a": [1, 2]}), "rows")
    assert cut.season.tolist() == [2025]
    late = pd.DataFrame({"season": [2025], "tip_utc": [pd.Timestamp("2025-07-01", tz="UTC")]})
    with pytest.raises(ValueError):
        gfit.check_frame(late, "rows")
    # the features_wide read drops a 2026 row in the read and returns none of them
    df = make_frame(per_season=20, seasons=[2024, 2025])
    df2026 = df.iloc[:5].assign(season=2026)
    pd.concat([df, df2026]).to_parquet(tmp_path / "features_wide.parquet", index=False)
    got = gfit.read_wide(tmp_path, ["espn_game_id", "f1"])
    assert got.season.max() == 2025 and len(got) == len(df)


# ---------------------------------------------------------------------------------- features


def dictionary_frame():
    rows = [("f1", "form"), ("f2", "form"), ("late1", "availability"), ("late2", "teammates out"),
            ("game_total", "game market"), ("team_spread", "game market")]  # fmt: skip
    return pd.DataFrame(rows, columns=["name", "group"])


def test_feature_lists_have_no_market_and_no_pricecompare_column():
    d = dictionary_frame()
    kept = {m: ["f1", "late1", "game_total", "team_spread", "f2"] for m in gfit.MODELS}
    gd = pd.DataFrame(
        {"name": ["late1", "late2", "own_state", "starters_chance"],
         "source": ["rebuilt", "rebuilt", "new", "new"]}
    )  # fmt: skip
    out = gfit.feature_lists(kept, d, gd, anytime=False)
    for cols in out.values():
        assert cols == ["f1", "f2", "late1", "late2", "own_state", "starters_chance"]
    anytime = gfit.feature_lists(kept, d, gd, anytime=True)
    assert anytime["minutes"][-2:] == gfit.STACK_INPUTS
    for bad in ("game_total", "team_implied", "over_price", "fair", "band", "line_spread"):
        with pytest.raises(ValueError):
            gfit.assert_clean_features(["f1", bad], d)


def test_real_dictionary_lists_are_clean_when_the_data_exists():
    from pathlib import Path

    path = Path("data/tidy_long/features_wide_dictionary.parquet")
    gdp = Path("data/gameday/smoke/gameday_dictionary.csv")
    if not (path.exists() and gdp.exists()):
        pytest.skip("no data")
    d = pd.read_parquet(path)
    gd = pd.read_csv(gdp)
    # the whole dictionary except the late groups is a legal feature list
    names = [n for n in d.name if n not in set(d.loc[d.group.isin(statmodel.LATE_GROUPS), "name"])]
    gfit.assert_clean_features([*names, *gd.name], d)


# ---------------------------------------------------------------------------------- cuts


def test_hours_cut_to_tip():
    tip = pd.Series(pd.to_datetime(["2025-01-10 00:00", "2025-01-10 18:00"], utc=True))
    assert np.allclose(gfit.hours_cut_to_tip(tip, "six"), 6.0)
    assert np.allclose(gfit.hours_cut_to_tip(tip, "last"), 0.5)
    assert np.allclose(gfit.hours_cut_to_tip(tip, "conf"), 0.5)
    # tip 7 PM ET on 2025-01-09: the evening cut is 11:59 PM ET on 2025-01-08, 19 h 1 min before
    eve = gfit.hours_cut_to_tip(tip, "eve")
    assert eve[0] == pytest.approx(19 + 1 / 60)
    assert eve[1] == pytest.approx(13 + 1 / 60)


def test_stacked_rows_carry_the_right_cut_inputs():
    base = make_frame(per_season=40, seasons=[2022, 2023, 2024])
    eve = base.assign(a_late=base.a_late + 100)
    conf = base.assign(a_late=base.a_late + 200)
    stacked = gfit.stack_cuts({"eve": eve, "conf": conf}, (2022, 2023))
    sel = base[base.season <= 2023]
    assert len(stacked) == 2 * len(sel)
    assert stacked.season.max() == 2023
    e, c = stacked[stacked.cut == "eve"], stacked[stacked.cut == "conf"]
    assert (e.five_confirmed == 0).all() and (c.five_confirmed == 1).all()
    assert np.allclose(c.hours_cut_to_tip, 0.5)
    assert np.allclose(e.hours_cut_to_tip, gfit.hours_cut_to_tip(e.tip_utc, "eve"))
    assert (e.a_late.to_numpy() > 90).all() and (c.a_late.to_numpy() > 190).all()
    assert (e.a_late.to_numpy() < 110).all() and (c.a_late.to_numpy() < 210).all()
    # the rows are the same player-games, once each per cut
    assert not e.duplicated(gfit.IDS).any() and not c.duplicated(gfit.IDS).any()
    assert set(e.espn_player_id + e.espn_game_id) == set(c.espn_player_id + c.espn_game_id)


# ---------------------------------------------------------------------------------- walk-forward


def test_walk_forward_does_not_see_the_held_season_or_later():
    frame = make_frame(seed=1, seasons=range(2019, 2025))
    base = gfit.walk_predict({"six": frame}, LISTS, 2023, 2019, False)["six"]
    changed = frame.copy()
    later = changed.season >= 2023
    for c in ("minutes", "pts", "reb", "ast", "fg3m"):  # the held season's own results
        changed.loc[later, c] = changed.loc[later, c] * 3 + 5
    after = changed.season > 2023
    for c in ("f1", "f2", "a_late", "n_new"):  # features of every later season
        changed.loc[after, c] = changed.loc[after, c] + 50
    again = gfit.walk_predict({"six": changed}, LISTS, 2023, 2019, False)["six"]
    pred = [c for c in base.columns if c.startswith("pred_")]
    assert len(pred) == 9
    np.testing.assert_allclose(base[pred].to_numpy(), again[pred].to_numpy(), rtol=0, atol=0)
    # the fit does use earlier seasons: changing one changes the prediction
    earlier = frame.copy()
    early = earlier.season == 2021
    earlier.loc[early, "pts"] = earlier.loc[early, "pts"] * 4 + 3
    earlier.loc[early, "minutes"] = earlier.loc[early, "minutes"] * 0.5
    moved = gfit.walk_predict({"six": earlier}, LISTS, 2023, 2019, False)["six"]
    assert not np.allclose(base[pred].to_numpy(), moved[pred].to_numpy())


def test_any_time_walk_forward_does_not_see_the_held_season_or_later():
    base = make_frame(seed=2, seasons=range(2019, 2025))
    frames = {"eve": base, "conf": base.assign(a_late=base.a_late * 2)}
    lists = {m: [*LISTS[m], *gfit.STACK_INPUTS] for m in gfit.MODELS}
    frames = {c: gfit.add_cut_inputs(f, c) for c, f in frames.items()}
    ref = gfit.walk_predict(frames, lists, 2023, 2019, True)
    changed = {}
    for c, f in frames.items():
        f = f.copy()
        f.loc[f.season >= 2023, ["minutes", "pts"]] *= 2
        f.loc[f.season > 2023, "f1"] += 30
        changed[c] = f
    out = gfit.walk_predict(changed, lists, 2023, 2019, True)
    pred = [c for c in ref["eve"].columns if c.startswith("pred_")]
    for c in frames:
        np.testing.assert_allclose(ref[c][pred].to_numpy(), out[c][pred].to_numpy(), atol=0)
        assert (ref[c].season == 2023).all()
    # one fit scores both cuts, and the cuts differ because their late column does
    assert not np.allclose(ref["eve"].pred_minutes, ref["conf"].pred_minutes)


# ---------------------------------------------------------------------------------- the ladder


def line_rows():
    rows = []
    specs = [
        ("consensus", "main", True, 20.5),
        ("consensus", "main", False, 19.5),
        ("consensus", "alt", True, 15.5),
        ("dk", "main", True, 21.5),
    ]
    for timing in ("open", "close"):
        for book, lt, modal, pt in specs:
            rows.append((timing, "g1", "p1", "pts", pt, book, lt, modal))
            rows.append((timing, "g1", "p2", "pts", pt + 1, book, lt, modal))
    return pd.DataFrame(
        rows, columns=["timing", "espn_game_id", "espn_player_id", "market", "point", "book",
                       "line_type", "modal"]
    )  # fmt: skip


def test_line_join_is_one_row_per_player_game_market_and_timing():
    lines = gfit.headline_lines(line_rows())
    assert len(lines) == 4  # 2 timings x 2 players
    assert not lines.duplicated(["timing", *gfit.IDS, "stat"]).any()
    assert set(lines.line) == {20.5, 21.5}
    rows = pd.DataFrame(
        {"espn_game_id": ["g1", "g1", "g1"], "espn_player_id": ["p1", "p2", "p3"],
         "stat": ["pts", "pts", "pts"], "actual": [1.0, 2.0, 3.0]}
    )  # fmt: skip
    joined = gfit.attach_line(rows, lines, "open")
    assert len(joined) == 3 and joined.line.isna().tolist() == [False, False, True]
    dup = pd.concat([line_rows(), line_rows().iloc[[0]]])
    with pytest.raises(AssertionError):
        gfit.headline_lines(dup)


def make_rows(point, seed=0, n=400, days=40):
    rng = np.random.default_rng(seed)
    actual = rng.poisson(10, n).astype(float)
    spread = np.array([-3.0, 0.0, 3.0])
    q = {s: np.tile(np.round(point + np.linspace(-6, 6, 19)), (n, 1)) for s in gfit.SERIES}
    pred = pd.DataFrame(
        {"espn_game_id": [f"g{i}" for i in range(n)], "espn_player_id": "p", "tip_utc":
         pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(rng.integers(0, days, n), "D"),
         "minutes": actual, "pts": actual, "reb": actual, "ast": actual, "fg3m": actual,
         "pred_minutes": point, "pred_pts": point, "pred_reb": point, "pred_ast": point,
         "pred_fg3m": point}
    )  # fmt: skip
    del spread
    return pred, q


def test_row_file_scores_are_recomputable():
    pred, q = make_rows(10.0)
    rows = gfit.rows_long(pred, q, "v", "m")
    assert len(rows) == len(pred) * len(gfit.SERIES)
    g = rows[rows.stat == "pts"]
    got = gfit.series_metrics(g)
    full = np.stack([q["pts"][:, i] for i in range(19)], axis=1)
    ref = quantile_report(g.actual.to_numpy(), full, integer=True)
    assert got["inside_10_90"] == pytest.approx(ref["inside 80% range"])
    assert got["below_10"] == pytest.approx(ref["below 10%"])
    assert got["mean_miss"] == pytest.approx(np.abs(g.actual - g.point).mean())
    assert got["lean"] == pytest.approx((g.point - g.actual).mean())
    assert QUANTILES[gfit.Q10] == 0.1 and QUANTILES[gfit.Q90] == 0.9
    combo = rows[rows.stat == "pts+reb"]
    assert np.allclose(combo.point, 20.0) and np.allclose(combo.actual, 2 * g.actual.to_numpy())


def test_line_metrics_and_half_point_form():
    g = pd.DataFrame({"actual": [10.0, 20.0], "point": [12.3, 18.9], "line": [10.5, np.nan]})
    m = gfit.line_metrics(g)
    assert m["n"] == 1 and m["line"] == pytest.approx(0.5)
    assert m["ours"] == pytest.approx(2.3) and m["ours_half"] == pytest.approx(2.5)
    assert m["pct"] == pytest.approx((2.3 / 0.5 - 1) * 100)
    assert gfit.half_point(np.array([24.3, 24.9, 24.0]))[0] == 24.5
    none = gfit.line_metrics(g.assign(line=np.nan))
    assert none["n"] == 0


def test_gap_share_of_a_version_halfway_is_one_half():
    pred, q = make_rows(10.0, seed=3)
    ahead = gfit.rows_long(pred, q, "ahead", "x")
    tip = ahead.copy()
    tip["point"] = tip.actual  # perfect
    mid = ahead.copy()
    mid["point"] = (ahead.point + tip.point) / 2
    rows = {"ahead|x": ahead, "true|x": tip, "mid|x": mid}
    out = gfit.gap_recovered(rows, "ahead|x", "true|x", 50)
    m = out[(out.series == "pts") & (out.metric == "mean miss")]
    assert m.share_recovered.iloc[0] == pytest.approx(0.5, abs=1e-9)
    assert m.lo.iloc[0] <= 0.5 <= m.hi.iloc[0]


def test_ladder_text_starts_with_a_key_that_names_the_labels_and_pairings():
    cols = ["label", "range_method", "n", "mean_miss", "rmse", "pinball_10_90", "pinball",
            "inside_10_90", "lean", "paired_timing", "paired_n", "paired_ours", "paired_line",
            "paired_pct", "paired_pct_half", "close_n", "close_ours", "close_line", "close_pct",
            "close_pct_half"]  # fmt: skip
    ladder = pd.DataFrame([dict.fromkeys(cols, 1.0) | {"series": s, "label": "x",
                           "range_method": "old_settings", "paired_timing": "open"}
                           for s in ("minutes", "pts")])  # fmt: skip
    text = gfit.render_ladder(ladder, pd.DataFrame())
    assert text.isascii()
    head, rest = text.split("## minutes: against outcomes")
    assert "## Key" in head and text.index("## Key") < text.index("## minutes")
    for label in (info[2] for info in gfit.YARDSTICKS.values()):
        assert label.split(":")[0] in head
    for design in gfit.DESIGNS:
        assert design in head
    for cut in gfit.CUTS:
        assert f"`{cut}`" in head
    for method in ("step1_old_settings", "old_settings", "walk_settings"):
        assert method in head
    assert "appears twice" in head and "`percut_six6_six`" in head and "_pruned" in head
    assert "only rows with a consensus line" in head
    for timing in gfit.PAIRED_LINE.values():
        assert timing in head


def test_winner_rule_ranks_complete_designs_by_the_average_ratio():
    rows = []
    for design, ratio in (("a", 1.0), ("b", 0.9), ("c", 0.8)):
        for cut in gfit.CUTS if design != "c" else gfit.CUTS[:3]:
            rows.append({"design": design, "cut": cut, "ratio": ratio, "ratio_minutes": ratio,
                         "ratio_pts": ratio})  # fmt: skip
    ranking = gfit.choose_winner(pd.DataFrame(rows))
    assert ranking.design.tolist() == ["b", "a", "c"]  # c lacks a cut, so it is not ranked first
    assert ranking.ranked.tolist() == [True, True, False]


# ---------------------------------------------------------------------------------- stacked fits


def test_stacked_early_stopping_holds_out_whole_player_games():
    base = make_frame(seed=4, per_season=300, seasons=[2022, 2023])
    frames = {c: gfit.add_cut_inputs(base, c) for c in ("eve", "six", "last", "conf")}
    stacked = gfit.stack_cuts(frames, (2022, 2023))
    held = gfit.stop_rows(stacked, 0.1)
    key = stacked.espn_game_id + "|" + stacked.espn_player_id
    per_game = pd.Series(held).groupby(key.to_numpy()).agg(["min", "max", "size"])
    assert (per_game["size"] == 4).all()
    assert (per_game["min"] == per_game["max"]).all()  # every copy on the same side
    assert 0.05 < held.mean() < 0.15
    lists = {m: [*LISTS[m], *gfit.STACK_INPUTS] for m in gfit.MODELS}
    models = gfit.fit_models(stacked, lists, stacked=True)
    assert set(models) == set(gfit.MODELS)
    pred = gfit.predict(models, frames["six"])
    assert np.isfinite(pred.pred_minutes).all() and len(pred) == len(base)
    # the same rows held out whatever the order of the stacked table
    shuffled = stacked.sample(frac=1.0, random_state=3)
    again = pd.Series(gfit.stop_rows(shuffled, 0.1), index=shuffled.index).sort_index()
    assert np.array_equal(again.to_numpy(), held)


# ---------------------------------------------------------------------------------- a full run


def make_world(tmp_path, per_season=700):
    """A synthetic tidy dir, cut tables, step 1 rows and line file: the files a full (not smoke)
    run reads, with a test-season row in every table that could hold one."""
    rng = np.random.default_rng(11)
    wide = make_frame(seed=5, per_season=per_season, seasons=range(2019, 2027))
    f1 = wide.f1.to_numpy(float)
    late = wide.a_late.to_numpy(float)
    minutes = np.clip(18 + 10 * f1 + 3 * late + rng.normal(0, 4, len(wide)), 0, 46).round()
    wide["minutes"] = minutes
    wide["pts"] = rng.poisson(minutes * 0.4 * (1 + 0.2 * np.clip(wide.f2, -2, 2)))
    wide["season_type"] = np.where(rng.uniform(size=len(wide)) < 0.9, 2, 3)
    wide["game_total"] = 220.0 + rng.normal(size=len(wide))  # a game market feature
    tidy, out, same = tmp_path / "tidy", tmp_path / "gameday", tmp_path / "sameday"
    for d in (tidy, out, same):
        d.mkdir()
    wide.to_parquet(tidy / "features_wide.parquet", index=False)
    dictionary = pd.DataFrame(
        [("f1", "form", "x"), ("f2", "form", "x"), ("a_late", "availability", "x"),
         ("game_total", "game market", "x")],
        columns=["name", "group", "meaning"],
    )  # fmt: skip
    dictionary.to_parquet(tidy / "features_wide_dictionary.parquet", index=False)
    for m in gfit.MODELS:
        (tidy / f"kept_features_{m}.txt").write_text("f1\nf2\na_late\ngame_total\n")
    settings = {m: {"best_params": {"max_iter": 30, "learning_rate": 0.3}} for m in gfit.MODELS}
    (tidy / "tuned_settings.json").write_text(json.dumps(settings))
    old = wide[wide.season.between(2021, 2025)][[*gfit.FRAME_KEYS, *gfit.TARGETS]].copy()
    old.insert(len(gfit.FRAME_KEYS), "fold", np.where(old.season == 2025, "validation", "walk"))
    f1_old = wide.loc[old.index, "f1"].to_numpy(float)
    old["pred_minutes"] = np.clip(18 + 10 * f1_old, 0.5, 44)
    for stat, rate in (("pts", 14.4), ("reb", 5.4), ("ast", 3.6), ("fg3m", 1.8)):
        old[f"pred_rate36_{stat}"] = rate
        old[f"pred_{stat}"] = rate * old.pred_minutes / 36
    old.to_parquet(tidy / "walkforward.parquet", index=False)
    keep = wide[wide.season <= 2025]
    for i, cut in enumerate(gfit.CUTS):
        table = keep[[*gfit.IDS, "season", "tip_utc", "team", "season_type"]].copy()
        noise = rng.normal(0, 1.5 - 0.4 * i, len(keep))  # later cuts know more
        table["a_late"] = (keep.a_late.to_numpy() + noise).astype("float32")
        table["n_new"] = keep.n_new.to_numpy()
        table.to_parquet(out / f"features_{cut}.parquet", index=False)
    pd.DataFrame(
        [("a_late", "availability", "x", "rebuilt"), ("n_new", "report detail", "x", "new")],
        columns=["name", "group", "meaning", "source"],
    ).to_csv(out / "gameday_dictionary.csv", index=False)
    scored = gfit.regular_2025(wide)
    for name, err in (("ahead", 5.0), ("true", 3.0)):
        parts = []
        for stat in gfit.SERIES:
            actual = gfit.actual_of(scored, stat)
            parts.append(
                pd.DataFrame(
                    {
                        "variant": name,
                        "espn_game_id": scored.espn_game_id,
                        "espn_player_id": scored.espn_player_id,
                        "game_date": scored.tip_utc.dt.tz_localize(None).dt.normalize(),
                        "stat": stat,
                        "actual": actual,
                        "prediction": actual + rng.normal(0, err, len(scored)),
                        "q10": actual - 6,
                        "q90": actual + 6,
                    }
                )  # fmt: skip
            )
        pd.concat(parts, ignore_index=True).to_parquet(same / f"rows_{name}.parquet", index=False)
    pd.DataFrame(
        [{"variant": v, "row_set": "regular", "series": s, "n": len(scored), "inside_10_90": 0.8}
         for v in ("ahead", "true") for s in gfit.SERIES]
    ).to_csv(same / "scores.csv", index=False)  # fmt: skip
    lines = []
    for timing, share in (("open", 0.3), ("morning", 0.5), ("close", 0.7)):
        has = scored[rng.uniform(size=len(scored)) < share]
        lines.append(
            pd.DataFrame(
                {
                    "timing": timing,
                    "espn_game_id": has.espn_game_id,
                    "espn_player_id": has.espn_player_id,
                    "market": "pts",
                    "point": np.floor(has.pts.to_numpy(float)) + 0.5,
                    "book": "consensus",
                    "line_type": "main",
                    "modal": True,
                    "fold": "validation",
                    "season": 2025,
                }
            )  # fmt: skip
        )
    lines.append(lines[-1].iloc[:20].assign(season=2026, fold="test"))
    pd.concat(lines, ignore_index=True).to_parquet(tidy / "pricecompare_rows.parquet", index=False)
    return tidy, out, same, scored


def listing(folder):
    return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in folder.iterdir())


def test_a_full_run_on_a_synthetic_world(tmp_path, monkeypatch):
    """Every command on the full-run (not smoke) paths: fit both kinds of design, winner, prune,
    walk, ranges, ladder. Nothing is written beside the inputs, no test-season row is read, no
    game market or line column reaches a fit, and the walk can be resumed."""
    monkeypatch.setattr(gfit.prune, "MIN_FEATURES", 1)
    tidy, out, same, scored = make_world(tmp_path)
    before = listing(tidy), listing(same)
    src = gfit.Source(tidy, out, smoke=False, sameday_dir=same)
    for design in ("percut_six6", "anytime_six6"):
        lists = src.lists(design)
        for cols in lists.values():
            assert "game_total" not in cols and "a_late" in cols and "n_new" in cols
            assert not set(cols) & set(gfit.PRICECOMPARE_COLUMNS)
    frame = src.frame("six", ["f1", "a_late", "n_new"])
    assert frame.season.max() == 2025 and frame.season.min() == 2019
    assert len(frame) == 7 * 700 and "season_x" not in frame and "season_y" not in frame
    cut_table = pd.read_parquet(out / "features_six.parquet")
    merged = frame.merge(cut_table[[*gfit.IDS, "a_late"]], on=gfit.IDS, suffixes=("", "_cut"))
    assert np.array_equal(merged.a_late.to_numpy(), merged.a_late_cut.to_numpy())  # not wide's

    gfit.run_fit(src, "percut_six6", None, False, 200)
    gfit.run_fit(src, "anytime_six6", None, False, 200)
    gfit.run_winner(src)
    pick = gfit.winner_design(out)
    assert pick in ("percut_six6", "anytime_six6")
    note = json.loads((out / "winner.json").read_text())["note"]
    assert "development choice" in note
    for design in ("percut_six6", "anytime_six6"):
        for cut in gfit.CUTS:
            pred = pd.read_parquet(out / f"preds_{design}_{cut}.parquet")
            assert len(pred) == len(scored) and (pred.season == 2025).all()
            rows = pd.read_parquet(out / f"rows_{design}_{cut}.parquet")
            assert len(rows) == len(scored) * len(gfit.SERIES)
            assert not rows.duplicated([*gfit.IDS, "stat"]).any()

    gfit.run_walk(src, "percut_six6", ["six"], False, False)
    walk = pd.read_parquet(out / "walk_percut_six6_six.parquet")
    assert sorted(walk.season.unique()) == [2021, 2022, 2023, 2024] and (walk.fold == "walk").all()
    assert all((out / "work" / f"walk_percut_six6_six_{s}.parquet").exists() for s in walk.season)
    # resumed: the pieces are on disk, so no fit is made again
    (out / "walk_percut_six6_six.parquet").unlink()
    with monkeypatch.context() as m:
        m.setattr(gfit, "fit_models", lambda *a, **k: pytest.fail("a finished season was refitted"))
        gfit.run_walk(src, "percut_six6", ["six"], False, False)
    again = pd.read_parquet(out / "walk_percut_six6_six.parquet")
    pd.testing.assert_frame_equal(walk, again)
    gfit.run_ranges(src, "percut_six6", ["six"], False, 200)
    wf_rows = pd.read_parquet(out / "rows_percut_six6_six_wf.parquet")
    assert set(wf_rows.range_method) == {"walk_settings"}

    gfit.run_prune(src, "percut_six6", "six", ["minutes"], 200)
    kept = (out / "kept_percut_six6_six_minutes.txt").read_text().split()
    assert kept and set(kept) <= set(src.lists("percut_six6")["minutes"])
    assert (out / "work" / "prune_rounds_percut_six6_six_minutes.parquet").exists()
    assert (out / "rows_percut_six6_six_pruned.parquet").exists()
    dropped = pd.read_csv(out / "prune_dropped_percut_six6_six.csv")
    assert set(dropped.model) == set(gfit.MODELS)
    assert not dropped[dropped.model == "rate_pts"].pruned.any()  # not pruned: its full list
    assert set(src.lists("percut_six6", "six", pruned=True)["rate_pts"]) == set(
        src.lists("percut_six6")["rate_pts"]
    )

    gfit.run_ladder(src, 50)
    ladder = pd.read_csv(out / "ladder.csv")
    assert {"ahead", "true", "percut_six6_six", "percut_six6_six_pruned"} <= set(ladder.version)
    assert (ladder.n == len(scored)).all()
    pts = ladder[ladder.series == "pts"].set_index(["version", "range_method"])
    six = pts.loc[("percut_six6_six", "old_settings")]
    assert six.paired_timing == "morning" and six.paired_n == six.morning_n > 0
    assert pts.loc[("percut_six6_eve", "old_settings")].paired_timing == "open"
    assert pts.loc[("percut_six6_conf", "old_settings")].paired_timing == "close"
    assert six.close_n > six.morning_n > six.open_n > 0  # every version against every timing
    assert pts.loc[("ahead", "step1_old_settings")].inside_10_90 == pytest.approx(0.8)
    assert 0 < six.inside_10_90 < 1 and six.inside_source == "row_file"
    # every outcome number of the ladder recomputed from the row file alone
    rows = pd.read_parquet(out / "rows_percut_six6_six.parquet")
    g = rows[rows.stat == "pts"]
    assert six.mean_miss == pytest.approx((g.actual - g.point).abs().mean())
    assert six.rmse == pytest.approx(np.sqrt(((g.actual - g.point) ** 2).mean()))
    assert six.lean == pytest.approx((g.point - g.actual).mean())
    assert six.inside_10_90 == pytest.approx(((g.pos >= 0.1) & (g.pos < 0.9)).mean())
    gap = pd.read_csv(out / "ladder_gap.csv")
    assert {"mean miss", "squared error"} == set(gap.metric)
    assert (out / "ladder.md").read_text().isascii()
    assert (listing(tidy), listing(same)) == before  # the inputs were only read


def test_a_full_run_refuses_a_short_cut_table_and_other_scored_rows(tmp_path):
    tidy, out, same, scored = make_world(tmp_path, per_season=120)
    src = gfit.Source(tidy, out, smoke=False, sameday_dir=same)
    table = pd.read_parquet(out / "features_eve.parquet")
    table[table.season != 2020].to_parquet(out / "features_eve.parquet", index=False)
    with pytest.raises(AssertionError, match="features_eve"):
        src.frame("eve", ["f1", "a_late"])
    table.iloc[5:].to_parquet(out / "features_eve.parquet", index=False)
    with pytest.raises(AssertionError, match="features_eve"):
        src.frame("eve", ["f1", "a_late"])
    # a cut table carrying a test-season row: cut in the read, so the frame never holds it
    extra = table.iloc[:3].assign(season=2026)
    pd.concat([table, extra]).to_parquet(out / "features_six.parquet", index=False)
    assert src.frame("six", ["f1", "a_late"]).season.max() == 2025
    # the scored rows must be step 1's
    keys = scored[gfit.IDS]
    gfit.check_scored_rows(src, keys, "ok")
    with pytest.raises(AssertionError):
        gfit.check_scored_rows(src, keys.iloc[1:], "one short")
    with pytest.raises(AssertionError):
        gfit.check_scored_rows(src, pd.concat([keys, keys.iloc[:1]]), "one twice")
    smoke = gfit.Source(tidy, out, smoke=True, sameday_dir=same)
    gfit.check_scored_rows(smoke, keys.iloc[:50], "a smoke subset")
