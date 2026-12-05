"""Weeksheet: each flag rule, one row per player-game, nothing changes when results on or after
the as-of day change, the page is plain ASCII and defines every flag."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # needs the `model` dependency group

from nbaprops import forecast as fc  # noqa: E402
from nbaprops import weeksheet as ws  # noqa: E402

AS_OF = date(2025, 2, 1)
STATS_LEVELS = fc.LEVEL_NAMES


def games(n_before=16, n_after=2):
    """Team 'A' plays one game a day; the last two are on or after the as-of day."""
    start = pd.Timestamp("2025-01-01 23:00", tz="UTC")
    days = [start + pd.Timedelta(days=i) for i in range(n_before + n_after)]
    ids = [f"g{i}" for i in range(n_before + n_after)]
    return list(zip(ids, days, strict=True))


def make_hist(extra=None):
    """Players on team A: S (regular starter, misses last 2 games before the as-of day),
    B (bench), L (starter out for 5 games), T (starter who moved to team C), R (role change)."""
    g = games(n_before=31)  # 2025-01-01 .. 2025-01-31 before the as-of day, two after
    rows = []

    def add(pid, name, gid, tip, team, start, minutes):
        rows.append({"espn_game_id": gid, "espn_player_id": pid, "player_name": name,
                     "team": team, "tip_utc": tip, "minutes": minutes,
                     "starting": float(start)})  # fmt: skip

    for i, (gid, tip) in enumerate(g):
        late = i >= 31  # games on or after the as-of day
        add("fill", "Filler", gid, tip, "A", 1, 30.0)  # always present, always starts
        add("B", "Bench Guy", gid, tip, "A", 0, 12.0)
        if i < 29:  # S misses games 29 and 30 (the two latest before the as-of day)
            add("S", "Sam Starter", gid, tip, "A", 1, 32.0)
        if i < 26:  # L misses the last 5 team games
            add("L", "Long Out", gid, tip, "A", 1, 30.0)
        if i < 28:
            add("T", "Traded Tom", gid, tip, "A", 1, 30.0)
        # R: bench for 15+ games, then starts the last 5 games before the as-of day
        add("R", "Role Rick", gid, tip, "A", int(26 <= i < 31 or late), 33.0 if i >= 26 else 14.0)
    h = pd.DataFrame(rows)
    # T moved to team C: a later game on team C, before the as-of day
    h = pd.concat([h, pd.DataFrame([{
        "espn_game_id": "gC", "espn_player_id": "T", "player_name": "Traded Tom", "team": "C",
        "tip_utc": pd.Timestamp("2025-01-30 18:00", tz="UTC"), "minutes": 20.0, "starting": 1.0,
    }])], ignore_index=True)  # fmt: skip
    if extra is not None:
        h = extra(h)
    return h.sort_values("tip_utc", kind="stable").reset_index(drop=True)


def upcoming_rows():
    pids = ["fill", "B", "S", "R"]
    return pd.DataFrame(
        {
            "espn_game_id": ["u1"] * len(pids),
            "espn_player_id": pids,
            "player_name": ["Filler", "Bench Guy", "Sam Starter", "Role Rick"],
            "team": "A",
            "opponent": "Z",
            "tip_utc": pd.Timestamp("2025-02-02 01:00", tz="UTC"),
            "game_date": "2025-02-01",
            "days_ahead": 0,
            "home": 1.0,
            "season": 2025,
            "team_rest_days": 1.02,
            "opp_rest_days": 2.0,
        }
    )


def test_starter_out_rule():
    h = ws.history_table(make_hist(), AS_OF)
    out = ws.starters_out(h, ["A"])["A"]
    found = {o["pid"]: o for o in out}
    assert "S" in found and found["S"]["streak"] == 2 and found["S"]["starts"] == 10
    assert "L" in found and found["L"]["streak"] == 5  # no three-game cap any more
    assert ws.return_rate(1) == 52 and ws.return_rate(5) == 19 and ws.return_rate(40) == 4
    assert "T" not in found  # his latest game was for another team
    assert "B" not in found and "fill" not in found  # bench, and present in the last game
    assert "R" not in found


def test_starter_out_needs_7_starts_of_the_10_before():
    def edit(h):  # S starts only 6 of the 10 games before his absence
        w = h[(h.espn_player_id == "S")].sort_values("tip_utc").tail(10).index[:4]
        h.loc[w, "starting"] = 0.0
        return h

    h = ws.history_table(make_hist(edit), AS_OF)
    assert not any(o["pid"] == "S" for o in ws.starters_out(h, ["A"]).get("A", []))


def test_flag_goes_on_teammates_not_on_the_starter_himself():
    h = ws.history_table(make_hist(), AS_OF)
    f = ws.compute_flags(h, upcoming_rows(), AS_OF)
    by = dict(zip(upcoming_rows().espn_player_id, f.starter_out, strict=True))
    assert by["fill"] and by["B"] and by["R"]
    text = dict(zip(upcoming_rows().espn_player_id, f.starter_out_text, strict=True))
    # S's own row names the other absent starter (L, out 5 games), never S himself
    assert by["S"] and "Long Out" in text["S"] and "Sam Starter" not in text["S"]
    assert "Sam Starter" in text["fill"] and "Long Out" in text["fill"]
    assert "Sam Starter" in f.starter_out_text[0] and "2 team games" in f.starter_out_text[0]


def test_role_change_rule():
    h = ws.history_table(make_hist(), AS_OF)
    r = ws.player_roles(h, ["R", "fill", "B"]).set_index("espn_player_id")
    assert r.loc["R", "role_change"] and r.loc["R", "role_change_text"].startswith("up:")
    assert not r.loc["fill", "role_change"] and not r.loc["B", "role_change"]
    assert r.loc["R", "start_share_10"] == 0.5  # 5 starts in his last 10

    # minutes alone: bench player whose minutes jump by 6 without starting
    def edit(x):
        i = x[x.espn_player_id == "B"].sort_values("tip_utc").tail(7).index  # last 2: after as-of
        x.loc[i, "minutes"] = 24.0  # 12 -> 24: more than ROLE_MINUTES_DIFF
        return x

    h2 = ws.history_table(make_hist(edit), AS_OF)
    assert ws.player_roles(h2, ["B"]).role_change.iloc[0]
    # a 6-minute jump alone is no longer a role change
    h6 = ws.history_table(
        make_hist(
            lambda x: edit(x).assign(
                minutes=lambda d: d.minutes.where(
                    d.espn_player_id != "B", 12.0 + (d.minutes - 12.0) / 12.0 * 6.0
                )
            )
        ),
        AS_OF,
    )
    assert not ws.player_roles(h6, ["B"]).role_change.iloc[0]  # fmt: skip
    # fewer than 8 earlier games: no flag
    short = h[h.espn_player_id == "R"].tail(10)
    assert not ws.player_roles(short, ["R"]).role_change.iloc[0]


def test_role_in_question_is_start_share_between_20_and_80_or_a_role_change():
    h = ws.history_table(make_hist(), AS_OF)
    f = ws.compute_flags(h, upcoming_rows(), AS_OF)
    q = dict(zip(upcoming_rows().espn_player_id, f.role_in_question, strict=True))
    assert q["R"] and not q["fill"] and not q["B"]


def test_the_absent_starter_s_own_row_is_marked():
    h = ws.history_table(make_hist(), AS_OF)
    f = ws.compute_flags(h, upcoming_rows(), AS_OF)
    f.index = upcoming_rows().espn_player_id
    assert f.loc["S", "own_out"] and f.loc["S", "missed_last"] == 2
    assert "missed the last 2 team games" in f.loc["S", "missed_last_text"]
    for pid in ("fill", "B", "R"):
        assert not f.loc[pid, "own_out"] and np.isnan(f.loc[pid, "missed_last"])
        assert f.loc[pid, "missed_last_text"] == ""


def test_minutes_only_role_change_gives_no_scenarios_but_a_share_change_does():
    def edit(x):  # bench player B: minutes jump by 12, still never starts
        i = x[x.espn_player_id == "B"].sort_values("tip_utc").tail(7).index
        x.loc[i, "minutes"] = 24.0
        return x

    f = ws.compute_flags(ws.history_table(make_hist(edit), AS_OF), upcoming_rows(), AS_OF)
    f.index = upcoming_rows().espn_player_id
    assert f.loc["B", "role_change"] and f.loc["B", "start_share_10"] == 0.0
    assert not f.loc["B", "role_in_question"]  # minutes arm only
    assert f.loc["R", "role_change"] and f.loc["R", "role_in_question"]  # start-share arm


def test_rest_flag_names_a_back_to_back_and_needs_fewer_days():
    rows = pd.DataFrame({"team_rest_days": [1.02, 2.0, 3.0, 2.04, 1.9],
                         "opp_rest_days": [2.0, 2.0, 2.0, 2.0, 3.0]})  # fmt: skip
    r = ws.rest_flag(rows)
    assert list(r.rest_disadvantage) == [True, False, False, False, True]
    assert "back-to-back" in r.rest_text[0] and r.team_back_to_back[0]
    assert r.rest_text[4] == "2 days of rest vs the opponent's 3" and not r.team_back_to_back[4]
    assert r.rest_text[1] == ""


def test_nothing_changes_when_results_on_or_after_the_as_of_day_change():
    base = make_hist()
    after = base.tip_utc.dt.date >= AS_OF

    def edit(h):
        h = h.copy()
        a = h.tip_utc.dt.date >= AS_OF
        h.loc[a, "starting"] = 1.0 - h.loc[a, "starting"]
        h.loc[a, "minutes"] = 0.0
        h.loc[a, "team"] = "C"
        return h

    assert after.any()
    f1 = ws.compute_flags(ws.history_table(base, AS_OF), upcoming_rows(), AS_OF)
    f2 = ws.compute_flags(ws.history_table(edit(base), AS_OF), upcoming_rows(), AS_OF)
    pd.testing.assert_frame_equal(f1, f2)
    # a defence: even an uncut table given to compute_flags gives the same flags
    f3 = ws.compute_flags(edit(base), upcoming_rows(), AS_OF)
    pd.testing.assert_frame_equal(f1, f3)

    # and an earlier result does change them
    def earlier(h):
        h = h.copy()
        h.loc[(h.espn_player_id == "R") & (h.tip_utc.dt.date == date(2025, 1, 29)), "minutes"] = 2
        return h

    f4 = ws.compute_flags(ws.history_table(earlier(base), AS_OF), upcoming_rows(), AS_OF)
    assert not f1.equals(f4)


def fake_parts(rows):
    n = len(rows)
    long = []
    for series in fc.SERIES:
        d = rows[["espn_game_id", "espn_player_id"]].copy()
        d["series"], d["pred_mean"] = series, 5.0
        for m in ("cur", "simA", "simB"):
            for j, lv in enumerate(STATS_LEVELS):
                d[f"{m}_{lv}"] = 1.0 + j
        long.append(d)
    forecast_long = pd.concat(long, ignore_index=True)
    chances = pd.DataFrame({f"chance_{s}_{k}plus": 0.3 for s, k in ws.CHANCES}, index=range(n))
    chances["chance_double_double"] = 0.1
    chances["chance_triple_double"] = 0.01
    key = rows[["espn_game_id", "espn_player_id"]]
    feats = pd.concat(
        [
            key.assign(stat=s, rank=r, feature="f", group="form", meaning="a thing", value=1.5,
                       contribution=c)
            for s in ws.TARGETS
            for r, c in enumerate([0.5, -1.2, 0.1, 0.9])
        ]
    )  # fmt: skip
    groups = pd.concat(
        [key.assign(stat=s, group=g, contribution=c)
         for s in ws.TARGETS for g, c in [("form", 1.0), ("role", -2.0), ("team", 0.1)]]
    )  # fmt: skip
    why = ws.reason_columns(rows, groups, feats)
    return forecast_long, chances, why


def test_one_row_per_player_game_and_the_page_is_ascii_and_defines_the_flags():
    rows = upcoming_rows()
    h = ws.history_table(make_hist(), AS_OF)
    flags = ws.compute_flags(h, rows, AS_OF)
    forecast_long, chances, why = fake_parts(rows)
    scen = pd.DataFrame(
        {f"if_{t}_{ws.skey(s)}_{lv}": np.nan for t in ("starts", "sits")
         for s in ws.SCENARIO_SERIES for lv in ws.LEVEL_KEEP}, index=range(len(rows)))  # fmt: skip
    sheet = ws.assemble(rows, forecast_long, chances, why, scen, flags)
    assert len(sheet) == len(rows)
    assert not sheet.duplicated(["espn_game_id", "espn_player_id"]).any()
    assert set(sheet.espn_player_id) == set(rows.espn_player_id)
    assert sheet.why_pts.iloc[0].startswith("-1.20 pts: a thing = 1.5 [form]")  # largest first
    assert sheet.why_pts.iloc[0].count("|") == ws.REASON_TOP - 1
    assert sheet.groups_pts.iloc[0] == "role -2.00, form +1.00"
    missing = [c.key for c in ws.columns() if c.key not in sheet]
    assert missing == []
    page = ws.render_html(sheet, {"as_of": "2025-02-01", "days": 7, "rows": len(sheet),
                                  "built_utc": "now"})  # fmt: skip
    page.encode("ascii")
    for word in (
        "Starter out (a)",
        "Role change (b)",
        "Rest disadvantage (c)",
        "unit is one player",
    ):
        assert word in page


def test_after_2025_stops_before_anything_is_built(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ws.upcoming, "build", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    code = ws.main(["--tidy-dir", str(tmp_path), "--as-of", "2025-12-01"])
    assert code == 2 and "test seasons are closed" in capsys.readouterr().out


def test_main_writes_three_files_with_aligned_rows(tmp_path, monkeypatch, capsys):
    """Wiring only: the heavy fits are replaced by stand-ins that carry the player's identity,
    so a row-order mix-up between predictions, chances, flags and reasons would show."""
    hist = make_hist()
    hist["player_key"] = hist.espn_player_id
    hist["season"] = 2025
    rows = upcoming_rows().iloc[::-1].reset_index(drop=True)  # not in the table's order
    rows["player_key"] = rows.espn_player_id
    code = {p: 10.0 + i for i, p in enumerate(rows.espn_player_id)}
    tag = rows.espn_player_id.map(code).to_numpy()
    key = rows[["espn_game_id", "espn_player_id"]]

    names = ["minutes", *ws.forecast.RATE_MODELS, *(ws.statmodel.model_name(t) for t in ws.TARGETS)]
    monkeypatch.setattr(ws.upcoming, "build", lambda *a, **k: (rows.copy(), None, None))
    monkeypatch.setattr(ws.forecast, "choose_tuned", lambda *a: None)
    monkeypatch.setattr(ws.forecast, "choose_walk_name", lambda *a: "walk.parquet")
    monkeypatch.setattr(ws.statmodel, "load_kept", lambda *a, **k: {n: [] for n in names})
    monkeypatch.setattr(ws.reasons, "feature_lists", lambda *a: ({n: [] for n in names}, "note"))
    dictionary = pd.DataFrame({"name": [], "group": []})
    walk = pd.DataFrame({"season": [2024], "tip_utc": [pd.Timestamp("2024-12-01", tz="UTC")]})

    real_read = pd.read_parquet

    def read(path, *a, **k):
        name = str(path)
        if name.endswith("dictionary.parquet"):
            return dictionary
        return walk if name.endswith("walk.parquet") else hist

    monkeypatch.setattr(ws.pd, "read_parquet", read)
    forecast_long, _, _ = fake_parts(rows)
    forecast_long["pred_mean"] = forecast_long.espn_player_id.map(code)
    forecast_long["cur_q50"] = forecast_long.espn_player_id.map(code)
    preds = pd.DataFrame({"pred_minutes": tag, **{f"pred_rate36_{s}": 1.0 for s in ws.STATS}})
    finfo = {"train_rows": len(hist), "train_last_game_day": "2025-01-31"}
    monkeypatch.setattr(ws.forecast, "make_forecast", lambda *a, **k: (forecast_long, preds, finfo))
    monkeypatch.setattr(ws.forecast, "oos_rows", lambda *a: pd.DataFrame(
        {"espn_game_id": ["x"], "espn_player_id": ["B"], "pred_minutes": [20.0], "minutes": [21.0]}
    ))  # fmt: skip
    monkeypatch.setattr(ws.simulate, "fit_params", lambda *a, **k: None)
    monkeypatch.setattr(ws.scenarios, "plain_run", lambda *a, **k: (None, None))
    monkeypatch.setattr(ws.scenarios, "fit_relation", lambda *a, **k: None)
    monkeypatch.setattr(ws.scenarios, "RoleHistory", lambda x: None)

    def chances(params, p, n):
        out = pd.DataFrame({f"chance_{s}_{k}plus": p.pred_minutes / 100 for s, k in ws.CHANCES})
        out["chance_double_double"] = out["chance_triple_double"] = 0.0
        return out

    monkeypatch.setattr(ws, "chance_columns", chances)

    def scen(r, pick, inp, as_of, n):
        names = [
            f"if_{t}_{ws.skey(s)}_{lv}"
            for t in ("starts", "sits")
            for s in ws.SCENARIO_SERIES
            for lv in ws.LEVEL_KEEP
        ]
        out = pd.DataFrame(dict.fromkeys(names, np.nan), index=range(len(r)))
        out.loc[pick, "if_starts_minutes_q50"] = 1.0
        return out

    monkeypatch.setattr(ws, "scenario_columns", scen)

    def why(wide, r, as_of, lists, dic, stats, top, jobs):
        g = pd.concat(
            [key.assign(stat=s, group="form", contribution=1.0, prediction=tag + 1.0,
                        baseline=tag - 1.0) for s in ws.TARGETS]
        )  # fmt: skip
        f = pd.concat(
            [key.assign(stat=s, rank=1, feature="f", group="form", meaning="m", value=1.0,
                        contribution=1.0) for s in ws.TARGETS]
        )  # fmt: skip
        return g, f

    monkeypatch.setattr(ws.reasons, "forecast_reasons", why)
    out = tmp_path / "out"
    rc = ws.main(["--tidy-dir", str(tmp_path), "--as-of", "2025-02-01", "--out-dir", str(out)])
    assert rc == 0, capsys.readouterr().out
    assert {p.name for p in out.iterdir()} == {
        "weeksheet.parquet",
        "weeksheet.html",
        "weeksheet_info.json",
    }
    sheet = real_read(out / "weeksheet.parquet")
    assert len(sheet) == len(rows)
    for r in sheet.itertuples():
        assert abs(r.chance_pts_20plus - code[r.espn_player_id] / 100) < 1e-9
        assert r.explained_pts == code[r.espn_player_id] + 1.0
        assert r.baseline_pts == code[r.espn_player_id] - 1.0
    by = sheet.set_index("espn_player_id")
    assert by.loc["S", "own_out"] and not by.loc["fill", "own_out"]
    assert by.loc["fill", "starter_out"] and "Sam Starter" not in by.loc["S", "starter_out_text"]
    assert by.loc["R", "if_starts_minutes_q50"] == 1.0 and np.isnan(
        by.loc["fill", "if_starts_minutes_q50"]
    )
