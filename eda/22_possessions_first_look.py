"""EDA 22: a first look at the possessions table (the possessions plan, step 2).

Reads data/tidy_long/possessions.parquet and possession_events.parquet (2018-19 to 2024-25
only; the table is built with the later seasons cut; All-Star and exhibition games are
left out). The aim is to catch a broken table, not to screen features. Season labels are
ESPN's: 2019 = 2018-19, 2025 = 2024-25.

    Possession   one team's turn with the ball (the rules are in src/nbaprops/possessions.py)
    Points       the offense's points in that possession, free throws included
    Length       seconds from the end of the last possession to the end of this one
    Margin       the offense's lead (+) or deficit (-) in points at its first action
    Time left    seconds left in the period when the possession started (regulation only)
    Share        a player's shot attempts divided by his team's shot attempts in the
                 possessions that started with him on the floor

Expected (written 2026-12-04, before drawing anything).
1. Points per possession by ending and season. made_three about 3.05 to 3.15 (and-one free
   throws add a little), made_two about 2.05 to 2.15, miss_def_rebound and turnover 0.00 to
   0.02 (only technical free throws add anything), free_throws 1.3 to 1.7, end_period under
   0.1, other under 0.5. Within an ending the seasons agree to within 0.05. The overall
   rate is about 1.11 in 2018-19 rising to about 1.15; the rise comes from the mix (the share
   of made_three rises from about 13% to about 16% of possessions, turnovers about 13% to
   14% fall slightly), not from points within an ending.
2. Possession length. By margin: within 1.5 seconds across bands; leaders (+10 or more)
   slower than trailers by 0.5 to 1.5 seconds. By time left in the period: the last minute
   is the shortest (median 8 to 11 seconds, cut by the horn), 8 to 12 minutes left about
   14 to 16 seconds; no band over 18 seconds. By period: periods 1 to 3 within 1 second of
   each other, period 4 shorter by 0.5 to 2 seconds, overtime 0.5 to 2 seconds shorter than
   period 4 or equal.
3. Shares of team shots. The five players on the floor average 20% each (19% to 21%, since
   five players share one ball and the shots of players who leave a possession midway are
   excluded). Against the share from his earlier games that season (at least 300 of his
   team's shots seen while he was on the floor) the one-game share has a mean within 1 point
   of the earlier share in every band and a spread (10th to 90th percentile) of about plus or
   minus 6 points, which is what a game of 20 to 30 shots gives by chance. A slope of the
   mean on the earlier share between 0.8 and 1.0. The five shares sum to 85% to 99% of the
   team's shots in a possession.

Observed (2026-12-04, after the run). 1: made_two 2.06 to 2.07, made_three 3.01 (below
   the expected 3.05 to 3.15: 99% of made threes score exactly 3, and-ones are 0.9%),
   miss_def_rebound and turnover 0.006 to 0.007, free_throws 1.60 to 1.63, end_period 0.01
   to 0.02, other 0.06 to 0.15; seasons within 0.01 except other. Overall 1.108 (2018-19)
   to 1.147 (2024-25, peak 1.156 in 2023-24). Shares: made_three 11.35% to 13.6%, turnover
   14.0% to 14.4% (flat), so the share of threes started lower and rose less than expected,
   and turnovers did not fall.
   2: median length 14.0 to 15.0 seconds in every margin band (means 14.1 to 15.0); leaders
   +10 to +19 average 14.8 against 14.1 to 14.3 for trailers by 10 or more. Last minute
   median 11.0 (mean 11.9), 8 to 12 minutes left median 15.0. Periods 1 to 3 means 14.3, 14.4,
   14.6; period 4 14.9 (longer, not shorter) and overtime 15.3. 3: mean on-floor share 19.0%
   (19.5% in the filtered rows); band means within 1.1 points of the earlier share, slope
   0.948, 10th to 90th percentile about -8 to +8 points (wider than expected); the five
   players' shots equal 99.9% of the team's shots in a possession. Against expectation:
   made_three points and share path, period 4 length, overtime length, and the spread in 3.

Review (2026-12-04, the Expected paragraph was not touched). The first run kept the 11
All-Star and exhibition games that nbaprops.possessions lists as known; four of them have a
period-4 first possession 622 to 720 seconds long, because the All-Star fourth quarter has
been untimed since 2020, and all 15 period openers whose first action came 120 seconds or
more after the period start were in those 11 games. They are now left out in load() (a side
with under 100 games in the table), which moved no figure above by more than 0.02 and the
slope from 0.946 to 0.948; the longest possession left is 102 seconds and 32 last over 60.
Lengths over 24 seconds are 8.6% of possessions; 3.9% are over 24 with no offensive
rebound, free throw or foul, and 78% of those start after a make (the clock runs before the
inbound; length counts from the last possession's end): after a defensive rebound with no
offensive rebound, free throw or foul only 1.1% run over 24 and 0.06% over 28. Nothing here
says the table is broken.

    uv run --group eda python eda/22_possessions_first_look.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MUTED, SERIES, save, style, titled
from plotly.subplots import make_subplots

TIDY = "data/tidy_long"
LAST_SEASON = 2025
ENDINGS = ["made_two", "made_three", "miss_def_rebound", "turnover", "free_throws",
           "end_period", "other"]  # fmt: skip
MARGIN_EDGES = [-200, -20, -10, -5, -1, 0, 4, 9, 19, 200]
MARGIN_NAMES = ["-20 or worse", "-19 to -10", "-9 to -5", "-4 to -1", "tied (0)", "1 to 4",
                "5 to 9", "10 to 19", "20 or more"]  # fmt: skip
LEFT_EDGES = [-0.1, 60, 120, 240, 480, 720]
LEFT_NAMES = ["0 to 1 min left", "1 to 2 min left", "2 to 4 min left", "4 to 8 min left",
              "8 to 12 min left"]  # fmt: skip
PERIOD_NAMES = {1: "Period 1 (game minutes 0-12)", 2: "Period 2 (12-24)",
                3: "Period 3 (24-36)", 4: "Period 4 (36-48)"}  # fmt: skip
OT = "Overtime (after 48, 5 min each)"
SHARE_EDGES = [0, 0.10, 0.15, 0.20, 0.25, 0.30, 1.01]
SHARE_NAMES = ["under 10%", "10% to 14.9%", "15% to 19.9%", "20% to 24.9%", "25% to 29.9%",
               "30% or more"]  # fmt: skip
MIN_PRIOR_TEAM_SHOTS = 300  # team shots seen while he was on the floor, earlier games only
MIN_GAME_TEAM_SHOTS = 15  # team shots while he was on the floor in the game itself
REAL_TEAM_GAMES = 100  # a side with fewer games in the table is an exhibition side


def season_label(s: int) -> str:
    return f"{s - 1}-{str(s)[2:]}"


def period_label(p: pd.Series) -> pd.Series:
    return p.map(PERIOD_NAMES).fillna(OT)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables, season cut first (the files are built to 2024-25 already)."""
    poss = pd.read_parquet(f"{TIDY}/possessions.parquet")
    poss = poss[poss.season <= LAST_SEASON].copy()
    # All-Star and exhibition sides (a team with under 100 games in the table, as
    # nbaprops.wide does): their fourth quarter has no real clock, so they are left out.
    per_team = pd.concat(
        [
            poss[["espn_game_id", "offense_team"]].set_axis(["g", "team"], axis=1),
            poss[["espn_game_id", "defense_team"]].set_axis(["g", "team"], axis=1),
        ]
    ).drop_duplicates()
    n_games = per_team.groupby("team").g.nunique()
    odd = per_team[per_team.team.isin(n_games[n_games < REAL_TEAM_GAMES].index)].g.unique()
    poss = poss[~poss.espn_game_id.isin(odd)].copy()
    print(f"left out {len(odd)} All-Star and exhibition games")
    ev = pd.read_parquet(f"{TIDY}/possession_events.parquet")
    ev = ev[ev.espn_game_id.isin(poss.espn_game_id.unique())].copy()
    print(
        f"possessions {len(poss):,}, events {len(ev):,}, games {poss.espn_game_id.nunique():,},"
        f" seasons {poss.season.min()} to {poss.season.max()}"
    )
    return poss, ev


def period_end(period: pd.Series) -> pd.Series:
    return np.where(period <= 4, period * 720, 2880 + (period - 4) * 300)


# -- chart 1 ---------------------------------------------------------------------------
def chart_points(poss: pd.DataFrame) -> None:
    g = poss.groupby(["season", "ending"], observed=True).agg(
        ppp=("points", "mean"), n=("points", "size")
    )
    g["share"] = g.n / g.groupby(level=0).n.transform("sum")
    ppp = g.ppp.unstack().reindex(columns=ENDINGS)
    share = g.share.unstack().reindex(columns=ENDINGS)
    print("\nPoints per possession by ending and season")
    print(ppp.round(3).rename(index=season_label).to_string())
    print("\nShare of possessions by ending and season")
    print((share * 100).round(2).rename(index=season_label).to_string())
    print("\nOverall points per possession by season")
    print(poss.groupby("season").points.mean().round(3).rename(index=season_label).to_string())

    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.16,
        subplot_titles=("Mean points per possession", "Share of possessions"),
    )
    for i, s in enumerate(ppp.index):
        c = SERIES[i % len(SERIES)] if i < 6 else "#7a3db8"
        fig.add_bar(
            x=ENDINGS,
            y=ppp.loc[s].values,
            name=season_label(s),
            marker_color=c,
            legendgroup=str(s),
            row=1,
            col=1,
        )
        fig.add_bar(
            x=ENDINGS,
            y=(share.loc[s] * 100).values,
            name=season_label(s),
            marker_color=c,
            legendgroup=str(s),
            showlegend=False,
            row=2,
            col=1,
        )
    fig.update_yaxes(title_text="points per possession", row=1, col=1)
    fig.update_yaxes(title_text="% of possessions", row=2, col=1)
    fig.update_layout(barmode="group", height=780)
    style(
        fig,
        titled(
            "Points per possession, by how the possession ended and by season",
            "One unit = one possession (1.76 million, 2018-19 to 2024-25, regular season and"
            " playoffs, All-Star games left out). Points are the offense's, free throws included."
            " Ending: made_two and"
            " made_three = a made field goal; miss_def_rebound = a miss the defense rebounded;"
            " free_throws = the last free throw of a trip; end_period = the horn; other = a gap in"
            " the feed.",
        ),
    )
    save(fig, "22_points_by_ending.html")


# -- chart 2 ---------------------------------------------------------------------------
def chart_length(poss: pd.DataFrame) -> None:
    d = poss.copy()
    d["margin_band"] = pd.cut(d.margin_start, MARGIN_EDGES, labels=MARGIN_NAMES)
    reg = d[d.period <= 4].copy()
    reg["left"] = period_end(reg.period) - reg.start_seconds
    reg["left_band"] = pd.cut(reg.left, LEFT_EDGES, labels=LEFT_NAMES)
    d["period_band"] = period_label(d.period)

    def summ(df, col, order):
        return (
            df.groupby(col, observed=True)
            .length.agg(median="median", mean="mean", n="size")
            .reindex(order)
        )

    by_margin = summ(d, "margin_band", MARGIN_NAMES)
    by_left = summ(reg, "left_band", LEFT_NAMES)
    by_period = summ(d, "period_band", [*PERIOD_NAMES.values(), OT])
    for name, t in (
        ("margin at the first action", by_margin),
        ("time left in the period at the start (periods 1 to 4)", by_left),
        ("period", by_period),
    ):
        print(f"\nPossession length (seconds) by {name}")
        print(t.round(2).to_string())
    print(
        f"\nlength: min {d.length.min():.1f}, max {d.length.max():.1f}, negative "
        f"{(d.length < 0).sum()}, margin range {d.margin_start.min()} to {d.margin_start.max()}"
    )

    fig = make_subplots(
        rows=1,
        cols=3,
        column_widths=[0.4, 0.35, 0.25],
        subplot_titles=("By offense's margin", "By time left in the period", "By period"),
    )
    for col, t in enumerate((by_margin, by_left, by_period), start=1):
        fig.add_bar(
            x=list(t.index),
            y=t["median"],
            name="median",
            marker_color=SERIES[0],
            showlegend=col == 1,
            legendgroup="median",
            row=1,
            col=col,
        )
        fig.add_bar(
            x=list(t.index),
            y=t["mean"],
            name="mean",
            marker_color=SERIES[1],
            showlegend=col == 1,
            legendgroup="mean",
            row=1,
            col=col,
        )
        fig.update_xaxes(tickangle=-35, row=1, col=col)
    fig.update_yaxes(title_text="seconds", row=1, col=1)
    fig.update_layout(barmode="group", height=620)
    style(
        fig,
        titled(
            "How long a possession lasts, by score margin and by time left",
            "One unit = one possession; length = seconds from the end of the last possession to the"
            " end of this one, dead time (timeouts, free-throw stoppages) included. Margin = the"
            " offense's lead (+) or deficit (-) in points before its first action. Time left = seconds"  # noqa: E501,B905
            " left in the period when the possession started, periods 1 to 4 only. Overtime periods"
            " are 5 minutes.",
        ),
    )
    save(fig, "22_length_by_margin_and_time.html")


# -- chart 3 ---------------------------------------------------------------------------
def share_table(poss: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """One row per player-game: his shots and his team's shots while he was on the floor."""
    p = poss[["espn_game_id", "possession", "season", "n_fga", "offense_players"]]
    long = p.explode("offense_players").rename(columns={"offense_players": "player"})
    long = long.rename(columns={"n_fga": "team_fga"}).dropna(subset=["player"])
    shots = (
        ev[ev.kind == "shot_attempt"]
        .groupby(["espn_game_id", "possession", "espn_player_id"])
        .size()
        .rename("own_fga")
        .reset_index()
    )
    long = long.merge(
        shots,
        left_on=["espn_game_id", "possession", "player"],
        right_on=["espn_game_id", "possession", "espn_player_id"],
        how="left",
    )
    long["own_fga"] = long.own_fga.fillna(0)
    pg = long.groupby(["espn_game_id", "season", "player"], as_index=False).agg(
        own=("own_fga", "sum"), team=("team_fga", "sum")
    )
    # Game order: the tip time from games.parquet, only for games already in the table.
    games = pd.read_parquet(f"{TIDY}/games.parquet", columns=["espn_game_id", "tip_utc", "season"])
    games = games[(games.season <= LAST_SEASON) & games.espn_game_id.isin(pg.espn_game_id)]
    pg = pg.merge(games[["espn_game_id", "tip_utc"]], on="espn_game_id")
    pg = pg.sort_values(["player", "season", "tip_utc"]).reset_index(drop=True)
    grp = pg.groupby(["player", "season"])
    pg["prior_own"] = grp.own.cumsum() - pg.own
    pg["prior_team"] = grp.team.cumsum() - pg.team
    pg["prior_share"] = pg.prior_own / pg.prior_team.where(pg.prior_team > 0)
    pg["share"] = pg.own / pg.team.where(pg.team > 0)
    # per-possession check: the five shares add up to at most the team's shots
    chk = long.groupby(["espn_game_id", "possession"]).agg(
        own=("own_fga", "sum"), team=("team_fga", "first")
    )
    chk = chk[chk.team > 0]
    print(
        f"\nFive on-floor players' shots over the team's shots in a possession (offense_players "
        f"at the first action): mean {chk.own.sum() / chk.team.sum():.3f}; possessions where "
        f"they exceed the team's count: {(chk.own > chk.team).sum():,} of {len(chk):,}"
    )
    return pg


def chart_shares(poss: pd.DataFrame, ev: pd.DataFrame) -> None:
    pg = share_table(poss, ev)
    ok = pg[(pg.prior_team >= MIN_PRIOR_TEAM_SHOTS) & (pg.team >= MIN_GAME_TEAM_SHOTS)].copy()
    ok["band"] = pd.cut(ok.prior_share, SHARE_EDGES, labels=SHARE_NAMES, right=False)
    print(
        f"\nplayer-games in the table {len(pg):,}; with enough earlier games and shots {len(ok):,}"
        f"; mean one-game share {ok.share.mean():.3f}; all on-floor shares mean "
        f"{pg.share.mean():.3f}"
    )
    band = ok.groupby("band", observed=True).agg(
        earlier=("prior_share", "mean"),
        game=("share", "mean"),
        p10=("share", lambda s: s.quantile(0.10)),
        p90=("share", lambda s: s.quantile(0.90)),
        n=("share", "size"),
    )
    print(
        "\nShare of team shots while on the floor: this game against his earlier games"
        " (same season)"
    )
    print(band.round(3).to_string())
    slope = np.polyfit(ok.prior_share, ok.share, 1)[0]
    print(
        f"slope of one-game share on earlier share: {slope:.3f}; correlation "
        f"{ok.prior_share.corr(ok.share):.3f}; mean abs gap {(ok.share - ok.prior_share).abs().mean():.3f}"  # noqa: E501,B905
    )

    fig = go.Figure()
    fig.add_scatter(
        x=[0.03, 0.40],
        y=[0.03, 0.40],
        mode="lines",
        name="same as earlier",
        line=dict(color=MUTED, dash="dash"),
    )
    fig.add_scatter(
        x=band.earlier,
        y=band.game,
        mode="markers+lines",
        name="mean in this game",
        marker=dict(color=SERIES[0], size=9),
        error_y=dict(
            type="data",
            symmetric=False,
            array=band.p90 - band.game,
            arrayminus=band.game - band.p10,
            color=SERIES[0],
        ),
        customdata=np.c_[band.index.astype(str), band.n],
        hovertemplate="earlier share %{x:.3f}<br>this game %{y:.3f}<br>"
        "band %{customdata[0]}, %{customdata[1]:,} player-games"
        "<extra></extra>",
    )
    fig.update_xaxes(
        title_text="share of team shots while on the floor, his earlier games", tickformat=".0%"
    )
    fig.update_yaxes(title_text="share in this game", tickformat=".0%")
    fig.update_layout(height=620)
    style(
        fig,
        titled(
            "A player's share of his team's shots, this game against his earlier games",
            "One unit = one player-game. Share = his shot attempts over his team's shot attempts in"
            " the possessions that started with him on the floor. Earlier share uses only games"
            " before this one in the same season and needs 300 team shots seen (the season share is"
            " a description built from prior games, no later game enters it). Points sit at the mean"  # noqa: E501,B905
            f" of each band of the earlier share ({', '.join(SHARE_NAMES)}); bars run from the 10th"
            " to the 90th percentile of the one-game share. Games with fewer than 15 team shots"
            " while he was on the floor are left out.",
        ),
    )
    save(fig, "22_shot_share_game_vs_earlier.html")


# -- substitution patterns ------------------------------------------------------------
def substitutions(poss: pd.DataFrame) -> None:
    n = len(poss)
    sub_inside = poss.start_stint != poss.end_stint
    print("\n=== Substitution patterns ===")
    print(
        f"possessions where the stint changes inside the possession (either team, the stint "
        f"id at the first action differs from the one at the end): {sub_inside.sum():,} "
        f"= {sub_inside.mean():.1%} of {n:,}"
    )
    d = poss.assign(pband=period_label(poss.period), inside=sub_inside)
    by_p = d.groupby("pband").inside.mean().reindex([*PERIOD_NAMES.values(), OT])
    print("share of possessions with a stint change inside, by period:")
    print((by_p * 100).round(2).to_string())

    def key(arr):
        return pd.Series(["-".join(sorted(r)) for r in arr], index=arr.index)

    off = pd.DataFrame(
        {
            "espn_game_id": poss.espn_game_id,
            "possession": poss.possession,
            "period": poss.period,
            "team": poss.offense_team,
            "lineup": key(poss.offense_players),
        }
    )
    de = pd.DataFrame(
        {
            "espn_game_id": poss.espn_game_id,
            "possession": poss.possession,
            "period": poss.period,
            "team": poss.defense_team,
            "lineup": key(poss.defense_players),
        }
    )
    t = pd.concat([off, de]).sort_values(["espn_game_id", "team", "possession"])
    grp = t.groupby(["espn_game_id", "team"])
    prev = grp.lineup.shift(1)
    t["changed"] = (t.lineup != prev).where(prev.notna())
    t["run"] = (t.lineup != prev).groupby([t.espn_game_id, t.team]).cumsum()
    t["pband"] = period_label(t.period)
    chg = t.groupby("pband").changed.agg(["mean", "count"]).reindex([*PERIOD_NAMES.values(), OT])
    chg["mean"] = (chg["mean"] * 100).round(2)
    print(
        "\nShare of a team's possessions (offense or defense) that start with a different five"
        " from the team's previous possession, by period:"
    )
    print(chg.rename(columns={"mean": "% different five", "count": "possessions"}).to_string())
    print(f"all periods: {t.changed.mean():.1%}")
    first = t[t.possession == t.groupby(["espn_game_id", "period"]).possession.transform("min")]
    print(
        f"(period openers compare with the team's last possession of the period before; "
        f"{first.changed.mean():.1%} of first possessions of a period differ)"
    )
    runs = t.groupby(["espn_game_id", "team", "run"]).size()
    print(
        "\nHow many possessions the same five stay on the floor together (a run = the team's "
        "consecutive possessions with an identical five):"
    )
    desc = runs.describe(percentiles=[0.1, 0.5, 0.9, 0.99])
    print(desc.round(2).to_string())
    print(
        f"runs of 1 possession: {(runs == 1).mean():.1%}; runs of 10 or more: "
        f"{(runs >= 10).mean():.1%}; runs of 20 or more: {(runs >= 20).mean():.1%}"
    )
    print(
        f"possessions in runs of 1 to 4: {runs[runs <= 4].sum() / runs.sum():.1%}; "
        f"in runs of 15 or more: {runs[runs >= 15].sum() / runs.sum():.1%}"
    )
    inside_team = (t.groupby(["espn_game_id", "team"]).lineup.nunique()).describe()
    print(
        f"\ndistinct fives per team per game: mean {inside_team['mean']:.1f}, "
        f"median {inside_team['50%']:.0f}, max {inside_team['max']:.0f}"
    )


def sanity(poss: pd.DataFrame) -> None:
    print("\n=== Sanity checks ===")
    five = poss.offense_players.map(len).eq(5) & poss.defense_players.map(len).eq(5)
    print(f"five a side: {five.mean():.2%}")
    print(f"possessions per team-game: {len(poss) / (2 * poss.espn_game_id.nunique()):.1f}")
    print(
        f"points over the possession's points_defense plus points: "
        f"{poss.points.sum() + poss.points_defense.sum():,}"
    )
    print(
        f"start before end: {(poss.end_seconds >= poss.start_seconds).mean():.4%}; "
        f"first action in [start, end]: "
        f"{((poss.first_action_seconds >= poss.start_seconds) & (poss.first_action_seconds <= poss.end_seconds)).mean():.4%}"  # noqa: E501,B905
    )
    print(
        f"offense and defense lists overlap: "
        f"{sum(len(set(a) & set(b)) > 0 for a, b in zip(poss.offense_players, poss.defense_players)):,}"  # noqa: E501,B905
    )


def main() -> None:
    poss, ev = load()
    sanity(poss)
    chart_points(poss)
    chart_length(poss)
    chart_shares(poss, ev)
    substitutions(poss)


if __name__ == "__main__":
    main()
