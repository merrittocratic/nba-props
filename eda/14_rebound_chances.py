"""EDA D9: do rebound chances predict rebounds better than the rebound count?

Catalog entry D9 in docs/eda_catalog.md. Nine seasons (2018-19 onward).

    Chance            a rebound that was there to be had while the player was on the floor
                      (any rebound by either team in his stints, team rebounds included)
    Rebound share     his rebounds divided by his chances
    Expected chances  the average of the two teams' chances per 48 minutes over their
                      previous 20 games, scaled to 36 minutes
    Three predictions of tonight's rebounds per 36 minutes, all from his previous 10
    games:
        rate          his rebounds per 36
        share only    his rebound share x the league-average chances per 36
        share x chances tonight   his rebound share x tonight's expected chances
    Scored on player-games of 10+ minutes, weighted by minutes.

Expected (written before running, 2026-11-30): "share only" is level with "rate" (within
1%); "share x chances tonight" is 1-2% better. Rebound share is slightly steadier from
one 10-game block to the next than rebounds per 36 (correlation 0.80 against 0.78). The
top fifth of games by expected chances gives about 5% more rebounds per 36 than the
player's usual, the bottom fifth about 4% fewer.

    uv run --group eda python eda/14_rebound_chances.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import SERIES, save, style, titled
from gameplay import fifths, floor_time, load_box, load_games, load_plays, prior, weighted_mean

FORM, TEAM_WINDOW, MIN_TONIGHT = 10, 20, 10


def load() -> pd.DataFrame:
    games = load_games()
    box = load_box(games)
    plays = load_plays(games, ["stint", "category"])
    available = plays[plays.category == "rebound"].groupby(["espn_game_id", "stint"]).size()
    available = available.rename("chances").reset_index()
    floor = floor_time(games).merge(available, on=["espn_game_id", "stint"], how="left")
    mine = floor.fillna({"chances": 0}).groupby(["espn_game_id", "player"], as_index=False)
    box = box.merge(mine.chances.sum(), on=["espn_game_id", "player"], how="left")
    box = box.dropna(subset=["chances"])

    game = available.groupby("espn_game_id").chances.sum().rename("game_chances").reset_index()
    length = box.groupby("espn_game_id").minutes.sum().div(10).rename("game_minutes")
    game = game.merge(length.reset_index(), on="espn_game_id")
    game["per48"] = game.game_chances / game.game_minutes * 48
    team = box[["espn_game_id", "team", "tip_utc"]].drop_duplicates().merge(game, on="espn_game_id")
    team = team.sort_values("tip_utc")
    team["team_per48"] = prior(team, "team", "per48", TEAM_WINDOW, 10)
    mine_ = team[["espn_game_id", "team", "team_per48"]]
    theirs = mine_.rename(columns={"team": "opponent", "team_per48": "opp_per48"})
    box = box.merge(mine_, on=["espn_game_id", "team"]).merge(
        theirs, on=["espn_game_id", "opponent"]
    )
    box["expected_chances"] = (box.team_per48 + box.opp_per48) / 2 * 36 / 48

    for col in ("reb", "minutes", "chances"):
        box[f"{col}_sum"] = prior(box, "player", col, FORM, FORM, "sum")
    box["rate"] = box.reb_sum / box.minutes_sum * 36
    box["share"] = box.reb_sum / box.chances_sum.replace(0, np.nan)
    box["own_chances"] = box.chances_sum / box.minutes_sum * 36
    box["reb36"] = box.reb / box.minutes * 36
    return box


def main() -> None:
    box = load()
    d = box[(box.minutes >= MIN_TONIGHT) & box.share.notna() & box.expected_chances.notna()].copy()
    league = weighted_mean(d.chances / d.minutes * 36, d.minutes)
    print(f"player-games: {len(d):,}; chances per 36 minutes on the floor: {league:.1f};"
          f" average rebound share {d.reb.sum() / d.chances.sum():.3f}")  # fmt: skip
    predictions = {
        "Rate (rebounds per 36)": d.rate,
        "Share only": d.share * league,
        "Share x chances tonight": d.share * d.expected_chances,
    }
    rows = {}
    for name, pred in predictions.items():
        rows[name] = {
            "average miss": weighted_mean((d.reb36 - pred).abs(), d.minutes),
            "correlation": np.corrcoef(pred, d.reb36)[0, 1],
        }
    scores = pd.DataFrame(rows).T
    scores["vs rate (%)"] = (scores["average miss"] / scores["average miss"].iloc[0] - 1) * 100
    print("\nPredicting tonight's rebounds per 36")
    print(scores.round(4).to_string())

    # Steadiness: one 10-game block against the next, per player.
    block = box.assign(block=box.groupby("player").cumcount() // FORM)
    sums = block.groupby(["player", "block"])[["reb", "minutes", "chances"]].sum()
    sums = sums[(sums.minutes >= 150)].assign(
        rate=lambda s: s.reb / s.minutes * 36, share=lambda s: s.reb / s.chances
    )
    nxt = sums.groupby(level=0)[["rate", "share"]].shift(-1)
    both = sums.join(nxt.add_suffix("_next")).dropna()
    print("\nCorrelation of one 10-game block with the next:"
          f" rebounds per 36 {both.rate.corr(both.rate_next):.3f},"
          f" rebound share {both.share.corr(both.share_next):.3f}")  # fmt: skip

    d["group"] = fifths(d.expected_chances)
    d["against_usual"] = d.reb36 / d.rate.replace(0, np.nan) - 1
    usable = d[d.rate >= 2]
    by = usable.groupby("group", observed=True).apply(
        lambda g: pd.Series(
            {
                "rebounds per 36 against usual (%)": (
                    weighted_mean(g.reb36, g.minutes) / weighted_mean(g.rate, g.minutes) - 1
                )
                * 100,
                "chances per 36 tonight": weighted_mean(g.chances / g.minutes * 36, g.minutes),
                "player-games": len(g),
            }
        ),
        include_groups=False,
    )
    print("\nBy tonight's expected chances per 36 (from both teams' previous 20 games)")
    print(by.round(2).to_string())

    col = "rebounds per 36 against usual (%)"
    fig = go.Figure(
        go.Bar(
            x=by.index.astype(str),
            y=by[col],
            marker_color=SERIES[0],
            text=by[col].map("{:+.1f}%".format),
            textposition="outside",
            hovertemplate="Expected chances %{x} per 36<br>%{y:+.1f}% against his usual"
            "<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Expected rebound chances per 36 minutes tonight")
    fig.update_yaxes(title_text="Rebounds per 36 against his usual (%)")
    title = titled(
        "Expected rebound chances barely move a player's rebounds",
        "Each bar: one fifth of player-games, grouped by the two teams' average rebound"
        " chances over their previous 20 games. Height: rebounds per 36 minutes tonight"
        " against the player's previous 10 games.",
        "A chance is any rebound by either team while the player is on the floor."
        " Players with 10+ minutes tonight and 2+ rebounds per 36; 2018-19 onward.",
    )
    save(style(fig, title), "d9_rebounds_by_expected_chances.html")


if __name__ == "__main__":
    main()
