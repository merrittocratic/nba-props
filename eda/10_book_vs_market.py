"""EDA A9: when one sportsbook's line differs from the others', does betting toward them pay?

Catalog entry A9 in docs/eda_catalog.md. No model and nothing fitted, so every season is
used. Close snapshot (about an hour before tip), sportsbooks only (DFS prices are
placeholders), players who played, pushes left out of the bets.

    Main line        the sportsbook's line priced nearest 50/50 in the standard market
    Market line      the most common main line among the OTHER sportsbooks for that player
                     and market; needs at least 3 others and one line that is clearly the
                     most common (ties are left out)
    Toward the market   the sportsbook's line is higher than the market line: bet the
                     under there. Lower: bet the over. Always at that sportsbook's price.
    Blind            same-line cases, average of betting the over and betting the under
    Alternate rungs  the separate "alternate" markets (points, rebounds, assists, threes;
                     most sportsbooks price the over only). Same rule, applied to every
                     rung priced between 15% and 85%: overs when the sportsbook's main
                     line is lower than the market line, unders when it is higher.

Expected (written before running, 2026-11-29): a sportsbook's main line differs from the
market line in 15-25% of cases. Betting toward the market beats blind betting (about
-4.5%) everywhere but stays between -3% and 0% at DraftKings, FanDuel, BetMGM and
Caesars, and is +2% to +6% at Bovada and the other offshore sportsbooks. A bigger gap
gives a better return. Alternate overs in general return -8% to -12%; toward the market
they are between -5% and 0% at DraftKings and FanDuel. FanDuel alternate unders toward
the market are between -3% and +2%.

    uv run --group eda python eda/10_book_vs_market.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from charts import MUTED, SERIES, TIDY, save, style, titled
from plotly.subplots import make_subplots

from nbaprops.features import DFS, MARKETS, implied, profit

PG = ["event_id", "market", "player_key"]
MIN_OTHERS = 3
MIN_BETS = 1000  # sportsbooks with fewer bets than this are left off the charts
ALT_PRICE = (0.15, 0.85)  # alternate rungs priced outside this are too long or too short
FRESH_MIN = 10  # a quote updated more than this many minutes before the snapshot is old
GAPS = ([0.75, 1.25], ["0.5", "1", "1.5 or more"])
BOOKS = {
    "draftkings": "DraftKings",
    "fanduel": "FanDuel",
    "betmgm": "BetMGM",
    "williamhill_us": "Caesars",
    "fanatics": "Fanatics",
    "betrivers": "BetRivers",
    "pointsbetus": "PointsBet",
    "unibet_us": "Unibet",
    "barstool": "Barstool",
    "wynnbet": "WynnBet",
    "bovada": "Bovada (offshore)",
    "betonlineag": "BetOnline (offshore)",
    "mybookieag": "MyBookie (offshore)",
}
NAMES = {key: name for key, (name, _) in MARKETS.items()}


def load() -> pd.DataFrame:
    cols = [
        "event_id", "espn_game_id", "kind", "book", "market", "player_key", "point",
        "over_price", "under_price", "result", "player_status", "snapshot_ts", "last_update",
    ]  # fmt: skip
    po = pd.read_parquet(
        TIDY / "prop_outcomes.parquet", columns=cols, filters=[("kind", "==", "close")]
    )
    for c in ("book", "market", "result", "player_status"):
        po[c] = po[c].astype(str)
    po = po[(po.player_status == "played") & (po.point > 0) & ~po.book.isin(DFS)]
    po = po[po.result.isin(["over", "under", "push"])].drop(columns=["kind", "player_status"])
    po["alternate"] = po.market.str.endswith("_alternate")
    po["market"] = po.market.str.removesuffix("_alternate")
    po = po[po.market.isin(list(MARKETS))]
    age = pd.to_datetime(po.snapshot_ts, utc=True) - pd.to_datetime(po.last_update, utc=True)
    po["age_min"] = age.dt.total_seconds() / 60
    games = pd.read_parquet(TIDY / "games.parquet", columns=["espn_game_id", "season"])
    po = po.merge(games, on="espn_game_id", how="left").drop(columns=["snapshot_ts", "last_update"])
    po["over_ret"] = np.where(po.result == "over", profit(po.over_price), -1.0)
    po["under_ret"] = np.where(po.result == "under", profit(po.under_price), -1.0)
    po.loc[po.over_price.isna(), "over_ret"] = np.nan
    po.loc[po.under_price.isna(), "under_ret"] = np.nan
    po["p_over_vig"], po["p_under_vig"] = implied(po.over_price), implied(po.under_price)
    return po.reset_index(drop=True)


def main_lines(std: pd.DataFrame) -> pd.DataFrame:
    """One row per sportsbook, player, game and market: the rung priced nearest 50/50."""
    p = std.p_over_vig / (std.p_over_vig + std.p_under_vig)
    dist = (p - 0.5).abs().fillna(1.0)
    return std.loc[dist.groupby([std.book, *[std[c] for c in PG]], observed=True).idxmin()]


def market_line(main: pd.DataFrame) -> pd.DataFrame:
    """Add the most common main line among the other sportsbooks (blank if no clear one)."""
    main = main.assign(pg=main.groupby(PG, observed=True).ngroup())
    slim = main[["pg", "book", "point"]]
    pairs = slim.merge(slim, on="pg", suffixes=("", "_other"))
    pairs = pairs[pairs.book != pairs.book_other]
    count = pairs.groupby(["pg", "book", "point_other"]).size().rename("k").reset_index()
    by = count.groupby(["pg", "book"]).k
    count["others"], count["top"] = by.transform("sum"), by.transform("max")
    count["tied"] = (count.k == count.top).groupby([count.pg, count.book]).transform("sum")
    clear = count[(count.k == count.top) & (count.tied == 1) & (count.others >= MIN_OTHERS)]
    clear = clear.assign(agree=clear.k / clear.others).rename(
        columns={"point_other": "market_line"}
    )
    out = main.merge(clear[["pg", "book", "market_line", "others", "agree"]], on=["pg", "book"])
    out["gap"] = out.point - out.market_line
    return out.drop(columns="pg")


def clustered_se(ret: pd.Series, games: pd.Series) -> float:
    """Standard error of the mean return, treating bets in the same game as one cluster."""
    by_game = (ret - ret.mean()).groupby(games).sum()
    k = len(by_game)
    return float(np.sqrt(k / (k - 1) * (by_game**2).sum()) / len(ret)) if k > 1 else np.nan


def returns(d: pd.DataFrame, ret: str = "ret") -> pd.Series:
    d = d[d[ret].notna()]
    if d.empty:
        return pd.Series({"bets": 0, "return": np.nan, "se": np.nan})
    return pd.Series(
        {"bets": len(d), "return": d[ret].mean(), "se": clustered_se(d[ret], d.espn_game_id)}
    )


def table(d: pd.DataFrame, by, ret: str = "ret") -> pd.DataFrame:
    return d.groupby(by, observed=True).apply(returns, ret=ret, include_groups=False)


def main_line_test(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bets at the sportsbook's own main line. Returns (toward-the-market bets, by book)."""
    m = m[m.result != "push"].copy()
    m["blind"] = (m.over_ret + m.under_ret) / 2
    m["ret"] = np.select([m.gap > 0, m.gap < 0], [m.under_ret, m.over_ret], np.nan)
    m["side"] = np.select([m.gap > 0, m.gap < 0], ["line higher: under", "line lower: over"], "")
    m["size"] = pd.cut(m.gap.abs(), [0.25, *GAPS[0], np.inf], labels=GAPS[1])
    m["market_name"] = m.market.map(NAMES)
    off = m[m.gap != 0]
    same = m[m.gap == 0]

    profile = m.groupby("book").agg(
        lines=("gap", "size"),
        differs=("gap", lambda g: (g != 0).mean()),
        higher=("gap", lambda g: (g > 0).mean()),
        lower=("gap", lambda g: (g < 0).mean()),
        old_quote=("age_min", lambda a: (a > FRESH_MIN).mean()),
    )
    by_book = profile.join(table(off, "book")).join(
        table(same, "book", "blind").add_prefix("blind ")
    )
    by_book = by_book.sort_values("lines", ascending=False)
    print(f"\nMain lines: {len(m):,} sportsbook lines with a clear market line")
    print(f"  line differs from the market line in {(m.gap != 0).mean():.1%}")
    print("\nBy sportsbook (differs/higher/lower/old_quote are shares of its lines)")
    print(by_book.round(4).to_string())
    print("\nAll sportsbooks, toward the market:", returns(off).round(4).to_dict())
    print("All sportsbooks, blind (same line):", returns(same, "blind").round(4).to_dict())
    print("  blind overs:", returns(same, "over_ret").round(4).to_dict())
    print("  blind unders:", returns(same, "under_ret").round(4).to_dict())
    print("\nBy side\n", table(off, "side").round(4).to_string())
    print("\nBy market and size of the gap between the two lines (stat units)")
    print(table(off, ["market_name", "size"]).round(4).to_string())
    print("\nBy season (label = the year the season ends)")
    print(table(off, "season").round(4).to_string())
    print("\nChecks")
    fresh = off[off.age_min <= FRESH_MIN]
    print(f"  quotes at most {FRESH_MIN} min old:", returns(fresh).round(4).to_dict())
    agreed = off[off.agree >= 0.75]
    print("  3 in 4 other books share the market line:", returns(agreed).round(4).to_dict())
    one = off.sort_values("gap", key=np.abs).groupby(["event_id", "player_key"]).tail(1)
    print("  one bet per player and game (widest gap):", returns(one).round(4).to_dict())
    return off, by_book


def alternate_test(alt: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Every alternate rung at a sportsbook, by its main line against the market line."""
    keys = ["book", *PG]
    a = alt.merge(m[[*keys, "point", "market_line", "gap"]], on=keys, suffixes=("", "_main"))
    a = a[a.result != "push"]
    a["line"] = np.select([a.gap > 0, a.gap < 0], ["higher", "lower"], "same")
    a["rung"] = np.select(
        [a.point < a.market_line, a.point > a.market_line],
        ["rung below the market line", "rung above the market line"],
        "rung at the market line",
    )
    lo, hi = ALT_PRICE
    overs = a[a.p_over_vig.between(lo, hi)].assign(side="over", ret=lambda d: d.over_ret)
    unders = a[a.p_under_vig.between(lo, hi)].assign(side="under", ret=lambda d: d.under_ret)
    both = pd.concat([overs, unders], ignore_index=True)
    both = both[both.ret.notna()]
    both["toward"] = np.select(
        [
            (both.side == "over") & (both.line == "lower"),
            (both.side == "under") & (both.line == "higher"),
            both.line == "same",
        ],
        ["toward the market", "toward the market", "same line"],
        "away from the market",
    )
    by_book = table(both, ["side", "book", "toward"]).unstack("toward")
    print(f"\nAlternate rungs priced {lo:.0%}-{hi:.0%}: {len(both):,} bets possible")
    print("By side, sportsbook and whether the bet is toward the market")
    print(by_book.round(4).to_string())
    print("\nAll sportsbooks")
    print(table(both, ["side", "toward"]).round(4).to_string())
    print("\nToward the market, by where the rung sits")
    print(table(both[both.toward == "toward the market"], ["side", "rung"]).round(4).to_string())
    print("\nToward the market, by season")
    print(table(both[both.toward == "toward the market"], ["side", "season"]).round(4).to_string())
    return table(both, ["side", "book", "toward"]).reset_index()


def dots(fig, d: pd.DataFrame, name: str, color: str, row: int = 1, col: int = 1, show=True):
    fig.add_trace(
        go.Scatter(
            x=d["return"] * 100,
            y=d.label,
            mode="markers",
            name=name,
            legendgroup=name,
            showlegend=show,
            marker=dict(color=color, size=10),
            error_x=dict(array=2 * d.se * 100, color=color, thickness=1.5, width=0),
            customdata=d.bets,
            hovertemplate="%{y}: %{x:.1f}% on %{customdata:,} bets<extra>" + name + "</extra>",
        ),
        row=row,
        col=col,
    )


def chart_main(by_book: pd.DataFrame) -> None:
    d = by_book[by_book.bets >= MIN_BETS].sort_values("return")
    d = d.assign(label=[BOOKS.get(b, b) for b in d.index])
    blind = d.assign(**{"return": d["blind return"], "se": d["blind se"], "bets": d["blind bets"]})
    fig = make_subplots(rows=1, cols=1)
    dots(fig, blind, "Blind: same line as the market, average of over and under", MUTED)
    dots(fig, d, "Toward the market: under if its line is higher, over if lower", SERIES[0])
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title="Return per bet (%)", ticksuffix="%")
    fig.update_layout(height=560, legend=dict(orientation="h", y=-0.18))
    title = titled(
        "Betting a sportsbook's main line toward the market line, by sportsbook",
        "Unit: one sportsbook's main closing line for one player, game and market, all six"
        " markets, every season in the data, pushes left out.",
        "Market line = the most common main line among the other sportsbooks (at least"
        f" {MIN_OTHERS} others, ties left out).",
        "Bars span 2 standard errors either side, with bets in the same game counted as one"
        f" cluster. Sportsbooks with under {MIN_BETS:,} bets are left off.",
    )
    save(style(fig, title), "a9_main_line_toward_market.html")


def chart_alternate(by: pd.DataFrame) -> None:
    by = by[(by.bets >= MIN_BETS) & (by.toward != "away from the market")]
    by = by.assign(label=by.book.map(lambda b: BOOKS.get(b, b)))
    fig = make_subplots(
        rows=1, cols=2, shared_xaxes=False, subplot_titles=["Overs", "Unders"],
        horizontal_spacing=0.2,
    )  # fmt: skip
    colors = {"same line": MUTED, "toward the market": SERIES[0]}
    labels = {
        "same line": "Same main line as the market (every rung, no selection)",
        "toward the market": "Toward the market: overs if its main line is lower, unders if higher",
    }
    for col, side in enumerate(["over", "under"], start=1):
        order = by[(by.side == side) & (by.toward == "same line")].sort_values("return").label
        for group, color in colors.items():
            d = by[(by.side == side) & (by.toward == group)]
            d = d.set_index("label").reindex(order).dropna(subset=["return"]).reset_index()
            dots(fig, d, labels[group], color, 1, col, show=col == 1)
        fig.add_vline(x=0, line_color=MUTED, line_width=1, row=1, col=col)
        fig.update_xaxes(title="Return per bet (%)", ticksuffix="%", row=1, col=col)
    fig.update_layout(height=560, legend=dict(orientation="h", y=-0.18))
    lo, hi = ALT_PRICE
    title = titled(
        "Betting a sportsbook's alternate rungs toward the market line, by sportsbook",
        "Unit: one alternate rung (points, rebounds, assists, threes) priced between"
        f" {lo:.0%} and {hi:.0%}, close snapshot, every season in the data.",
        "A sportsbook's main line and the market line are as in the main-line chart; most"
        " sportsbooks price alternate overs only.",
        "Bars span 2 standard errors either side, clustered by game; groups under"
        f" {MIN_BETS:,} bets are left off.",
    )
    save(style(fig, title), "a9_alternate_toward_market.html")


def main() -> None:
    po = load()
    m = market_line(main_lines(po[~po.alternate]))
    _, by_book = main_line_test(m)
    chart_main(by_book)
    chart_alternate(alternate_test(po[po.alternate], m))


if __name__ == "__main__":
    main()
