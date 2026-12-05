"""Who on the injury list counts as out for which upcoming game."""

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from nbaprops import absent  # noqa: E402


def ts(text):
    return pd.Timestamp(text, tz="UTC")


def listed():
    rows = [
        # team, id, name, status, return, edited
        ("Sixers", "1", "Out Soon Back", "Out", "2026-12-08", "2026-12-03T22:04Z"),
        ("Sixers", "2", "Day To Day", "Day-To-Day", "2026-12-06", "2026-12-03T22:04Z"),
        ("Sixers", "3", "Season Over", "Out", "2027-10-01", "2026-10-06T19:17Z"),
        ("Sixers", "4", "No Return Day", "Suspension", None, "2026-12-01T10:00Z"),
        ("Hawks", "5", "Hurt In The Game", "Out", "2026-12-12", "2026-12-05T07:00Z"),
    ]
    t = pd.DataFrame(rows, columns=["team", "espn_player_id", "player_name", "status",
                                    "return_date", "updated_at"])  # fmt: skip
    t["return_date"] = pd.to_datetime(t.return_date, utc=True)
    t["updated_at"] = pd.to_datetime(t.updated_at, utc=True)
    return t


def upcoming_rows():
    return pd.DataFrame(
        {
            "espn_game_id": ["g1", "g1", "g1", "g2", "g2"],
            "team": ["Sixers", "Sixers", "Hawks", "Sixers", "Hawks"],
            # g1 tips Dec 4, 7 pm Eastern; g2 tips Dec 9, 7 pm Eastern
            "tip_utc": [ts("2026-12-05T00:00Z")] * 3 + [ts("2026-12-10T00:00Z")] * 2,
        }
    )


def test_out_for_games_rules():
    out = absent.out_for_games(listed(), upcoming_rows())
    got = {(r.espn_game_id, r.player_name) for r in out.itertuples()}
    assert got == {
        ("g1", "Out Soon Back"),  # back Dec 8, the game is Dec 4
        ("g1", "Season Over"),
        ("g1", "No Return Day"),
        ("g2", "Season Over"),  # g2 is Dec 9: the Dec 8 return has passed
        ("g2", "No Return Day"),
        ("g2", "Hurt In The Game"),  # edited Dec 5, before g2 but after g1's tip
    }
    assert not (out.player_name == "Day To Day").any()
    assert list(out.columns) == ["espn_game_id", "team", "espn_player_id", "player_name"]


def test_test_season_stop_without_the_flag(capsys):
    assert absent.main(["--as-of", "2026-12-04", "--tidy-dir", "nowhere"]) == 2
    assert "STOP" in capsys.readouterr().out


def test_adjust_shift_lowers_full_strength_and_adds_a_share_of_the_effect():
    full, share = absent.ADJUST["pts"]
    assert absent.adjust_shift("pts") == full < 0
    assert absent.adjust_shift("pts", {"pts": 2.0}) == pytest.approx(full + 2.0 * share)
    assert absent.adjust_shift("reb", {"pts": 2.0}) == absent.ADJUST["reb"][0]
    parts = sum(absent.adjust_shift(s, {"pts": 1.0, "ast": 0.5}) for s in ("pts", "reb", "ast"))
    assert absent.adjust_shift("pts+reb+ast", {"pts": 1.0, "ast": 0.5}) == pytest.approx(parts)
