"""Entry point: python -m nbaprops.possessions [--tidy-dir data/tidy_long]

The possessions table: every game cut into possessions, in game order, from plays.parquet
and stints.parquet (nbaprops.plays and nbaprops.lineups already handle the ESPN quirks).
Writes <tidy-dir>/possessions.parquet (one row per possession) and
<tidy-dir>/possession_events.parquet (one row per player event, each counted play in
exactly one possession) and prints a check. No model is fitted here. It is the first step
of the possessions plan: the input to a sequence model and, later, a Markov chain.

Seasons: ESPN's label, 2025 = 2024-25. Only seasons up to 2025 are read: the plays and
stints files also hold 2025-26 and 2026-27, which this plan does not touch, so they are
cut by season as the first step after loading. Preseason (season_type 1), season_type 5
and game 401838140 (period-2 clocks above 12:00) are dropped as nbaprops.ingame says.

Expected (written 2026-12-04, before the first full build): about 95 to 105 possessions per
team per game in every season (the league's pace was 98 to 101 over these years); median
possession length 13 to 16 seconds, counted from the end of the last possession, so dead
time (timeouts, free-throw stoppages) is in it; points per possession 1.10 to 1.18 by
season, rising over the seasons with the three-point era. Against the box-score estimate
FGA - OREB + TOV + 0.44 x FTA the count should be within 2 on average (I expect a mean
difference under 1 and a mean absolute difference near 1.5, since the 0.44 is itself an
approximation). The two teams' counts in a game differ by at most 2 in 97% of games or
more. Points over possessions equal the final score in 99% or more of games; the misses
are the feed's, not the table's, because the feed's scoring plays disagree with the box
score in about 1% of games. Rebuilt from the possession events, each player's points,
rebounds, assists and threes equal what nbaprops.plays.player_totals gets from the raw
plays in every player-game (the table only re-files plays), and equal the box score in
98.5% to 99.5% of player-games, the same as the plays themselves. Five players a side in
99% or more of possessions (99.6% of stints are five a side).

Observed (first full build, 2018-19 to 2024-25 regular season and playoffs, 8,889 games,
1,762,495 possessions, 6,263,163 events, about 25 seconds; the figures below are from the
rebuild after the review fixes of the same day, 1,761,606 possessions, see "Review"):
possessions per team per game 98.0 to 100.4, median length 14.0 to 14.2 seconds, points
per possession 1.109 in 2018-19 rising to 1.157 in 2023-24 (1.148 in 2024-25): inside the
expected ranges. Points over possessions equal the final score in 99.72% of games; 24 of
the 25 misses are games where the plays' own scoring plays disagree with the final score
(the feed's), the other one has a technical free throw with no team in the feed, which the
table gives to the possession's offense and so to the wrong side. Possession events
rebuild pts, reb, ast and fg3m exactly as nbaprops.plays.player_totals does in 100% of
player-games, so the box-score matches (99.91%, 99.12%, 99.76%, 99.98% exact) are the
plays' own. Against the box-score estimate the count is NOT within 2 as expected (mean
-2.23, mean absolute 2.41). The estimate is the loose part, not the table: it subtracts
only the players' offensive rebounds, and about 3.3 live offensive rebounds a team-game
are credited to the team (a blocked shot or a loose ball out of bounds that the offense
keeps), each of which keeps a possession going; the box-score file has player rows only,
so team turnovers (0.7 a team-game) are missing from it as well. With team rebounds and
turnovers counted from the plays (c2) it is mean +0.81, mean absolute 1.15, within 2 in
84% of team-games. The two teams differ by at most 2 in 98.3% of games. Five a side in
99.69% of possessions. Endings: 564 possessions (0.03%) ended as other and 1,407 started
as unrecorded (feed gaps); 47 possessions last over 60 seconds (a gap of missing plays).
The same team has two possessions in a row in 0.89% of possessions, nearly all at a
period start (g). Against expectation: all met except the box-score estimate, which was
my error about what the estimate counts, not about the table.

Review (2026-12-04, after the first build; the Expected paragraph was not touched). Four
things were changed and the table rebuilt. (1) The single free throw of an away-from-play
or transition take foul used to end a possession and open another for the same team; it
now follows the keep-the-ball rule written below (about 890 fewer possessions; the two
teams within 2 went from 97.6% to 98.3%). (2) A rebound row after a missed last flagrant
or clear-path free throw is dead-ball and no longer counts in n_oreb, and the ball goes
to the shooter's team whether or not the feed logs that row. (3) A possession opened for
one team where the other team acts first is now marked unrecorded instead of keeping the
start it was opened with (544 to 1,407 unrecorded starts; no possession added or removed).
(4) A missed technical free throw no longer makes the walk skip the rebound of a later
free-throw trip. Check (g) was added. Player totals from the events did not change.

Known and left alone: 11 All-Star and exhibition games (Team LeBron, Team Giannis, Team
Durant, Team Chuck, Team Shaq, USA, Eastern Conf All-Stars as home team; season_type 2 in
games.parquet, three of them one period long) are in the table; filter them by team name
before modelling. Game 401468786 has plays for three periods only.

Rules for the cases that need one. A possession is one team's turn with the ball: it opens
when a team gets the ball and ends at the first of the endings below.

    Endings (a short fixed list): made_two, made_three, miss_def_rebound, turnover,
    free_throws, end_period, plus one the data forces, other (see "unrecorded").
    Starts: period_start, after_make, after_def_rebound, after_turnover, after_free_throws,
    jump_ball, offensive_rebound (only after a missed and-one free throw), unrecorded.
    The offense changes from one possession to the next except at a period start, after
    an offensive_rebound or unrecorded start, and where keep-the-ball free throws (below)
    hand a team the ball straight after its own possession; check (g) counts these.

    Offensive rebounds and tip-ins: an offensive rebound does NOT end the possession (the
    standard definition). The next shot, a tip-in or putback, is in the same possession;
    n_oreb and n_fga count them. A defensive rebound ends it (miss_def_rebound).
    Team rebounds: counted like player rebounds with no player; one by the shooter's team
    is offensive, by the other team defensive.
    Dead-ball rebounds between free throws: a rebound after a missed free throw that is
    not the last of its trip (or after a missed technical) is attached to the possession
    and changes nothing.
    And-ones: a made shot ends the possession at once (made_two or made_three). A free
    throw by the same team before anyone else acts belongs to that possession (and_one is
    True, its point is in points), and so does the shooting foul committed just before it.
    If that free throw misses and the shooter's team rebounds it, a new possession opens
    for the same team (start offensive_rebound); otherwise nothing follows.
    Free-throw trips: the possession ends when the last free throw of the trip is made
    (free_throws) or when the other team rebounds a miss of the last free throw
    (free_throws as well); a missed last free throw rebounded by the shooter's team keeps
    the possession going. Substitutions between free throws change nothing in the flow:
    they are not events, the lineup columns are as of the first action and start_stint and
    end_stint (and each event's own stint) show a change inside the possession.
    Technical fouls: the foul is not counted (the box score leaves technicals out of
    fouls) and the technical free throw (a shot with no trip behind it) is attached to
    whatever possession is open at that moment, with no effect on the flow. If the shooter
    is on the other team to the possession's offense the point goes to points_defense.
    Flagrant, clear-path, away-from-play and transition take fouls (the fouled team keeps
    the ball): once the trip is over, made or missed, if the shooter's team is the offense
    the possession simply continues (it keeps the ball); if the shooter's team is the
    other one the possession ends with free_throws and a new one opens for the shooter's
    team. A rebound row after a missed last free throw of such a trip is dead-ball: filed,
    not counted in n_oreb. The feed types flagrant and clear-path free throws as such. The
    one free throw of an away-from-play or transition take foul is typed plain "1 of 1";
    it is recognised by the last foul row before it, at the same clock, being one of
    those two fouls (about 1,300 free throws). If that free throw comes straight after
    its own team's basket it is treated as an and-one instead (in the feed the other team
    has the ball next).
    Foul committed: every foul except technicals and "No Foul" rows. Foul drawn: the feed
    names the fouled player only through the free throws, so the first free throw of every
    non-technical trip carries a foul_drawn event for its shooter; offensive fouls name no
    one (a handful of "double personal foul" texts do, not used).
    Jump balls: the opening tip changes nothing (the first action of the game decides who
    the first possession belongs to). A held ball inside a possession marks it; if the
    same team acts next the possession goes on, if the other team acts next the possession
    ends as other and a new one opens (start jump_ball).
    End-of-period heaves: an ordinary shot. A miss with no rebound ends the possession as
    end_period like any possession cut off by the horn; nothing special is done (the
    2025-26 rule that takes a missed heave off the shooter is outside the seasons read).
    Possessions with no action (a period with nothing but a stoppage, the empty possession
    opened after the last basket of a period) are dropped; any events they hold are filed
    in the previous possession.
    Late plays logged after the period-end row (same period) are filed in the last
    possession without changing the flow.
    Missing or out-of-order clocks: plays.py sorts by period, then clock running down, then
    sequence, so a late-logged play lands in its clock place; that order is trusted.
    Game seconds are clipped into their period (counted in the check, expected to be zero).
    Scoring plays whose team is missing: the side comes from the player (who was on the
    floor in that game's stints), else from the possession's offense; counted in the check.
    Unrecorded: when a shot, free throw or turnover arrives from a team that does not have
    the ball and no ending was logged (a missing rebound or turnover in the feed), the
    open possession is closed as other and a new one opens for the acting team (start
    unrecorded). If the possession that was open had no action yet (it was opened for
    one team after a basket, rebound, turnover or free throws, and the other team acts
    first: plays logged out of order, or a defensive team rebound followed by a loose-ball
    foul that gives the ball back), no possession is closed; it is handed to the acting
    team and its start becomes unrecorded. These are the feed's own gaps; the counts are
    in the check.

Columns of possessions.parquet: espn_game_id, season, possession (1, 2, ... in game order),
period, start_seconds (game seconds when the team got the ball: the end of the last
possession, or the period start), first_action_seconds, end_seconds, length (end minus
start), offense_home, offense_team, defense_team, margin_start (offense's side, at the first
action, before it), offense_score_start, defense_score_start, offense_players and
defense_players (five ESPN ids each, the stint at the first action), start_stint,
end_stint (stint ids as in stints.parquet), start_kind, ending, points (the offense's, free
throws included), points_defense (scored by the other team inside this possession:
technical and flagrant free throws), n_oreb, n_fga, n_fta, and_one, shooter_id (last shot
attempt), assister_id, rebounder_id (the defensive rebounder that ended it), turnover_id,
fouled_id (first free-throw shooter of the last trip), n_events.

Columns of possession_events.parquet: espn_game_id, possession, espn_player_id (empty for
team rebounds and team turnovers), home (the player's side), kind, points, game_seconds,
stint. Kinds: shot_attempt, shot_make (points 2 or 3), three_attempt, three_make (points
0: the shot_make row carries them), ft_attempt, ft_make (points 1), assist, oreb, dreb,
turnover, steal, block, foul_committed, foul_drawn. A block belongs to the possession of
the missed shot, a steal to the turnover's, a defensive rebound to the possession it
ends. Totals from these rows: pts = sum of points, reb = oreb + dreb, ast = assists, fg3m
= three_make.

    uv run --group model python -m nbaprops.possessions --tidy-dir data/tidy_long
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops import plays as plays_mod

LAST_SEASON = 2025  # ESPN label for 2024-25: nothing later is read
DROP_GAMES = {"401838140"}
DROP_SEASON_TYPES = {1, 5}  # preseason and season_type 5
PERIOD_SECONDS, OVERTIME_SECONDS, REGULATION_PERIODS = 720, 300, 4
ENDINGS = ["made_two", "made_three", "miss_def_rebound", "turnover", "free_throws",
           "end_period", "other"]  # fmt: skip
EVENT_KINDS = ["shot_attempt", "shot_make", "three_attempt", "three_make", "ft_attempt",
               "ft_make", "assist", "oreb", "dreb", "turnover", "steal", "block",
               "foul_committed", "foul_drawn"]  # fmt: skip
USED_CATEGORIES = {"shot", "free_throw", "rebound", "turnover", "foul", "jump_ball",
                   "period_end", "other"}  # fmt: skip
ONE_AND_ONE_WINDOW = 10.0  # seconds between a made shot and its and-one free throw
KEEP_BALL_FOULS = ["Away from Play Foul", "Transition Take Foul"]  # one free throw and the ball


def period_start(period: int) -> float:
    if period <= REGULATION_PERIODS:
        return float((period - 1) * PERIOD_SECONDS)
    return float(REGULATION_PERIODS * PERIOD_SECONDS + (period - REGULATION_PERIODS - 1) * 300)


def period_stop(period: int) -> float:
    if period <= REGULATION_PERIODS:
        return float(period * PERIOD_SECONDS)
    return period_start(period) + OVERTIME_SECONDS


class Poss:
    """One possession while it is being built."""

    __slots__ = (
        "offense", "start_kind", "start_sec", "period", "events", "actions", "awaiting",
        "ft_trip", "ft_pending", "skip_reb", "pending_jump", "pts", "n_oreb", "n_fga",
        "n_fta", "shooter", "assister", "rebounder", "turnover", "fouled", "and_one",
        "ending", "end_sec", "last_sec", "st0", "st1", "first_sec", "score_start", "closed",
    )  # fmt: skip

    def __init__(self, offense, start_kind, start_sec, period):
        self.offense = offense
        self.start_kind = start_kind
        self.start_sec = start_sec
        self.period = period
        self.events = []
        self.actions = 0
        self.awaiting = False  # a missed shot or free throw is waiting for its rebound
        self.ft_trip = False  # the miss being waited on was a last free throw
        self.ft_pending = False  # inside a free-throw trip, more to come
        self.skip_reb = False  # the next rebound is dead-ball (after a missed technical)
        self.pending_jump = False
        self.pts = {True: 0, False: 0}
        self.n_oreb = self.n_fga = self.n_fta = 0
        self.shooter = self.assister = self.rebounder = self.turnover = self.fouled = None
        self.and_one = False
        self.ending = None
        self.end_sec = None
        self.last_sec = start_sec
        self.st0 = self.st1 = None
        self.first_sec = None
        self.score_start = None
        self.closed = False


class Builder:
    """Walks one game's plays in order and cuts it into possessions."""

    def __init__(self, side_lookup=None):
        self.out: list[Poss] = []
        self.cur: Poss | None = None
        self.last: Poss | None = None  # the possession closed most recently
        self.and1_reb: Poss | None = None  # closed possession whose and-one miss awaits a rebound
        self.frozen = False
        self.period = 0
        self.score = {True: 0, False: 0}
        self.side_lookup = side_lookup
        self.side_guesses = 0
        self.clipped = 0

    # -- helpers ---------------------------------------------------------------------
    def open(self, offense, kind, sec, period):
        p = Poss(offense, kind, sec, period)
        self.cur = p
        self.out.append(p)
        return p

    def close(self, p, ending, sec):
        p.ending = ending
        p.end_sec = p.last_sec if ending == "other" else sec
        p.closed = True
        self.last = p
        self.and1_reb = None

    def side_of(self, side, pid):
        """The side an event belongs to: the row's, else from the player, else the offense."""
        if side is not None:
            return side
        self.side_guesses += 1
        if pid is not None and self.side_lookup is not None:
            found = self.side_lookup(pid)
            if found is not None:
                return found
        if self.cur is not None and self.cur.offense is not None:
            return self.cur.offense
        return True

    @staticmethod
    def ev(p, kind, pid, side, pts, sec, stint):
        p.events.append((kind, pid, side, pts, sec, stint))
        if sec > p.last_sec:
            p.last_sec = sec
        p.st1 = stint

    def act(self, p, r_sec, stint):
        """Mark an action by the offense; the first one fixes the lineup and score start."""
        if p.actions == 0:
            p.st0 = stint
            p.first_sec = r_sec
            p.score_start = (self.score[True], self.score[False])
        p.actions += 1

    def offense_acts(self, side, sec, stint):
        """Make the open possession belong to `side`, closing it as 'other' if it cannot."""
        p = self.cur
        if p.offense is None:
            p.offense = side
        elif p.offense != side:
            if p.actions == 0:
                # opened for the other team, which never acted: the feed logged no change
                p.offense = side
                p.start_kind = "unrecorded"
            else:
                kind = "jump_ball" if p.pending_jump else "unrecorded"
                self.close(p, "other", sec)
                p = self.open(side, kind, p.end_sec, p.period)
        elif p.pending_jump:
            p.pending_jump = False
        return p

    # -- one play --------------------------------------------------------------------
    def play(self, per, sec, cat, typ, side, pid, assist, block, steal, made, pa, sv, stint,
             ftn, ftm, ftc, off_reb, foul_ok):  # fmt: skip
        lo, hi = period_start(per), period_stop(per)
        if sec < lo or sec > hi:
            sec = min(max(sec, lo), hi)
            self.clipped += 1
        if per != self.period:
            if self.cur is not None and not self.cur.closed and self.cur.actions > 0:
                self.close(self.cur, "end_period", period_stop(self.period))
            self.period = per
            self.frozen = False
            self.and1_reb = None
            self.open(None, "period_start", lo, per)
        if cat == "period_end":
            if not self.frozen:
                p = self.cur
                if p is not None and not p.closed and p.actions > 0:
                    self.close(p, "end_period", sec)
                self.frozen = True
            return
        if self.frozen:
            self.late(cat, typ, side, pid, assist, block, steal, made, pa, sv, stint, ftn,
                      off_reb, foul_ok, sec)  # fmt: skip
            return
        p = self.cur
        if cat == "shot":
            side = self.side_of(side, pid)
            p = self.offense_acts(side, sec, stint)
            self.act(p, sec, stint)
            self.and1_reb = None
            p.ft_pending = p.ft_trip = p.skip_reb = False
            p.n_fga += 1
            p.shooter = pid
            self.shot_events(p, side, pid, assist, block, made, pa, sv, sec, stint)
            if made:
                p.assister = assist
                p.awaiting = False
                self.close(p, "made_three" if pa == 3 else "made_two", sec)
                self.open(not side, "after_make", sec, per)
            else:
                p.awaiting = True
        elif cat == "free_throw":
            self.free_throw(side, pid, made, sv, stint, ftn, ftm, ftc, sec)
        elif cat == "rebound":
            self.rebound(side, pid, typ, off_reb, stint, sec)
        elif cat == "turnover":
            side = self.side_of(side, pid)
            p = self.offense_acts(side, sec, stint)
            self.act(p, sec, stint)
            self.and1_reb = None
            p.ft_pending = p.awaiting = p.skip_reb = False
            self.ev(p, "turnover", pid, side, 0, sec, stint)
            if steal is not None:
                self.ev(p, "steal", steal, not side, 0, sec, stint)
            p.turnover = pid
            self.close(p, "turnover", sec)
            self.open(not side, "after_turnover", sec, per)
        elif cat == "foul":
            if foul_ok:
                side = self.side_of(side, pid)
                target = p
                last = self.last
                if (
                    p is not None
                    and p.actions == 0
                    and last is not None
                    and last.ending in ("made_two", "made_three")
                    and last.offense != side
                    and "Shooting" in typ
                    and sec - last.end_sec <= ONE_AND_ONE_WINDOW
                    and last.period == per
                ):
                    target = last  # the foul behind an and-one
                self.ev(target, "foul_committed", pid, side, 0, sec, stint)
        elif cat == "jump_ball" or (cat == "other" and typ in ("Jump Ball", "Jumpball")):
            if p is not None and p.actions > 0 and not p.closed:
                p.pending_jump = True

    def late(self, cat, typ, side, pid, assist, block, steal, made, pa, sv, stint, ftn, off_reb,
             foul_ok, sec):  # fmt: skip
        """A play logged after its period's end row: filed in the last possession, no flow."""
        p = self.last if self.last is not None else self.cur
        if p is None:
            return
        side = self.side_of(side, pid)
        if cat == "shot":
            self.shot_events(p, side, pid, assist, block, made, pa, sv, sec, stint)
        elif cat == "free_throw":
            self.ft_events(p, side, pid, made, sv, ftn, sec, stint)
        elif cat == "rebound":
            self.ev(p, "oreb" if off_reb else "dreb", pid, side, 0, sec, stint)
        elif cat == "turnover":
            self.ev(p, "turnover", pid, side, 0, sec, stint)
            if steal is not None:
                self.ev(p, "steal", steal, not side, 0, sec, stint)
        elif cat == "foul" and foul_ok:
            self.ev(p, "foul_committed", pid, side, 0, sec, stint)

    def shot_events(self, p, side, pid, assist, block, made, pa, sv, sec, stint):
        self.ev(p, "shot_attempt", pid, side, 0, sec, stint)
        if pa == 3:
            self.ev(p, "three_attempt", pid, side, 0, sec, stint)
        if made:
            self.ev(p, "shot_make", pid, side, sv, sec, stint)
            p.pts[side] += sv
            self.score[side] += sv
            if pa == 3:
                self.ev(p, "three_make", pid, side, 0, sec, stint)
            if assist is not None:
                self.ev(p, "assist", assist, side, 0, sec, stint)
        elif block is not None:
            self.ev(p, "block", block, not side, 0, sec, stint)

    def ft_events(self, p, side, pid, made, sv, ftn, sec, stint):
        if ftn == 1:
            self.ev(p, "foul_drawn", pid, side, 0, sec, stint)
        self.ev(p, "ft_attempt", pid, side, 0, sec, stint)
        if made:
            self.ev(p, "ft_make", pid, side, sv, sec, stint)
            p.pts[side] += sv
            self.score[side] += sv

    def free_throw(self, side, pid, made, sv, stint, ftn, ftm, ftc, sec):
        side = self.side_of(side, pid)
        p = self.cur
        if ftc == 2:  # technical: filed, no flow
            self.ft_events(p, side, pid, made, sv, 0, sec, stint)
            p.skip_reb = not made
            return
        last = self.last
        if (
            ftc in (0, 3)
            and p.actions == 0
            and last is not None
            and last.ending in ("made_two", "made_three")
            and last.offense == side
            and last.period == p.period
            and sec - last.end_sec <= ONE_AND_ONE_WINDOW
        ):  # the free throw of an and-one
            last.and_one = True
            self.ft_events(last, side, pid, made, sv, ftn, sec, stint)
            last.end_sec = max(last.end_sec, sec)
            last.n_fta += 1
            if ftn == 1:
                last.fouled = pid
            p.start_sec = max(p.start_sec, sec)
            if ftn == ftm and not made:
                self.and1_reb = last
            return
        if ftc == 3:
            ftc = 1
        p = self.offense_acts(side, sec, stint) if ftc == 0 else self.bonus_owner(side, p)
        self.act(p, sec, stint)
        self.and1_reb = None
        p.skip_reb = False
        p.n_fta += 1
        if ftn == 1:
            p.fouled = pid
        self.ft_events(p, side, pid, made, sv, ftn, sec, stint)
        if ftn < ftm:
            p.ft_pending = True
            p.awaiting = False
            return
        p.ft_pending = False
        if ftc == 1:  # the fouled team keeps the ball, made or missed
            p.awaiting = False
            if p.offense != side:
                self.close(p, "free_throws", sec)
                p = self.open(side, "after_free_throws", sec, p.period)
            p.skip_reb = not made  # the rebound row after a miss is dead-ball
            return
        if made:
            p.awaiting = False
            self.close(p, "free_throws", sec)
            self.open(not side, "after_free_throws", sec, p.period)
        else:
            p.awaiting = True
            p.ft_trip = True

    def bonus_owner(self, side, p):
        """Flagrant-type free throws: the possession of the shooter's team, or the open one."""
        if p.offense is None or p.actions == 0:
            p.offense = side
        return p

    def rebound(self, side, pid, typ, off_reb, stint, sec):
        p = self.cur
        if self.and1_reb is not None and p.actions == 0:
            target = self.and1_reb
            side = self.side_of(side, pid)
            self.ev(target, "oreb" if side == target.offense else "dreb", pid, side, 0, sec, stint)
            if side == target.offense:
                p.offense = side
                p.start_kind = "offensive_rebound"
            p.start_sec = max(p.start_sec, sec)
            self.and1_reb = None
            return
        if side is None:
            self.side_guesses += 1
            if pid is not None and self.side_lookup is not None:
                side = self.side_lookup(pid)
            if side is None and p.offense is not None:
                side = p.offense if off_reb else not p.offense
            if side is None:
                side = True
        if p.ft_pending or p.skip_reb:
            p.skip_reb = False
            self.ev(p, "oreb" if off_reb else "dreb", pid, side, 0, sec, stint)
            return
        if p.awaiting and p.offense is not None:
            if side == p.offense:
                self.ev(p, "oreb", pid, side, 0, sec, stint)
                p.n_oreb += 1
                p.awaiting = p.ft_trip = False
            else:
                self.ev(p, "dreb", pid, side, 0, sec, stint)
                p.rebounder = pid
                self.close(p, "free_throws" if p.ft_trip else "miss_def_rebound", sec)
                self.open(side, "after_def_rebound", sec, p.period)
            return
        # a rebound with no miss recorded: filed, no flow
        self.ev(p, "oreb" if off_reb else "dreb", pid, side, 0, sec, stint)

    # -- end of game -----------------------------------------------------------------
    def finish(self):
        p = self.cur
        if p is not None and not p.closed and p.actions > 0:
            self.close(p, "end_period", p.last_sec)
        result: list[Poss] = []
        carry: list[Poss] = []
        for q in self.out:
            if q.actions == 0:
                if q.events:
                    if result:
                        merge(result[-1], q)
                    else:
                        carry.append(q)
                continue
            for c in carry:
                merge(q, c)
            carry = []
            result.append(q)
        return result


def merge(target: Poss, extra: Poss) -> None:
    target.events.extend(extra.events)
    target.pts[True] += extra.pts[True]
    target.pts[False] += extra.pts[False]


def prepare(plays: pd.DataFrame) -> pd.DataFrame:
    """The columns the walk needs, as plain Python objects, for the plays that matter."""
    cat = plays.category.astype(str)
    typ = plays.type.astype(str)
    keep = cat.isin(USED_CATEGORIES)
    keep &= ~((cat == "other") & ~typ.isin(["Jump Ball", "Jumpball"]))
    p = plays[keep]
    cat, typ = cat[keep], typ[keep]
    nums = typ.str.extract(r"(\d) of (\d)").astype(float)
    foul_ok = (cat == "foul") & ~typ.str.contains("Technical|No Foul|Ejection|Delay")
    # The feed gives the one free throw of an away-from-play or transition take foul the
    # plain type "1 of 1"; it is told apart by the last foul before it, at the same clock.
    gid = p.espn_game_id.astype(str)
    last_foul = typ.where(foul_ok).groupby(gid).ffill()
    last_foul_sec = p.game_seconds.where(foul_ok).groupby(gid).ffill()
    single = (
        (typ == "Free Throw - 1 of 1")
        & last_foul.isin(KEEP_BALL_FOULS)
        & (last_foul_sec == p.game_seconds)
    )
    # free-throw class: 0 ordinary, 1 the fouled team keeps the ball, 2 technical, 3 the
    # single free throw above (1, unless it follows its own team's basket: then an and-one)
    ftc = np.where(typ.str.contains("Technical"), 2, np.where(typ.str.contains(
        "Flagrant|Clear Path"), 1, np.where(single, 3, 0)))  # fmt: skip

    def obj(col):
        return p[col].astype(object).where(p[col].notna(), None)

    return pd.DataFrame(
        {
            "gid": p.espn_game_id.astype(str),
            "per": p.period.astype(int),
            "sec": p.game_seconds.astype(float),
            "cat": cat,
            "typ": typ,
            "side": p.home.astype(object).where(p.home.notna(), None),
            "pid": obj("player_id"),
            "assist": obj("assist_id"),
            "block": obj("block_id"),
            "steal": obj("steal_id"),
            "made": p.made.fillna(False).astype(bool),
            "pa": p.points_attempted.fillna(0).astype(int),
            "sv": p.score_value.fillna(0).astype(int),
            "stint": p.stint.astype(int),
            "ftn": nums[0].fillna(0).astype(int).where(ftc != 2, 0),
            "ftm": nums[1].fillna(0).astype(int),
            "ftc": ftc,
            "off_reb": typ.str.startswith("Offensive"),
            "foul_ok": foul_ok,
        }
    ).reset_index(drop=True)


def build(plays: pd.DataFrame, stints: pd.DataFrame | None = None):
    """plays (already cut to the seasons wanted) -> (possessions, events, notes dict)."""
    names = (
        plays.dropna(subset=["team", "home"]).drop_duplicates(["espn_game_id", "home"])
        .assign(g=lambda d: d.espn_game_id.astype(str))
        .set_index(["g", "home"]).team.astype(str).to_dict()
    )  # fmt: skip
    prep = prepare(plays)
    gids = prep.gid.to_numpy()
    cuts = np.flatnonzero(np.r_[True, gids[1:] != gids[:-1], True])
    if len(cuts) - 1 != len(set(gids)):
        raise ValueError("plays are not grouped by game")
    stint_rows = stints.groupby("espn_game_id").indices if stints is not None else {}
    cols = [prep[c].tolist() for c in prep.columns[1:]]
    sides_cache: dict = {}
    rows, events = [], []
    notes = {"side_guesses": 0, "clipped": 0}
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        gid = gids[a]
        lookup = None
        if stints is not None and gid in stint_rows:
            idx = stint_rows[gid]

            def lookup(pid, idx=idx, gid=gid):
                if gid not in sides_cache:
                    sub = stints.iloc[idx]
                    home = {x for ps in sub.home_players for x in ps}
                    away = {x for ps in sub.away_players for x in ps}
                    sides_cache.clear()
                    sides_cache[gid] = (home, away)
                home, away = sides_cache[gid]
                return True if pid in home else False if pid in away else None

        g = Builder(lookup)
        for i in range(a, b):
            g.play(*[c[i] for c in cols])
        notes["side_guesses"] += g.side_guesses
        notes["clipped"] += g.clipped
        for n, q in enumerate(g.finish(), start=1):
            off = q.offense if q.offense is not None else True
            ss = q.score_start or (g.score[True], g.score[False])
            mine, theirs = (ss[0], ss[1]) if off else (ss[1], ss[0])
            rows.append(
                (
                    gid,
                    n,
                    q.period,
                    q.start_sec,
                    q.first_sec,
                    q.end_sec,
                    off,
                    names.get((gid, off)),
                    names.get((gid, not off)),
                    mine - theirs,
                    mine,
                    theirs,
                    q.st0,
                    q.st1,
                    q.start_kind,
                    q.ending,
                    q.pts[off],
                    q.pts[not off],
                    q.n_oreb,
                    q.n_fga,
                    q.n_fta,
                    q.and_one,
                    q.shooter,
                    q.assister,
                    q.rebounder,
                    q.turnover,
                    q.fouled,
                    len(q.events),
                )  # fmt: skip
            )
            for kind, pid, side, pts, sec, stint in q.events:
                events.append((gid, n, pid, side, kind, pts, sec, stint))
    poss = pd.DataFrame(rows, columns=POSS_COLUMNS)
    poss["first_action_seconds"] = poss.pop("first_sec")
    poss["end_seconds"] = poss.end_seconds.fillna(poss.start_seconds)
    poss["length"] = (poss.end_seconds - poss.start_seconds).clip(lower=0)
    ev = pd.DataFrame(events, columns=EVENT_COLUMNS)
    ev["home"] = ev.home.astype(bool)
    ev["kind"] = pd.Categorical(ev.kind, categories=EVENT_KINDS)
    poss["start_kind"] = poss.start_kind.astype("category")
    poss["ending"] = pd.Categorical(poss.ending, categories=ENDINGS)
    if stints is not None:
        poss = add_lineups(poss, stints)
    return poss, ev, notes


POSS_COLUMNS = [
    "espn_game_id", "possession", "period", "start_seconds", "first_sec", "end_seconds",
    "offense_home", "offense_team", "defense_team", "margin_start", "offense_score_start",
    "defense_score_start", "start_stint", "end_stint", "start_kind", "ending", "points",
    "points_defense", "n_oreb", "n_fga", "n_fta", "and_one", "shooter_id", "assister_id",
    "rebounder_id", "turnover_id", "fouled_id", "n_events",
]  # fmt: skip
EVENT_COLUMNS = ["espn_game_id", "possession", "espn_player_id", "home", "kind", "points",
                 "game_seconds", "stint"]  # fmt: skip


def add_lineups(poss: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Five a side, from the stint at the possession's first action."""
    s = stints[["espn_game_id", "stint", "home_players", "away_players"]].rename(
        columns={"stint": "start_stint"}
    )
    s = s.assign(espn_game_id=s.espn_game_id.astype(str))
    m = poss.merge(s, on=["espn_game_id", "start_stint"], how="left")
    home = m.offense_home.to_numpy()
    hp, ap = m.home_players.tolist(), m.away_players.tolist()
    m["offense_players"] = [h if o else a for h, a, o in zip(hp, ap, home, strict=True)]
    m["defense_players"] = [a if o else h for h, a, o in zip(hp, ap, home, strict=True)]
    return m.drop(columns=["home_players", "away_players"])


def reconstruct(ev: pd.DataFrame) -> pd.DataFrame:
    """Each player's pts, reb, ast, fg3m rebuilt from the possession events."""
    e = ev[ev.espn_player_id.notna()]
    kind = e.kind.astype(str)
    cols = {
        "pts": (e.points).where(kind.isin(["shot_make", "ft_make"]), 0),
        "reb": kind.isin(["oreb", "dreb"]).astype(int),
        "ast": (kind == "assist").astype(int),
        "fg3m": (kind == "three_make").astype(int),
    }
    d = pd.DataFrame({"espn_game_id": e.espn_game_id, "espn_player_id": e.espn_player_id, **cols})
    return d.groupby(["espn_game_id", "espn_player_id"], as_index=False).sum()


def load_plays(tidy: Path):
    """plays, stints, games, box cut to the seasons this plan may read, before anything else."""
    games = pd.read_parquet(tidy / "games.parquet")
    games["espn_game_id"] = games.espn_game_id.astype(str)
    ok = games[
        (games.season <= LAST_SEASON)
        & ~games.season_type.isin(DROP_SEASON_TYPES)
        & ~games.espn_game_id.isin(DROP_GAMES)
    ]
    keep = set(ok.espn_game_id)
    plays = pd.read_parquet(tidy / "plays.parquet")
    plays = plays[plays.espn_game_id.astype(str).isin(keep)].reset_index(drop=True)
    stints = pd.read_parquet(tidy / "stints.parquet")
    stints = stints[stints.espn_game_id.astype(str).isin(keep)].reset_index(drop=True)
    box = pd.read_parquet(tidy / "box_scores.parquet")
    box = box[box.espn_game_id.astype(str).isin(keep)].reset_index(drop=True)
    return plays, stints, ok.reset_index(drop=True), box


def estimate_from_plays(poss: pd.DataFrame, plays: pd.DataFrame) -> str:
    """(c2): the same estimate from the plays, with team rebounds and turnovers counted.

    The box-score file holds player rows only, so its OREB and TOV leave out team rebounds
    and team turnovers. Here every offensive rebound counts except those straight after a
    missed free throw that is not the last of its trip (or a missed technical): ESPN logs
    those as team rebounds but they are dead-ball. The rule is a look at the previous
    play, independent of the walk that builds the table.
    """
    cat, typ = plays.category.astype(str), plays.type.astype(str)
    keep = ~cat.isin(["substitution", "timeout", "review", "foul", "violation"])
    pl = plays[keep].assign(cat=cat[keep], typ=typ[keep], g=plays.espn_game_id.astype(str))
    pl = pl.reset_index(drop=True)
    n = pl.typ.str.extract(r"(\d) of (\d)").astype(float)
    ft_miss = (pl.cat == "free_throw") & (pl.made == False)  # noqa: E712
    ft_miss &= (n[0] < n[1]) | pl.typ.str.contains("Technical")
    dead = ft_miss.shift(1, fill_value=False) & (pl.g == pl.g.shift(1))
    pl["oreb"] = (pl.cat == "rebound") & pl.typ.str.startswith("Off") & ~dead
    pl["tov"] = pl.cat == "turnover"
    pl["fga"] = pl.cat == "shot"
    pl["fta"] = (pl.cat == "free_throw") & ~pl.typ.str.contains("Technical")
    a = pl[pl.home.notna()].groupby(["g", "home"])[["oreb", "tov", "fga", "fta"]].sum()
    a = a.reset_index()
    a["home"] = a.home.astype(bool)
    c = poss.groupby(["espn_game_id", poss.offense_home.rename("home")]).size().rename("n")
    t = a.merge(c.reset_index(), left_on=["g", "home"], right_on=["espn_game_id", "home"])
    d = t.n - (t.fga - t.oreb + t.tov + 0.44 * t.fta)
    return (
        f"(c2) the same from the plays (team rebounds and turnovers in, dead-ball team "
        f"rebounds out): mean {d.mean():+.2f}, mean absolute {d.abs().mean():.2f}, "
        f"within 2: {(d.abs() <= 2).mean():.1%}"
    )


def check(poss, ev, plays, games, box, notes=None) -> list[str]:
    """Reconciliation of the table against final scores, box scores and the raw plays."""
    lines = []
    games = games.assign(espn_game_id=games.espn_game_id.astype(str))
    season = games.set_index("espn_game_id").season
    poss = poss.assign(season=poss.espn_game_id.map(season))
    lines.append(
        f"possessions: {len(poss):,} in {poss.espn_game_id.nunique():,} games; events: {len(ev):,}"
    )
    if notes:
        lines.append(
            f"plays with a side that had to be guessed: {notes['side_guesses']:,}; "
            f"clocks clipped into their period: {notes['clipped']:,}"
        )
    long = (poss.length > 60).sum()
    lines.append(f"possessions longer than 60 seconds: {long:,} (gaps in the feed)")
    lines.append("endings: " + ", ".join(f"{k} {v:.1%}" for k, v in
                 poss.ending.value_counts(normalize=True).items()))  # fmt: skip
    lines.append("starts: " + ", ".join(f"{k} {v:.1%}" for k, v in
                 poss.start_kind.value_counts(normalize=True).items()))  # fmt: skip
    # (a) points over possessions against the final score
    home_pts = poss.points.where(poss.offense_home, poss.points_defense)
    away_pts = poss.points.where(~poss.offense_home, poss.points_defense)
    got = pd.DataFrame({"h": home_pts, "a": away_pts}).groupby(poss.espn_game_id).sum()
    fin = games.set_index("espn_game_id")[["home_score", "away_score"]].reindex(got.index)
    same = (got.h == fin.home_score) & (got.a == fin.away_score)
    lines.append(f"(a) points over possessions equal the final score: {same.mean():.2%} of games")
    miss = (got.h - fin.home_score).abs() + (got.a - fin.away_score).abs()
    lines.append(f"    games off by 1-2 points: {((miss > 0) & (miss <= 2)).mean():.2%}, "
                 f"by more: {(miss > 2).mean():.2%}")  # fmt: skip
    # (b) players
    played = box[~box.did_not_play].assign(espn_game_id=lambda d: d.espn_game_id.astype(str))
    keys = ["espn_game_id", "espn_player_id"]
    mine = reconstruct(ev)
    raw = plays_mod.player_totals(plays).assign(espn_game_id=lambda d: d.espn_game_id.astype(str))
    both = played.merge(mine, on=keys, how="left", suffixes=("", "_poss")).merge(
        raw[[*keys, "pts", "reb", "ast", "fg3m"]], on=keys, how="left", suffixes=("", "_plays")
    )
    lines.append(f"(b) player-games checked against the box score: {len(both):,}")
    for stat in ["pts", "reb", "ast", "fg3m"]:
        a = both[f"{stat}_poss"].fillna(0)
        r = both[f"{stat}_plays"].fillna(0)
        lines.append(
            f"    {stat:5s} possessions: exact {(a == both[stat]).mean():6.2%}, miss "
            f"{(a - both[stat]).abs().mean():.3f} | raw plays: exact "
            f"{(r == both[stat]).mean():6.2%}, miss {(r - both[stat]).abs().mean():.3f} | "
            f"possessions = plays: {(a == r).mean():6.2%}"
        )
    # (c) possession counts against the box-score estimate
    team = (
        box.assign(espn_game_id=box.espn_game_id.astype(str))
        .groupby(["espn_game_id", "home"], as_index=False)[["fga", "oreb", "tov", "fta"]]
        .sum()
    )
    team["estimate"] = team.fga - team.oreb + team.tov + 0.44 * team.fta
    n = poss.groupby(["espn_game_id", poss.offense_home.rename("home")]).size().rename("n")
    t = team.merge(n.reset_index(), on=["espn_game_id", "home"])
    d = t.n - t.estimate
    lines.append(
        f"(c) possessions minus FGA - OREB + TOV + 0.44 FTA, per team-game: mean {d.mean():+.2f}, "
        f"mean absolute {d.abs().mean():.2f}, within 2: {(d.abs() <= 2).mean():.1%}"
    )
    lines.append(estimate_from_plays(poss, plays))
    # (d) the two teams
    pair = t.pivot(index="espn_game_id", columns="home", values="n").dropna()
    gap = (pair[True] - pair[False]).abs()
    lines.append(f"(d) the two teams' counts differ by at most 2: {(gap <= 2).mean():.1%} of games "
                 f"(mean gap {gap.mean():.2f})")  # fmt: skip
    # (e) by season
    t["season"] = t.espn_game_id.map(season)
    per = t.groupby("season").n.mean()
    gs = poss.assign(pp=poss.points + poss.points_defense)
    by = gs.groupby("season").agg(length=("length", "median"), pp=("pp", "sum"), n=("pp", "size"))
    lines.append("(e) by season (ESPN label; 2025 = 2024-25): possessions per team per game, "
                 "median length (s), points per possession")  # fmt: skip
    for s in sorted(per.index):
        lines.append(
            f"    {s}: {per[s]:6.1f}  {by.loc[s, 'length']:5.1f}  "
            f"{by.loc[s, 'pp'] / by.loc[s, 'n']:.3f}"
        )
    # (f) lineups
    if "offense_players" in poss:
        full = poss.offense_players.map(
            lambda x: x is not None and len(x) == 5
        ) & poss.defense_players.map(lambda x: x is not None and len(x) == 5)
        lines.append(f"(f) possessions with five players a side: {full.mean():.2%}")
    # (g) the ball changes hands between possessions, except where a rule says it does not
    p = poss.sort_values(["espn_game_id", "possession"])
    twice = (p.espn_game_id == p.espn_game_id.shift()) & (p.offense_home == p.offense_home.shift())
    kinds = p.start_kind[twice].astype(str).value_counts()
    lines.append(
        f"(g) same team as the possession before: {twice.mean():.2%} of possessions ("
        + ", ".join(f"{k} {v:,}" for k, v in kinds.items())
        + ")"
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nbaprops.possessions", description=__doc__)
    p.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    args = p.parse_args(argv)
    t0 = time.time()
    plays, stints, games, box = load_plays(args.tidy_dir)
    print(f"read {len(plays):,} plays in {games.shape[0]:,} games, seasons <= {LAST_SEASON}")
    poss, ev, notes = build(plays, stints)
    poss["season"] = poss.espn_game_id.map(games.set_index("espn_game_id").season)
    front = ["espn_game_id", "season", "possession"]
    poss = poss[[*front, *[c for c in poss.columns if c not in front]]]
    poss.to_parquet(args.tidy_dir / "possessions.parquet", index=False)
    ev.to_parquet(args.tidy_dir / "possession_events.parquet", index=False)
    print(f"built in {time.time() - t0:.0f} seconds")
    for line in check(poss, ev, plays, games, box, notes):
        print(line)
    print(f"total {time.time() - t0:.0f} seconds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
