"""Problem instance: teams, shared home grounds, venue blackouts and the match calendar.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Model (see documentation/problem_model.md for the full specification):
- A double round-robin (DRR, default) or single round-robin (SRR) league with n teams.
- Every team has a home ground. Some grounds are shared by two teams, which is the
  source of venue conflicts: a ground can host at most one match per calendar day.
- The season is a sequence of rounds. Each round belongs to a template (weekend or
  midweek) that defines the time slots in which its matches may be played.
- A venue may be unavailable (blackout) during a given round.
- Each slot can host at most ceil(M / slots in round) + capacity_slack matches
  (broadcast and officiating capacity), so matches must be spread over the slots.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# Slot templates: (label, day offset from round start in days, hour, class)
# Round start is the first day of the round (Saturday for weekend, Tuesday for midweek).
WEEKEND_SLOTS = [
    ("Sat 15:00", 0, 15.0, "afternoon"),
    ("Sat 17:30", 0, 17.5, "evening"),
    ("Sat 20:00", 0, 20.0, "prime"),
    ("Sun 15:00", 1, 15.0, "afternoon"),
    ("Sun 17:30", 1, 17.5, "evening"),
    ("Sun 20:00", 1, 20.0, "prime"),
]
MIDWEEK_SLOTS = [
    ("Tue 19:00", 0, 19.0, "evening"),
    ("Tue 21:00", 0, 21.0, "prime"),
    ("Wed 19:00", 1, 19.0, "evening"),
    ("Wed 21:00", 1, 21.0, "prime"),
]
SLOT_CLASSES = ["afternoon", "evening", "prime"]


@dataclass
class Weights:
    """Penalty weights. Hard violations dominate every soft term."""
    hard: float = 1000.0
    rest_deficit: float = 1.0      # per day of rest below the comfort threshold
    rest_mismatch: float = 1.0     # per day of opponent rest difference above tolerance
    slot_spread: float = 2.0       # per unit of (max - min) slot-class count across teams
    breaks: float = 1.0            # per home-home or away-away pair of consecutive rounds


@dataclass
class Instance:
    name: str
    teams: list[str]
    venues: list[str]
    home_venue: list[int]                 # venue index per team
    round_start_hours: list[float]        # hours from season start, one per round
    round_template: list[str]             # "weekend" or "midweek" per round
    round_dates: list[str]                # ISO date of the first day of each round
    blackouts: list[tuple[int, int]]      # (venue, round) pairs where venue is unavailable
    double_round_robin: bool = True
    min_rest_hours: float = 48.0          # hard minimum rest between two matches of a team
    comfort_rest_hours: float = 72.0      # soft target, deficit below it is penalised
    mismatch_tolerance_hours: float = 24.0
    capacity_slack: int = 0               # extra matches allowed per slot above the even share
    weights: Weights = field(default_factory=Weights)
    season_start: str = "2027-02-06"

    # ---- derived arrays (filled by prepare) ----
    def prepare(self) -> "Instance":
        n = len(self.teams)
        if n % 2:
            raise ValueError("Use an even number of teams; add a 'BYE' team for odd n.")
        self.n = n
        self.R = len(self.round_start_hours)
        expected = (2 if self.double_round_robin else 1) * (n - 1)
        if self.R != expected:
            raise ValueError(f"Calendar has {self.R} rounds, expected {expected}.")
        self.M = n // 2
        self.S = max(len(WEEKEND_SLOTS), len(MIDWEEK_SLOTS))
        self.n_slots = np.array([len(self._tmpl(r)) for r in range(self.R)])
        # absolute time (hours) and calendar day index for every (round, slot)
        self.slot_time = np.full((self.R, self.S), np.nan)
        self.slot_day = np.full((self.R, self.S), -1, dtype=np.int64)
        self.slot_class = np.full((self.R, self.S), -1, dtype=np.int64)
        for r in range(self.R):
            for s, (_, d, h, c) in enumerate(self._tmpl(r)):
                t = self.round_start_hours[r] + 24.0 * d + h
                self.slot_time[r, s] = t
                self.slot_day[r, s] = int(t // 24)
                self.slot_class[r, s] = SLOT_CLASSES.index(c)
        # H6 broadcast capacity: matches must be spread over the slots of a round
        self.slot_cap = np.array([-(-self.M // int(k)) + self.capacity_slack
                                  for k in self.n_slots], dtype=np.int64)
        self.home_venue_arr = np.array(self.home_venue, dtype=np.int64)
        self.V = len(self.venues)
        self.blackout = np.zeros((self.V, self.R), dtype=bool)
        for v, r in self.blackouts:
            self.blackout[v, r] = True
        return self

    def _tmpl(self, r: int):
        return WEEKEND_SLOTS if self.round_template[r] == "weekend" else MIDWEEK_SLOTS

    def slot_label(self, r: int, s: int) -> str:
        return self._tmpl(r)[s][0]

    def slot_datetime(self, r: int, s: int) -> datetime:
        start = datetime.fromisoformat(self.season_start)
        return start + timedelta(hours=float(self.slot_time[r, s]))

    # ---- persistence ----
    def to_json(self, path: str | Path) -> None:
        d = asdict(self)
        Path(path).write_text(json.dumps(d, indent=2))

    @staticmethod
    def from_json(path: str | Path) -> "Instance":
        d = json.loads(Path(path).read_text())
        d["weights"] = Weights(**d.get("weights", {}))
        d["blackouts"] = [tuple(x) for x in d["blackouts"]]
        return Instance(**d).prepare()


def make_calendar(n_rounds: int, start: str = "2027-02-06", midweek_every: int = 3):
    """Weekly rounds starting on Saturdays; after every `midweek_every` weekend rounds a
    midweek round (Tuesday/Wednesday) is inserted inside the following week."""
    start_dt = datetime.fromisoformat(start)
    hours, templ, dates = [], [], []
    day = 0  # days from season start; season starts on a Saturday
    weekend_count = 0
    while len(hours) < n_rounds:
        hours.append(day * 24.0)
        templ.append("weekend")
        dates.append((start_dt + timedelta(days=day)).date().isoformat())
        weekend_count += 1
        if len(hours) < n_rounds and weekend_count % midweek_every == 0:
            mid = day + 3  # Tuesday after the weekend
            hours.append(mid * 24.0)
            templ.append("midweek")
            dates.append((start_dt + timedelta(days=mid)).date().isoformat())
        day += 7
    return hours[:n_rounds], templ[:n_rounds], dates[:n_rounds]


def make_instance(n: int, seed: int = 0, shared_pairs: int | None = None,
                  blackout_rate: float = 0.04, double_round_robin: bool = True,
                  midweek_every: int = 3) -> Instance:
    """Generate a reproducible synthetic league.

    shared_pairs: number of grounds shared by two teams (default n // 4).
    blackout_rate: probability that a venue is unavailable in a given round.
    """
    if n % 2:
        raise ValueError("n must be even (add a bye team for odd leagues)")
    rng = np.random.default_rng(seed)
    shared_pairs = n // 4 if shared_pairs is None else shared_pairs
    teams = [f"Team {chr(65 + i)}" if i < 26 else f"Team {i + 1}" for i in range(n)]
    n_venues = n - shared_pairs
    venues = [f"Ground {i + 1}" for i in range(n_venues)]
    order = rng.permutation(n)
    home = [0] * n
    # first 2*shared_pairs teams in the random order share grounds pairwise
    for k in range(shared_pairs):
        home[order[2 * k]] = k
        home[order[2 * k + 1]] = k
    for j, t in enumerate(order[2 * shared_pairs:]):
        home[t] = shared_pairs + j
    n_rounds = (2 if double_round_robin else 1) * (n - 1)
    hours, templ, dates = make_calendar(n_rounds, midweek_every=midweek_every)
    blackouts = [(v, r) for v in range(n_venues) for r in range(n_rounds)
                 if rng.random() < blackout_rate]
    if double_round_robin:
        # A ground closed in leg-1 round r AND in its mirror r + n - 1 makes every mirrored
        # schedule infeasible (its team must host that opponent in one of the two legs),
        # so the mirror closure is dropped.
        bset = set(blackouts)
        blackouts = [(v, r) for v, r in blackouts
                     if not (r >= n - 1 and (v, r - (n - 1)) in bset)]
    inst = Instance(name=f"league_n{n}_s{seed}", teams=teams, venues=venues,
                    home_venue=[int(h) for h in home], round_start_hours=hours,
                    round_template=templ, round_dates=dates,
                    blackouts=[(int(v), int(r)) for v, r in blackouts],
                    double_round_robin=double_round_robin)
    return inst.prepare()


def mirrored_blackout_pairs(inst: Instance) -> list[tuple[int, int]]:
    """Grounds closed in both a leg-1 round and its mirror (makes a DRR infeasible)."""
    if not inst.double_round_robin:
        return []
    k = inst.n - 1
    return [(v, r) for v in range(inst.V) for r in range(k)
            if inst.blackout[v, r] and inst.blackout[v, r + k]]
