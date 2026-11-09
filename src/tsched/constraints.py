"""Constraint evaluation and fitness.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Hard constraints (each violation costs Weights.hard):
  H1 completeness   - every pair meets exactly once (SRR) or once each way (DRR)
  H2 team clash     - a team plays at most once in a round
  H3 venue conflict - a ground hosts at most one match per calendar day
  H4 blackout       - no home match at a ground during a round when it is unavailable
  H5 minimum rest   - at least min_rest_hours between two matches of the same team
  H6 slot capacity  - a slot holds at most slot_cap[r] matches (broadcast capacity)

Soft constraints (weighted penalties):
  S1 rest deficit   - days of rest below comfort_rest_hours, summed over all gaps
  S2 rest mismatch  - days by which opponents' rest differs beyond the tolerance
  S3 slot spread    - for each slot class (afternoon/evening/prime), the difference
                      between the most- and least-exposed team, summed over classes
  S4 breaks         - consecutive home-home or away-away rounds of a team

penalty = hard * (H1+...+H6) + sum_k w_k * S_k   (lower is better)
fitness = -penalty                               (higher is better, used by GA/MA)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .instance import Instance
from .schedule import Schedule

HARD_KEYS = ["H1_completeness", "H2_team_clash", "H3_venue_conflict",
             "H4_blackout", "H5_min_rest", "H6_slot_capacity"]
SOFT_KEYS = ["S1_rest_deficit_days", "S2_rest_mismatch_days", "S3_slot_spread",
             "S4_breaks"]


@dataclass
class Evaluation:
    penalty: float
    hard_total: int
    soft_total: float
    H1_completeness: int
    H2_team_clash: int
    H3_venue_conflict: int
    H4_blackout: int
    H5_min_rest: int
    H6_slot_capacity: int
    S1_rest_deficit_days: float
    S2_rest_mismatch_days: float
    S3_slot_spread: float
    S4_breaks: int
    # descriptive fairness statistics (not part of the penalty)
    mean_rest_hours: float
    min_rest_hours: float
    rest_spread_hours: float      # max - min of per-team mean rest

    @property
    def feasible(self) -> bool:
        return self.hard_total == 0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["feasible"] = self.feasible
        return d


def structural_violations(inst: Instance, s: Schedule) -> tuple[int, int]:
    """H1 and H2 counted from scratch, so any schedule (also hand-made ones) is checked."""
    n = inst.n
    # H2: per round, team appearances above 1
    h2 = 0
    for r in range(s.home.shape[0]):
        cnt = np.bincount(np.concatenate([s.home[r], s.away[r]]), minlength=n)
        h2 += int(np.clip(cnt - 1, 0, None).sum())
    # H1: count of each ordered (DRR) or unordered (SRR) pair must be exactly 1
    if inst.double_round_robin:
        m = np.zeros((n, n), dtype=np.int64)
        np.add.at(m, (s.home.ravel(), s.away.ravel()), 1)
        np.fill_diagonal(m, 1)
        h1 = int(np.abs(m - 1).sum())
    else:
        m = np.zeros((n, n), dtype=np.int64)
        a = np.minimum(s.home.ravel(), s.away.ravel())
        b = np.maximum(s.home.ravel(), s.away.ravel())
        np.add.at(m, (a, b), 1)
        iu = np.triu_indices(n, 1)
        h1 = int(np.abs(m[iu] - 1).sum())
    return h1, h2


def evaluate(inst: Instance, s: Schedule, check_structure: bool = True) -> Evaluation:
    n, R, M = inst.n, s.home.shape[0], s.home.shape[1]
    w = inst.weights
    rr = np.arange(R)[:, None]
    t_match = inst.slot_time[rr, s.slot]                 # (R, M)
    day_match = inst.slot_day[rr, s.slot]
    cls_match = inst.slot_class[rr, s.slot]
    venue = inst.home_venue_arr[s.home]                  # (R, M)

    h1, h2 = structural_violations(inst, s) if check_structure else (0, 0)

    # H3: venue used twice on the same day (pairs of matches beyond the first)
    key = venue * 100000 + day_match
    srt = np.sort(key, axis=1)
    h3 = int((srt[:, 1:] == srt[:, :-1]).sum())

    # H4: blackout
    h4 = int(inst.blackout[venue, rr].sum())

    # team-by-round time and home flag (valid when every team plays every round)
    team_time = np.full((n, R), np.nan)
    is_home = np.zeros((n, R), dtype=np.int8)
    team_time[s.home, rr] = t_match
    team_time[s.away, rr] = t_match
    is_home[s.home, rr] = 1
    gaps = np.diff(team_time, axis=1)                    # (n, R-1)
    if np.isnan(gaps).any():                              # only for malformed schedules
        gaps = np.where(np.isnan(gaps), inst.comfort_rest_hours, gaps)

    h5 = int((gaps < inst.min_rest_hours).sum())
    s1 = float(np.clip(inst.comfort_rest_hours - gaps, 0, None).sum() / 24.0)

    # S2: rest before round r (r >= 1) of home vs away team
    rest_before = np.concatenate([np.full((n, 1), np.nan), gaps], axis=1)  # (n, R)
    rh = rest_before[s.home, rr][1:]
    ra = rest_before[s.away, rr][1:]
    diff = np.abs(rh - ra)
    s2 = float(np.clip(diff - inst.mismatch_tolerance_hours, 0, None).sum() / 24.0)

    # S3: slot-class exposure spread across teams
    counts = np.zeros((n, 3), dtype=np.int64)
    np.add.at(counts, (s.home.ravel(), cls_match.ravel()), 1)
    np.add.at(counts, (s.away.ravel(), cls_match.ravel()), 1)
    s3 = float((counts.max(axis=0) - counts.min(axis=0)).sum())

    # H6: slot capacity
    occ = np.zeros((R, inst.S), dtype=np.int64)
    np.add.at(occ, (np.repeat(np.arange(R), M), s.slot.ravel()), 1)
    h6 = int(np.clip(occ - inst.slot_cap[:, None], 0, None).sum())

    # S4: breaks
    s4 = int((is_home[:, 1:] == is_home[:, :-1]).sum())

    hard = h1 + h2 + h3 + h4 + h5 + h6
    soft = (w.rest_deficit * s1 + w.rest_mismatch * s2 + w.slot_spread * s3
            + w.breaks * s4)
    team_mean = gaps.mean(axis=1)
    return Evaluation(
        penalty=float(w.hard * hard + soft), hard_total=hard, soft_total=float(soft),
        H1_completeness=h1, H2_team_clash=h2, H3_venue_conflict=h3, H4_blackout=h4,
        H5_min_rest=h5, H6_slot_capacity=h6, S1_rest_deficit_days=s1, S2_rest_mismatch_days=s2,
        S3_slot_spread=s3, S4_breaks=s4,
        mean_rest_hours=float(gaps.mean()), min_rest_hours=float(gaps.min()),
        rest_spread_hours=float(team_mean.max() - team_mean.min()))


class Evaluator:
    """Counts fitness evaluations so every algorithm can be given the same budget."""

    def __init__(self, inst: Instance):
        self.inst = inst
        self.count = 0

    def __call__(self, s: Schedule, check_structure: bool = False) -> Evaluation:
        self.count += 1
        return evaluate(self.inst, s, check_structure=check_structure)
