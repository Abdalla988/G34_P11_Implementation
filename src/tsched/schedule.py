"""Schedule representation, the circle method and the GA chromosome.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Two representations are used:

1. Schedule (phenotype): three (R x M) integer arrays
   home[r, m], away[r, m] - team indices of match m in calendar round r
   slot[r, m]             - time-slot index of that match inside round r
   Every algorithm (baselines, backtracking, GA, MA) produces this form and the
   same evaluator scores it, which keeps comparisons fair.

2. Chromosome (genotype) used by GA and MA:
   team_perm  (n,)        - assigns real teams to the positions of the circle method
   round_order (n-1,)     - order in which the n-1 base rounds are played in leg 1
   flip (n-1, M) bool     - reverses the base home/away orientation of a pair
                            (keyed by base round and pair, so it travels with the pair)
   slots (R, M) int       - time slot of each match, keyed by calendar round
   Leg 2 of a double round-robin mirrors leg 1 with home and away swapped.
   This encoding makes "every pair meets once per leg" and "a team plays at most once
   per round" true by construction, so the search concentrates on venue, rest,
   time-slot and break quality.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instance import Instance


def circle_method(n: int) -> np.ndarray:
    """Canonical 1-factorisation of K_n (n even) by the circle (polygon) method.

    Returns base[b, m, 0:2] = (home position, away position) for base round b.
    Orientation follows the classic alternation that keeps breaks low.
    """
    assert n % 2 == 0 and n >= 2
    k = n - 1
    base = np.zeros((k, n // 2, 2), dtype=np.int64)
    for b in range(k):
        # match with the fixed position n-1
        if b % 2 == 0:
            base[b, 0] = (b, n - 1)
        else:
            base[b, 0] = (n - 1, b)
        for i in range(1, n // 2):
            p, q = (b + i) % k, (b - i) % k
            base[b, i] = (p, q) if i % 2 == 1 else (q, p)
    return base


@dataclass
class Schedule:
    home: np.ndarray   # (R, M)
    away: np.ndarray   # (R, M)
    slot: np.ndarray   # (R, M)

    def copy(self) -> "Schedule":
        return Schedule(self.home.copy(), self.away.copy(), self.slot.copy())


@dataclass
class Chromosome:
    team_perm: np.ndarray
    round_order: np.ndarray
    flip: np.ndarray
    slots: np.ndarray

    def copy(self) -> "Chromosome":
        return Chromosome(self.team_perm.copy(), self.round_order.copy(),
                          self.flip.copy(), self.slots.copy())

    def key(self) -> bytes:
        return (self.team_perm.tobytes() + self.round_order.tobytes()
                + self.flip.tobytes() + self.slots.tobytes())


class Codec:
    """Builds chromosomes and decodes them into schedules for one instance."""

    def __init__(self, inst: Instance):
        self.inst = inst
        self.n, self.R, self.M = inst.n, inst.R, inst.M
        self.base = circle_method(self.n)
        self.legs = 2 if inst.double_round_robin else 1

    def random(self, rng: np.random.Generator) -> Chromosome:
        n, R, M = self.n, self.R, self.M
        slots = np.empty((R, M), dtype=np.int64)
        for r in range(R):
            slots[r] = rng.integers(0, self.inst.n_slots[r], size=M)
        return Chromosome(rng.permutation(n), rng.permutation(n - 1),
                          rng.random((n - 1, M)) < 0.5, slots)

    def identity(self) -> Chromosome:
        n, R, M = self.n, self.R, self.M
        slots = np.zeros((R, M), dtype=np.int64)
        return Chromosome(np.arange(n), np.arange(n - 1),
                          np.zeros((n - 1, M), dtype=bool), slots)

    def decode(self, c: Chromosome) -> Schedule:
        k = self.n - 1
        b = c.round_order                      # (k,)
        pairs = self.base[b]                   # (k, M, 2) positions
        f = c.flip[b][..., None]               # (k, M, 1)
        oriented = np.where(f, pairs[..., ::-1], pairs)
        teams = c.team_perm[oriented]          # (k, M, 2) team ids
        h1, a1 = teams[..., 0], teams[..., 1]
        if self.legs == 2:
            home = np.concatenate([h1, a1], axis=0)
            away = np.concatenate([a1, h1], axis=0)
        else:
            home, away = h1, a1
        return Schedule(home.copy(), away.copy(), c.slots.copy())

    # helpers used by local search: locate the gene that controls a calendar match
    def base_round_of(self, c: Chromosome, r: int) -> int:
        return int(c.round_order[r % (self.n - 1)])
