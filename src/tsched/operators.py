"""Genetic operators, repair and local-search moves on the chromosome.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Permutation genes (team_perm, round_order) use order-based crossovers that always
return permutations: OX (order crossover) or PMX (partially mapped crossover).
Orientation and slot genes use row-wise uniform crossover: each base round (flip) or
calendar round (slots) is inherited whole from one parent, so slot occupancy inside a
round is inherited intact and the capacity constraint is not broken by crossover.
"""
from __future__ import annotations

import numpy as np

from .schedule import Chromosome, Codec


# ---------------- permutation crossovers ----------------
def ox(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order crossover: copy a slice of p1, fill the rest in the order of p2."""
    n = len(p1)
    i, j = sorted(rng.choice(n + 1, 2, replace=False))
    child = np.full(n, -1, dtype=p1.dtype)
    child[i:j] = p1[i:j]
    used = set(p1[i:j].tolist())
    fill = [g for g in np.roll(p2, -j).tolist() if g not in used]
    pos = [(j + t) % n for t in range(n - (j - i))]
    child[pos] = fill
    return child


def pmx(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Partially mapped crossover."""
    n = len(p1)
    i, j = sorted(rng.choice(n + 1, 2, replace=False))
    child = p2.copy()
    child[i:j] = p1[i:j]
    mapping = {int(p1[t]): int(p2[t]) for t in range(i, j)}
    seg = set(p1[i:j].tolist())
    for t in list(range(0, i)) + list(range(j, n)):
        g = int(p2[t])
        while g in seg:
            g = mapping[g]
        child[t] = g
    return child


PERM_XO = {"ox": ox, "pmx": pmx}


def crossover(c1: Chromosome, c2: Chromosome, rng, perm_xo: str = "ox") -> Chromosome:
    f = PERM_XO[perm_xo]
    tp = f(c1.team_perm, c2.team_perm, rng)
    ro = f(c1.round_order, c2.round_order, rng)
    rows_f = rng.random(c1.flip.shape[0]) < 0.5
    flip = np.where(rows_f[:, None], c1.flip, c2.flip)
    rows_s = rng.random(c1.slots.shape[0]) < 0.5
    slots = np.where(rows_s[:, None], c1.slots, c2.slots)
    return Chromosome(tp, ro, flip.copy(), slots.copy())


def mutate(c: Chromosome, rate: float, rng: np.random.Generator) -> None:
    """Per-gene mutation probability `rate` on every gene block (in place)."""
    for perm in (c.team_perm, c.round_order):
        n = len(perm)
        for i in np.nonzero(rng.random(n) < rate)[0]:
            j = rng.integers(n)
            perm[i], perm[j] = perm[j], perm[i]
    mask = rng.random(c.flip.shape) < rate
    c.flip ^= mask
    R, M = c.slots.shape
    for r, m in zip(*np.nonzero(rng.random((R, M)) < rate)):
        m2 = rng.integers(M)            # swap with another match of the same round
        c.slots[r, m], c.slots[r, m2] = c.slots[r, m2], c.slots[r, m]


# ---------------- repair ----------------
def repair(c: Chromosome, codec: Codec, rng: np.random.Generator) -> None:
    """Best-effort repair of slot genes, in place.

    Removes slot-capacity overflow (H6) by moving matches to slots with spare capacity,
    and moves a match away from a same-day shared-ground clash (H3) only when a slot
    with spare capacity exists on another day. It never swaps matches, so when every
    slot of a round is full (midweek rounds, or 12-team weekend rounds) a ground clash
    stays and is left to the penalty and the search. The independent audit measured
    that H3 > 0 remains after repair in about 77% of random chromosomes; H6 is almost
    always removed. Rest and blackout violations are not touched.
    """
    inst = codec.inst
    s = codec.decode(c)
    venue = inst.home_venue_arr[s.home]
    for r in range(inst.R):
        k = int(inst.n_slots[r])
        cap = int(inst.slot_cap[r])
        occ = np.bincount(c.slots[r], minlength=k)
        order = rng.permutation(inst.M)
        used_days: dict[int, set] = {}
        for m in order:
            sl = int(c.slots[r, m])
            v = int(venue[r, m])
            day = int(inst.slot_day[r, sl])
            clash = day in used_days.get(v, set())
            if occ[sl] > cap or clash:
                cands = [x for x in range(k) if occ[x] < cap and
                         int(inst.slot_day[r, x]) not in used_days.get(v, set())]
                if cands:
                    new = int(rng.choice(cands))
                    occ[sl] -= 1
                    occ[new] += 1
                    c.slots[r, m] = new
                    sl, day = new, int(inst.slot_day[r, new])
            used_days.setdefault(v, set()).add(day)


# Note: two earlier local-search neighbourhoods (random moves and "focus" moves scored
# with full evaluations) were removed after they lost to the delta-evaluated slot descent
# in fastls.py; see documentation/methodology_notes.md section 2.


def seeded(codec: Codec, rng: np.random.Generator) -> Chromosome:
    """Heuristic seed: canonical (low-break) orientation and round order with random
    team labels and random slots. Used for a share of the initial population."""
    c = codec.random(rng)
    c.round_order = np.arange(codec.n - 1)
    c.flip[:] = False
    return c
