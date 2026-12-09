"""Parent selection for the GA and the MA.

Five methods are available (EAConfig.selection):

  tournament      draw k individuals at random, the one with the lowest penalty wins
  roulette        classic roulette wheel: slice proportional to the windowed fitness
                  f_i = P_max - P_i + eps   (the problem minimises the penalty P)
  roulette_sigma  roulette wheel on sigma-scaled fitness
                  f_i = max(0, 1 + (mean(P) - P_i) / (2 * std(P)))
  roulette_rank   roulette wheel on linear ranks (pressure s, 1 < s <= 2):
                  p_i = (2 - s) / mu + 2 * r_i * (s - 1) / (mu * (mu - 1)),
                  r_i = 0 for the worst individual and mu - 1 for the best
  sus             stochastic universal sampling: one spin of a wheel with equally
                  spaced pointers selects the whole mating pool of a generation

A Selector is built once per generation from the penalties of the population and
then asked for one parent index at a time.
"""
from __future__ import annotations

import numpy as np

METHODS = ["tournament", "roulette", "roulette_sigma", "roulette_rank", "sus"]


def wheel_probabilities(penalties: np.ndarray, method: str, pressure: float = 1.7) -> np.ndarray:
    """Selection probability of every individual (slice sizes of the wheel)."""
    p = np.asarray(penalties, dtype=float)
    mu = len(p)
    if method in ("roulette", "sus"):
        f = p.max() - p + 1e-9 * max(1.0, p.max())          # windowing: worst gets ~0
        if p.max() == p.min():
            f = np.ones(mu)
    elif method == "roulette_sigma":
        sd = p.std()
        f = np.ones(mu) if sd == 0 else np.maximum(0.0, 1.0 + (p.mean() - p) / (2.0 * sd))
        if f.sum() == 0:
            f = np.ones(mu)
    elif method == "roulette_rank":
        rank = np.empty(mu)
        rank[np.argsort(-p, kind="stable")] = np.arange(mu)   # worst -> 0, best -> mu - 1
        f = (2.0 - pressure) / mu + 2.0 * rank * (pressure - 1.0) / (mu * (mu - 1))
    else:
        raise ValueError(f"no wheel for selection method {method!r}")
    return f / f.sum()


def sus_pool(probs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Stochastic universal sampling: n equally spaced pointers, one random offset."""
    pointers = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(probs), pointers, side="right")
    idx = np.minimum(idx, len(probs) - 1)
    rng.shuffle(idx)                                        # pair parents at random
    return idx


class Selector:
    """Selects parent indices for one generation."""

    def __init__(self, penalties, method: str, rng: np.random.Generator,
                 tournament_k: int = 3, pressure: float = 1.7, pool_size: int = 0):
        if method not in METHODS:
            raise ValueError(f"unknown selection method {method!r}; choose from {METHODS}")
        self.pen = np.asarray(penalties, dtype=float)
        self.method, self.rng, self.k = method, rng, tournament_k
        self.pool, self.pos = None, 0
        if method != "tournament":
            self.probs = wheel_probabilities(self.pen, method, pressure)
            self.cum = np.cumsum(self.probs)
        if method == "sus":
            self.pool = sus_pool(self.probs, max(2, pool_size), rng)

    def pick(self) -> int:
        """Index of one selected parent."""
        if self.method == "tournament":
            idx = self.rng.choice(len(self.pen), self.k, replace=False)
            return int(min(idx, key=lambda i: self.pen[i]))
        if self.method == "sus":
            if self.pos >= len(self.pool):                   # pool used up: spin again
                self.pool, self.pos = sus_pool(self.probs, len(self.pool), self.rng), 0
            i = int(self.pool[self.pos])
            self.pos += 1
            return i
        return int(min(np.searchsorted(self.cum, self.rng.random(), side="right"),
                       len(self.pen) - 1))                   # one spin of the wheel
